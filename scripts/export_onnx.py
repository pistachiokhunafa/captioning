"""Export the best captioner to ONNX (fp32 + int8) and check it against PyTorch (Phase 9, TECHNIQUES #43, #44).

    python scripts/export_onnx.py [--run 2026-12-15_tf3-clip-scst-mean_s0] [--images 50]

Two graphs, written to demo/model/ (git-ignored *.onnx), plus vocab.json and preprocess.json for the demo:
    encoder.onnx   image (B,3,224,224), CLIP-normalised -> image tokens (B,196,512)
                   = CLIP ViT-B/16 patch features followed by the decoder's img_proj + img_pos
    decoder.onnx   tokens (B,T) int64 incl. <start>, image tokens (B,196,512)
                   -> log-probabilities of the next word (B,V), last-layer cross-attention of that step (B,196)
    *.int8.onnx    the same graphs with int8 dynamic quantisation of the weights (onnxruntime quantize_dynamic)

Check: on the first --images test images (sorted by filename), the PyTorch model and each ONNX pair decode with
the same beam search (src.decode.beam_search, via an onnxruntime adapter) from the same preprocessed pixels.
Reports caption equality, attention difference, file sizes and CPU latency in results/onnx_export.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HOME", str(ROOT / "data" / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "data" / "torch_cache"))

from src.data import Vocab, load_flickr8k  # noqa: E402
from src.decode import beam_search  # noqa: E402
from src.features import CLIP_MEAN, CLIP_STD, ImageList  # noqa: E402
from src.train import DEFAULTS, build_model, resolve_config  # noqa: E402
from src.utils import load_checkpoint  # noqa: E402

OUT = ROOT / "demo" / "model"
OPSET = 17


class EncoderGraph(nn.Module):
    def __init__(self, clip: nn.Module, captioner: nn.Module):
        super().__init__()
        self.clip, self.captioner = clip, captioner

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.clip(pixel_values=images).last_hidden_state[:, 1:, :]     # drop CLS -> (B,196,768)
        return self.captioner.memory(feats)


class DecoderGraph(nn.Module):
    def __init__(self, captioner: nn.Module):
        super().__init__()
        self.captioner = captioner

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor):
        h, att = self.captioner.decode(tokens, memory)
        return torch.log_softmax(self.captioner.out(h[:, -1]), dim=-1), att[:, -1]


class OrtCaptioner:
    """init_state/step adapter so src.decode.beam_search drives the two onnxruntime sessions unchanged.
    Set .image (1,3,224,224) before calling beam_search (its feats argument is then a placeholder);
    state = (tokens so far, image tokens)."""

    def __init__(self, encoder_path: Path, decoder_path: Path):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.enc = ort.InferenceSession(str(encoder_path), opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(decoder_path), opts, providers=["CPUExecutionProvider"])

    def init_state(self, _feats):
        memory = self.enc.run(None, {"images": self.image.numpy()})[0]
        return torch.zeros(1, 0, dtype=torch.long), torch.from_numpy(memory)

    def step(self, prev_words, state, feats):
        tokens, memory = state
        if memory.size(0) != prev_words.size(0):          # first step: one image, then k beams
            memory = memory.expand(prev_words.size(0), -1, -1).contiguous()
        tokens = torch.cat([tokens, prev_words.unsqueeze(1)], dim=1)
        logp, att = self.dec.run(None, {"tokens": tokens.numpy(), "memory": memory.numpy()})
        return torch.from_numpy(logp), torch.from_numpy(att), (tokens, memory)


class TorchCaptioner:
    """Same interface for the PyTorch model, starting from images (so both paths see identical pixels)."""

    def __init__(self, enc: EncoderGraph, captioner: nn.Module):
        self.enc, self.captioner = enc, captioner

    def init_state(self, _feats):
        return torch.zeros(1, 0, dtype=torch.long), self.enc(self.image)

    def step(self, prev_words, state, feats):
        tokens, memory = state
        if memory.size(0) != prev_words.size(0):
            memory = memory.expand(prev_words.size(0), -1, -1)
        tokens = torch.cat([tokens, prev_words.unsqueeze(1)], dim=1)
        h, att = self.captioner.decode(tokens, memory)
        return self.captioner.out(h[:, -1]), att[:, -1], (tokens, memory)


def load(run: str):
    from transformers import CLIPVisionModel
    ck = load_checkpoint(ROOT / "checkpoints" / run / "best.pt", "cpu")
    cfg = resolve_config({k: v for k, v in ck["config"].items() if k in DEFAULTS})
    if cfg["features"] != "features_clip" or cfg["model"] != "transformer":
        raise SystemExit("export_onnx.py exports CLIP-feature Transformer runs only")
    vocab = Vocab(ck["vocab"])
    captioner = build_model(cfg, len(vocab), 768).eval()
    captioner.load_state_dict(ck["model"])
    clip = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16", attn_implementation="eager").eval()
    return cfg, vocab, EncoderGraph(clip, captioner).eval(), captioner


def export(enc: EncoderGraph, captioner: nn.Module) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    images = torch.randn(1, 3, 224, 224)
    torch.onnx.export(enc, (images,), OUT / "encoder.onnx", input_names=["images"], output_names=["memory"],
                      dynamic_axes={"images": {0: "batch"}, "memory": {0: "batch"}}, opset_version=OPSET,
                      dynamo=False)
    tokens = torch.tensor([[1, 4, 5]])
    memory = torch.randn(1, 196, captioner.d)
    torch.onnx.export(DecoderGraph(captioner).eval(), (tokens, memory), OUT / "decoder.onnx",
                      input_names=["tokens", "memory"], output_names=["logp", "attention"],
                      dynamic_axes={"tokens": {0: "batch", 1: "length"}, "memory": {0: "batch"},
                                    "logp": {0: "batch"}, "attention": {0: "batch"}},
                      opset_version=OPSET, dynamo=False)
    quantize()


def quantize() -> None:
    """int8 dynamic quantisation of MatMul weights only. Convolutions stay fp32: ONNX Runtime Web has no
    ConvInteger kernel, so a quantised CLIP patch embedding would not load in the browser demo."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    for name in ("encoder", "decoder"):
        quantize_dynamic(OUT / f"{name}.onnx", OUT / f"{name}.int8.onnx", weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="2026-12-15_tf3-clip-scst-mean_s0")
    ap.add_argument("--images", type=int, default=50)
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--quantize-only", action="store_true", help="re-make *.int8.onnx from the fp32 graphs")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    cfg, vocab, enc, captioner = load(a.run)
    if a.quantize_only:
        quantize()
    elif not a.skip_export:
        export(enc, captioner)
    (OUT / "vocab.json").write_text(json.dumps(vocab.itos))
    (OUT / "preprocess.json").write_text(json.dumps({
        "run": a.run, "image_size": 224, "resize": "bilinear, whole image to 224x224 (no crop)",
        "mean": list(CLIP_MEAN), "std": list(CLIP_STD), "beam_size": cfg["beam_size"],
        "length_penalty": cfg["length_penalty"], "max_len": 30, "block_repeat": True,
        "pad": 0, "start": 1, "end": 2, "grid": 14}, indent=1))

    splits = load_flickr8k(ROOT / "data")
    names = sorted(splits["test"])[: a.images]
    ds = ImageList(ROOT / "data" / "flickr8k" / "Images", names, 224, mean=CLIP_MEAN, std=CLIP_STD)
    # int8 on both graphs, and on one at a time, to see which graph loses accuracy when quantised
    pairs = {"onnx fp32": ("encoder.onnx", "decoder.onnx"),
             "onnx int8": ("encoder.int8.onnx", "decoder.int8.onnx"),
             "onnx enc fp32 + dec int8": ("encoder.onnx", "decoder.int8.onnx"),
             "onnx enc int8 + dec fp32": ("encoder.int8.onnx", "decoder.onnx")}
    systems = {"pytorch fp32": TorchCaptioner(enc, captioner),
               **{s: OrtCaptioner(OUT / e, OUT / d) for s, (e, d) in pairs.items()}}
    caps = {s: {} for s in systems}
    atts = {s: {} for s in systems}
    secs = {s: 0.0 for s in systems}
    for i, n in enumerate(names):
        img = ds[i][0].unsqueeze(0)
        for s, m in systems.items():
            m.image = img
            t0 = time.time()
            words, alphas = beam_search(m, torch.zeros(1, 1, 1), k=cfg["beam_size"],
                                        length_penalty=cfg["length_penalty"])
            secs[s] += time.time() - t0
            caps[s][n] = " ".join(vocab.itos[w] for w in words)
            atts[s][n] = alphas
    ref = "pytorch fp32"
    from src.data import references
    from src.evaluate import compute_metrics
    refs = references(splits, "test")
    report = {"run": a.run, "images": len(names), "opset": OPSET,
              "note": "CIDEr/BLEU-4 on these images only (document frequencies from their references)", "systems": {}}
    for s in systems:
        same = [n for n in names if caps[s][n] == caps[ref][n]]
        att_diff = max((float((atts[s][n] - atts[ref][n]).abs().max()) for n in same), default=None)
        files = [OUT / f for f in pairs[s]] if s != ref else []
        m = compute_metrics({n: refs[n] for n in names}, {n: [caps[s][n]] for n in names}, meteor=False)
        report["systems"][s] = {
            "cider": m["cider"], "bleu4": m["bleu4"],
            "identical_captions": f"{len(same)}/{len(names)}",
            "max_attention_diff_on_identical": None if s == ref else att_diff,
            "size_mb": round(sum(f.stat().st_size for f in files) / 1e6, 1) if files else None,
            "ms_per_image_cpu": round(1000 * secs[s] / len(names), 1),
            "differing": {n: [caps[ref][n], caps[s][n]] for n in names if caps[s][n] != caps[ref][n]}}
        print(f"{s:25s} CIDEr {m['cider']:.4f} BLEU-4 {m['bleu4']:.4f} | identical {len(same)}/{len(names)} | "
              f"{report['systems'][s]['size_mb']} MB | {report['systems'][s]['ms_per_image_cpu']} ms/image")
    report["examples"] = {n: caps[ref][n] for n in names[:5]}
    (ROOT / "results" / "onnx_export.json").write_text(json.dumps(report, indent=1) + "\n")
    print("wrote results/onnx_export.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
