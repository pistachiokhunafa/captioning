"""Re-decode a finished run's test split from its best checkpoint and save one caption per image (Phase 8).

Training saved only corpus metrics and a few samples; the bootstrap CIs and paired tests need every test
caption. This loads checkpoints/<run_id>/best.pt, rebuilds the model and inputs from the saved config, runs the
same beam search as the final evaluation in src/train.py, and checks the corpus metrics against the run's
metrics.json.

    python scripts/decode_test.py <run_id> [<run_id> ...] [--data data] [--device mps]
    python scripts/decode_test.py <run_id> --split train --limit 1000     # bias/variance: train-set score

Writes results/runs/<run_id>/test_captions.json:
    {"run_id", "device", "commit", "checkpoint_epoch", "metrics": {...recomputed...},
     "recorded": {"cider", "bleu4"}, "captions": {filename: caption}}

The node evaluated with bf16 autocast on CUDA; the laptop decodes in fp32, so a few beams can differ. The
recomputed and recorded scores are both stored; the difference is printed and checked (--tolerance, CIDEr).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import Vocab, build_vocab, load_flickr8k, references  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.train import DEFAULTS, Inputs, build_model, generate_beam, git_commit, resolve_config  # noqa: E402
from src.utils import load_checkpoint  # noqa: E402


def decode_run(run_id: str, data: Path, device: torch.device, splits, tolerance: float,
               split: str = "test", limit: int | None = None, checkpoints: Path = ROOT / "checkpoints",
               out_root: Path = ROOT / "results" / "runs") -> dict:
    ck = load_checkpoint(checkpoints / run_id / "best.pt", device)
    cfg = resolve_config({k: v for k, v in ck["config"].items() if k in DEFAULTS})
    vocab = Vocab(ck["vocab"])
    if vocab.itos != build_vocab(splits).itos:
        raise SystemExit(f"{run_id}: checkpoint vocabulary differs from the one built from the data")
    inputs = Inputs(cfg, data, splits, vocab, device)
    pretrained_emb = None
    if cfg["embedding"] in ("glove_frozen", "glove_ft"):          # shape only: weights come from the checkpoint
        glove = data / cfg["glove_path"]
        pretrained_emb = torch.from_numpy(np.load(glove)) if glove.exists() else torch.zeros(len(vocab), 300)
    model = build_model(cfg, len(vocab), inputs.feat_dim, pretrained_emb).to(device)
    model.load_state_dict(ck["model"])
    if inputs.encoder is not None:
        inputs.encoder.load_state_dict(ck["encoder"])
    names = sorted(splits[split])[:limit]
    t0 = time.time()
    hyps, _ = generate_beam(model, inputs, names, vocab, cfg, device)
    refs = references(splits, split)
    metrics = compute_metrics({n: refs[n] for n in names}, hyps)
    if split != "test":                 # bias/variance: no recorded score to compare with
        path = out_root / run_id / f"{split}{limit or ''}_captions.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"run_id": run_id, "split": split, "images": len(names), "device": str(device),
                                    "commit": git_commit(), "decode": f"beam{cfg['beam_size']}",
                                    "metrics": metrics, "captions": {n: hyps[n][0] for n in names}}, indent=1) + "\n")
        print(f"{run_id} [{split}{limit or ''}]: CIDEr {metrics['cider']:.4f} BLEU-4 {metrics['bleu4']:.4f}", flush=True)
        return {"status": "ok"}
    recorded = json.loads((ROOT / "results" / "runs" / run_id / "metrics.json").read_text())
    diff = metrics["cider"] - recorded["cider"]
    out = {"run_id": run_id, "device": str(device), "commit": git_commit(), "checkpoint_epoch": ck.get("epoch"),
           "decode": f"beam{cfg['beam_size']}", "seconds": round(time.time() - t0, 1),
           "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()},
           "recorded": {"cider": recorded["cider"], "bleu4": recorded["bleu4"]},
           "captions": {n: hyps[n][0] for n in names}}
    path = out_root / run_id / "test_captions.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    status = "ok" if abs(diff) <= tolerance else "MISMATCH"
    print(f"{run_id}: CIDEr {metrics['cider']:.4f} (recorded {recorded['cider']:.4f}, diff {diff:+.4f}) "
          f"BLEU-4 {metrics['bleu4']:.4f} (recorded {recorded['bleu4']:.4f}) | {out['seconds']:.0f}s | {status}",
          flush=True)
    return out | {"status": status}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_ids", nargs="+")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    "mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--tolerance", type=float, default=0.01, help="max |recomputed - recorded| test CIDEr")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--limit", type=int, default=None, help="first N images of the split (sorted by filename)")
    ap.add_argument("--checkpoints", default=str(ROOT / "checkpoints"), help="<dir>/<run_id>/best.pt")
    ap.add_argument("--out-root", default=str(ROOT / "results" / "runs"), help="writes <dir>/<run_id>/*_captions.json")
    a = ap.parse_args()
    splits = load_flickr8k(Path(a.data))
    bad = []
    for run_id in a.run_ids:
        out_name = "test_captions.json" if a.split == "test" else f"{a.split}{a.limit or ''}_captions.json"
        if a.skip_existing and (Path(a.out_root) / run_id / out_name).exists():
            print(f"{run_id}: already decoded")
            continue
        if decode_run(run_id, Path(a.data), torch.device(a.device), splits, a.tolerance,
                      a.split, a.limit, Path(a.checkpoints), Path(a.out_root))["status"] != "ok":
            bad.append(run_id)
    if bad:
        print(f"{len(bad)} run(s) outside tolerance: {', '.join(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
