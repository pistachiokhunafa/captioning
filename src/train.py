"""Training entry point (PROJECT_SPEC.md §5).

    python -m src.train --config configs/<id>.json --data <dir> --out <dir> [--max_steps N] [--smoke]

<data> holds flickr8k/, karpathy/ and (frozen-encoder runs) features/ from src.features.
--smoke only reports the environment. Re-running with the same --out resumes from last.pt.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent

# Spec defaults for Baseline / Model A; a run config only lists what differs.
DEFAULTS = {
    "model": "sat", "encoder": "frozen", "seed": 0,
    "epochs": 30, "batch_size": 64, "lr": 4e-4, "encoder_lr": 1e-4,
    "dropout": 0.5, "lambda_att": 1.0, "att_reg_reduce": "mean", "use_beta": True, "deep_output": False,
    "grad_clip": 5.0, "patience": 8, "lr_patience": 3, "lr_decay": 0.8, "hflip": False,
    "precision": "bf16", "image_size": 256, "workers": 8, "features_in_memory": True,
    "init_from": None, "val_batch_size": 256, "beam_size": 3, "length_penalty": 0.7, "n_samples": 20, "n_attention": 5,
}


def git_commit() -> str:
    """Full hash of the commit this code is running from, or 'unknown'."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def gpu_name() -> str:
    """Name of the accelerator PyTorch will use."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "Apple MPS"
    return "none (CPU)"


def describe_data(data: Path | None) -> str:
    """One line per entry of the data folder, to check what is there."""
    if data is None:
        return "  (no --data given)"
    if not data.exists():
        return f"  {data} does NOT exist"
    lines = []
    for entry in sorted(data.iterdir()):
        if entry.is_dir():
            lines.append(f"  {entry.name}/  ({sum(1 for _ in entry.iterdir())} entries)")
        else:
            lines.append(f"  {entry.name}  ({entry.stat().st_size / 1e6:.1f} MB)")
    return "\n".join(lines) or "  (empty)"


def write_json(path: Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def smoke(args: argparse.Namespace, config: dict, run_id: str) -> None:
    """Report the environment and write minimal run outputs."""
    start = time.time()
    commit, gpu = git_commit(), gpu_name()
    print(f"run:    {run_id}")
    print(f"commit: {commit}")
    print(f"gpu:    {gpu}")
    print(f"torch:  {torch.__version__}")
    print(f"data:   {args.data}")
    print(describe_data(args.data))
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "config.json", config)
        write_json(args.out / "metrics.json", {
            "run_id": run_id, "smoke": True, "commit": commit, "gpu": gpu, "torch": torch.__version__,
            "seed": config.get("seed"), "seconds": round(time.time() - start, 1)})
        print(f"wrote config.json and metrics.json to {args.out}")


# --------------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------------

def build_model(cfg: dict, vocab_size: int) -> torch.nn.Module:
    from src.models.baseline import BaselineLSTM
    from src.models.sat import ShowAttendTell
    if cfg["model"] == "sat":
        return ShowAttendTell(vocab_size, dropout=cfg["dropout"], use_beta=cfg["use_beta"],
                              deep_output=cfg["deep_output"])
    if cfg["model"] == "baseline":
        return BaselineLSTM(vocab_size, dropout=cfg["dropout"])
    raise ValueError(f"unknown model {cfg['model']!r} (sat, baseline)")


class Inputs:
    """Where image features come from: the feature cache (frozen) or images + ResNet layer4 (finetune)."""

    def __init__(self, cfg: dict, data: Path, splits, vocab, device: torch.device):
        from src.data import CaptionDataset, FeatureCaptionDataset, FeatureStore
        self.cfg, self.data, self.device = cfg, Path(data), device
        self.finetune = cfg["encoder"] == "finetune"
        if self.finetune:
            from src.models.encoder import Encoder
            self.encoder = Encoder(pretrained=True, finetune_layer4=True).to(device)
            self.train_ds = CaptionDataset(data, "train", vocab, splits, image_size=cfg["image_size"], hflip=cfg["hflip"])
        elif cfg["encoder"] == "frozen":
            self.encoder = None
            self.store = FeatureStore(self.data / "features", in_memory=cfg["features_in_memory"])
            self.train_ds = FeatureCaptionDataset(self.store, splits, "train", vocab)
        else:
            raise ValueError(f"unknown encoder {cfg['encoder']!r} (frozen, finetune)")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """A training batch (images or cached features) -> (B,196,2048) on the device."""
        x = x.to(self.device, non_blocking=True)
        return self.encoder(x) if self.finetune else x.float()

    @torch.no_grad()
    def eval_features(self, names: list[str]) -> torch.Tensor:
        if not self.finetune:
            return torch.stack([self.store.get(n) for n in names]).to(self.device).float()
        from src.features import ImageList
        ds = ImageList(self.data / "flickr8k" / "Images", names, self.cfg["image_size"])
        images = torch.stack([ds[i][0] for i in range(len(ds))])
        return self.encoder(images.to(self.device))

    def train_mode(self, on: bool) -> None:
        if self.encoder is not None:
            self.encoder.eval()   # BatchNorm statistics stay frozen; layer4 weights still get gradients
            self.encoder.backbone[7].train(False)


@torch.no_grad()
def generate(model, inputs: Inputs, names: list[str], vocab, batch_size: int, device):
    """Greedy captions for names -> ({name: [caption string]}, {name: (words, alphas)})."""
    from src.decode import greedy
    from src.utils import autocast
    model.eval()
    hyps, attn = {}, {}
    for i in range(0, len(names), batch_size):
        chunk = names[i:i + batch_size]
        with autocast(device, inputs.cfg["precision"]):
            feats = inputs.eval_features(chunk)
            words, alphas = greedy(model, feats)
        for name, ids, al in zip(chunk, words, alphas):
            tokens = [vocab.itos[t] for t in ids]
            hyps[name] = [" ".join(tokens)]
            attn[name] = (tokens, al)
    return hyps, attn


@torch.no_grad()
def generate_beam(model, inputs: Inputs, names: list[str], vocab, cfg: dict, device):
    """Beam-search captions (k = cfg["beam_size"]) for names -> same format as generate()."""
    from src.decode import beam_search
    from src.utils import autocast
    model.eval()
    hyps, attn = {}, {}
    for i in range(0, len(names), cfg["val_batch_size"]):
        chunk = names[i:i + cfg["val_batch_size"]]
        with autocast(device, cfg["precision"]):
            feats = inputs.eval_features(chunk)
            for j, name in enumerate(chunk):
                ids, alphas = beam_search(model, feats[j], k=cfg["beam_size"], length_penalty=cfg["length_penalty"])
                tokens = [vocab.itos[t] for t in ids]
                hyps[name] = [" ".join(tokens)]
                attn[name] = (tokens, alphas)
    return hyps, attn


def train(cfg: dict, run_id: str, data: Path, out: Path, max_steps: int | None = None) -> dict:
    from src.data import build_vocab, collate, load_flickr8k, references
    from src.evaluate import bleu4, compute_metrics
    from src.models.sat import caption_loss, sat_loss
    from src.utils import CsvLog, Timer, autocast, load_checkpoint, pick_device, save_checkpoint, seed_everything

    timer = Timer()
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    device = pick_device()
    commit, gpu = git_commit(), gpu_name()
    print(f"run {run_id} | commit {commit[:7]} | gpu {gpu} | seed {cfg['seed']}", flush=True)

    splits = load_flickr8k(data)
    vocab = build_vocab(splits)
    vocab.save(out / "vocab.json")
    write_json(out / "config.json", cfg)
    model = build_model(cfg, len(vocab)).to(device)
    inputs = Inputs(cfg, data, splits, vocab, device)
    print(f"vocab {len(vocab)} | train captions {len(inputs.train_ds)} | truncated {inputs.train_ds.truncated}",
          flush=True)

    groups = [{"params": model.parameters(), "lr": cfg["lr"]}]
    if inputs.finetune:
        groups.append({"params": [p for p in inputs.encoder.parameters() if p.requires_grad], "lr": cfg["encoder_lr"]})
    opt = torch.optim.Adam(groups)

    start_epoch, best, best_epoch, stall, step = 1, -1.0, 0, 0, 0
    train_done = False
    if (out / "last.pt").exists():                      # resume after a lost node / restart
        ck = load_checkpoint(out / "last.pt", device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if inputs.finetune and ck.get("encoder"):
            inputs.encoder.load_state_dict(ck["encoder"])
        start_epoch, best, best_epoch, stall, step = ck["epoch"] + 1, ck["best"], ck["best_epoch"], ck["stall"], ck["step"]
        print(f"resumed from last.pt: epoch {ck['epoch']}, best val BLEU-4 {best:.4f}", flush=True)
        if stall >= cfg["patience"] or ck["epoch"] >= cfg["epochs"]:
            train_done = True
            print("training had already finished (early stop / max epochs): final evaluation only", flush=True)
    elif cfg["init_from"]:
        path = Path(cfg["init_from"])
        if not path.is_file():
            path = out.parent / cfg["init_from"] / "best.pt"
        model.load_state_dict(load_checkpoint(path, device)["model"])
        print(f"initialised decoder from {path}", flush=True)

    loader = DataLoader(inputs.train_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate,
                        num_workers=cfg["workers"], pin_memory=device.type == "cuda",
                        persistent_workers=cfg["workers"] > 0)
    val_names = sorted(splits["val"])
    val_refs = references(splits, "val")
    log = CsvLog(out / "train_log.csv", ["epoch", "step", "train_loss", "train_ce", "att_reg", "val_bleu4", "lr", "seconds"])

    def checkpoint(epoch: int) -> dict:
        return dict(model=model.state_dict(), optimizer=opt.state_dict(),
                    encoder=inputs.encoder.state_dict() if inputs.finetune else None,
                    epoch=epoch, best=best, best_epoch=best_epoch, stall=stall, step=step,
                    vocab=vocab.itos, config=cfg, run_id=run_id, commit=commit)

    def progress(status: str, epoch: int, extra: dict | None = None) -> dict:
        m = {"run_id": run_id, "smoke": False, "status": status, "commit": commit, "gpu": gpu, "seed": cfg["seed"],
             "model": cfg["model"], "encoder": cfg["encoder"], "epochs_run": epoch, "best_epoch": best_epoch,
             "val_bleu4_greedy": round(best, 4), "seconds": timer.seconds(), **(extra or {})}
        write_json(out / "metrics.json", m)
        return m

    epoch = start_epoch - 1
    for epoch in (range(0) if train_done else range(start_epoch, cfg["epochs"] + 1)):
        model.train()
        inputs.train_mode(True)
        sums, n = {"loss": 0.0, "ce": 0.0, "att_reg": 0.0}, 0
        for x, caps, _, _ in loader:
            caps = caps.to(device, non_blocking=True)
            with autocast(device, cfg["precision"]):
                logits, alphas = model(inputs.encode(x), caps)
            if alphas is not None:
                loss, parts = sat_loss(logits, alphas, caps[:, 1:], cfg["lambda_att"], cfg["att_reg_reduce"])
            else:
                loss = caption_loss(logits, caps[:, 1:])
                parts = {"ce": loss.item(), "att_reg": 0.0}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], cfg["grad_clip"])
            opt.step()
            step += 1
            n += 1
            sums["loss"] += loss.item()
            sums["ce"] += parts["ce"]
            sums["att_reg"] += parts["att_reg"]
            if max_steps and step >= max_steps:
                break

        hyps, _ = generate(model, inputs, val_names, vocab, cfg["val_batch_size"], device)
        val_b4 = bleu4({k: val_refs[k] for k in hyps}, hyps)
        if val_b4 > best:
            best, best_epoch, stall = val_b4, epoch, 0
            save_checkpoint(out / "best.pt", **checkpoint(epoch))
        else:
            stall += 1
            if stall % cfg["lr_patience"] == 0:
                for g in opt.param_groups:
                    g["lr"] *= cfg["lr_decay"]
        save_checkpoint(out / "last.pt", **checkpoint(epoch))
        log.write({"epoch": epoch, "step": step, "train_loss": round(sums["loss"] / max(n, 1), 4),
                   "train_ce": round(sums["ce"] / max(n, 1), 4), "att_reg": round(sums["att_reg"] / max(n, 1), 4),
                   "val_bleu4": round(val_b4, 4), "lr": opt.param_groups[0]["lr"], "seconds": timer.seconds()})
        progress("training", epoch)
        print(f"epoch {epoch} | loss {sums['loss'] / max(n, 1):.3f} | val BLEU-4 {val_b4:.4f} (best {best:.4f} @ {best_epoch}) "
              f"| {timer.seconds():.0f}s", flush=True)
        if stall >= cfg["patience"]:
            print(f"early stop: no improvement for {stall} epochs", flush=True)
            break
        if max_steps and step >= max_steps:
            break

    # Final evaluation with the best checkpoint.
    model.load_state_dict(load_checkpoint(out / "best.pt", device)["model"])
    if inputs.finetune and load_checkpoint(out / "best.pt", device).get("encoder"):
        inputs.encoder.load_state_dict(load_checkpoint(out / "best.pt", device)["encoder"])
    results = {}
    attn_all = {}
    for split in ("val", "test"):
        names = sorted(splits[split])
        hyps, attn = generate_beam(model, inputs, names, vocab, cfg, device)
        results[split] = compute_metrics(references(splits, split), hyps)
        attn_all[split] = (hyps, attn)
    write_samples(out / "samples.md", attn_all["test"][0], references(splits, "test"), cfg["n_samples"])
    if cfg["model"] == "sat":
        save_attention_examples(out / "attention", data, attn_all["test"][1], cfg["n_attention"])
    test = results["test"]
    if cfg["model"] == "sat":
        from src.models.sat import attention_entropy
        test["attention_entropy"] = attention_entropy([a for _, a in attn_all["test"][1].values()])
    metrics = progress("finished", epoch, {**{k: test[k] for k in ("bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider")},
                                          "decode": f"beam{cfg['beam_size']}", "test": test, "val": results["val"]})
    print(f"test: CIDEr {test['cider']:.3f}, BLEU-4 {test['bleu4']:.3f} (beam {cfg['beam_size']}) | {timer.seconds():.0f}s", flush=True)
    return metrics


def write_samples(path: Path, hyps: dict, refs: dict, n: int) -> None:
    lines = ["| image | generated | reference 1 | reference 2 |", "|---|---|---|---|"]
    for name in sorted(hyps)[:n]:
        lines.append(f"| {name} | {hyps[name][0]} | {refs[name][0]} | {refs[name][1]} |")
    Path(path).write_text("\n".join(lines) + "\n")


def save_attention_examples(folder: Path, data: Path, attn: dict, n: int) -> None:
    from src.visualize import save_attention_figure
    for name in sorted(attn)[:n]:
        words, alphas = attn[name]
        if alphas is not None and words:
            save_attention_figure(Path(data) / "flickr8k" / "Images" / name, words, alphas,
                                  Path(folder) / f"{Path(name).stem}.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="only report the environment")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    run_id = args.config.stem  # configs/<id>.json
    if args.smoke or config.get("smoke"):
        time.sleep(float(config.get("smoke_seconds", 0)))   # lets tests simulate a longer run
        smoke(args, config, run_id)
        return
    if args.data is None or args.out is None:
        sys.exit("--data and --out are required for training")
    unknown = set(config) - set(DEFAULTS) - {"est_gpu_min", "notes"}
    if unknown:
        sys.exit(f"unknown config keys: {sorted(unknown)}")
    train({**DEFAULTS, **config}, run_id, args.data, args.out, args.max_steps)


if __name__ == "__main__":
    main()
