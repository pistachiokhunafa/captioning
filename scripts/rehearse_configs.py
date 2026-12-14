"""Run every given config for a few steps on the 200-image subset, in dependency order (before every session).

    python scripts/rehearse_configs.py configs/2026-12-14_*.json [--out remote_outputs/.rehearse]

Catches crashes, shape mismatches and missing dependencies on the laptop instead of on a paid GPU node.
Each run: 2 optimisation steps per epoch for up to 3 epochs (so epoch-dependent features such as gradual
unfreezing at epoch 3 and the scheduled-sampling ramp really run), validation, then the full final evaluation.
Features that only exist on the node (ResNet-50, CLIP) and the GloVe matrix are replaced by random arrays
with the real shapes. Results are meaningless; only "did it run and write its outputs" matters.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
SMALL = ROOT / "data" / "flickr8k_small"
OVERRIDES = {"debug_steps_per_epoch": 2, "batch_size": 8, "val_batch_size": 16, "workers": 0, "scst_batch_images": 8, "lr_finder_steps": 15,
             "warmup_steps": 2, "n_attention": 2, "n_samples": 5, "features_in_memory": True}


def make_data(root: Path) -> Path:
    from src.data import build_vocab, load_flickr8k
    data = root / "data"
    if data.exists():
        return data
    data.mkdir(parents=True)
    for name in ("flickr8k", "karpathy", "features"):
        (data / name).symlink_to(SMALL / name)
    (data / "features_resnet50").symlink_to(SMALL / "features")
    clip = data / "features_clip"
    clip.mkdir()
    index = json.loads((SMALL / "features" / "index.json").read_text())
    np.save(clip / "features.npy", (np.random.default_rng(0).normal(size=(len(index), 196, 768)) * 0.5).astype(np.float16))
    (clip / "index.json").write_text(json.dumps(index))
    (data / "glove").mkdir()
    vocab = build_vocab(load_flickr8k(data))
    np.save(data / "glove" / "glove300_vocab.npy", np.random.default_rng(0).normal(size=(len(vocab), 300)).astype(np.float32))
    return data


def order(configs: dict[str, dict]) -> list[str]:
    """Topological order on init_from / distill_from (dependencies outside the set are ignored)."""
    done, out = set(), []

    def visit(rid: str, stack: tuple = ()) -> None:
        if rid in done:
            return
        if rid in stack:
            raise ValueError(f"dependency cycle at {rid}")
        for dep in (configs[rid].get("init_from"), configs[rid].get("distill_from")):
            if dep in configs:
                visit(dep, stack + (rid,))
        done.add(rid)
        out.append(rid)

    for rid in sorted(configs):
        visit(rid)
    return out


def main() -> int:
    from src.train import resolve_config, train
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "remote_outputs" / ".rehearse")
    args = parser.parse_args()
    configs = {p.stem: json.loads(p.read_text()) for p in args.configs}
    configs = {k: v for k, v in configs.items() if not v.get("smoke")}
    outputs = args.out / "outputs"
    if outputs.exists():
        shutil.rmtree(outputs)
    data = make_data(args.out)
    failures = []
    for rid in order(configs):
        cfg = resolve_config(configs[rid])
        epochs = min(cfg["epochs"], 3)
        cfg.update(OVERRIDES, epochs=epochs)
        t0 = time.time()
        try:
            m = train(cfg, rid, data, outputs / rid)
            files = sorted(p.name for p in (outputs / rid).iterdir())
            needed = {"metrics.json", "config.json"} | ({"lr_finder.csv"} if cfg["lr_finder"] else {"best.pt", "samples.md", "train_log.csv"})
            missing = needed - set(files)
            if missing or m.get("status") != "finished":
                raise RuntimeError(f"missing {missing} / status {m.get('status')}")
            print(f"OK   {rid:42s} {time.time() - t0:5.1f}s", flush=True)
        except Exception:
            failures.append(rid)
            print(f"FAIL {rid}\n{traceback.format_exc()}", flush=True)
    print(f"\n{len(configs) - len(failures)}/{len(configs)} configs ran" + (f"; FAILED: {failures}" if failures else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
