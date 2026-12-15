"""Copy only what decoding needs from checkpoints/<id>/best.pt to checkpoints/slim/<id>/best.pt (for upload).

Keeps model and encoder weights (as fp16), config, vocab and epoch; drops optimizer and scheduler state, which
are most of the file. Loading fp16 weights into the fp32 model is exact to fp16 precision; decoding on the
node runs under the same bf16 autocast as the original evaluation.

    python scripts/slim_checkpoints.py <run_id> [<run_id> ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent


def half(state: dict | None) -> dict | None:
    if state is None:
        return None
    return {k: (v.half() if torch.is_floating_point(v) else v) for k, v in state.items()}


def slim(run_id: str) -> Path:
    src = ROOT / "checkpoints" / run_id / "best.pt"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    dst = ROOT / "checkpoints" / "slim" / run_id / "best.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": half(ck["model"]), "encoder": half(ck.get("encoder")), "config": ck["config"],
                "vocab": ck["vocab"], "epoch": ck.get("epoch"), "run_id": run_id}, dst)
    print(f"{run_id}: {src.stat().st_size / 1e6:.0f} MB -> {dst.stat().st_size / 1e6:.0f} MB")
    return dst


if __name__ == "__main__":
    for rid in sys.argv[1:]:
        slim(rid)
