"""Human-level reference (TECHNIQUES #16): score each test image's reference k against its other 4 references.

    python scripts/human_baseline.py --data data      -> results/human_baseline/metrics.json

Averaged over k = 1..5. Approximation: a human caption is scored against 4 references, the models against 5.
Runs on the laptop (no GPU, no model).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import load_flickr8k, references  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402

KEYS = ["bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider"]


def human_metrics(refs: dict[str, list[str]], meteor: bool = True) -> dict:
    per_k = []
    for k in range(5):
        hyps = {n: [r[k]] for n, r in refs.items()}
        others = {n: r[:k] + r[k + 1:] for n, r in refs.items()}
        per_k.append(compute_metrics(others, hyps, meteor=meteor))
    out = {}
    for key in KEYS:
        values = [m[key] for m in per_k if m.get(key) is not None]
        out[key] = round(sum(values) / len(values), 4) if values else None
    out["per_reference"] = per_k
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    refs = references(load_flickr8k(args.data), args.split)
    m = human_metrics(refs)
    m.update({"split": args.split, "images": len(refs),
              "note": "each reference scored against the other 4 (models are scored against 5); mean over k=1..5"})
    out = ROOT / "results" / "human_baseline"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print({k: m[k] for k in KEYS})


if __name__ == "__main__":
    main()
