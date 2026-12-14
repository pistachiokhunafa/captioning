"""Training entry point.

    python -m src.train --config configs/<id>.json --data <dir> --out <dir> [--max_steps N] [--smoke]

Phase 0: only --smoke works. It reports the environment (commit, GPU, data folder) and writes
config.json + metrics.json to --out, so the Kaggle launch/fetch pipeline can be tested end to end.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def git_commit() -> str:
    """Full hash of the commit this code is running from, or 'unknown'."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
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
    """One line per entry of the data folder (two levels deep), to check what Kaggle mounted."""
    if data is None:
        return "  (no --data given)"
    if not data.exists():
        return f"  {data} does NOT exist"
    lines = []
    for entry in sorted(data.iterdir()):
        if entry.is_dir():
            n = sum(1 for _ in entry.iterdir())
            lines.append(f"  {entry.name}/  ({n} entries)")
        else:
            lines.append(f"  {entry.name}  ({entry.stat().st_size / 1e6:.1f} MB)")
    return "\n".join(lines) or "  (empty)"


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
        (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        metrics = {
            "run_id": run_id,
            "smoke": True,
            "commit": commit,
            "gpu": gpu,
            "torch": torch.__version__,
            "seed": config.get("seed"),
            "seconds": round(time.time() - start, 1),
        }
        (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"wrote config.json and metrics.json to {args.out}")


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
        smoke(args, config, run_id)
        return
    sys.exit("Training is not implemented yet (Phase 3). Use --smoke.")


if __name__ == "__main__":
    main()
