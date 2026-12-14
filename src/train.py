"""Training entry point. For now it only reports the GPU and the git commit it runs on."""
import argparse
import subprocess
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        return "Apple MPS"
    return "none (CPU)"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/debug.json")
    parser.add_argument("--run-id", default="local")
    parser.add_argument("--out", default=None, help="run output folder (unused for now)")
    args = parser.parse_args()

    print(f"run:    {args.run_id}")
    print(f"config: {args.config}")
    print(f"commit: {git_commit()}")
    print(f"gpu:    {gpu_name()}")


if __name__ == "__main__":
    main()
