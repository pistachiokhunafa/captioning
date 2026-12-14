import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_train_prints_commit_and_gpu():
    out = subprocess.run(
        [sys.executable, "src/train.py", "--config", "configs/debug.json"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    assert "commit:" in out and "unknown" not in out
    assert "gpu:" in out
