import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SMOKE = "configs/2026-12-14_smoke_s0.json"


def test_smoke_prints_commit_gpu_and_writes_outputs(tmp_path):
    out = subprocess.run(
        [sys.executable, "-m", "src.train", "--config", SMOKE, "--data", str(tmp_path), "--out", str(tmp_path / "out"), "--smoke"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    assert "commit:" in out and "unknown" not in out
    assert "gpu:" in out

    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert metrics["run_id"] == "2026-12-14_smoke_s0"
    assert metrics["smoke"] is True
    assert len(metrics["commit"]) == 40
    assert (tmp_path / "out" / "config.json").exists()


def test_training_without_smoke_is_not_implemented(tmp_path):
    config = tmp_path / "x.json"
    config.write_text('{"model": "sat"}')
    result = subprocess.run(
        [sys.executable, "-m", "src.train", "--config", str(config)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
