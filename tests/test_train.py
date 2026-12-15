import json
import subprocess
import sys
from pathlib import Path

import pytest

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


def test_training_needs_data_and_out_and_known_keys(tmp_path):
    config = tmp_path / "2026-12-14_x_s0.json"
    config.write_text('{"model": "sat"}')
    run = lambda *a: subprocess.run([sys.executable, "-m", "src.train", "--config", str(config), *a],
                                    cwd=ROOT, capture_output=True, text=True)
    assert run().returncode != 0
    config.write_text('{"model": "sat", "learning_rate": 1}')            # typo'd key must be refused
    result = run("--data", str(tmp_path), "--out", str(tmp_path / "o"))
    assert result.returncode != 0 and "unknown config keys" in result.stderr


SMALL = ROOT / "data" / "flickr8k_small"


@pytest.mark.skipif(not (SMALL / "features" / "meta.json").exists(),
                    reason="no cached features for data/flickr8k_small (python -m src.features ...)")
@pytest.mark.parametrize("model", ["sat", "baseline"])
def test_tiny_training_run_writes_all_outputs_and_resumes(tmp_path, model):
    from src.train import DEFAULTS, train
    cfg = {**DEFAULTS, "model": model, "epochs": 1, "batch_size": 16, "workers": 0, "val_batch_size": 32}
    out = tmp_path / "out"
    m = train(cfg, "2026-12-14_tiny_s0", SMALL, out, max_steps=3)
    for f in ("config.json", "vocab.json", "metrics.json", "train_log.csv", "best.pt", "last.pt", "samples.md"):
        assert (out / f).exists(), f
    assert m["status"] == "finished" and m["epochs_run"] == 1
    for k in ("bleu1", "bleu4", "rouge_l", "cider"):
        assert 0.0 <= m[k] <= 10.0
    assert len((out / "samples.md").read_text().splitlines()) == 2 + DEFAULTS["n_samples"]
    if model == "sat":
        assert len(list((out / "attention").glob("*.png"))) == DEFAULTS["n_attention"]
        assert 0.0 < m["test"]["attention_entropy"] <= 1.0
    # resume: a second call with more epochs continues from last.pt
    m2 = train({**cfg, "epochs": 2}, "2026-12-14_tiny_s0", SMALL, out, max_steps=6)
    assert m2["epochs_run"] == 2
    assert (out / "train_log.csv").read_text().count("\n") == 3      # header + 2 epochs
    # resuming a run whose training already finished must only redo the final evaluation
    (out / "metrics.json").unlink()
    m3 = train({**cfg, "epochs": 2}, "2026-12-14_tiny_s0", SMALL, out, max_steps=6)
    assert m3["status"] == "finished" and m3["epochs_run"] == 2
    assert (out / "train_log.csv").read_text().count("\n") == 3      # no extra epoch trained


@pytest.mark.skipif(not (SMALL / "features" / "meta.json").exists(),
                    reason="no cached features for data/flickr8k_small (python -m src.features ...)")
@pytest.mark.parametrize("baseline,k", [("greedy", 1), ("mean", 3)])
def test_tiny_scst_scores_the_start_model_first(tmp_path, baseline, k):
    from src.train import DEFAULTS, train
    base = {**DEFAULTS, "model": "sat", "epochs": 1, "batch_size": 16, "workers": 0, "val_batch_size": 32}
    train(base, "2026-12-14_tinyxe_s0", SMALL, tmp_path / "xe", max_steps=3)
    cfg = {**base, "scst": True, "scst_baseline": baseline, "scst_samples": k, "scst_batch_images": 8,
           "select_metric": "cider", "lr": 1e-5, "schedule": "constant", "init_from": str(tmp_path / "xe" / "best.pt")}
    m = train(cfg, "2026-12-14_tinyscst_s0", SMALL, tmp_path / "scst", max_steps=2)
    assert m["status"] == "finished"
    rows = (tmp_path / "scst" / "train_log.csv").read_text().splitlines()
    assert rows[1].startswith("0,") and rows[2].startswith("1,")        # epoch 0 = the starting model
    assert m["best_epoch"] in (0, 1)


def test_mean_baseline_needs_two_samples():
    from src.train import resolve_config
    with pytest.raises(ValueError):
        resolve_config({"model": "transformer", "scst": True, "scst_baseline": "mean", "scst_samples": 1})
