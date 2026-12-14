import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from update_summary import headline, update  # noqa: E402


def make_run(root: Path, run_id: str, metrics: dict) -> Path:
    run = root / run_id
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"model": "sat", "encoder": "frozen", "seed": 0}))
    (run / "metrics.json").write_text(json.dumps({"run_id": run_id, "commit": "a" * 40, "gpu": "Tesla T4", **metrics}))
    return run


def read(summary: Path) -> list[dict]:
    with summary.open(newline="") as f:
        return list(csv.DictReader(f))


def test_smoke_row_and_headline(tmp_path):
    summary = tmp_path / "summary.csv"
    row = update(make_run(tmp_path, "r_smoke", {"smoke": True, "seconds": 30}), summary)
    assert headline(row) == "smoke (Tesla T4)"
    rows = read(summary)
    assert len(rows) == 1 and rows[0]["commit"] == "aaaaaaa" and rows[0]["minutes"] == "0.5"


def test_minutes_use_training_log_after_resume(tmp_path):
    run = make_run(tmp_path, "r_resumed", {"cider": 0.6, "bleu4": 0.2, "seconds": 35})
    (run / "train_log.csv").write_text("epoch,seconds\n1,60.0\n13,700.3\n")
    assert update(run, tmp_path / "summary.csv")["minutes"] == 11.7


def test_metrics_headline(tmp_path):
    row = update(make_run(tmp_path, "r1", {"cider": 0.512, "bleu4": 0.198}), tmp_path / "summary.csv")
    assert headline(row) == "CIDEr 0.512, BLEU-4 0.198"


def test_same_run_replaces_row(tmp_path):
    summary = tmp_path / "summary.csv"
    run = make_run(tmp_path, "r1", {"cider": 0.4})
    update(run, summary)
    update(make_run(tmp_path, "r2", {"cider": 0.5}), summary)
    (run / "metrics.json").write_text(json.dumps({"run_id": "r1", "cider": 0.45}))
    update(run, summary)
    rows = read(summary)
    assert [r["run_id"] for r in rows] == ["r2", "r1"]
    assert rows[1]["cider"] == "0.45"
