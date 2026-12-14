"""Add or replace one run's row in results/summary.csv.

    python scripts/update_summary.py results/runs/<run-id>

The last printed line is the headline for the commit message, e.g. "CIDEr 0.512, BLEU-4 0.198".
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

SUMMARY = Path(__file__).resolve().parent.parent / "results" / "summary.csv"
METRICS = ["bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider"]
COLUMNS = ["run_id", "model", "encoder", "seed", "smoke", "commit", "gpu", "minutes"] + METRICS + ["kind", "suggested_lr"]


def make_row(run_dir: Path) -> dict:
    """Build the summary row for one run folder."""
    config = json.loads((run_dir / "config.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    seconds = metrics.get("seconds")
    log = run_dir / "train_log.csv"
    if log.exists():   # a resumed run restarts its timer; training time is in the last log row
        rows = list(csv.DictReader(log.open()))
        if rows and rows[-1].get("seconds"):
            seconds = max(float(seconds or 0), float(rows[-1]["seconds"]))
    row = {
        "run_id": run_dir.name,
        "model": config.get("model", ""),
        "encoder": config.get("encoder", ""),
        "seed": config.get("seed", ""),
        "smoke": bool(metrics.get("smoke", False)),
        "commit": str(metrics.get("commit", ""))[:7],
        "gpu": metrics.get("gpu", ""),
        "minutes": "" if seconds is None else round(seconds / 60, 1),
    }
    for m in METRICS:
        row[m] = metrics.get(m, "")
    row["kind"] = metrics.get("kind", "smoke" if row["smoke"] else "train")
    row["suggested_lr"] = metrics.get("suggested_lr", "")
    return row


def headline(row: dict) -> str:
    """Short result for the commit message."""
    if row.get("kind") == "lr_finder":
        return f"lr finder, suggested lr {row.get('suggested_lr')}"
    if row["smoke"]:
        return f"smoke ({row['gpu']})"
    return f"CIDEr {row['cider']}, BLEU-4 {row['bleu4']}"


def update(run_dir: Path, summary: Path = SUMMARY) -> dict:
    """Write run_dir's row into summary, replacing an existing row with the same run_id."""
    row = make_row(run_dir)
    rows = []
    if summary.exists():
        with summary.open(newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["run_id"] != row["run_id"]]
    rows.append(row)
    summary.parent.mkdir(parents=True, exist_ok=True)
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return row


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    row = update(Path(sys.argv[1]))
    print(f"updated {SUMMARY.name}: {row['run_id']}")
    print(headline(row))


if __name__ == "__main__":
    main()
