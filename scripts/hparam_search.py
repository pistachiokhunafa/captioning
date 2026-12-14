"""Random hyperparameter search on a log scale (TECHNIQUES #13, EXTRA-1): Model B, lr x dropout, 8 short trials.

    python scripts/hparam_search.py --date 2026-12-14     writes configs/<date>_hp-tf3-t<i>_s0.json
    python scripts/hparam_search.py --collect             results/hparam_search.csv + results/figures/hparam_search.png

lr ~ log-uniform[1e-4, 1e-3], dropout ~ uniform[0.05, 0.3], fixed seed, 8 epochs each, frozen R101 features.
Selection uses the validation BLEU-4 (greedy) only; the test numbers are not used to choose.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
N_TRIALS, EPOCHS, SEED = 8, 8, 1234


def trials() -> list[dict]:
    rng = random.Random(SEED)
    return [{"lr": round(10 ** rng.uniform(math.log10(1e-4), math.log10(1e-3)), 6),
             "dropout": round(rng.uniform(0.05, 0.3), 3)} for _ in range(N_TRIALS)]


def write_configs(date: str) -> list[Path]:
    paths = []
    for i, t in enumerate(trials()):
        cfg = {"model": "transformer", "encoder": "frozen", "seed": 0, "epochs": EPOCHS, "lr": t["lr"],
               "dropout": t["dropout"], "est_gpu_min": 8, "notes": "EXTRA-1 hparam search trial"}
        p = ROOT / "configs" / f"{date}_hp-tf3-t{i}_s0.json"
        p.write_text(json.dumps(cfg, indent=2) + "\n")
        paths.append(p)
    return paths


def collect() -> Path:
    rows = []
    for run in sorted((ROOT / "results" / "runs").glob("*_hp-tf3-t*_s0")):
        cfg = json.loads((run / "config.json").read_text())
        m = json.loads((run / "metrics.json").read_text())
        rows.append({"run_id": run.name, "lr": cfg["lr"], "dropout": cfg["dropout"],
                     "val_bleu4_greedy": m.get("val_bleu4_greedy"), "best_epoch": m.get("best_epoch")})
    out = ROOT / "results" / "hparam_search.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "lr", "dropout", "val_bleu4_greedy", "best_epoch"])
        w.writeheader()
        w.writerows(rows)
    if rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 3.5))
        sc = ax.scatter([r["lr"] for r in rows], [r["dropout"] for r in rows],
                        c=[r["val_bleu4_greedy"] for r in rows], cmap="viridis", s=80)
        ax.set_xscale("log")
        ax.set_xlabel("learning rate")
        ax.set_ylabel("dropout")
        fig.colorbar(sc, label="val BLEU-4 (greedy)")
        fig.tight_layout()
        (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / "results" / "figures" / "hparam_search.png", dpi=110)
    print(f"{len(rows)} trial(s) -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--date")
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    elif args.date:
        for p in write_configs(args.date):
            print(p.name)
    else:
        parser.error("give --date or --collect")


if __name__ == "__main__":
    main()
