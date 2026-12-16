"""Phase 8 figures and analysis files, all from files in results/ and checkpoints/ (nothing typed by hand).

    python scripts/make_figures.py            # every figure whose inputs exist; others are skipped with a note

results/figures/
    training_curves.png   val BLEU-4 per epoch, headline runs (seed 0)
    learning_curve.png    test CIDEr vs fraction of training images (Model B, frozen)              #19
    seed_ci.png           test CIDEr mean ± 95 % CI over seeds, with the human reference
    paired_tests.png      Δ CIDEr with 95 % bootstrap CI for every comparison in paired_tests.csv
    bias_variance.png     CIDEr on 1,000 train images vs test vs human (seed 0)                   #17
    embeddings.png        PCA of learned vs GloVe word embeddings for word groups                 #32
results/bias_variance.csv, results/embedding_neighbours.md
results/error_analysis.csv   100 lowest-CIDEr test images of the best model, empty `category` column  #18
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
FIG = ROOT / "results" / "figures"
RUNS = ROOT / "results" / "runs"
HEADLINE = [("baseline-frozen", "No attention"), ("sat-frozen", "Model A, frozen"), ("sat-ft", "Model A, fine-tuned"),
            ("tf3-frozen", "Model B, frozen"), ("tf3-ft", "Model B, fine-tuned")]
EXTRA = [("tf3-ft-scst-mean", "Model B, fine-tuned + SCST"), ("tf3-clip", "Model B, CLIP features"),
         ("tf3-clip-scst-mean", "Model B, CLIP + SCST")]
BEST = "2026-12-14_tf3-clip_s0"          # best test CIDEr; used for the error-analysis sheet
WORD_GROUPS = {
    "colours": ["red", "blue", "green", "yellow", "black", "white", "brown", "pink", "orange", "purple"],
    "animals": ["dog", "dogs", "cat", "horse", "bird", "cow", "sheep", "puppy", "animal", "birds"],
    "people": ["man", "woman", "boy", "girl", "child", "men", "women", "person", "lady", "kid"],
    "actions": ["running", "jumping", "swimming", "walking", "climbing", "riding", "playing", "sitting", "standing",
                "throwing"],
    "places": ["beach", "water", "snow", "grass", "street", "field", "park", "mountain", "pool", "road"],
}


def human() -> dict | None:
    p = ROOT / "results" / "human_baseline" / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open())) if path.exists() else []


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print(f"wrote results/figures/{name}")


# ----------------------------------------------------------------------------------------------------------
def training_curves() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, label in HEADLINE:
        rows = read_csv(RUNS / f"2026-12-14_{name}_s0" / "train_log.csv")
        rows = [r for r in rows if r.get("val_bleu4")]
        if rows:
            ax.plot([int(r["epoch"]) for r in rows], [float(r["val_bleu4"]) for r in rows], marker=".", label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation BLEU-4 (greedy)")
    ax.set_title("Training curves, seed 0")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "training_curves.png")


def learning_curve() -> None:
    ci = {(r["run"], r["metric"]): r for r in read_csv(ROOT / "results" / "seed_ci.csv")}
    pts = [(0.25, "tf3-frac25"), (0.5, "tf3-frac50"), (1.0, "tf3-frozen")]
    pts = [(f, ci[(n, "cider")]) for f, n in pts if (n, "cider") in ci]
    if len(pts) < 3:
        print("skip learning_curve.png (needs seed_ci.csv with tf3-frac25/50 and tf3-frozen)")
        return
    fig, ax = plt.subplots(figsize=(5, 3.6))
    xs = [f * 6000 for f, _ in pts]
    ys = [float(r["mean"]) for _, r in pts]
    err = [float(r["ci95_half"]) if r["ci95_half"] else 0 for _, r in pts]
    ax.errorbar(xs, ys, yerr=err, marker="o", capsize=4)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [f"{int(x):,}" for x in xs])
    ax.set_xlabel("training images (log scale)")
    ax.set_ylabel("test CIDEr")
    ax.set_title("Learning curve, Model B (frozen ResNet-101)")
    ax.grid(alpha=0.3)
    save(fig, "learning_curve.png")


def seed_ci_plot() -> None:
    ci = {(r["run"], r["metric"]): r for r in read_csv(ROOT / "results" / "seed_ci.csv")}
    items = [(label, ci[(n, "cider")]) for n, label in HEADLINE + EXTRA if (n, "cider") in ci]
    if not items:
        print("skip seed_ci.png (no results/seed_ci.csv)")
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(items))[::-1]
    for yi, (label, r) in zip(y, items):
        half = float(r["ci95_half"]) if r["ci95_half"] else None
        ax.errorbar(float(r["mean"]), yi, xerr=half if half else None, fmt="o" if half else "s", capsize=4,
                    color="C0" if half else "C1")
    ax.set_yticks(y, [f"{label} ({r['n']} seed{'s' if int(r['n']) > 1 else ''})" for label, r in items])
    h = human()
    if h:
        ax.axvline(h["cider"], ls="--", color="grey")
        ax.text(h["cider"], y[0] + 0.3, " human", color="grey", va="bottom", fontsize=8)
    ax.set_xlabel("test CIDEr: mean ± 95 % CI over seeds (orange square: 1 seed)")
    ax.grid(alpha=0.3, axis="x")
    save(fig, "seed_ci.png")


def paired_plot() -> None:
    rows = read_csv(ROOT / "results" / "paired_tests.csv")
    if not rows:
        print("skip paired_tests.png (no results/paired_tests.csv)")
        return
    rows = sorted(rows, key=lambda r: float(r["cider_delta"]))
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(rows) + 1.2))
    for i, r in enumerate(rows):
        d, lo, hi = float(r["cider_delta"]), float(r["cider_lo"]), float(r["cider_hi"])
        sig = float(r["cider_p_holm"]) < 0.05
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", capsize=3, color="C3" if sig else "grey")
    ax.set_yticks(range(len(rows)), [r["comparison"][:60] for r in rows], fontsize=7)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ test CIDEr (A − B), 95 % paired bootstrap CI\nred: significant after Holm correction")
    ax.grid(alpha=0.3, axis="x")
    save(fig, "paired_tests.png")


def bias_variance() -> None:
    rows = []
    for name, label in HEADLINE + EXTRA:
        run = f"2026-12-14_{name}_s0" if (RUNS / f"2026-12-14_{name}_s0").exists() else f"2026-12-15_{name}_s0"
        tr, te = RUNS / run / "train1000_captions.json", RUNS / run / "metrics.json"
        if tr.exists() and te.exists():
            rows.append({"run": run, "label": label, "train1000_cider": json.loads(tr.read_text())["metrics"]["cider"],
                         "test_cider": json.loads(te.read_text())["cider"]})
    h = human()
    if not rows or not h:
        print("skip bias_variance.png (needs train1000_captions.json; run decode_test.py --split train --limit 1000)")
        return
    for r in rows:
        r["avoidable_bias"] = round(h["cider"] - r["train1000_cider"], 4)
        r["variance"] = round(r["train1000_cider"] - r["test_cider"], 4)
    with (ROOT / "results" / "bias_variance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["train1000_cider"] for r in rows], 0.4, label="train (1,000 images)")
    ax.bar(x + 0.2, [r["test_cider"] for r in rows], 0.4, label="test")
    ax.axhline(h["cider"], ls="--", color="grey", label="human (4 refs)")
    ax.set_xticks(x, [r["label"] for r in rows], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("CIDEr (beam 3)")
    ax.set_title("Bias / variance, seed 0")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    save(fig, "bias_variance.png")


def embeddings() -> None:
    import torch
    learned_ck = ROOT / "checkpoints" / "2026-12-14_sat-frozen_s0" / "best.pt"
    glove_ck = ROOT / "checkpoints" / "2026-12-14_sat-glove-frozen_s0" / "best.pt"
    tied_ck = ROOT / "checkpoints" / "2026-12-14_tf3-frozen_s0" / "best.pt"
    if not (learned_ck.exists() and glove_ck.exists() and tied_ck.exists()):
        print("skip embeddings.png (needs sat-frozen_s0, sat-glove-frozen_s0, tf3-frozen_s0 checkpoints)")
        return
    ck_l = torch.load(learned_ck, map_location="cpu", weights_only=False)
    ck_g = torch.load(glove_ck, map_location="cpu", weights_only=False)
    ck_t = torch.load(tied_ck, map_location="cpu", weights_only=False)
    itos = ck_l["vocab"]
    stoi = {w: i for i, w in enumerate(itos)}
    mats = {"Model A, learned (untied)": ck_l["model"]["embed.weight"].float().numpy(),
            "Model B, learned (tied to output)": ck_t["model"]["embed.weight"].float().numpy(),
            "GloVe-300 (frozen)": ck_g["model"]["embed.0.weight"].float().numpy()}

    def unit(m):
        return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)

    lines = ["# Nearest neighbours (cosine) of word embeddings", "",
             "Generated by `scripts/make_figures.py` from `sat-frozen_s0` (Model A, untied input embedding), "
             "`tf3-frozen_s0` (Model B, embedding tied to the output layer) and `sat-glove-frozen_s0` (GloVe, frozen).",
             "", "| Word | Model A, learned (untied) | Model B, learned (tied) | GloVe |", "|---|---|---|---|"]
    probe = ["dog", "red", "man", "running", "beach", "ball", "two", "water", "snow", "bike"]
    nn = {}
    for title, m in mats.items():
        u = unit(m)
        nn[title] = {}
        for w in probe:
            sims = u @ u[stoi[w]]
            sims[:4] = -2
            sims[stoi[w]] = -2
            nn[title][w] = ", ".join(itos[i] for i in np.argsort(-sims)[:5])
    t1, t2, t3 = list(mats)
    lines += [f"| {w} | {nn[t1][w]} | {nn[t2][w]} | {nn[t3][w]} |" for w in probe if w in stoi]
    (ROOT / "results" / "embedding_neighbours.md").write_text("\n".join(lines) + "\n")
    print("wrote results/embedding_neighbours.md")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (title, m) in zip(axes, mats.items()):
        words = [(g, w) for g, ws in WORD_GROUPS.items() for w in ws if w in stoi]
        x = unit(m[[stoi[w] for _, w in words]])
        x = x - x.mean(0)
        _, _, vt = np.linalg.svd(x, full_matrices=False)
        p = x @ vt[:2].T
        for gi, g in enumerate(WORD_GROUPS):
            idx = [i for i, (gg, _) in enumerate(words) if gg == g]
            ax.scatter(p[idx, 0], p[idx, 1], s=14, color=f"C{gi}", label=g)
            for i in idx:
                ax.annotate(words[i][1], p[i], fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set_title(f"{title}: PCA of 50 words", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].legend(fontsize=7, loc="best")
    save(fig, "embeddings.png")


def error_analysis() -> None:
    tc = RUNS / BEST / "test_captions.json"
    if not tc.exists():
        print(f"skip error_analysis.csv (no {BEST}/test_captions.json)")
        return
    from bootstrap_ci import Scorer
    from src.data import load_flickr8k, references
    refs = references(load_flickr8k(ROOT / "data"), "test")
    caps = json.loads(tc.read_text())["captions"]
    scorer = Scorer(refs)
    cider, _ = scorer.per_image(caps)
    order = np.argsort(cider)[:100]
    with (ROOT / "results" / "error_analysis.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "image", "cider", "generated", "ref1", "ref2", "ref3", "ref4", "ref5", "category", "notes"])
        for rank, i in enumerate(order, 1):
            n = scorer.names[i]
            w.writerow([rank, n, round(float(cider[i]), 4), caps[n], *refs[n][:5], "", ""])
    print(f"wrote results/error_analysis.csv (100 lowest-CIDEr test images of {BEST})")


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (training_curves, learning_curve, seed_ci_plot, paired_plot, bias_variance, embeddings, error_analysis):
        f()
    return 0


if __name__ == "__main__":
    sys.exit(main())
