"""Regenerate the generated blocks of README.md and DETAILS.md from files in the repo (no numbers are typed by hand).

    python scripts/build_readme_tables.py            # rewrite README.md / DETAILS.md (and results/figures/attention_*.png)
    python scripts/build_readme_tables.py --check    # exit 1 if either file is out of date

Each block may live in either file (the long tables are in DETAILS.md).

Blocks (everything outside them is hand-written and left alone):
    <!-- BEGIN results -->    ... <!-- END results -->     from results/summary.csv
    <!-- BEGIN techniques --> ... <!-- END techniques -->  from TECHNIQUES.md + docs/techniques_status.md
    <!-- BEGIN attention -->  ... <!-- END attention -->   from the newest SAT fine-tune run's attention/ + samples.md
Called by scripts/remote_fetch.sh after every fetched run.
"""
from __future__ import annotations

import csv
import re
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN_ID = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+)_s(\d+)$")
MODEL_NAMES = {"sat": "Show, Attend and Tell (Model A)", "baseline": "CNN-LSTM, no attention (baseline)",
               "transformer": "Transformer (Model B)"}
ENCODER_NAMES = {"frozen": "ResNet-101, frozen", "finetune": "ResNet-101, layer4 fine-tuned",
                 "scratch": "ResNet-101, random init, trained"}
FEATURE_NAMES = {"features_clip": "CLIP ViT-B/16 patches, frozen", "features_resnet50": "ResNet-50, frozen"}
ORDER = ["baseline-frozen", "sat-frozen", "sat-ft", "tf3-frozen", "tf3-ft", "tf3-clip", "tf3-clip-scst-mean",
         "tf3-ft-scst-mean"]
# Runs kept for the record but replaced by a corrected run (text only; numbers still come from summary.csv).
SUPERSEDED = {"tf3-ft-scst": "superseded by `tf3-ft-scst-mean`: greedy-baseline SCST collapsed (see What didn't work)"}
# Published Flickr8k results, checked against each paper's own table (0-1 scale; papers print x100).
PUBLISHED = [
    ("Xu et al. 2015, soft attention", "Table 1", "VGG", "–", "0.195", "BLEU-4 19.5; no CIDEr reported"),
    ("Xu et al. 2015, hard attention", "Table 1", "VGG", "–", "0.213", "BLEU-4 21.3; no CIDEr reported"),
    ("Wu et al. 2016, Att-RegionCNN+LSTM", "Table 1", "VGG + predicted attributes", "–", "0.27",
     "2 decimals as printed; split \"pre-defined\" (not stated as Karpathy); beam 5"),
    ("Fusion models (arXiv 2010.15251), SAT baseline", "Table 1", "as in paper", "0.551", "0.213",
     "Karpathy split, mean of 3 runs, beam 5"),
    ("Fusion models (arXiv 2010.15251), best (simple fusion)", "Table 1", "as in paper", "0.569", "0.228",
     "Karpathy split, mean of 3 runs, beam 5"),
]
COURSES = {"1": "1–2", "2": "3", "3": "4", "4": "5", "5": "beyond"}
N_ATTENTION = 3


def fmt(x: str | float | None, digits: int = 4) -> str:
    if x in (None, ""):
        return "–"
    return f"{float(x):.{digits}f}"


def read_summary(root: Path) -> list[dict]:
    path = root / "results" / "summary.csv"
    if not path.exists():
        return []
    rows = [r for r in csv.DictReader(path.open()) if r.get("smoke") != "True" and r.get("cider")]
    for r in rows:
        m = RUN_ID.match(r["run_id"])
        r["name"], r["seed"] = (m.group(2), int(m.group(3))) if m else (r["run_id"], int(r.get("seed") or 0))
    return rows


def encoder_label(root: Path, r: dict) -> str:
    cfg = root / "results" / "runs" / r["run_id"] / "config.json"
    if cfg.exists():
        import json
        feats = json.loads(cfg.read_text()).get("features", "features")
        if feats in FEATURE_NAMES:
            return FEATURE_NAMES[feats]
    return ENCODER_NAMES.get(r["encoder"], r["encoder"])


def results_block(root: Path) -> str:
    rows = read_summary(root)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)
    names = [n for n in ORDER if n in groups] + sorted(n for n in groups if n not in ORDER)

    out = ["| Run | Model | Encoder | Seeds | CIDEr | BLEU-4 | Note |", "|---|---|---|---|---|---|---|"]
    for name in names:
        g = sorted(groups[name], key=lambda r: r["seed"])
        seeds = ", ".join(str(r["seed"]) for r in g)
        ciders, bleus = [float(r["cider"]) for r in g], [float(r["bleu4"]) for r in g]
        if len(g) == 1:
            cider, bleu, note = fmt(ciders[0]), fmt(bleus[0]), f"seed {g[0]['seed']} only"
        else:
            cider = f"{statistics.mean(ciders):.4f} ± {statistics.stdev(ciders):.4f}"
            bleu = f"{statistics.mean(bleus):.4f} ± {statistics.stdev(bleus):.4f}"
            note = f"mean ± sd over {len(g)} seeds" + ("; 95 % CI in Statistics" if len(g) >= 3 else "")
        model = MODEL_NAMES.get(g[0]["model"], g[0]["model"])
        encoder = encoder_label(root, g[0])
        if name in SUPERSEDED:
            note = f"{note}; **{SUPERSEDED[name]}**"
        out.append(f"| `{name}` | {model} | {encoder} | {seeds} | {cider} | {bleu} | {note} |")
    human = root / "results" / "human_baseline" / "metrics.json"
    if human.exists():
        import json
        h = json.loads(human.read_text())
        out.append(f"| Human (reference) | one human caption scored against the other 4 | – | – | {fmt(h['cider'])} | "
                   f"{fmt(h['bleu4'])} | [{h.get('images', '?')} test images](results/human_baseline/metrics.json); "
                   "4 references instead of 5 |")
    out += ["",
            "Test split of Flickr8k (Karpathy split, 1,000 images), beam search k = 3, all 5 references.",
            "",
            "**Published Flickr8k results** (numbers as printed in each paper's table, divided by 100). "
            "**They are not like-for-like:** different encoders, training setups, beam sizes and, for Wu et al., possibly "
            "a different split. Large models pretrained on millions of image-text pairs (e.g. BLIP) score higher "
            "but are not listed: no peer-reviewed Flickr8k numbers under a comparable protocol were found.",
            "",
            "| Published model | Source | Encoder | CIDEr | BLEU-4 | Note |",
            "|---|---|---|---|---|---|"]
    out += [f"| {m} | {src} | {enc} | {c} | {b4} | {note} |" for m, src, enc, c, b4, note in PUBLISHED]
    out += ["",
            "<details><summary>All metrics per run (from <code>results/summary.csv</code>)</summary>",
            "",
            "| Run id | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Train min | GPU | Commit |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in names:
        for r in sorted(groups[name], key=lambda r: r["seed"]):
            out.append(f"| [`{r['run_id']}`](results/runs/{r['run_id']}/) | {fmt(r['bleu1'])} | {fmt(r['bleu2'])} | "
                       f"{fmt(r['bleu3'])} | {fmt(r['bleu4'])} | {fmt(r['meteor'])} | {fmt(r['rouge_l'])} | "
                       f"{fmt(r['cider'])} | {fmt(r['minutes'], 1)} | {r['gpu']} | `{r['commit']}` |")
    out += ["", "</details>"]
    return "\n".join(out)


# (id, change, run name, reference run name). Text only; every number comes from results/summary.csv.
ABLATIONS = [
    ("A1", "λ_att = 0 (no doubly stochastic regulariser)", "sat-nolambda", "sat-frozen"),
    ("A2", "no gate β", "sat-nobeta", "sat-frozen"),
    ("A3", "random-init encoder, trained from scratch (no transfer)", "sat-scratch", "sat-frozen"),
    ("A4", "RMSprop instead of Adam", "sat-rmsprop", "sat-frozen"),
    ("A4b", "SGD + momentum instead of Adam", "sat-sgd", "sat-frozen"),
    ("A5", "GloVe-300 embeddings, frozen", "sat-glove-frozen", "sat-frozen"),
    ("A5b", "GloVe-300 embeddings, fine-tuned", "sat-glove-ft", "sat-frozen"),
    ("A14", "GRU instead of LSTM", "sat-gru", "sat-frozen"),
    ("A15", "scheduled sampling (up to 0.25)", "sat-ss", "sat-frozen"),
    ("#27", "image augmentation, fine-tuned encoder", "sat-ft-aug", "sat-ft"),
    ("A11", "gradual unfreezing (+layer3 at epoch 3)", "sat-ft-unfreeze", "sat-ft"),
    ("A6", "sinusoidal instead of learned positions", "tf3-sinpos", "tf3-frozen"),
    ("A6b", "no weight tying", "tf3-notie", "tf3-frozen"),
    ("A7", "post-LN and no warmup", "tf3-postln-nowarmup", "tf3-frozen"),
    ("A8", "no label smoothing", "tf3-nols", "tf3-frozen"),
    ("A9", "default PyTorch init", "tf3-definit", "tf3-frozen"),
    ("A10", "25 % of training images", "tf3-frac25", "tf3-frozen"),
    ("A10b", "50 % of training images", "tf3-frac50", "tf3-frozen"),
    ("A12", "ResNet-50 features", "tf3-r50", "tf3-frozen"),
    ("A12b", "CLIP ViT-B/16 patch features", "tf3-clip", "tf3-frozen"),
    ("A13", "auxiliary tag-prediction head (weight 0.5)", "tf3-aux", "tf3-frozen"),
    ("#45", "2-layer d=256 student distilled from tf3-frozen", "tf2-small-distill", "tf3-frozen"),
    ("#41", "SCST, 5 samples, mean-of-others baseline", "tf3-ft-scst-mean", "tf3-ft"),
    ("#41b", "SCST (as #41) on CLIP features", "tf3-clip-scst-mean", "tf3-clip"),
]


def ablations_block(root: Path) -> str:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in read_summary(root):
        groups[r["name"]].append(r)

    def stats(name: str, key: str) -> tuple[float, float | None, int]:
        xs = [float(r[key]) for r in groups[name]]
        return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else None), len(xs)

    out = ["| Id | Change | Run | Reference | CIDEr | Δ CIDEr | BLEU-4 | Δ BLEU-4 | Reference seed sd (CIDEr) |",
           "|---|---|---|---|---|---|---|---|---|"]
    for aid, change, run, ref in ABLATIONS:
        if run not in groups or ref not in groups:
            out.append(f"| {aid} | {change} | `{run}` | `{ref}` | – | – | – | – | not run yet |")
            continue
        c, _, n = stats(run, "cider")
        b4, _, _ = stats(run, "bleu4")
        rc, rsd, rn = stats(ref, "cider")
        rb, _, _ = stats(ref, "bleu4")
        sd = f"{rsd:.4f} ({rn} seeds)" if rsd is not None else "1 seed"
        out.append(f"| {aid} | {change} | `{run}` ({n} seed{'s' if n > 1 else ''}) | `{ref}` | {c:.4f} | "
                   f"{c - rc:+.4f} | {b4:.4f} | {b4 - rb:+.4f} | {sd} |")
    out += ["", "Δ = run minus the reference's mean over its seeds. Most ablations have 1 seed: a Δ smaller "
            "than about 2 × the reference's seed sd is within seed noise and is not evidence of an effect."]
    return "\n".join(out)


STAT_NAMES = {"baseline-frozen": "No attention (baseline)", "sat-frozen": "Model A, frozen",
              "sat-ft": "Model A, fine-tuned", "tf3-frozen": "Model B, frozen", "tf3-ft": "Model B, fine-tuned",
              "tf3-clip": "Model B, CLIP features"}


def statistics_block(root: Path) -> str:
    seed_rows = list(csv.DictReader((root / "results" / "seed_ci.csv").open())) \
        if (root / "results" / "seed_ci.csv").exists() else []
    tests = list(csv.DictReader((root / "results" / "paired_tests.csv").open())) \
        if (root / "results" / "paired_tests.csv").exists() else []
    if not seed_rows and not tests:
        return "*Not computed yet* (`python scripts/bootstrap_ci.py`)."
    ci = {(r["run"], r["metric"]): r for r in seed_rows}
    out = ["**Test scores over seeds** (mean ± half-width of the 95 % t interval; "
           "[`results/seed_ci.csv`](results/seed_ci.csv))", "",
           "| Model | Seeds | CIDEr | BLEU-4 |", "|---|---|---|---|"]
    for name, label in STAT_NAMES.items():
        if (name, "cider") in ci:
            c, b = ci[(name, "cider")], ci[(name, "bleu4")]
            f = lambda r: f"{float(r['mean']):.3f} ± {float(r['ci95_half']):.3f}" if r["ci95_half"] else f"{float(r['mean']):.3f}"
            out.append(f"| {label} | {c['n']} | {f(c)} | {f(b)} |")
    if tests:
        n = len(tests)
        sig_c = sum(float(t["cider_p_holm"]) < 0.05 for t in tests)
        sig_b = sum(float(t["bleu4_p_holm"]) < 0.05 for t in tests)
        out += ["", f"**Paired bootstrap over the 1,000 test images** ([`results/paired_tests.csv`](results/paired_tests.csv)): "
                f"**{sig_c} of {n}** comparisons significant on CIDEr and **{sig_b} of {n}** on BLEU-4 after Holm's "
                "correction (α = 0.05). Δ = A − B; ✓ = significant.", "",
                "| Comparison | A | B | Seeds | Δ CIDEr [95 % CI] | p (Holm) | Δ BLEU-4 [95 % CI] | p (Holm) |",
                "|---|---|---|---|---|---|---|---|"]
        for t in tests:
            def cell(m):
                mark = " ✓" if float(t[f"{m}_p_holm"]) < 0.05 else ""
                return (f"{float(t[f'{m}_delta']):+.3f} [{float(t[f'{m}_lo']):+.3f}, {float(t[f'{m}_hi']):+.3f}]",
                        f"{float(t[f'{m}_p_holm']):.3f}{mark}")
            c1, c2 = cell("cider")
            b1, b2 = cell("bleu4")
            out.append(f"| {t['comparison']} | `{t['a']}` | `{t['b']}` | {t['seeds']} | {c1} | {c2} | {b1} | {b2} |")
        out += ["", "The image bootstrap measures test-set sampling error, not seed-to-seed variance; single-seed "
                "comparisons can still flip with another seed. With 1,000 resamples the smallest p is 0.001, so the "
                "smallest Holm-adjusted p is about 0.03."]
    return "\n".join(out)


def parse_tables(text: str) -> list[tuple[str, list[str]]]:
    """(section heading, cells) for every table row whose first cell is a technique number."""
    rows, section = [], ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells and cells[0].isdigit():
                rows.append((section, cells))
    return rows


def techniques_block(root: Path) -> str:
    tech = parse_tables((root / "TECHNIQUES.md").read_text())
    status_path = root / "docs" / "techniques_status.md"
    status = {cells[0]: cells for _, cells in parse_tables(status_path.read_text())} if status_path.exists() else {}
    out = ["| # | Technique | Course | Tier | Status | Where in code | Result / evidence |",
           "|---|---|---|---|---|---|---|"]
    for section, cells in tech:
        num, name, tier = cells[0], cells[1], cells[2]
        course = COURSES.get(section.split(".")[0], "–")
        st = status.get(num)
        state, where, evidence = (st[3], st[4], st[5]) if st and len(st) >= 6 else ("todo", "–", "–")
        out.append(f"| {num} | {name} | {course} | {tier} | {state} | {where} | {evidence} |")
    out += ["", "Generated from [TECHNIQUES.md](TECHNIQUES.md) and "
            "[docs/techniques_status.md](docs/techniques_status.md). *measured* = has a result in `results/`."]
    return "\n".join(out)


def attention_block(root: Path) -> str:
    runs = sorted(p for p in (root / "results" / "runs").glob("*_sat-ft_s*") if (p / "attention").is_dir())
    if not runs:
        return "_No attention figures yet (they come from the newest `sat-ft` run)._"
    run = runs[-1]
    samples = {}
    for line in (run / "samples.md").read_text().splitlines()[2:]:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3:
            samples[cells[0]] = cells
    figures = root / "results" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    out = [f"From [`{run.name}`](results/runs/{run.name}/) (test images, beam search; one panel per generated "
           "word, its 14 × 14 attention map upsampled over the image, one colour scale per image)."]
    for png in sorted((run / "attention").glob("[!.]*.png"))[:N_ATTENTION]:
        target = figures / f"attention_{run.name}_{png.stem}.png"
        if not target.exists() or target.stat().st_size != png.stat().st_size:
            shutil.copyfile(png, target)
        s = samples.get(f"{png.stem}.jpg")
        out += ["", f"**{png.stem}.jpg**  ",
                f"Generated: *{s[1]}*  " if s else "Generated: (not in samples.md)  ",
                f"Reference: *{s[2]}*" if s else "",
                "", f"![attention for {png.stem}](results/figures/{target.name})"]
    return "\n".join(out)


def render(readme: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- BEGIN {name} -->).*?(<!-- END {name} -->)", re.S)
        if not pattern.search(readme):
            raise ValueError(f"README.md has no <!-- BEGIN {name} --> ... <!-- END {name} --> block")
        readme = pattern.sub(lambda m: m.group(1) + "\n" + body + "\n" + m.group(2), readme)
    return readme


SPLIT = "\n<!-- next document -->\n"  # joins README.md and DETAILS.md so blocks can live in either


def doc_files(root: Path = ROOT) -> list[Path]:
    return [p for p in (root / "README.md", root / "DETAILS.md") if p.exists()]


def build(root: Path = ROOT) -> tuple[str, str]:
    """(current text, regenerated text) of README.md plus DETAILS.md if present, joined by SPLIT."""
    readme = SPLIT.join(p.read_text() for p in doc_files(root))
    blocks = {"results": results_block(root), "techniques": techniques_block(root), "attention": attention_block(root)}
    if "<!-- BEGIN ablations -->" in readme:
        blocks["ablations"] = ablations_block(root)
    if "<!-- BEGIN statistics -->" in readme:
        blocks["statistics"] = statistics_block(root)
    return readme, render(readme, blocks)


def main() -> int:
    old, new = build()
    if "--check" in sys.argv:
        print("README.md / DETAILS.md up to date" if old == new else "README.md / DETAILS.md out of date")
        return 0 if old == new else 1
    if old != new:
        parts = new.split(SPLIT)
        files = doc_files(ROOT)
        assert len(parts) == len(files)
        for path, text in zip(files, parts):
            path.write_text(text)
        print("README.md / DETAILS.md tables regenerated")
    else:
        print("README.md / DETAILS.md already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
