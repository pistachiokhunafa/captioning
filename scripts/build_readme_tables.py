"""Regenerate the generated blocks of README.md from files in the repo (no numbers are typed by hand).

    python scripts/build_readme_tables.py            # rewrite README.md (and results/figures/attention_*.png)
    python scripts/build_readme_tables.py --check    # exit 1 if README.md is out of date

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
ORDER = ["baseline-frozen", "sat-frozen", "sat-ft", "tf3-frozen", "tf3-ft", "tf3-ft-scst"]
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
            cider, bleu, note = fmt(ciders[0]), fmt(bleus[0]), f"seed {g[0]['seed']} only, CIs pending"
        else:
            cider = f"{statistics.mean(ciders):.4f} ± {statistics.stdev(ciders):.4f}"
            bleu = f"{statistics.mean(bleus):.4f} ± {statistics.stdev(bleus):.4f}"
            note = f"mean ± sd over {len(g)} seeds" + ("" if len(g) >= 3 else "; CIs pending")
        model = MODEL_NAMES.get(g[0]["model"], g[0]["model"])
        encoder = ENCODER_NAMES.get(g[0]["encoder"], g[0]["encoder"])
        out.append(f"| `{name}` | {model} | {encoder} | {seeds} | {cider} | {bleu} | {note} |")
    human = root / "results" / "human_baseline" / "metrics.json"
    if human.exists():
        import json
        h = json.loads(human.read_text())
        out.append(f"| Human (reference) | one human caption scored against the other 4 | – | – | {fmt(h['cider'])} | "
                   f"{fmt(h['bleu4'])} | [{h.get('images', '?')} test images](results/human_baseline/metrics.json); "
                   "4 references instead of 5 |")
    out.append("| Xu et al. 2015 (reference) | Show, Attend and Tell, soft attention | VGG (Oxford), "
               "as published | – | not reported | 0.195 | published number, see below |")
    out += ["",
            "Test split of Flickr8k (Karpathy split, 1,000 images), beam search k = 3, all 5 references. "
            "**The reference row is not like-for-like:** Xu et al. used a VGG encoder and their own training "
            "setup; ours is ResNet-101 (ImageNet weights) with the settings in Method.",
            "",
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


def build(root: Path = ROOT) -> tuple[str, str]:
    """(current README, regenerated README)."""
    readme = (root / "README.md").read_text()
    blocks = {"results": results_block(root), "techniques": techniques_block(root), "attention": attention_block(root)}
    return readme, render(readme, blocks)


def main() -> int:
    old, new = build()
    if "--check" in sys.argv:
        print("README.md is up to date" if old == new else "README.md is out of date")
        return 0 if old == new else 1
    if old != new:
        (ROOT / "README.md").write_text(new)
        print("README.md tables regenerated")
    else:
        print("README.md already up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
