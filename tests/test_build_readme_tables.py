import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_readme_tables as b  # noqa: E402

COLUMNS = ["run_id", "model", "encoder", "seed", "smoke", "commit", "gpu", "minutes",
           "bleu1", "bleu2", "bleu3", "bleu4", "meteor", "rouge_l", "cider"]
README = """# T

<!-- BEGIN results -->
old
<!-- END results -->

hand-written text stays

<!-- BEGIN techniques -->
<!-- END techniques -->

<!-- BEGIN attention -->
<!-- END attention -->
"""


def make_root(tmp_path: Path, rows: list[dict]) -> Path:
    (tmp_path / "results" / "runs").mkdir(parents=True)
    with (tmp_path / "results" / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})
    (tmp_path / "TECHNIQUES.md").write_text(
        "## 1. Course 1–2: x\n\n| # | Technique | Tier | Where |\n|---|---|---|---|\n| 1 | Batching | CORE | x |\n"
        "| 13 | Search | EXTRA-1 | y |\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "techniques_status.md").write_text(
        "| # | Technique | Tier | Status | Where / flag | Evidence |\n|---|---|---|---|---|---|\n"
        "| 1 | Batching | CORE | done | `collate` | tests |\n")
    (tmp_path / "README.md").write_text(README)
    return tmp_path


def row(run_id, cider, bleu4, model="sat", encoder="frozen", smoke="False"):
    return {"run_id": run_id, "model": model, "encoder": encoder, "smoke": smoke, "commit": "abc1234",
            "gpu": "NVIDIA L4", "minutes": "12.0", "bleu4": bleu4, "cider": cider}


def test_single_seed_marked_and_smoke_excluded_and_idempotent(tmp_path):
    root = make_root(tmp_path, [row("2026-12-14_smoke_s0", "", "", model="smoke", smoke="True"),
                                row("2026-12-14_sat-frozen_s0", "0.6", "0.2375")])
    old, new = b.build(root)
    assert "seed 0 only" in new and "smoke" not in new.split("BEGIN results")[1].split("END results")[0]
    assert "| `sat-frozen` |" in new and "0.6000" in new and "0.2375" in new
    assert "Xu et al. 2015" in new and "not like-for-like" in new
    assert "hand-written text stays" in new and "\nold\n" not in new
    (root / "README.md").write_text(new)
    assert b.build(root)[1] == new                              # second run changes nothing


def test_multiple_seeds_mean_sd(tmp_path):
    root = make_root(tmp_path, [row(f"2026-12-14_sat-frozen_s{s}", c, "0.2") for s, c in [(0, "0.6"), (1, "0.7"), (2, "0.8")]])
    new = b.build(root)[1]
    assert "| 0, 1, 2 |" in new and "0.7000 ± 0.1000" in new and "mean ± sd over 3 seeds" in new


def test_techniques_join(tmp_path):
    new = b.build(make_root(tmp_path, []))[1]
    assert "| 1 | Batching | 1–2 | CORE | done | `collate` | tests |" in new
    assert "| 13 | Search | 1–2 | EXTRA-1 | todo | – | – |" in new


def test_missing_marker_is_an_error(tmp_path):
    root = make_root(tmp_path, [])
    (root / "README.md").write_text(README.replace("<!-- END attention -->", ""))
    with pytest.raises(ValueError, match="attention"):
        b.build(root)


def test_feature_encoder_label_and_superseded_note(tmp_path):
    root = make_root(tmp_path, [row("2026-12-14_tf3-clip_s0", "0.7651", "0.2803", model="transformer"),
                                row("2026-12-14_tf3-ft-scst_s0", "0.4858", "0.1924", model="transformer",
                                    encoder="finetune")])
    (root / "results" / "runs" / "2026-12-14_tf3-clip_s0").mkdir()
    (root / "results" / "runs" / "2026-12-14_tf3-clip_s0" / "config.json").write_text('{"features": "features_clip"}')
    new = b.build(root)[1]
    clip = next(l for l in new.splitlines() if l.startswith("| `tf3-clip` |"))
    assert "CLIP ViT-B/16" in clip and "ResNet-101" not in clip
    scst = next(l for l in new.splitlines() if l.startswith("| `tf3-ft-scst` |"))
    assert "superseded by `tf3-ft-scst-mean`" in scst
    assert "| Fusion models (arXiv 2010.15251), SAT baseline | Table 1 | as in paper | 0.551 | 0.213 |" in new


def test_ablation_delta_against_reference_mean(tmp_path):
    root = make_root(tmp_path, [row("2026-12-14_sat-frozen_s0", "0.60", "0.23"),
                                row("2026-12-14_sat-frozen_s1", "0.62", "0.25"),
                                row("2026-12-14_sat-nobeta_s0", "0.65", "0.26")])
    (root / "README.md").write_text(README + "\n<!-- BEGIN ablations -->\n<!-- END ablations -->\n")
    new = b.build(root)[1]
    a2 = next(l for l in new.splitlines() if l.startswith("| A2 |"))
    assert "| 0.6500 | +0.0400 | 0.2600 | +0.0200 | 0.0141 (2 seeds) |" in a2
    a1 = next(l for l in new.splitlines() if l.startswith("| A1 |"))
    assert "not run yet" in a1


def test_statistics_block_counts_significant(tmp_path):
    root = make_root(tmp_path, [row("2026-12-14_sat-frozen_s0", "0.60", "0.23")])
    (root / "results" / "seed_ci.csv").write_text(
        "run,metric,seeds,n,mean,ci95_half\nsat-frozen,cider,0 1 2,3,0.6076,0.0269\nsat-frozen,bleu4,0 1 2,3,0.2358,0.0057\n")
    cols = "comparison,a,b,seeds," + ",".join(f"{m}_{k}" for m in ("cider", "bleu4") for k in ("delta", "lo", "hi", "p")) \
        + ",cider_p_holm,bleu4_p_holm"
    (root / "results" / "paired_tests.csv").write_text(
        cols + "\nx,sat-frozen,baseline-frozen,0 1 2,0.055,0.036,0.074,0.001,0.012,0.003,0.02,0.001,0.029,0.042\n"
        "y,a,b,0,0.01,-0.01,0.03,0.4,0.0,-0.01,0.01,0.9,1.0,1.0\n")
    (root / "README.md").write_text(README + "\n<!-- BEGIN statistics -->\n<!-- END statistics -->\n")
    new = b.build(root)[1]
    assert "| Model A, frozen | 3 | 0.608 ± 0.027 | 0.236 ± 0.006 |" in new
    assert "**1 of 2** comparisons significant on CIDEr" in new and "0.029 ✓" in new


def test_blocks_may_live_in_details_md(tmp_path):
    """Blocks moved from README.md to DETAILS.md are still regenerated, and each file keeps its own text."""
    root = make_root(tmp_path, [])
    readme = (root / "README.md").read_text()
    i = readme.index("<!-- BEGIN techniques -->")
    (root / "README.md").write_text("# Short README\n\n" + readme[:i])
    (root / "DETAILS.md").write_text("# Details\n\n" + readme[i:])
    old, new = b.build(root)
    short, details = new.split(b.SPLIT)
    assert short.startswith("# Short README") and details.startswith("# Details")
    assert "<!-- BEGIN techniques -->" in details and "<!-- BEGIN techniques -->" not in short
    assert b.build(root)[0] == old                               # build() does not write files
