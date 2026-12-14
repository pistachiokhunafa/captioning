# Attention regulariser: sum vs mean vs off (small local experiment)

Why: PROJECT_SPEC.md §4.3 specifies `λ Σ_i (1 − Σ_t α_ti)²` with λ = 1. Before the first real run we compared
three settings to see what it does to the attention. Decision: PROJECT_SPEC.md Appendix A, #1.

Setup (not comparable with the main results): Show, Attend and Tell, 200-image subset
(`data/flickr8k_small`: 140 train / 30 val / 30 test images), 8 epochs, batch 32, Apple MPS (Mac),
greedy validation, beam-3 test, commit 9cf88ca + local changes. One seed. With 30 test images the
BLEU/CIDEr values are noise; the point is the attention entropy.

| Folder | Setting |
|---|---|
| `sum/` | `att_reg_reduce: "sum"`, λ = 1 (spec) |
| `mean/` | `att_reg_reduce: "mean"`, λ = 1 (= sum with λ/196) |
| `off/` | `lambda_att: 0` |

`test.attention_entropy` in each `metrics.json` = mean entropy of each generated word's attention divided by
log(196): 1.0 = uniform (no focus). `train_log.csv` column `att_reg` vs `train_ce` shows the size of the
regulariser relative to the caption loss.
