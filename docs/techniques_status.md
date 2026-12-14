# Techniques status

Checklist for [TECHNIQUES.md](../TECHNIQUES.md) (§7.4). Status: **todo** → **done** (implemented + test) →
**measured** (has a result in `results/`). EXTRA tiers are approved to be built; **every EXTRA GPU run needs the
user's go first** (run list, GPU hours and ₹ shown before the session).

Last updated: 2026-12-14 (after session S2).

## 1. Foundations and training (Courses 1–2)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 1 | Vectorised forward/backward, batching, masking | CORE | done | `src/data.py` `collate`, `src/models/sat.py` | `tests/test_data.py`, `tests/test_sat.py` |
| 2 | Gradient check of the attention layer (float64 `gradcheck`) | CORE | todo (Phase 3 add-on) | `tests/test_gradcheck.py` | – |
| 3 | Weight init (Xavier / He / orthogonal LSTM, forget bias 1) | CORE | todo (Phase 3 add-on) | `utils.init_weights`, `init` | ablation A9 |
| 4 | Optimisers: SGD+momentum, RMSprop, Adam, AdamW | CORE | todo (Adam done) | `optimizer` | ablation A4 |
| 5 | LR schedules: step-on-plateau (A), warmup + cosine (B) | CORE | partly done: plateau ×0.8 measured in S2; warmup+cosine Phase 6 | `lr_patience`, `lr_decay`, `schedule` | `train_log.csv`; ablation A7 |
| 6 | LR range test | CORE | todo | `scripts/lr_finder.py` | `lr_finder.png` |
| 7 | Mini-batches, gradient clipping | CORE | done (grad-norm logging todo) | `grad_clip` | `train_log.csv` |
| 8 | Dropout, weight decay, label smoothing, attention regulariser | CORE | dropout + `lambda_att` done; `weight_decay`, `label_smoothing` flags todo | `dropout`, `lambda_att`, `att_reg_reduce` | ablations A1, A8 |
| 9 | BatchNorm (ResNet), LayerNorm, pre-/post-LN | CORE | BN done; LN Phase 6 | `ln_position` | ablation A7 |
| 10 | Early stopping, best-checkpoint selection | CORE | **measured** (S2: early stops at epochs 13–14) | `patience` | `results/runs/*/train_log.csv` |
| 11 | Mixed precision (bf16 on L4/L40S) | CORE | done (throughput logging todo) | `precision` | S2 runs |
| 12 | Reproducibility: seed, config + commit saved | CORE | done | `seed`; `config.json`, `metrics.json` | every run folder |
| 13 | Random log-scale hyperparameter search | EXTRA-1 | todo (approved; ask before running) | `scripts/hparam_search.py` | `hparam_search.csv` |

## 2. Structuring the project (Course 3)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 14 | Karpathy split by image; test touched once | CORE | done | `src/data.py` | `tests/test_data.py` |
| 15 | Single-number metric CIDEr + satisficing BLEU-4, ms/image | CORE | CIDEr/BLEU done; ms/image todo | `src/evaluate.py` | `results/summary.csv` |
| 16 | Baseline first + human-level reference | CORE | baseline **measured** (S2); human baseline todo | `scripts/human_baseline.py` | `summary.csv` row |
| 17 | Bias/variance diagnosis | CORE | todo (Phase 8) | `make_figures.py` | `bias_variance.png` |
| 18 | Error analysis, 100 lowest-CIDEr images | CORE | todo (Phase 8) | `results/error_analysis.csv` | README |
| 19 | Learning curve (25/50/100 %) | CORE | todo | `train_fraction` | ablation A10 |
| 20 | Transfer learning | CORE | see 22–26 | – | – |
| 21 | Multi-task aux tag head | EXTRA-3 | todo (approved; ask before running) | `models/aux_head.py`, `aux_tags_weight` | ablation A13 |

## 3. CNNs and transfer learning (Course 4)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 22 | Frozen ImageNet ResNet-101 (feature extraction) | CORE | **measured** (`sat-frozen_s0`, `baseline-frozen_s0`) | `encoder: frozen` (= `encoder_trainable: none`) | `summary.csv` |
| 23 | Fine-tune layer4, 4× smaller LR | CORE | **measured** (`sat-ft_s0`: CIDEr 0.637 vs 0.600 frozen) | `encoder: finetune` (= `encoder_trainable: layer4`), `encoder_lr` 1e-4 vs `lr` 4e-4 | `summary.csv` |
| 24 | Gradual unfreezing layer4 → layer3 | EXTRA-2 | todo (approved; ask before running) | `unfreeze_schedule` | ablation A11 |
| 25 | Encoder comparison: R50 vs R101 (CORE); CLIP ViT-B/16 (EXTRA-2) | CORE / EXTRA-2 | R101 done; R50, CLIP todo | `encoder_name` | ablation A12 |
| 26 | Random-init encoder (no transfer) | CORE | todo | `encoder_pretrained: false` | ablation A3 |
| 27 | Augmentation (crop, flip, colour jitter) only when encoder trains | CORE | flag `hflip` exists (off, see spec Appendix A #5); crop/jitter + `augment` todo | `augment` | fine-tune ablation row |
| 28 | Feature caching | CORE | **measured** (8000 images in 70 s on an L4; zstd 6.4 GB → 0.8 GB) | `src/features.py` | `features/meta.json` |
| 29 | Attention maps (CORE); Grad-CAM (EXTRA-3) | CORE / EXTRA-3 | attention **measured** (5 PNGs per SAT run); Grad-CAM todo | `src/visualize.py` | `results/runs/*/attention/` |

## 4. Sequence models and attention (Course 5)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 30 | Learned word embeddings | CORE | **measured** (all S2 runs) | `embedding: learned` (implicit) | – |
| 31 | GloVe embeddings, frozen / fine-tuned | CORE | todo | `embedding`, `scripts/glove.py` | ablation A5 |
| 32 | Embedding analysis (neighbours, t-SNE/PCA) | CORE | todo (Phase 8) | `make_figures.py` | `embeddings.png` |
| 33 | LSTM decoder, teacher forcing | CORE | **measured** | `src/models/sat.py` | S2 |
| 34 | GRU vs LSTM | EXTRA-2 | todo (approved; ask before running) | `rnn_cell` | ablation A14 |
| 35 | Additive attention + gate β | CORE | done (β on); ablation todo | `use_beta` | ablation A2 |
| 36 | Own multi-head / masked / cross attention | CORE | todo (Phase 6) | `src/models/attention.py` | tests |
| 37 | Learned vs sinusoidal positions | CORE | todo (Phase 6) | `pos_enc` | ablation A6 |
| 38 | Weight tying | CORE | todo (Phase 6) | `tie_weights` | ablation A6b |
| 39 | Beam search (length norm, no repeat), greedy vs beam | CORE | done (beam 3 used for all metrics); sweep todo | `beam_size`, `length_penalty` (= `length_alpha`) | decoding sweep |
| 40 | Scheduled sampling | EXTRA-3 | todo (approved; ask before running) | `scheduled_sampling` | ablation A15 |
| 41 | SCST (CIDEr reward, greedy baseline) | EXTRA-1 | todo (approved; ask before running) | `train_scst.py` | row "tf3-ft + SCST" |
| 42 | BLEU/METEOR/ROUGE/CIDEr + their limits | CORE | metrics **measured** (METEOR works on the node); discussion todo | `src/evaluate.py` | README |

## 5. Deployment and efficiency

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 43 | ONNX export | CORE | todo (Phase 9) | `scripts/export_onnx.py` | demo |
| 44 | int8 dynamic quantisation | CORE | todo (Phase 9) | `scripts/export_onnx.py` | README table |
| 45 | Knowledge distillation | EXTRA-2 | todo (approved; ask before running) | `distill_from` | row "distilled-small" |
| 46 | Seed ensembling | EXTRA-1 | todo (approved; decode only) | `decode.py ensemble` | row "tf3-ft ×3 ensemble" |
| 47 | Checkpoint averaging | EXTRA-1 | todo (approved; decode only) | `scripts/avg_ckpt.py` | row |
| 48 | Browser demo with heatmaps | CORE | todo (Phase 9) | `demo/` | live link |
