# Techniques status

Checklist for [TECHNIQUES.md](../TECHNIQUES.md) (§7.4). Status: **todo** → **done** (implemented + test) →
**measured** (has a result in `results/`). EXTRA tiers are approved to be built; **every EXTRA GPU run needs the
user's go first** (run list, GPU hours and ₹ shown before the session).

Last updated: 2026-12-16 (Phases 8 and 9 done: statistics, figures, ONNX export, int8, browser demo; error categories pending).

## 1. Foundations and training (Courses 1–2)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 1 | Vectorised forward/backward, batching, masking | CORE | done | `src/data.py` `collate`, `src/models/sat.py` | `tests/test_data.py`, `tests/test_sat.py` |
| 2 | Gradient check of the attention layer (float64 `gradcheck`) | CORE | done (float64 `gradcheck` passes) | `tests/test_gradcheck.py` | – |
| 3 | Weight init (Xavier / He / orthogonal LSTM, forget bias 1) | CORE | **measured** (A9: default init −0.087 CIDEr) | `src/utils.py` `init_weights`, `init: default\|custom` | ablation A9 `tf3-definit` |
| 4 | Optimisers: SGD+momentum, RMSprop, Adam, AdamW | CORE | **measured** (A4: RMSprop ≈ Adam, SGD −0.016) | `src/utils.py` `build_optimizer`, `optimizer` | ablation A4 `sat-rmsprop`, `sat-sgd` |
| 5 | LR schedules: step-on-plateau (A), warmup + cosine (B) | CORE | **measured** (plateau for A; warmup-cosine for B; A7) | `schedule: plateau\|warmup_cosine\|constant`, `warmup_steps` | `train_log.csv` lr column; ablation A7 |
| 6 | LR range test | CORE | **measured** (suggested LR: SAT 2.2e-3, Transformer 4.6e-4) | `lr_finder: true` in `src/train.py` | `sat-lrfind`, `tf3-lrfind` → `lr_finder.png` |
| 7 | Mini-batches, gradient clipping | CORE | done (grad norm logged) | `grad_clip`; `grad_norm` column | `train_log.csv` |
| 8 | Dropout, weight decay, label smoothing, attention regulariser | CORE | **measured** (A1, A8) | `dropout`, `weight_decay`, `label_smoothing`, `lambda_att`, `att_reg_reduce` | ablations A1, A8 |
| 9 | BatchNorm (ResNet), LayerNorm, pre-/post-LN | CORE | **measured** (A7) | `ln_position: pre\|post` (Model B) | ablation A7 |
| 10 | Early stopping, best-checkpoint selection | CORE | **measured** (S2: early stops at epochs 13–14) | `patience` | `results/runs/*/train_log.csv` |
| 11 | Mixed precision (bf16 on L4/L40S) | CORE | done (throughput logged) | `precision`; `samples_per_s` column | `train_log.csv` |
| 12 | Reproducibility: seed, config + commit saved | CORE | done | `seed`; `config.json`, `metrics.json` | every run folder |
| 13 | Random log-scale hyperparameter search | EXTRA-1 | **measured** (8 trials; no gain over defaults beyond seed noise) | `scripts/hparam_search.py` (8 configs) | `results/hparam_search.csv` |

## 2. Structuring the project (Course 3)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 14 | Karpathy split by image; test touched once | CORE | done | `src/data.py` | `tests/test_data.py` |
| 15 | Single-number metric CIDEr + satisficing BLEU-4, ms/image | CORE | done (ms/image logged) | `src/evaluate.py`; `ms_per_image_beam` | `metrics.json` |
| 16 | Baseline first + human-level reference | CORE | **measured** (human: one reference vs the other 4) | `scripts/human_baseline.py` | `results/human_baseline/metrics.json` |
| 17 | Bias/variance diagnosis | CORE | **measured** (variance dominates: train CIDEr above human, test well below) | `make_figures.py` | `bias_variance.png` |
| 18 | Error analysis, 100 lowest-CIDEr images | CORE | sheet **ready** (100 lowest-CIDEr, CLIP s0); categories to be filled by hand | `results/error_analysis.csv` | README |
| 19 | Learning curve (25/50/100 %) | CORE | **measured** (A10: −0.16 at 25 %, −0.09 at 50 %) | `train_fraction` | ablation A10 `tf3-frac25`, `tf3-frac50` |
| 20 | Transfer learning | CORE | see 22–26 | – | – |
| 21 | Multi-task aux tag head | EXTRA-3 | **measured** (A13, 1 seed) | `aux_tags_weight` (`src/models/transformer.py` aux head) | ablation A13 `tf3-aux` |

## 3. CNNs and transfer learning (Course 4)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 22 | Frozen ImageNet ResNet-101 (feature extraction) | CORE | **measured** (`sat-frozen_s0`, `baseline-frozen_s0`) | `encoder: frozen` (= `encoder_trainable: none`) | `summary.csv` |
| 23 | Fine-tune layer4, 4× smaller LR | CORE | **measured** (`sat-ft_s0`: CIDEr 0.637 vs 0.600 frozen) | `encoder: finetune` (= `encoder_trainable: layer4`), `encoder_lr` 1e-4 vs `lr` 4e-4 | `summary.csv` |
| 24 | Gradual unfreezing layer4 → layer3 | EXTRA-2 | **measured** (A11, within noise) | `unfreeze_schedule`, `Encoder.set_trainable` | ablation A11 `sat-ft-unfreeze` |
| 25 | Encoder comparison: R50 vs R101 (CORE); CLIP ViT-B/16 (EXTRA-2) | CORE / EXTRA-2 | **measured** (R50 −0.010; CLIP +0.193 CIDEr, 1 seed) | `src/features.py --encoder resnet101\|resnet50\|clip_vitb16`, `features` | ablation A12 `tf3-r50`, `tf3-clip` |
| 26 | Random-init encoder (no transfer) | CORE | **measured** (A3: −0.34 CIDEr) | `encoder: scratch` | ablation A3 `sat-scratch` |
| 27 | Augmentation (crop, flip, colour jitter) only when encoder trains | CORE | **measured** (`sat-ft-aug`, within noise) | `augment` (crop 0.8–1, flip, colour jitter; trainable encoders only) | `sat-ft-aug` |
| 28 | Feature caching | CORE | **measured** (8000 images in 70 s on an L4; zstd 6.4 GB → 0.8 GB) | `src/features.py` | `features/meta.json` |
| 29 | Attention maps (CORE); Grad-CAM (EXTRA-3) | CORE / EXTRA-3 | attention **measured** (5 PNGs per SAT run); Grad-CAM todo | `src/visualize.py` | `results/runs/*/attention/` |

## 4. Sequence models and attention (Course 5)

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 30 | Learned word embeddings | CORE | **measured** (all S2 runs) | `embedding: learned` (implicit) | – |
| 31 | GloVe embeddings, frozen / fine-tuned | CORE | **measured** (A5, within noise) | `embedding: glove_frozen\|glove_ft`, `scripts/glove.py` | ablation A5 |
| 32 | Embedding analysis (neighbours, t-SNE/PCA) | CORE | **measured** (tied Model B embeddings organised; untied Model A barely moved from init) | `make_figures.py` | `embeddings.png` |
| 33 | LSTM decoder, teacher forcing | CORE | **measured** | `src/models/sat.py` | S2 |
| 34 | GRU vs LSTM | EXTRA-2 | **measured** (GRU −0.013, within noise) | `rnn_cell: gru` | ablation A14 `sat-gru` |
| 35 | Additive attention + gate β | CORE | **measured** (A2, within noise) | `use_beta` | ablation A2 |
| 36 | Own multi-head / masked / cross attention | CORE | done | `src/models/attention.py` (matches `F.scaled_dot_product_attention` to 1e-5) | `tests/test_attention.py`, `tests/test_transformer.py` |
| 37 | Learned vs sinusoidal positions | CORE | **measured** (A6) | `pos_enc: learned\|sinusoidal` | ablation A6 `tf3-sinpos` |
| 38 | Weight tying | CORE | **measured** (A6b) | `tie_weights` | ablation A6b `tf3-notie` |
| 39 | Beam search (length norm, no repeat), greedy vs beam | CORE | done (beam 3 used for all metrics); sweep todo | `beam_size`, `length_penalty` (= `length_alpha`) | decoding sweep |
| 40 | Scheduled sampling | EXTRA-3 | **measured** (A15, within noise) | `scheduled_sampling`, `ss_ramp_epochs` | ablation A15 `sat-ss` |
| 41 | SCST (CIDEr reward; greedy or mean-of-k-samples baseline) | EXTRA-1 | **measured** (greedy baseline collapsed; 5-sample mean baseline +0.072 CIDEr over its start) | `scst: true` in `src/train.py`; CIDEr-D reward `src/cider.py` (matches pycocoevalcap) | rows `tf3-ft-scst`, `tf3-ft-scst-mean` |
| 42 | BLEU/METEOR/ROUGE/CIDEr + their limits | CORE | metrics **measured** (METEOR works on the node); discussion todo | `src/evaluate.py` | README |

## 5. Deployment and efficiency

| # | Technique | Tier | Status | Where / flag | Evidence |
|---|---|---|---|---|---|
| 43 | ONNX export | CORE | **measured** (fp32 captions identical to PyTorch on 200/200 test images) | `scripts/export_onnx.py` | `results/onnx_export.json` |
| 44 | int8 dynamic quantisation | CORE | **measured** (401 → 109 MB, 210 → 91 ms, CIDEr 0.870 → 0.868) | `scripts/export_onnx.py --quantize-only` | `results/onnx_export.json` |
| 45 | Knowledge distillation | EXTRA-2 | **measured** (`tf2-small-distill`) | `distill_from`, `distill_alpha`, `distill_temperature` | row `tf2-small-distill` |
| 46 | Seed ensembling | EXTRA-1 | todo (approved; decode only) | `decode.py ensemble` | row "tf3-ft ×3 ensemble" |
| 47 | Checkpoint averaging | EXTRA-1 | todo (approved; decode only) | `scripts/avg_ckpt.py` | row |
| 48 | Browser demo with heatmaps | CORE | done (runs locally; screenshots in README) | `demo/` | `docs/screenshots/` |
