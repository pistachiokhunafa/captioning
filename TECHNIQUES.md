# TECHNIQUES.md — Every deep-learning technique this project must use (addendum to PROJECT_SPEC.md)

Goal: the project should visibly demonstrate the full toolkit from Andrew Ng's 5 courses (and a little
beyond), each one implemented, switchable by config, and measured. Every technique below has:
**where it lives**, **config flag**, and **how it is evidenced** (test, ablation row, or figure).
Tiers: **CORE** = must be in the final project; **EXTRA** = do if GPU credit and time allow (order given).

> **Status (2026-12-14): EXTRA-1, EXTRA-2 and EXTRA-3 are approved** to be built in the phases of §7.
> Any EXTRA run on a GPU still needs the user's go first: before each E2E session, show the run list,
> estimated GPU hours and ₹, and stop if the total exceeds the remaining credit. Progress:
> [docs/techniques_status.md](docs/techniques_status.md).

Rules:
- Every technique is a config flag with a sensible default, so ablations need no code changes.
- Don't add a run for a technique unless it appears in the ablation list in section 4 (credit is limited).
- The README gets a "Techniques used" table generated from this file, linking each to its code and result.

---

## 1. Course 1–2: neural-network foundations and training

| # | Technique | Tier | Where | Config | Evidence |
|---|---|---|---|---|---|
| 1 | Vectorised forward/backward, batching, masking | CORE | everywhere | – | tests |
| 2 | Manual gradient check of the attention layer vs autograd | CORE | tests/test_gradcheck.py | – | `torch.autograd.gradcheck` in float64 on CPU |
| 3 | Weight initialisation: Xavier for linear/attention, He for ReLU/GELU paths, LSTM orthogonal recurrent weights, forget-gate bias = 1 | CORE | utils.init_weights | `init: xavier\|default` | ablation A9 |
| 4 | Optimisers implemented by PyTorch but compared: SGD+momentum, RMSprop, Adam, AdamW | CORE | train.py | `optimizer` | ablation A4 |
| 5 | Learning-rate schedules: step-on-plateau (Model A), linear warmup + cosine (Model B) | CORE | train.py | `schedule` | LR curve figure; ablation A7 (no warmup) |
| 6 | LR range test (find a good LR before full runs) | CORE | scripts/lr_finder.py | – | figure `lr_finder.png` (runs on node, ~5 min) |
| 7 | Mini-batch training, gradient clipping (norm) | CORE | train.py | `grad_clip` | logged grad-norm curve |
| 8 | Regularisation: dropout, weight decay (L2), label smoothing, doubly stochastic attention reg. | CORE | models, train.py | `dropout`, `weight_decay`, `label_smoothing`, `lambda_att` | ablations A1, A8 |
| 9 | Normalisation: BatchNorm (in ResNet), LayerNorm (Transformer), pre-LN vs post-LN | CORE | models | `ln_position` | ablation A7 |
| 10 | Early stopping on val BLEU-4, best-checkpoint selection | CORE | train.py | `patience` | train_log.csv |
| 11 | Mixed precision (bf16 on L4/L40S, fp16+GradScaler on T4) | CORE | train.py | `precision` | throughput logged |
| 12 | Reproducibility: seeds, deterministic data order, config+commit saved | CORE | utils | `seed` | every run folder |
| 13 | Random hyperparameter search on a log scale (small budget: 8 short trials, Model B LR × dropout) | EXTRA-1 | scripts/hparam_search.py | – | `hparam_search.csv` + plot |

## 2. Course 3: structuring the ML project

| # | Technique | Tier | Where | Evidence |
|---|---|---|---|---|
| 14 | Train/dev/test split by image (Karpathy), dev = model selection, test touched once at the end | CORE | data.py | test_data.py |
| 15 | Single-number metric (CIDEr) + satisficing metrics (BLEU-4, inference ms/image) | CORE | evaluate.py | README table |
| 16 | Baseline first (no-attention CNN-LSTM) and human-level reference (score one reference caption against the other 4 = "human" CIDEr/BLEU) | CORE | scripts/human_baseline.py | README table row "human" |
| 17 | Bias/variance diagnosis: train vs val loss and metrics; avoidable bias vs variance written up | CORE | make_figures.py | `bias_variance.png` + 3 sentences |
| 18 | Error analysis on 100 lowest-CIDEr test images, error categories counted | CORE | error_analysis.csv | README table |
| 19 | Learning curve: train on 25 / 50 / 100% of training images (Model B) — "would more data help?" | CORE | config `train_fraction` | ablation A10, `learning_curve.png` |
| 20 | Transfer learning (see section 3) | CORE | – | – |
| 21 | Multi-task learning: auxiliary head predicting which vocabulary words appear in the image (multi-label BCE from the encoder) added to the caption loss | EXTRA-3 | models/aux_head.py, `aux_tags_weight` | ablation A13 |

## 3. Course 4: CNNs and transfer learning (the centrepiece)

| # | Technique | Tier | Where | Config | Evidence |
|---|---|---|---|---|---|
| 22 | ImageNet-pretrained ResNet-101 encoder, **frozen** (feature extraction) | CORE | encoder.py | `encoder_trainable: none` | headline rows |
| 23 | **Fine-tuning** the last block (layer4) with a 4× smaller LR (discriminative learning rates) | CORE | encoder.py, train.py | `encoder_trainable: layer4`, `encoder_lr` | headline rows `*-ft` |
| 24 | **Gradual unfreezing**: layer4 → layer3 over epochs | EXTRA-2 | train.py | `unfreeze_schedule` | ablation A11 |
| 25 | **Encoder comparison** (transfer from different pretrained models): ResNet-50 vs ResNet-101 (CNN) vs CLIP ViT-B/16 patch features (vision Transformer) | CORE (R50, R101) / EXTRA-2 (CLIP) | features.py | `encoder_name` | ablation A12 |
| 26 | **Random-init encoder** (no transfer) trained from scratch, short run — shows why transfer matters | CORE | encoder.py | `encoder_pretrained: false` | ablation A3 |
| 27 | Data augmentation: random resized crop (mild), horizontal flip (note left/right caveat), colour jitter — only when the encoder is trainable | CORE | data.py | `augment` | ablation in fine-tune rows |
| 28 | Feature caching (frozen encoder computed once) — engineering for speed | CORE | features.py | – | timing in README |
| 29 | Attention maps as visual explanation + Grad-CAM on the encoder for a predicted word (compare where attention vs gradients point) | CORE (attention) / EXTRA-3 (Grad-CAM) | visualize.py | – | figures |

## 4. Course 5: sequence models, embeddings, attention, Transformers

| # | Technique | Tier | Where | Config | Evidence |
|---|---|---|---|---|---|
| 30 | Word embeddings learned from scratch | CORE | models | `embedding: learned` | default |
| 31 | **Transfer learning for text: pretrained GloVe embeddings** (frozen vs fine-tuned) | CORE | models, scripts/glove.py | `embedding: glove_frozen\|glove_ft` | ablation A5 |
| 32 | Embedding analysis: nearest neighbours + 2-D t-SNE/PCA of learned vs GloVe embeddings | CORE | make_figures.py | – | `embeddings.png` |
| 33 | LSTM decoder, teacher forcing | CORE | sat.py | – | – |
| 34 | GRU vs LSTM decoder | EXTRA-2 | sat.py | `rnn_cell: lstm\|gru` | ablation A14 |
| 35 | Additive (Bahdanau) attention + gating β | CORE | sat.py | `use_beta` | ablation A2 |
| 36 | Scaled dot-product, multi-head, masked self-attention, cross-attention (own implementation) | CORE | attention.py | `n_heads` | tests |
| 37 | Positional encodings: learned vs sinusoidal | CORE | transformer.py | `pos_enc` | ablation A6 |
| 38 | Weight tying (embedding ↔ output) | CORE | transformer.py | `tie_weights` | ablation A6b |
| 39 | Beam search with length normalisation, no-repeat; greedy vs beam | CORE | decode.py | `beam_size`, `length_alpha` | decoding sweep (no training) |
| 40 | Scheduled sampling (reduce exposure bias) for Model A | EXTRA-3 | train.py | `scheduled_sampling` | ablation A15 |
| 41 | **Self-critical sequence training (SCST)**: REINFORCE fine-tuning on CIDEr with greedy baseline, starting from the best Model B checkpoint | EXTRA-1 | train_scst.py | `scst: true` | row "tf3-ft + SCST" (expected clear CIDEr gain) |
| 42 | BLEU/METEOR/ROUGE/CIDEr metrics, and their limits (CIDEr vs human judgement discussion) | CORE | evaluate.py | – | README |

## 5. Deployment and efficiency (beyond the courses)

| # | Technique | Tier | Where | Evidence |
|---|---|---|---|---|
| 43 | ONNX export of encoder + decoder step | CORE | export_onnx.py | demo |
| 44 | Post-training **int8 dynamic quantisation**; size + latency + CIDEr before/after | CORE | export_onnx.py | README table |
| 45 | **Knowledge distillation**: small Transformer (2 layers, d=256) trained to match the best model's soft outputs; size/speed vs CIDEr | EXTRA-2 | train.py `distill_from` | row "distilled-small" |
| 46 | **Ensembling**: average log-probs of the 3 seeds at decode time | EXTRA-1 | decode.py `ensemble` | row "tf3-ft ×3 ensemble" (no training cost) |
| 47 | Checkpoint averaging (last 3 epochs) | EXTRA-1 | scripts/avg_ckpt.py | row (no training cost) |
| 48 | Browser demo (ONNX Runtime Web) with per-word attention heatmaps | CORE | demo/ | live link |

---

## 6. Ablation list (runs; seed 0, frozen R101 features unless stated)

| Id | Change | Model | Est. L4 time |
|---|---|---|---|
| A1 | λ_att = 0 | SAT | 40 min |
| A2 | no gate β | SAT | 40 min |
| A3 | random-init encoder, trainable, 10 epochs (no transfer) | SAT | 60 min |
| A4 | RMSprop / SGD+momentum vs Adam (2 runs) | SAT | 80 min |
| A5 | GloVe frozen / GloVe fine-tuned (2 runs) | SAT | 80 min |
| A6 | sinusoidal positions; A6b no weight tying | TF3 | 60 min |
| A7 | post-LN without warmup | TF3 | 30 min |
| A8 | label smoothing 0 | TF3 | 30 min |
| A9 | default PyTorch init (no custom init) | TF3 | 30 min |
| A10 | train_fraction 0.25, 0.5 | TF3 | 40 min |
| A11 | gradual unfreezing (EXTRA-2) | SAT | 60 min |
| A12 | ResNet-50 features (CORE); CLIP ViT-B/16 features (EXTRA-2) | TF3 | 30 + 30 min + feature caching |
| A13 | multi-task aux tag head (EXTRA-3) | TF3 | 30 min |
| A14 | GRU decoder (EXTRA-2) | SAT | 40 min |
| A15 | scheduled sampling (EXTRA-3) | SAT | 40 min |
| – | SCST on best TF checkpoint (EXTRA-1) | TF3 | 60–90 min |
| – | distilled small model (EXTRA-2) | TF-small | 30 min |
| – | decoding sweep, ensemble, checkpoint averaging | – | decode only, ~20 min |

Credit check: CORE ablations ≈ 8–9 GPU-hours on an L4 (≈ ₹400–450 at ₹49/hr), or ≈ half that on an L40S.
EXTRA-1 adds ≈ 2 h, EXTRA-2 ≈ 4 h, EXTRA-3 ≈ 2 h. Before each session, show the list of runs, estimated
hours and ₹, and the remaining credit I tell you; I choose which EXTRA tiers to include.

---

## 7. Instructions for Claude Code

1. Add this file to the repo root; add to CLAUDE.md: "Implement every CORE technique in TECHNIQUES.md as a
   config flag with a test or measured result; EXTRA tiers only when I approve."
2. Don't rewrite finished code; add flags incrementally as each phase is built (data/augmentation in Phase 1,
   encoders + feature caching for R50/R101 in S1, init/optimisers/schedules/GloVe in Phase 3, Transformer
   variants in Phase 6, SCST/ensemble/distillation after the headline results, quantisation in Phase 9).
3. Update the session plan in PLAN_E2E.md to include the extra feature caching (R50 in S1; CLIP only if
   EXTRA-2 approved) and the ablation runs above, packed 2 per L4 / 4 per L40S.
4. Keep a `docs/techniques_status.md` checklist: technique → status (todo / done / measured) → link.
