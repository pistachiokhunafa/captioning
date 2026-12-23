# PROJECT_SPEC.md — Image Captioning with Visual Attention → Transformer Captioner

> **Historical document.** This is the original build brief, written before the code and kept as the design record.
> It was written for the coding assistant (Claude Code) that implemented much of the project under my review;
> machine-specific setup in §1 no longer applies. Every change to the plan, and why, is in Appendix A.

This file is the complete brief for Claude Code. Follow it phase by phase. Do one phase at a time, show the
plan and the files before running anything expensive, and stop at the end of each phase for my review.
CLAUDE.md holds the standing rules; this file holds the what and the how.

---

## 0. Goal and deliverables

Build two image-captioning models from scratch in PyTorch, compare them fairly, and ship a demo:

- **Model A — Show, Attend and Tell** (Xu et al. 2015): ResNet-101 encoder → 14×14 grid of 2048-d features →
  LSTM decoder with soft (Bahdanau-style) attention, gate β, doubly stochastic attention regulariser.
- **Model B — Transformer captioner**: same encoder features → linear projection to d_model=512 + learned
  2D position embedding → N pre-LN Transformer decoder blocks (masked self-attention, cross-attention to the
  196 image tokens, FFN) → vocabulary.
- **Baseline — no-attention CNN-LSTM** (Show and Tell style): mean-pooled image vector initialises the LSTM.

Deliverables at the end:
1. Clean repo with tests, configs, scripts, results tables and figures.
2. `results/summary.csv` + README tables: BLEU-1..4, METEOR, ROUGE-L, CIDEr (mean ± 95% CI over 3 seeds).
3. Ablation table and a 100-error analysis table.
4. ONNX export (fp32 + int8) and a browser demo showing captions + per-word attention heatmaps.
5. README written like a short paper: result first, then method, ablations, errors, limitations,
   "written by me vs library".

Main metric: **CIDEr**. Secondary: **BLEU-4**. Always computed on free-running (beam search) captions
against all 5 references, never teacher-forced.

---

## 1. Environment and storage (fixed — do not change)

| Item | Value |
|---|---|
| Machine | MacBook M2, macOS, zsh |
| Project folder | `~/T7/captioning` (symlink to `/Volumes/T7 Shield/captioning`, an exFAT SSD) |
| Python env | `~/venvs/captioning` (on the Mac). Activate: `source ~/venvs/captioning/bin/activate` |
| Local device | `mps` for tests and tiny debug runs only |
| GPU training | **E2E Networks GPU node over SSH (`scripts/remote_*.sh`).** Kaggle T4 via Kaggle CLI is backup only (`~/.kaggle/kaggle.json` is still used to download data) |
| GitHub | Private repo `pistachiokhunafa/captioning`, branch `main`, `gh` already logged in |
| Kaggle username | `KAGGLE_USERNAME` ← ask me once and store it in `configs/env.json` |

Rules:
- Never create files outside `~/T7/captioning` except inside `~/venvs/captioning` and `~/.kaggle`.
- Never delete, move, rename or format anything on the T7 drive outside the project folder.
- Never commit: `data/`, `checkpoints/`, `kaggle_outputs/`, `*.pt`, `*.pth`, `*.onnx`, tokens, `kaggle.json`.
- Never `git push --force`. Never `rm -rf` anything under `checkpoints/` or `results/`.
- Run `pytest -q` before every commit. Commit messages: `phase N: <what>` or `run <id>: CIDEr x, BLEU-4 y`.

---

## 2. Repository layout (target)

```
captioning/
├── CLAUDE.md, PROJECT_SPEC.md, README.md, requirements.txt, .gitignore
├── configs/            # one JSON per run; env.json (usernames, paths)
├── src/
│   ├── data.py         # caption cleaning, vocab, Karpathy split, Dataset, collate
│   ├── features.py     # ResNet-101 feature caching (Kaggle)
│   ├── models/
│   │   ├── encoder.py      # ResNet-101 → (B,196,2048)
│   │   ├── baseline.py     # no-attention CNN-LSTM
│   │   ├── sat.py          # Show, Attend and Tell
│   │   ├── attention.py    # MultiHeadAttention written from scratch
│   │   └── transformer.py  # Transformer captioner
│   ├── train.py        # python -m src.train --config ... --data ... --out ...
│   ├── decode.py       # greedy + beam search (length norm, no-repeat)
│   ├── evaluate.py     # pycocoevalcap wrapper → metrics.json
│   ├── visualize.py    # attention heatmaps
│   └── utils.py        # seeding, logging, checkpoint save/load, timing
├── scripts/
│   ├── launch_kaggle.sh    # push a run to Kaggle at the current commit
│   ├── fetch_kaggle.sh     # download outputs → kaggle_outputs/<id>, sort into results/ and checkpoints/
│   ├── update_summary.py   # append run to results/summary.csv
│   ├── bootstrap_ci.py     # CIs across seeds / paired bootstrap over images
│   ├── make_figures.py
│   └── export_onnx.py
├── kaggle/             # kernel-metadata.json, run.py (template)
├── tests/
├── results/
│   ├── summary.csv
│   ├── runs/<run-id>/  # config.json, metrics.json, train_log.csv, samples.md, attention/*.png
│   └── figures/
├── demo/               # static web page + ONNX Runtime Web
├── data/               # (ignored) local Flickr8k copy for Mac tests
├── checkpoints/        # (ignored)
└── kaggle_outputs/     # (ignored) raw downloads
```

---

## 3. Data specification

- **Images + captions:** Kaggle dataset `adityajn105/flickr8k` (8,000 images, 5 captions each).
- **Split:** Karpathy split — 6,000 train / 1,000 val / 1,000 test, from `dataset_flickr8k.json`
  (find a Kaggle dataset containing it, e.g. search "karpathy splits"; add it to `dataset_sources`).
  If unavailable, stop and ask me.
- **Split by image, never by caption.** All 5 captions of an image stay in one split.
- **Cleaning:** lowercase, strip punctuation, collapse spaces, tokenize on whitespace.
- **Special tokens:** `<pad>`=0, `<start>`=1, `<end>`=2, `<unk>`=3.
- **Vocabulary:** from TRAIN captions only, min count 5. Save `vocab.json` with the run.
- **Max length:** 30 tokens + `<start>`/`<end>`; longer captions truncated (log how many).
- **Images:** resize to 256×256, ImageNet mean/std normalisation; train-time random horizontal flip only.
- **Local copy for Mac tests:** download a 200-image subset into `data/flickr8k_small/` (not committed).

Feature caching (Phase 2): run frozen ResNet-101 (`IMAGENET1K_V2`) once on all 8k images on Kaggle,
adaptive-pool to 14×14, store fp16 `(196, 2048)` per image (~6.4 GB total) in `/root/data/features` on the
E2E node, and keep a tar of them on the T7 so later sessions upload it instead of recomputing (`scripts/remote_setup.sh`).
(Kaggle backup: private Kaggle dataset `<user>/flickr8k-resnet101-14x14`.) Frozen-encoder runs read these
features instead of images.

---

## 4. Model specifications

### 4.1 Encoder (`src/models/encoder.py`)
torchvision ResNet-101 without avgpool/fc → AdaptiveAvgPool2d(14,14) → flatten to `(B,196,2048)`.
Frozen by default; option `finetune_layer4: true` unfreezes `layer4` only, with its own LR.

### 4.2 Baseline (`baseline.py`)
Mean of the 196 vectors → Linear → h0, c0 of an `LSTMCell(emb=512, hid=512)`; input = word embedding only;
output = Linear(512 → V) on dropout(h). No attention.

### 4.3 Model A — Show, Attend and Tell (`sat.py`)
- Attention: `e = w^T tanh(W_a a_i + W_h h_{t-1})`, `alpha = softmax(e)`, `z = Σ alpha_i a_i`
  (att_dim 512).
- Gate: `beta = sigmoid(W_beta h_{t-1})`, `z = beta * z`.
- Init: `h0 = tanh(W_h0 mean(a))`, `c0 = tanh(W_c0 mean(a))`.
- Step: `h, c = LSTMCell([emb(y_{t-1}); z], (h, c))`, logits = `Linear(dropout(h, 0.5))`.
- Loss: CE (ignore `<pad>`) + `λ Σ_i (1 − Σ_t alpha_{t,i})^2`, λ=1, padded steps masked out.
- Returns logits `(B,T-1,V)` and alphas `(B,T-1,196)`.
- Config flags for ablations: `use_beta`, `lambda_att`, `deep_output` (paper's L_o(Ey + L_h h + L_z z)).

### 4.4 Model B — Transformer (`attention.py`, `transformer.py`)
- `MultiHeadAttention` written by hand (Q/K/V/O linears, split heads, scaled dot product, mask, dropout),
  returns output and attention weights. Must match `F.scaled_dot_product_attention` (dropout off) to 1e-5.
- Image tokens: Linear(2048→512) + learned position embedding (196×512).
- Word tokens: embedding (V×512) + learned position embedding (32×512).
- Block (pre-LN): `x += MHSA(LN(x), causal)`; `x += MHCA(LN(x), img)`; `x += FFN(LN(x))`,
  FFN 512→2048→512 GELU, dropout 0.1, 8 heads.
- Default 3 layers; ablate 2/3/6 and pre-LN vs post-LN; optional weight tying (embedding ↔ output).
- Returns logits and last-layer cross-attention (for heatmaps).

---

## 5. Training specification (`src/train.py`)

CLI: `python -m src.train --config configs/<id>.json --data <dir> --out <dir> [--max_steps N]`

| Setting | Baseline / Model A | Model B |
|---|---|---|
| Optimiser | Adam lr 4e-4 | AdamW lr 3e-4, wd 0.01 |
| Schedule | ×0.8 when val BLEU-4 stalls 8 epochs | warmup 1,000 steps → cosine |
| Batch | 64 | 128 |
| Regularisation | dropout 0.5, λ_att 1 | dropout 0.1, label smoothing 0.1 |
| Grad clip | 5.0 | 1.0 |
| Epochs | max 30, early stop patience 8 on val BLEU-4 (greedy) | same |
| Fine-tune phase | layer4 unfrozen, lr 1e-4, 5 epochs | same |
| Precision | bf16 autocast on the L40S (no GradScaler); fp16 + GradScaler only on a Kaggle T4; attention softmax in fp32 | same |

Every epoch: save `last.pt` and (if improved) `best.pt`; append a row to `train_log.csv`
(epoch, train_loss, val_bleu4, lr, seconds); write `metrics.json` so a timed-out run still has results.
At the end: beam search (k=3) on val and test, full metrics via pycocoevalcap, 20 sample captions to
`samples.md`, 5 attention-heatmap PNGs to `attention/`. Record GPU name, commit hash, wall-clock time.

Seeding: `torch.manual_seed`, `numpy`, `random`, `torch.backends.cudnn.deterministic=False` (speed) — log the seed.

---

## 6. Decoding and evaluation

- `decode.py`: greedy and beam search (k configurable), length-normalised score `logp / len^0.7`,
  block immediate word repetition, max 30 tokens, batched where possible.
- `evaluate.py`: pycocoevalcap Bleu, Meteor (needs Java — install `default-jre` on Kaggle if missing; if it
  still fails, skip METEOR and log it), Rouge, Cider. Input: dict image_id → [generated], dict image_id →
  [5 refs]. Output: `metrics.json`.
- Statistics (`bootstrap_ci.py`): mean ± 95% CI across 3 seeds for headline rows; paired bootstrap over test
  images (1,000 resamples) for "A vs B" comparisons; report "k of N comparisons significant".

---

## 7. Kaggle workflow (BACKUP ONLY)

> **Superseded:** training runs on an E2E Networks node over SSH. Use the E2E scripts (
> `remote_setup.sh`, `remote_run.sh`, `remote_status.sh`, `remote_fetch.sh`, `remote_end_session.sh`).
> The Kaggle workflow below is kept as a backup and still works.

`kaggle/kernel-metadata.json`:
```json
{
  "id": "KAGGLE_USERNAME/captioning-run",
  "title": "captioning-run",
  "code_file": "run.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["adityajn105/flickr8k"],
  "competition_sources": [],
  "kernel_sources": []
}
```
(Add the Karpathy-split dataset and, from Phase 3, the features dataset to `dataset_sources`.)

`kaggle/run.py` template: reads secret `GH_TOKEN` via `kaggle_secrets.UserSecretsClient`, clones
`https://x-access-token:$TOKEN@github.com/pistachiokhunafa/captioning.git`, checks out `__COMMIT__`,
pip-installs requirements, runs `python -m src.train --config __CONFIG__ --data /kaggle/input/... --out
/kaggle/working/output`. Never print the token.

`scripts/launch_kaggle.sh <config>`:
1. Refuse if the working tree is dirty or `main` is not pushed.
2. Run pytest.
3. Copy `kaggle/` to a temp dir, substitute `__COMMIT__` (= `git rev-parse HEAD`) and `__CONFIG__`.
4. `kaggle kernels push -p <tempdir>`; print the run id and `kaggle kernels status` command.

`scripts/fetch_kaggle.sh <run-id>`:
1. `kaggle kernels output KAGGLE_USERNAME/captioning-run -p kaggle_outputs/<run-id>`.
2. Move `*.pt` to `checkpoints/<run-id>/`; copy the small result files to `results/runs/<run-id>/`.
3. `python scripts/update_summary.py results/runs/<run-id>`; pytest; commit `run <id>: CIDEr x, BLEU-4 y`; push.

Limits: ~30 GPU-h/week, 12 h per session. One push = one run; for two parallel runs use a second kernel
id `captioning-run-2`. Before each launch, print estimated GPU time and the remaining weekly budget I give you.

Manual steps I do myself (remind me, never ask for the token value): GitHub fine-grained token
(Contents: read-only, repo `captioning`) saved as Kaggle secret `GH_TOKEN`; after the first push, attach the
secret to the kernel and confirm Accelerator = GPU T4 in the Kaggle UI.

---

## 8. Tests (`tests/`)

| Test | Checks |
|---|---|
| `test_data.py` | cleaning; vocab built from train only; no image in two splits; padding/lengths |
| `test_encoder.py` | output shape (B,196,2048); frozen params have no grad |
| `test_sat.py` | output shapes; each alpha row sums to 1; regulariser ≥ 0 and masked; overfits 20 samples |
| `test_attention.py` | MultiHeadAttention == F.scaled_dot_product_attention (1e-5, dropout off) |
| `test_transformer.py` | causal mask: changing token t+1 never changes outputs ≤ t; shapes; overfits 20 samples |
| `test_decode.py` | beam k=1 equals greedy; length norm prefers longer correct caption; no immediate repeats |
| `test_evaluate.py` | identical caption vs refs → BLEU-4 = 1; known toy example values |

Overfit tests run on CPU/MPS in < 60 s using `data/flickr8k_small/`.

---

## 9. Phases (stop for review after each)

> Where each phase runs moved to E2E GPU sessions (Mac for tests only); the "Runs on"
> column below is the original Kaggle plan.

| Phase | Task | Runs on | Done when |
|---|---|---|---|
| 0 | `configs/env.json`, `requirements.txt`, Kaggle metadata + run.py template, launch/fetch scripts, `src/train.py --smoke` that prints GPU name + commit | Mac → Kaggle | Kaggle log shows T4 + correct commit; fetch script commits a smoke run |
| 1 | `data.py` + tests; small local subset | Mac | tests pass; vocab size and split counts printed |
| 2 | `features.py`; Kaggle job caching features → private dataset | Kaggle | dataset exists, shapes verified on 5 random images |
| 3 | encoder, baseline, Model A + tests; overfit locally; first full run `…_sat-frozen_s0` | Mac → Kaggle | val BLEU-4 plausible (> 0.15); heatmaps move with words |
| 4 | `decode.py` (beam), `evaluate.py` (pycocoevalcap) + tests; re-evaluate Phase 3 checkpoint | Mac/Kaggle | first full metrics row in summary.csv |
| 5 | baseline full run; Model A fine-tune run | Kaggle | 2 more rows |
| 6 | `attention.py`, `transformer.py` + tests; Model B frozen + fine-tune runs | Mac → Kaggle | Transformer rows in summary |
| 7 | seeds 1 and 2 for the 5 headline rows; ablations (below) | Kaggle | all rows present |
| 8 | `bootstrap_ci.py`, `make_figures.py`; error-analysis sheet for 100 lowest-CIDEr test images (`results/error_analysis.csv` with empty category column for me to fill) | Mac | figures + CI tables |
| 9 | `export_onnx.py` (fp32 + int8, check caption equality on 50 images), `demo/` static page (ONNX Runtime Web) with caption + clickable word heatmaps; README | Mac | demo works locally; README complete |

### Headline runs (×3 seeds each)
| Run id pattern | Model | Encoder |
|---|---|---|
| `baseline-frozen` | no-attention LSTM | frozen |
| `sat-frozen` | Model A | frozen |
| `sat-ft` | Model A | layer4 fine-tuned |
| `tf3-frozen` | Model B, 3 layers | frozen |
| `tf3-ft` | Model B, 3 layers | layer4 fine-tuned |

### Ablations (seed 0, frozen encoder)
| Run id | Change |
|---|---|
| `sat-nolambda` | λ_att = 0 |
| `sat-nobeta` | no gate β |
| `sat-glove` | GloVe-300 initialised embeddings (+ Linear to 512) |
| `sat-rmsprop` | RMSprop instead of Adam |
| `tf2-frozen`, `tf6-frozen` | depth 2 / 6 |
| `tf3-postln-nowarmup` | post-LN, no warmup (expect instability — plot it) |
| `tf3-nols` | label smoothing 0 |
| decoding only | beam 1/3/5 × length penalty 0/0.7 on the best A and B checkpoints |

Estimated GPU time on a T4: features ~10 min; each frozen run 30–70 min; each fine-tune run 30–60 min;
total ≈ 20–25 GPU-h. Queue runs so the weekly quota is never exceeded; ask me before starting a batch.

---

## 10. README structure (Phase 9)

1. Title, one-line result, demo GIF, links (demo, report).
2. Results table (headline rows, mean ± CI), reference: Xu et al. 2015 Flickr8k soft attention BLEU-4 19.5.
3. Method: data, Model A, Model B (with equations), training, decoding.
4. Ablations table + 2–3 sentences of findings.
5. Error analysis table + examples with heatmaps.
6. What didn't work.
7. Limitations (small dataset, BLEU/CIDEr limits, pretrained encoder, flip augmentation and left/right).
8. Written by me vs library.
9. Reproduce: exact commands.
10. References.

---

## 11. Working style

- Explain each new file in 3–5 sentences before writing it; I want to understand every line.
- Prefer clear code over clever code; type hints and docstrings on public functions.
- After each phase: summary of what was built, test results, commit hash, and what's next.
- If something in this spec is wrong or impossible (dataset missing, library error), stop and tell me
  with options instead of improvising.

---

## Appendix A. Decisions taken (2026-12-14)

The user asked Claude Code to decide these on scientific grounds. Defaults live in `src/train.py` (`DEFAULTS`).

| # | Topic | Decision | Why |
|---|---|---|---|
| 1 | Attention regulariser (§4.3) | `λ · mean_i (1 − Σ_t α_ti)²`, λ = 1 (`att_reg_reduce: "mean"`) | The spec's sum over 196 cells with λ = 1 is ~173 vs CE ~2 and drove attention to near-uniform in a test (normalised entropy 0.99; mean: 0.76). Mean = sum with λ/196, as in common SAT implementations. `sat-nolambda` stays as the ablation. |
| 2 | Image size | 256 × 256 (as spec) | Features are cached and verified at 256; A and B share the encoder, so the comparison is fair. Limitation for the README: ResNet-101 gives an 8 × 8 grid at 256, pooled to 14 × 14, so heatmaps are coarse. 448 would roughly triple fine-tune cost. |
| 3 | Fine-tune runs (`*-ft`) | Continue from the matching frozen run's `best.pt` (`init_from`), 5 epochs, layer4 lr 1e-4, decoder lr 4e-4 | Standard two-stage fine-tuning; the ft row measures "frozen + 5 epochs of layer4". The node queue starts it after its frozen run finishes with exit 0. |
| 4 | LR schedule (§5, A/baseline) | ×0.8 after 3 epochs without val BLEU-4 improvement (`lr_patience: 3`); early stop after 8 (`patience: 8`) | With 8 and 8 the decay could never act before the stop. |
| 5 | Horizontal flip (§3) | Off for all runs (`hflip: false`) | Cached-feature (frozen) runs cannot be flipped, so flipping only ft runs would confound "frozen vs ft"; flips also contradict "left/right" in captions (already a listed limitation). |
| 6 | Hardware | E2E NVIDIA L4 24 GB (not L40S): bf16, max 2 runs at once (`configs/env.local.json`) | What the node provides. |
