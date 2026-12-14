# CLAUDE.md

Follow PROJECT_SPEC.md for all project work.
Compute: follow PLAN_E2E.md (E2E over SSH); Kaggle is backup only.
Implement every CORE technique in TECHNIQUES.md as a config flag with a test or measured result; EXTRA tiers
(EXTRA-1/2/3, approved 2026-12-14) are built in their phases, but ask the user before running any EXTRA run.
Keep docs/techniques_status.md up to date. Don't change finished code unnecessarily.
Before every E2E session: show the run list, estimated GPU hours and ₹ (L4 ≈ ₹49/h), and stop if the total
would exceed the user's remaining credit.

## Project
Image captioning portfolio project. Both models are written from scratch in PyTorch and trained on
**Flickr8k with the Karpathy split**:
- **Model A, Show, Attend and Tell:** ResNet encoder + LSTM decoder with soft attention.
- **Model B:** Transformer decoder.

## Environment
- The Python environment is `~/venvs/captioning`. It lives on the Mac, not on the SSD.
- Always activate it before running Python: `source ~/venvs/captioning/bin/activate`.
- Training runs on an **E2E Networks L40S node over SSH** (key `~/.ssh/e2e_ed25519`, scripts `scripts/remote_*.sh`).
  Use the Mac only for tests and tiny debug runs. Kaggle T4 (`scripts/*_kaggle.sh`) is backup only.
- Never create or delete E2E nodes. Tell the user when a session is ready ("please create an L40S node and paste
  its IP"), print estimated GPU time and credit (~₹110/hr) first, and at the end of every session fetch and push
  everything, then say "Safe to delete the node now."

## Git rules
- Never commit `data/`, `checkpoints/`, model weights (`*.pt`, `*.pth`, `*.onnx`) or any token or
  credential (`kaggle.json`, `.env`, API keys).
- Run `pytest` before every commit. Don't commit if it fails.

## Runs
- Every run gets an id in the form `YYYY-MM-DD_<model>-<variant>_s<seed>`, e.g. `2026-12-15_sat-frozen_s0`.
- Each run has a folder `results/runs/<id>/` that contains:
  - `config.json`
  - `metrics.json`
  - `train_log.csv`
  - sample captions
- After every finished run:
  `scripts/remote_fetch.sh <id>` does all of this: copy outputs to the SSD (`results/runs/<id>/`, weights to
  `checkpoints/<id>/`), update `results/summary.csv`, run `pytest`, commit `run <id>: CIDEr x, BLEU-4 y`
  (CIDEr is the main metric), push.

## Safety
- Never delete, move, rename or format anything on the T7 drive (`/Volumes/T7 Shield`, i.e. `~/T7`)
  outside `~/T7/captioning`.
- Never delete `checkpoints/` or `results/`.
