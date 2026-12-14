# CLAUDE.md

Follow PROJECT_SPEC.md for all project work.

## Project
Image captioning portfolio project. Both models are written from scratch in PyTorch and trained on
**Flickr8k with the Karpathy split**:
- **Model A, Show, Attend and Tell:** ResNet encoder + LSTM decoder with soft attention.
- **Model B:** Transformer decoder.

## Environment
- The Python environment is `~/venvs/captioning`. It lives on the Mac, not on the SSD.
- Always activate it before running Python: `source ~/venvs/captioning/bin/activate`.
- Training runs on **Kaggle T4 GPUs** through the Kaggle CLI. Use the Mac only for tests and tiny debug runs.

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
  1. Copy the outputs from Kaggle to the SSD (`results/runs/<id>/`).
  2. Update `results/summary.csv`.
  3. Run `pytest`, then commit with the main metric in the message (format: `run <id>: CIDEr x, BLEU-4 y`; CIDEr is the main metric).
  4. Push.

## Safety
- Never delete, move, rename or format anything on the T7 drive (`/Volumes/T7 Shield`, i.e. `~/T7`)
  outside `~/T7/captioning`.
- Never delete `checkpoints/` or `results/`.
