# Image Captioning with Visual Attention -> Transformer Captioner

Image captioning project: starting from a CNN encoder + LSTM decoder with visual attention
("Show, Attend and Tell"), then moving to a Transformer-based captioner.

## Layout

```
src/              model, data and training code
tests/            unit tests
scripts/          entry points (train, evaluate, caption an image)
kaggle/           notebooks / scripts for running on Kaggle
configs/          experiment configs
results/runs/     run logs and metrics
results/figures/  plots and attention visualizations
data/             datasets (git-ignored)
checkpoints/      model weights (git-ignored)
```

## Notes

- `data/`, `checkpoints/`, weight files (`*.pt`, `*.pth`, `*.onnx`), `kaggle.json` and `.env`
  are git-ignored. Never commit API keys or large files.
- The project lives on an external drive (`~/T7/captioning` -> `/Volumes/T7 Shield/captioning`).
