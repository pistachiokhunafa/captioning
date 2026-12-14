"""Attention heatmaps: one panel per generated word, its attention map upsampled over the image."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch


def save_attention_figure(image_path: Path, words: list[str], alphas: torch.Tensor, out_png: Path,
                          size: int = 256, max_words: int = 15) -> None:
    """alphas: (len(words), N) with N = grid*grid (196 -> 14x14). Writes a PNG grid of overlays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    words = words[:max_words]
    alphas = alphas[: len(words)].float()
    grid = int(math.isqrt(alphas.shape[1]))
    with Image.open(image_path) as img:
        image = np.asarray(img.convert("RGB").resize((size, size)))

    panels = len(words) + 1
    cols = min(panels, 6)
    rows = math.ceil(panels / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.2 * cols, 2.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    axes[0].imshow(image)
    axes[0].set_title(" ".join(words)[:40], fontsize=7)
    vmax = float(alphas.max())   # one colour scale for all words: near-uniform attention must look flat
    for k, (word, alpha) in enumerate(zip(words, alphas), start=1):
        heat = torch.nn.functional.interpolate(alpha.view(1, 1, grid, grid), size=(size, size),
                                               mode="bilinear", align_corners=False)[0, 0].numpy()
        axes[k].imshow(image)
        axes[k].imshow(heat, cmap="jet", alpha=0.5, vmin=0.0, vmax=vmax)
        axes[k].set_title(word, fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=90)
    plt.close(fig)
