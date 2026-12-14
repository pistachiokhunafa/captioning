"""Cache frozen ResNet-101 14x14 features for every Karpathy-split image (Phase 2, runs on the node).

    python -m src.features --data /root/data --out /root/data/features [--image_size 256] [--batch_size 64] [--check 5]

Output (<out>/):
    features.npy   float16, shape (N, 196, 2048); row i = image index["filename"]
    index.json     {filename: row}
    meta.json      model, weights, shape, commit, seconds
Images use the eval transform (image_size x image_size, no flip). At the end, --check random images are re-encoded and
compared with the cache.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data import SPLITS, image_transform, load_flickr8k
from src.models.encoder import Encoder
from src.train import git_commit


class ImageList(Dataset):
    """(image tensor, row) for a list of filenames, eval transform."""

    def __init__(self, images_dir: Path, names: list[str], size: int = 256):
        self.images_dir, self.names = Path(images_dir), names
        self.transform = image_transform(train=False, size=size)

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        from PIL import Image
        with Image.open(self.images_dir / self.names[i]) as img:
            return self.transform(img.convert("RGB")), i


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def encode(encoder: Encoder, images: torch.Tensor, device: torch.device) -> np.ndarray:
    """Encode a batch to float16; refuse values float16 can't hold (they would become inf)."""
    x = encoder(images.to(device)).float().cpu()
    if not torch.isfinite(x).all() or x.abs().max() > np.finfo(np.float16).max:
        raise RuntimeError(f"features not finite in float16 (max |x| = {x.abs().max():.3g}); "
                           "wrong weights or input normalisation?")
    return x.numpy().astype(np.float16)


def make_encoder(pretrained: bool) -> torch.nn.Module:
    """The frozen ResNet-101 encoder (a separate function so tests can swap in a small stand-in)."""
    return Encoder(pretrained=pretrained)


def cache_features(data: Path, out: Path, batch_size: int = 64, workers: int = 8,
                   pretrained: bool = True, check: int = 5, seed: int = 0, image_size: int = 256) -> dict:
    """Encode all split images into <out>/features.npy; returns the meta dict."""
    start = time.time()
    splits = load_flickr8k(data)
    names = sorted(n for s in SPLITS for n in splits[s])
    images_dir = Path(data) / "flickr8k" / "Images"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    device = pick_device()
    encoder = make_encoder(pretrained).to(device).eval()
    feats = np.lib.format.open_memmap(out / "features.npy.part", mode="w+", dtype=np.float16,
                                      shape=(len(names), 196, encoder.out_dim))
    loader = DataLoader(ImageList(images_dir, names, image_size), batch_size=batch_size, num_workers=workers,
                        pin_memory=device.type == "cuda")
    done = 0
    for images, rows in loader:
        feats[rows.numpy()] = encode(encoder, images, device)
        done += len(rows)
        if done % (batch_size * 20) < batch_size or done == len(names):
            print(f"{done}/{len(names)} images, {time.time() - start:.0f}s", flush=True)
    feats.flush()
    del feats
    (out / "features.npy.part").rename(out / "features.npy")   # only complete files get the final name

    index = {n: i for i, n in enumerate(names)}
    (out / "index.json").write_text(json.dumps(index))

    # Re-encode a few random images and compare with the cache.
    cached = np.load(out / "features.npy", mmap_mode="r")
    sample = random.Random(seed).sample(names, min(check, len(names)))
    ds = ImageList(images_dir, sample, image_size)
    # Tolerance is relative: float16 steps are 0.0625 at values ~64-90, and CUDA batch-of-64 vs single-image
    # kernels (TF32) differ by a rounding step or two. A wrong row or wrong weights differ by ~100%.
    worst, worst_rel = 0.0, 0.0
    for j, name in enumerate(sample):
        fresh = encode(encoder, ds[j][0].unsqueeze(0), device)[0].astype(np.float32)
        row = cached[index[name]].astype(np.float32)
        assert row.shape == (196, encoder.out_dim), row.shape
        diff = float(np.abs(fresh - row).max())
        worst = max(worst, diff)
        worst_rel = max(worst_rel, diff / max(float(np.abs(fresh).max()), 1e-6))
    if worst_rel > 1e-2:
        raise RuntimeError(f"cached features differ from a fresh encode by {worst:.4f} ({worst_rel:.2%} of the max value)")
    print(f"checked {len(sample)} random images: shape (196, {encoder.out_dim}), "
          f"max abs diff {worst:.2e} ({worst_rel:.3%} of the max value)")

    meta = {"model": "resnet101", "weights": "IMAGENET1K_V2" if pretrained else "random",
            "grid": 14, "dtype": "float16", "shape": [len(names), 196, encoder.out_dim],
            "image_size": image_size, "transform": f"resize {image_size}x{image_size}, ImageNet norm, no flip", "device": str(device),
            "commit": git_commit(), "seconds": round(time.time() - start, 1), "checked": len(sample),
            "check_max_abs_diff": round(worst, 4), "check_max_rel_diff": round(worst_rel, 5)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check", type=int, default=5)
    parser.add_argument("--image_size", type=int, default=256, help="256 (spec) gives an 8x8 ResNet grid pooled to 14x14; 448 gives a native 14x14")
    parser.add_argument("--random_weights", action="store_true", help="tests only: skip the weight download")
    args = parser.parse_args()
    meta = cache_features(args.data, args.out, args.batch_size, args.workers,
                          pretrained=not args.random_weights, check=args.check,
                          image_size=args.image_size)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
