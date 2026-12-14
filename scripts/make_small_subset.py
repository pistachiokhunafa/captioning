"""Build data/flickr8k_small/: a fixed 200-image subset (140 train / 30 val / 30 test) for Mac tests.

    python scripts/make_small_subset.py [--data data] [--out data/flickr8k_small] [--seed 0]

Needs data/flickr8k/captions.txt and data/karpathy/dataset_flickr8k.json (already downloaded) and the
Kaggle CLI for the images. Same layout as the full data folder, so code takes the same --data argument:
    <out>/flickr8k/Images/*.jpg, <out>/flickr8k/captions.txt, <out>/karpathy/dataset_flickr8k.json
Re-running skips images that are already there.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import subprocess
import zipfile
from pathlib import Path

COUNTS = {"train": 140, "val": 30, "test": 30}
KAGGLE = Path.home() / "venvs" / "captioning" / "bin" / "kaggle"
DATASET = "adityajn105/flickr8k"


def pick(images: list[dict], seed: int) -> list[dict]:
    """Deterministic per-split sample of the Karpathy entries."""
    rng = random.Random(seed)
    chosen = []
    for split, n in COUNTS.items():
        pool = sorted((im for im in images if im["split"] == split), key=lambda im: im["filename"])
        chosen += rng.sample(pool, n)
    return chosen


def download(filename: str, images_dir: Path, full_images: Path | None = None) -> None:
    """Copy one image from the full local copy if there is one, else download it with the Kaggle CLI
    (the CLI keeps the Images/ prefix and may zip the file)."""
    target = images_dir / filename
    if target.exists():
        return
    if full_images is not None and (full_images / filename).exists():
        shutil.copy2(full_images / filename, target)
        return
    parent = images_dir.parent  # the CLI writes Images/<filename> under the -p folder
    subprocess.run([str(KAGGLE), "datasets", "download", DATASET, "-f", f"Images/{filename}",
                    "-p", str(parent), "-q"], check=True)
    for zipped in (parent / f"{filename}.zip", images_dir / f"{filename}.zip"):
        if zipped.exists():
            with zipfile.ZipFile(zipped) as z:
                z.extractall(images_dir)
            zipped.unlink()
    if not target.exists():
        raise FileNotFoundError(f"download did not produce {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/flickr8k_small"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    karpathy = json.loads((args.data / "karpathy" / "dataset_flickr8k.json").read_text())
    chosen = pick(karpathy["images"], args.seed)
    names = {im["filename"] for im in chosen}

    images_dir = args.out / "flickr8k" / "Images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "karpathy").mkdir(parents=True, exist_ok=True)

    with open(args.data / "flickr8k" / "captions.txt", newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["image"] in names]
    with open(args.out / "flickr8k" / "captions.txt", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "caption"])
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "karpathy" / "dataset_flickr8k.json").write_text(
        json.dumps({"images": chosen, "dataset": "flickr8k_small"}))

    full_images = args.data / "flickr8k" / "Images"
    for i, name in enumerate(sorted(names), 1):
        download(name, images_dir, full_images if full_images.is_dir() else None)
        if i % 20 == 0:
            print(f"{i}/{len(names)} images", flush=True)
    print(f"done: {len(names)} images, {len(rows)} captions in {args.out}")


if __name__ == "__main__":
    main()
