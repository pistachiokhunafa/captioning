"""Flickr8k data: caption cleaning, vocabulary, Karpathy split, Dataset and collate (PROJECT_SPEC.md §3).

Data folder layout (same locally, in data/flickr8k_small/, and on the node in /root/data):
    <data>/flickr8k/Images/*.jpg
    <data>/flickr8k/captions.txt              image,caption (Kaggle adityajn105/flickr8k)
    <data>/karpathy/dataset_flickr8k.json     Karpathy split (6000 / 1000 / 1000 images)

    python -m src.data --data data/flickr8k_small     prints split counts and vocabulary size
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

PAD, START, END, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<start>", "<end>", "<unk>"]
MAX_LEN = 30            # words, not counting <start>/<end>
MIN_COUNT = 5
SPLITS = ("train", "val", "test")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_PUNCT = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def clean_caption(text: str) -> list[str]:
    """Lowercase, strip punctuation, collapse spaces, split on whitespace."""
    text = _PUNCT.sub("", text.lower())
    return _SPACES.sub(" ", text).strip().split()


def load_flickr8k(data: Path) -> dict[str, dict[str, list[str]]]:
    """{split: {filename: [5 raw captions]}} for the images in the Karpathy split.

    Captions are grouped by image before splitting, so all 5 captions of an image are in one split.
    """
    data = Path(data)
    split_of = {im["filename"]: im["split"]
                for im in json.loads((data / "karpathy" / "dataset_flickr8k.json").read_text())["images"]}
    by_image: dict[str, list[str]] = {}
    with open(data / "flickr8k" / "captions.txt", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["image"] in split_of:
                by_image.setdefault(row["image"], []).append(row["caption"])

    missing = set(split_of) - set(by_image)
    if missing:
        raise ValueError(f"{len(missing)} split images have no captions, e.g. {sorted(missing)[:3]}")
    wrong = {name: len(caps) for name, caps in by_image.items() if len(caps) != 5}
    if wrong:
        raise ValueError(f"{len(wrong)} images do not have 5 captions, e.g. {list(wrong.items())[:3]}")

    out: dict[str, dict[str, list[str]]] = {s: {} for s in SPLITS}
    for name, caps in by_image.items():
        out[split_of[name]][name] = caps
    return out


class Vocab:
    """Word <-> id mapping. Ids 0-3 are <pad>, <start>, <end>, <unk>."""

    def __init__(self, itos: list[str]):
        if itos[:4] != SPECIALS:
            raise ValueError("the first four tokens must be " + ", ".join(SPECIALS))
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, captions: list[list[str]], min_count: int = MIN_COUNT) -> "Vocab":
        """Words seen at least min_count times, most frequent first (ties alphabetical)."""
        counts = Counter(w for tokens in captions for w in tokens)
        words = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
        return cls(SPECIALS + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int = MAX_LEN) -> tuple[list[int], bool]:
        """[<start>, ids..., <end>] with at most max_len words; also returns whether it was truncated."""
        ids = [self.stoi.get(w, UNK) for w in tokens]
        return [START] + ids[:max_len] + [END], len(ids) > max_len

    def decode(self, ids: list[int]) -> list[str]:
        """Words up to the first <end>, without <pad>/<start>."""
        words = []
        for i in ids:
            if i == END:
                break
            if i not in (PAD, START):
                words.append(self.itos[i])
        return words

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.itos))

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(Path(path).read_text()))


def build_vocab(splits: dict[str, dict[str, list[str]]], min_count: int = MIN_COUNT) -> Vocab:
    """Vocabulary from TRAIN captions only."""
    return Vocab.build([clean_caption(c) for caps in splits["train"].values() for c in caps], min_count)


def references(splits: dict[str, dict[str, list[str]]], split: str) -> dict[str, list[str]]:
    """{filename: [5 cleaned reference captions as strings]} for evaluation."""
    return {name: [" ".join(clean_caption(c)) for c in caps] for name, caps in splits[split].items()}


def image_transform(train: bool, size: int = 256, hflip: bool = True, augment: bool = False):
    """Resize to size x size, ImageNet normalisation; for training: horizontal flip if hflip, and with
    augment=True a mild random resized crop (scale 0.8-1), flip and colour jitter (TECHNIQUES #27)."""
    from torchvision import transforms as T
    if train and augment:
        steps = [T.RandomResizedCrop((size, size), scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                 T.ColorJitter(0.2, 0.2, 0.2)]
    else:
        steps = [T.Resize((size, size))]
        if train and hflip:
            steps.append(T.RandomHorizontalFlip())
    steps += [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return T.Compose(steps)


class CaptionDataset(Dataset):
    """One item per (image, caption) pair: (image tensor (3,H,W), caption ids (L,), filename)."""

    def __init__(self, data: Path, split: str, vocab: Vocab,
                 splits: dict[str, dict[str, list[str]]] | None = None, image_size: int = 256,
                 hflip: bool = True, augment: bool = False):
        self.images_dir = Path(data) / "flickr8k" / "Images"
        splits = splits if splits is not None else load_flickr8k(data)
        self.transform = image_transform(train=(split == "train"), size=image_size, hflip=hflip, augment=augment)
        self.items: list[tuple[str, list[int]]] = []
        self.truncated = 0
        for name in sorted(splits[split]):
            for caption in splits[split][name]:
                ids, cut = vocab.encode(clean_caption(caption))
                self.items.append((name, ids))
                self.truncated += cut

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from PIL import Image
        name, ids = self.items[i]
        with Image.open(self.images_dir / name) as img:
            image = self.transform(img.convert("RGB"))
        return image, torch.tensor(ids, dtype=torch.long), name


class FeatureStore:
    """Cached encoder features from src.features: <data>/features/{features.npy, index.json}.

    in_memory=True reads the whole array into RAM (fast training); False memory-maps it.
    get(name) -> float16 tensor (196, 2048).
    """

    def __init__(self, features_dir: Path, in_memory: bool = True):
        import numpy as np
        features_dir = Path(features_dir)
        self.index = json.loads((features_dir / "index.json").read_text())
        self.array = np.load(features_dir / "features.npy", mmap_mode=None if in_memory else "r")

    def get(self, name: str) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(self.array[self.index[name]]))


class FeatureCaptionDataset(Dataset):
    """Like CaptionDataset but returns cached features instead of images: (feats (196,2048) fp16, ids, name)."""

    def __init__(self, store: FeatureStore, splits: dict[str, dict[str, list[str]]], split: str, vocab: Vocab):
        self.store = store
        self.items: list[tuple[str, list[int]]] = []
        self.truncated = 0
        for name in sorted(splits[split]):
            for caption in splits[split][name]:
                ids, cut = vocab.encode(clean_caption(caption))
                self.items.append((name, ids))
                self.truncated += cut

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        name, ids = self.items[i]
        return self.store.get(name), torch.tensor(ids, dtype=torch.long), name


def collate(batch):
    """Stack images, pad captions with <pad> to the longest in the batch.

    Returns images (B,3,H,W), captions (B,T) long, lengths (B,) incl. <start>/<end>, filenames.
    """
    images, captions, names = zip(*batch)
    lengths = torch.tensor([len(c) for c in captions], dtype=torch.long)
    padded = torch.full((len(captions), int(lengths.max())), PAD, dtype=torch.long)
    for i, c in enumerate(captions):
        padded[i, : len(c)] = c
    return torch.stack(images), padded, lengths, list(names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print Flickr8k split counts and vocabulary size.")
    parser.add_argument("--data", type=Path, default=Path("data/flickr8k_small"))
    parser.add_argument("--min_count", type=int, default=MIN_COUNT)
    parser.add_argument("--save_vocab", type=Path, default=None)
    args = parser.parse_args()

    splits = load_flickr8k(args.data)
    vocab = build_vocab(splits, args.min_count)
    for s in SPLITS:
        caps = [clean_caption(c) for cs in splits[s].values() for c in cs]
        too_long = sum(len(t) > MAX_LEN for t in caps)
        mean = sum(map(len, caps)) / max(len(caps), 1)
        print(f"{s:5s}: {len(splits[s]):5d} images, {len(caps):6d} captions, "
              f"mean {mean:.1f} words, {too_long} longer than {MAX_LEN} (truncated)")
    train_words = Counter(w for cs in splits["train"].values() for c in cs for w in clean_caption(c))
    unk = sum(c for w, c in train_words.items() if w not in vocab.stoi)
    print(f"vocab: {len(vocab)} tokens (min count {args.min_count}, train only); "
          f"{unk / sum(train_words.values()):.1%} of train words map to <unk>")
    if args.save_vocab:
        vocab.save(args.save_vocab)
        print(f"saved {args.save_vocab}")


if __name__ == "__main__":
    main()
