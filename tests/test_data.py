import csv
import json
from pathlib import Path

import pytest
import torch

from src.data import (END, MAX_LEN, PAD, SPECIALS, START, UNK, CaptionDataset, Vocab, build_vocab,
                      clean_caption, collate, load_flickr8k, references)

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data"
SMALL = ROOT / "data" / "flickr8k_small"


def write_dataset(root: Path, captions: dict[str, list[str]], split_of: dict[str, str]) -> Path:
    """Tiny dataset on disk in the real layout."""
    (root / "flickr8k").mkdir(parents=True)
    (root / "karpathy").mkdir()
    with open(root / "flickr8k" / "captions.txt", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "caption"])
        for name, caps in captions.items():
            for c in caps:
                w.writerow([name, c])
    images = [{"filename": n, "split": s} for n, s in split_of.items()]
    (root / "karpathy" / "dataset_flickr8k.json").write_text(json.dumps({"images": images}))
    return root


# --- cleaning -------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, tokens", [
    ("A black dog is running .", ["a", "black", "dog", "is", "running"]),
    ("Dog, with ball;  near   the shore!", ["dog", "with", "ball", "near", "the", "shore"]),
    ("  The dog's ball  ", ["the", "dogs", "ball"]),
    ("Two-year-old girl", ["twoyearold", "girl"]),
    ("", []),
])
def test_clean_caption(raw, tokens):
    assert clean_caption(raw) == tokens


# --- vocabulary -----------------------------------------------------------------------------------

def test_special_token_ids():
    assert SPECIALS == ["<pad>", "<start>", "<end>", "<unk>"]
    assert (PAD, START, END, UNK) == (0, 1, 2, 3)


def test_vocab_min_count_and_order():
    caps = [["a", "dog"]] * 5 + [["a", "cat"]] * 4 + [["rare"]]
    v = Vocab.build(caps, min_count=5)
    assert v.itos == SPECIALS + ["a", "dog"]          # "a" (9) before "dog" (5); "cat" (4) and "rare" dropped
    v4 = Vocab.build(caps, min_count=4)
    assert v4.itos == SPECIALS + ["a", "dog", "cat"]


def test_encode_decode_unk_and_truncation():
    v = Vocab(SPECIALS + ["a", "dog"])
    ids, cut = v.encode(["a", "dog", "zebra"])
    assert ids == [START, 4, 5, UNK, END] and not cut
    assert v.decode(ids) == ["a", "dog", "<unk>"]
    assert v.decode([START, 4, END, 5, 5]) == ["a"]            # stops at <end>
    ids, cut = v.encode(["a"] * (MAX_LEN + 7))
    assert cut and len(ids) == MAX_LEN + 2 and ids[0] == START and ids[-1] == END


def test_vocab_save_load(tmp_path):
    v = Vocab(SPECIALS + ["a", "dog"])
    v.save(tmp_path / "vocab.json")
    assert Vocab.load(tmp_path / "vocab.json").itos == v.itos


def test_vocab_built_from_train_only(tmp_path):
    caps = {f"tr{i}.jpg": ["a dog runs"] * 5 for i in range(2)}
    caps["va.jpg"] = ["a zebra zebra"] * 5                     # "zebra" x10, only in val
    split_of = {"tr0.jpg": "train", "tr1.jpg": "train", "va.jpg": "val"}
    splits = load_flickr8k(write_dataset(tmp_path, caps, split_of))
    vocab = build_vocab(splits, min_count=5)
    assert "dog" in vocab.stoi and "zebra" not in vocab.stoi


# --- loading and splits ---------------------------------------------------------------------------

def test_load_groups_by_image_and_keeps_quoted_commas(tmp_path):
    caps = {"x.jpg": ["A dog , a ball", "b", "c", "d", "e"], "y.jpg": list("abcde"), "extra.jpg": list("abcde")}
    split_of = {"x.jpg": "train", "y.jpg": "test"}                    # extra.jpg is not in the split
    splits = load_flickr8k(write_dataset(tmp_path, caps, split_of))
    assert set(splits["train"]) == {"x.jpg"} and set(splits["test"]) == {"y.jpg"} and splits["val"] == {}
    assert splits["train"]["x.jpg"][0] == "A dog , a ball"
    assert references(splits, "train")["x.jpg"][0] == "a dog a ball"


def test_load_rejects_wrong_caption_count(tmp_path):
    root = write_dataset(tmp_path, {"x.jpg": list("abcd")}, {"x.jpg": "train"})
    with pytest.raises(ValueError, match="5 captions"):
        load_flickr8k(root)


def assert_disjoint(splits):
    seen = {}
    for s, images in splits.items():
        for name in images:
            assert name not in seen, f"{name} in {seen.get(name)} and {s}"
            seen[name] = s


@pytest.mark.skipif(not (FULL / "karpathy" / "dataset_flickr8k.json").exists() or
                    not (FULL / "flickr8k" / "captions.txt").exists(), reason="full captions/split not downloaded")
def test_full_karpathy_split_counts_and_disjoint():
    splits = load_flickr8k(FULL)
    assert {s: len(v) for s, v in splits.items()} == {"train": 6000, "val": 1000, "test": 1000}
    assert_disjoint(splits)


# --- dataset and collate --------------------------------------------------------------------------

def test_collate_pads_and_lengths():
    batch = [(torch.zeros(3, 4, 4), torch.tensor([START, 7, END]), "a.jpg"),
             (torch.ones(3, 4, 4), torch.tensor([START, 7, 8, 9, END]), "b.jpg")]
    images, caps, lengths, names = collate(batch)
    assert images.shape == (2, 3, 4, 4)
    assert caps.tolist() == [[START, 7, END, PAD, PAD], [START, 7, 8, 9, END]]
    assert lengths.tolist() == [3, 5] and names == ["a.jpg", "b.jpg"]


@pytest.mark.skipif(not (SMALL / "flickr8k" / "Images").exists() or
                    len(list((SMALL / "flickr8k" / "Images").glob("[!.]*.jpg"))) < 200,
                    reason="data/flickr8k_small not downloaded (scripts/make_small_subset.py)")
def test_small_subset_dataset():
    splits = load_flickr8k(SMALL)
    assert {s: len(v) for s, v in splits.items()} == {"train": 140, "val": 30, "test": 30}
    assert_disjoint(splits)
    vocab = build_vocab(splits)
    train = CaptionDataset(SMALL, "train", vocab, splits)
    assert len(train) == 140 * 5
    image, caption, name = train[0]
    assert image.shape == (3, 256, 256) and image.dtype == torch.float32
    assert -3 < image.mean() < 3                                   # normalised, not 0..255
    assert caption[0] == START and caption[-1] == END and name.endswith(".jpg")
    flips = [type(t).__name__ for t in train.transform.transforms]
    assert "RandomHorizontalFlip" in flips
    val = CaptionDataset(SMALL, "val", vocab, splits)
    assert "RandomHorizontalFlip" not in [type(t).__name__ for t in val.transform.transforms]
    images, caps, lengths, _ = collate([train[i] for i in range(4)])
    assert images.shape == (4, 3, 256, 256) and caps.shape[0] == 4 and int(lengths.max()) == caps.shape[1]
