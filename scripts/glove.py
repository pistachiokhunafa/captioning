"""Build the GloVe-300 embedding matrix for our vocabulary (TECHNIQUES #31). Runs on the node in setup.

    python scripts/glove.py --data /root/data      -> <data>/glove/glove300_vocab.npy + glove_meta.json

Downloads glove.6B.zip once (822 MB; Stanford, else the Hugging Face mirror) into <data>/glove/, reads only
glove.6B.300d.txt from it. Row i = vector of vocab word i; words not in GloVe get N(0, 0.1); <pad> = 0.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import PAD, build_vocab, load_flickr8k  # noqa: E402

URLS = ["https://nlp.stanford.edu/data/glove.6B.zip",
        "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip"]
MEMBER = "glove.6B.300d.txt"


def download(target: Path) -> None:
    for url in URLS:
        try:
            print(f"downloading {url}", flush=True)
            urllib.request.urlretrieve(url, target.with_suffix(".part"))
            target.with_suffix(".part").rename(target)
            return
        except Exception as e:
            print(f"  failed: {e}", flush=True)
    raise RuntimeError("could not download GloVe from any mirror")


def build_matrix(vocab_itos: list[str], vectors: dict[str, np.ndarray], dim: int = 300, seed: int = 0):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.1, size=(len(vocab_itos), dim)).astype(np.float32)
    found = 0
    for i, w in enumerate(vocab_itos):
        if w in vectors:
            matrix[i] = vectors[w]
            found += 1
    matrix[PAD] = 0.0
    return matrix, found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    out = args.data / "glove"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "glove300_vocab.npy").exists():
        print("already built")
        return
    vocab = build_vocab(load_flickr8k(args.data))
    wanted = set(vocab.itos)
    zpath = out / "glove.6B.zip"
    if not zpath.exists():
        download(zpath)
    vectors = {}
    with zipfile.ZipFile(zpath) as z, z.open(MEMBER) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8"):
            word, rest = line.split(" ", 1)
            if word in wanted:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    matrix, found = build_matrix(vocab.itos, vectors)
    np.save(out / "glove300_vocab.npy", matrix)
    meta = {"source": MEMBER, "vocab_size": len(vocab), "found_in_glove": found,
            "coverage": round(found / len(vocab), 4), "dim": 300}
    (out / "glove_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
