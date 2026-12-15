"""Unpack the features tar kept on the T7 by remote_end_session.sh (macOS tar has no zstd).

    python scripts/unpack_features.py data/features_resnet101_14x14.tar.zst data/     # -> data/features/

Needs the `zstandard` package (laptop only; not used on the node).
"""
from __future__ import annotations

import sys
import tarfile
from pathlib import Path

import zstandard


def main(archive: str, dest: str) -> None:
    dest_path = Path(dest)
    with open(archive, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as reader, \
            tarfile.open(fileobj=reader, mode="r|") as tar:
        tar.extractall(dest_path, filter="data")
    print(f"unpacked {archive} into {dest_path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
