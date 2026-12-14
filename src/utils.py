"""Seeding, device, mixed precision, checkpoints, CSV logging, timing."""
from __future__ import annotations

import contextlib
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """torch / numpy / random seeds; cudnn.deterministic=False for speed (spec §5)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device, precision: str = "bf16"):
    """bf16 autocast on CUDA (L40S, no GradScaler needed); plain fp32 elsewhere."""
    if device.type == "cuda" and precision == "bf16" and torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def save_checkpoint(path: Path, **state) -> None:
    """Write to <path>.tmp then rename, so an interrupted save never leaves a broken file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=False)


class CsvLog:
    """Append rows (dicts with fixed columns) to a CSV, writing the header once."""

    def __init__(self, path: Path, columns: list[str]):
        self.path, self.columns = Path(path), columns
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(columns)

    def write(self, row: dict) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([row.get(c, "") for c in self.columns])


class Timer:
    def __init__(self):
        self.start = time.time()

    def seconds(self) -> float:
        return round(time.time() - self.start, 1)
