import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import slim_checkpoints as sc  # noqa: E402


def test_half_keeps_integer_buffers_and_halves_floats():
    s = sc.half({"w": torch.ones(2, 2), "n": torch.tensor(3, dtype=torch.long)})
    assert s["w"].dtype == torch.float16 and s["n"].dtype == torch.long
    assert sc.half(None) is None
