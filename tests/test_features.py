import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src import features
from src.features import cache_features

SMALL = Path(__file__).resolve().parent.parent / "data" / "flickr8k_small"


def tiny_dataset(tmp_path: Path, n: int = 10) -> Path:
    """First n images of the small subset, same layout (images symlinked)."""
    src = json.loads((SMALL / "karpathy" / "dataset_flickr8k.json").read_text())["images"]
    chosen = sorted(src, key=lambda im: im["filename"])[:n]
    names = {im["filename"] for im in chosen}
    root = tmp_path / "data"
    (root / "flickr8k" / "Images").mkdir(parents=True)
    (root / "karpathy").mkdir()
    for name in names:
        (root / "flickr8k" / "Images" / name).symlink_to(SMALL / "flickr8k" / "Images" / name)
    lines = (SMALL / "flickr8k" / "captions.txt").read_text(encoding="utf-8").splitlines()
    keep = [lines[0]] + [l for l in lines[1:] if l.split(",", 1)[0] in names]
    (root / "flickr8k" / "captions.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    (root / "karpathy" / "dataset_flickr8k.json").write_text(json.dumps({"images": chosen}))
    return root


class SmallEncoder(torch.nn.Module):
    """Stand-in with realistic magnitudes: pool to 14x14, fixed projection 3 -> 2048."""
    out_dim = 2048

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = torch.nn.Linear(3, 2048)

    def forward(self, images):
        x = torch.nn.functional.adaptive_avg_pool2d(images.cpu(), (14, 14)).flatten(2).transpose(1, 2)
        return self.proj(x.to(images.device)).relu()


needs_small = pytest.mark.skipif(not (SMALL / "flickr8k" / "Images").exists(),
                                 reason="data/flickr8k_small not downloaded")


@needs_small
def test_cache_features_small(tmp_path, monkeypatch):
    monkeypatch.setattr(features, "make_encoder", lambda pretrained, name="resnet101": SmallEncoder())
    data = tiny_dataset(tmp_path)
    out = tmp_path / "features"
    meta = cache_features(data, out, batch_size=4, workers=0, pretrained=False, check=3)

    feats = np.load(out / "features.npy", mmap_mode="r")
    index = json.loads((out / "index.json").read_text())
    assert feats.shape == (10, 196, 2048) and feats.dtype == np.float16
    assert sorted(index.values()) == list(range(10)) and len(index) == 10
    assert not (out / "features.npy.part").exists()
    assert json.loads((out / "meta.json").read_text())["shape"] == [10, 196, 2048]
    assert meta["checked"] == 3
    assert np.isfinite(feats.astype(np.float32)).all() and float(np.abs(feats).max()) > 0


@needs_small
def test_overflowing_features_are_refused(tmp_path):
    # Random-weight ResNet-101 activations exceed float16's range: must fail, not save inf.
    with pytest.raises(RuntimeError, match="not finite in float16"):
        cache_features(tiny_dataset(tmp_path, n=2), tmp_path / "f", batch_size=2, workers=0,
                       pretrained=False, check=1)
    assert not (tmp_path / "f" / "features.npy").exists()


def test_clip_patch_tokens_shape():
    pytest.importorskip("transformers")
    from src.features import ClipPatches
    enc = ClipPatches(pretrained=False).eval()
    with torch.no_grad():
        out = enc(torch.randn(2, 3, 224, 224))
    assert out.shape == (2, 196, 768)


def test_resnet50_shape():
    from src.models.encoder import Encoder
    with torch.no_grad():
        assert Encoder(pretrained=False, arch="resnet50").eval()(torch.randn(1, 3, 256, 256)).shape == (1, 196, 2048)
