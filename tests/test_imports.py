"""Every library the code imports anywhere (including lazily inside functions) must be installed.
Runs in the node preflight, so a missing package fails before any paid GPU time."""
import importlib

import pytest

THIRD_PARTY = ["numpy", "torch", "torchvision", "PIL", "matplotlib", "pycocoevalcap",
               "pycocoevalcap.bleu.bleu", "pycocoevalcap.cider.cider", "pycocoevalcap.rouge.rouge",
               "pycocoevalcap.meteor.meteor"]
OURS = ["src.data", "src.decode", "src.evaluate", "src.features", "src.train", "src.utils", "src.visualize",
        "src.models.encoder", "src.models.sat", "src.models.baseline"]


@pytest.mark.parametrize("name", THIRD_PARTY + OURS)
def test_import(name):
    importlib.import_module(name)


def test_matplotlib_headless():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.close(plt.figure())
