<div align="center">

# Show, Attend and Tell

**Image captioning from scratch in PyTorch: a model that describes a photo<br>and shows where it looked for every word.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white)](src/models/)
[![ONNX Runtime Web](https://img.shields.io/badge/demo-ONNX%20Runtime%20Web-005CED?logo=onnx&logoColor=white)](demo/)
[![Flickr8k CIDEr](https://img.shields.io/badge/Flickr8k%20CIDEr-0.863-19d3c5)](#main-results)
[![Tests](https://img.shields.io/badge/tests-112%20passed-2ea44f)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

[**Demo**](#the-browser-demo) · [**Results**](#main-results) · [**Quick start**](#quick-start) · [**How it works**](#how-it-works) · [**Full details**](#full-details)

<img src="docs/screenshots/demo.gif" alt="The browser demo moving across the words of its caption, showing a heatmap for each" width="100%">

<sub>The browser demo on a test photo it never saw in training. Each word lights up the part of the photo
the model looked at while writing it.</sub>

</div>

## Highlights

- **CIDEr 0.863 on Flickr8k**, above a held-out human caption (0.821; approximate, since the human caption is
  scored against the other 4 references and the model against all 5), and above the published Show, Attend and
  Tell numbers on this dataset (not a like-for-like comparison).
- **Three models written from scratch**: a CNN-LSTM baseline, Show, Attend and Tell (LSTM + soft attention), and a
  Transformer decoder with hand-written multi-head attention.
- **Careful science**: 3 seeds for every main model, 95 % confidence intervals, paired bootstrap tests with Holm
  correction, 23 ablations, a learning curve and a bias/variance check.
- **Runs in the browser**: exported to ONNX and int8, 3.7 × smaller and 2.3 × faster, for −0.003 CIDEr. Your
  photo never leaves your computer.

## Contents

- [Quick start](#quick-start)
- [The project in one minute](#the-project-in-one-minute)
- [Main results](#main-results) · [What I learned](#what-i-learned-in-plain-words)
- [The browser demo](#the-browser-demo) · [Small and fast with int8](#making-the-model-small-and-fast-onnx--int8)
- [How it works](#how-it-works)
- [Full details](DETAILS.md): [all runs](DETAILS.md#all-runs), [statistics](DETAILS.md#statistics), [method](DETAILS.md#method),
  [ablations](DETAILS.md#ablations), [what didn't work](DETAILS.md#what-didnt-work), [limitations](DETAILS.md#limitations),
  [reproduce](DETAILS.md#reproduce)
- [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

## Quick start

```bash
git clone https://github.com/pistachiokhunafa/captioning.git && cd captioning
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt kaggle            # Kaggle API key in ~/.kaggle/kaggle.json

# data: Flickr8k images + captions and the Karpathy split
kaggle datasets download adityajn105/flickr8k -p data/flickr8k --unzip
kaggle datasets download shtvkumar/karpathy-splits -f dataset_flickr8k.json -p data/karpathy
python scripts/make_small_subset.py               # 200-image subset used by the tests
pytest -q                                         # 112 tests, a few minutes on a laptop

# train one model (a GPU is strongly recommended), then evaluate it on the test split
python -m src.train --config configs/2026-12-14_sat-frozen_s0.json --data data --out checkpoints

# export the best model and open the demo (needs the checkpoint of 2026-12-15_tf3-clip-scst-mean_s0)
python scripts/export_onnx.py --run 2026-12-15_tf3-clip-scst-mean_s0
python3 -m http.server 8000 -d demo               # open http://localhost:8000
```

Trained checkpoints are not in the repository (too large). Every run's config, logs, metrics and test captions
are in [`results/runs/`](results/runs/). The GPU-node workflow is under [Reproduce](DETAILS.md#reproduce).

## The project in one minute

- **What it does.** You give it a photo. It writes one sentence describing the photo, word by word. For each
  word, it can show a heatmap of the part of the photo it paid attention to.
- **What I built.** Three caption models, written from scratch in PyTorch:
  1. a **baseline** (a CNN looks at the photo once, an LSTM writes the sentence),
  2. **Model A, "Show, Attend and Tell"**: an LSTM that looks at a different part of the photo for each word,
  3. **Model B, a Transformer** decoder that does the same with multi-head attention.
- **What data.** Flickr8k: 8,000 photos with 5 human captions each. 6,000 to train, 1,000 to pick settings,
  1,000 to test. The test photos were used only once per model, at the very end.
- **How it is scored.** The model's sentence is compared with the 5 human sentences. **CIDEr** is the main score
  (higher is better; it rewards using the same words and phrases as people do). **BLEU-4** is the second one.
- **How careful.** The main models were trained 3 times with different random seeds; differences are
  checked with statistical tests, not just eyeballed. 40+ training runs in total, on rented NVIDIA L4 GPUs.

## Main results

Test set, 1,000 photos. Mean of 3 training runs ± 95 % confidence interval, unless marked "1 run".

| Model | What changes | CIDEr | BLEU-4 |
|---|---|---|---|
| Baseline (no attention) | CNN + LSTM, looks at the photo once | 0.550 ± 0.044 | 0.223 ± 0.015 |
| Model A (LSTM + attention) | looks at a new part of the photo for each word | 0.608 ± 0.027 | 0.236 ± 0.006 |
| Model A, fine-tuned | also trains the last block of the image network | 0.639 ± 0.028 | 0.248 ± 0.009 |
| Model B (Transformer) | Transformer instead of LSTM | 0.572 ± 0.014 | 0.223 ± 0.012 |
| Model B, fine-tuned | also trains the last block of the image network | 0.615 ± 0.033 | 0.230 ± 0.013 |
| Model B + CLIP features | better image features (CLIP instead of ResNet-101) | 0.779 ± 0.029 | 0.284 ± 0.009 |
| **Model B + CLIP + SCST** | **then trained to directly improve CIDEr** | **0.863** (1 run) | **0.315** (1 run) |
| *Human* | *one human caption scored against the other 4* | *0.821* | *0.214* |

The human row is an approximation: each human caption is compared with 4 references, while the models are
compared with 5, which gives the models a small advantage.

![Test CIDEr of each model, with 95 % confidence intervals](results/figures/seed_ci.png)

### What I learned, in plain words

1. **Better image features beat everything else.** Swapping the image network from ResNet-101 to CLIP gave
   +0.209 CIDEr, the biggest jump in the whole project. CLIP learned from millions of images *with text*, so
   its features already "speak language".
2. **Attention helps.** Letting the model look at different parts of the photo for each word adds +0.055 CIDEr
   over the baseline. Fine-tuning the image network adds another +0.03 to +0.05.
3. **A Transformer is not automatically better.** On only 6,000 training photos, the LSTM with attention was as
   good as or better than the Transformer.
4. **Training on the score itself works, if done right.** SCST (self-critical sequence training) adds
   +0.07 to +0.10 CIDEr. My first version collapsed; comparing each sampled caption with the average of 4 others
   fixed it.
5. **Most small design choices don't matter here.** 17 of 23 single changes (optimiser, GloVe word vectors, GRU
   vs LSTM, positional encoding type, label smoothing, ...) made no measurable difference. Data, features and
   the training objective matter; the details mostly don't.
6. **More data would still help.** With 25 % or 50 % of the training photos, the score drops a lot, and the curve
   has not flattened at 100 %. The models also fit the training captions far better than the test ones
   (overfitting), which points the same way.

## The browser demo

The best model is exported to ONNX and runs in the browser with ONNX Runtime Web. **The photo never leaves the
computer**: no server, no upload. A caption takes 1 to 2 seconds.

| Start page | Results section |
|---|---|
| ![Start page with the animated attention grid](docs/screenshots/demo_home.png) | ![Results section of the demo](docs/screenshots/demo_results.png) |

- **Choose or drop a photo** and it fills the screen; the caption becomes the big headline.
- **Hover any word** to see its heatmap on the photo, or use the small per-word thumbnails at the bottom.
- The page uses the **int8** version of the model by default (109 MB). Add `?fp32` to the address for the
  full-precision version (401 MB).

Run it locally:

```bash
python scripts/export_onnx.py          # once: writes demo/model/*.onnx (not in git, too large)
python3 -m http.server 8000 -d demo    # then open http://localhost:8000
```

More detail in [demo/README.md](demo/README.md).

### Making the model small and fast (ONNX + int8)

From [`results/onnx_export.json`](results/onnx_export.json): 200 test photos, on a laptop CPU.

| Version | CIDEr | Same caption as PyTorch | Size | Time per photo |
|---|---|---|---|---|
| PyTorch (original) | 0.870 | – | – | 209 ms |
| ONNX, full precision | 0.870 | 200 of 200 | 401 MB | 210 ms |
| **ONNX, int8 (used in the demo)** | **0.868** | 104 of 200 | **109 MB** | **91 ms** |
| ONNX, int8 decoder only | 0.869 | 195 of 200 | 365 MB | 166 ms |

**int8 makes the model 3.7 × smaller and 2.3 × faster for almost the same score** (−0.003 CIDEr). About half
the captions change by a word or two ("standing in front of a car" vs "holding a blue car"), but they are about
as good on average. Only the matrix multiplications are quantised: the browser runtime has no int8 convolution,
and quantising CLIP's first convolution also cost more accuracy (0.856).

## How it works

```
photo ──► image network ──► 14 × 14 grid of features ──► caption decoder ──► beam search ──► "a dog is ..."
          (ResNet-101 or CLIP)    (196 small regions)       (LSTM + attention,   (keeps the 3 best
                                                             or Transformer)      partial sentences)
```

1. **See.** A pretrained image network turns the photo into a 14 × 14 grid: 196 vectors, one per region.
2. **Attend.** At every word, the decoder computes a weight for each of the 196 regions (the weights add up to 1)
   and mixes the regions with those weights. These weights are the heatmaps in the demo.
3. **Tell.** The decoder predicts the next word from the mixed image information and the words so far. Beam
   search keeps the 3 best partial sentences and returns the most likely complete one.

The exact equations, training settings and evaluation are in [Method](DETAILS.md#method).

The project followed [PROJECT_SPEC.md](PROJECT_SPEC.md) phase by phase; every change to the plan, and why, is in
its Appendix A. Training ran on rented GPU nodes over SSH (`scripts/remote_*.sh`); coding and testing happened
on a laptop.

## Full details

The complete record is in **[DETAILS.md](DETAILS.md)**: [all 40 runs](DETAILS.md#all-runs),
[detailed findings](DETAILS.md#detailed-findings), [statistics](DETAILS.md#statistics),
[training curves and bias/variance](DETAILS.md#training-curves-learning-curve-bias-and-variance),
[embedding analysis](DETAILS.md#embedding-analysis), [method](DETAILS.md#method),
[techniques used](DETAILS.md#techniques-used), [ablations](DETAILS.md#ablations),
[error analysis](DETAILS.md#error-analysis), [attention examples](DETAILS.md#attention-examples),
[what didn't work](DETAILS.md#what-didnt-work), [limitations](DETAILS.md#limitations),
[written by me vs library](DETAILS.md#written-by-me-vs-library), [reproduce](DETAILS.md#reproduce) and
[references](DETAILS.md#references).

## Citation

If this project is useful to you, please cite it:

```bibtex
@misc{kumar2026showattendtell,
  author       = {Vishal Kumar},
  title        = {Show, Attend and Tell: Image Captioning from Scratch},
  year         = {2026},
  howpublished = {\url{https://github.com/pistachiokhunafa/captioning}}
}
```

## Acknowledgements

- The Flickr8k dataset (Hodosh, Young and Hockenmaier, 2013) and Karpathy's train/val/test split.
- Pretrained weights: torchvision's ImageNet ResNet-101/50 and OpenAI's CLIP ViT-B/16.
- `pycocoevalcap` for the evaluation metrics, and ONNX Runtime for the browser demo.
- Training ran on NVIDIA L4 GPUs rented from E2E Networks.

## License

The code is released under the [MIT License](LICENSE). The Flickr8k images and captions, and the pretrained
ResNet and CLIP weights, keep their own licences and terms of use and are not covered by this licence. The
dataset and weights are not included in the repository; five Flickr8k test images appear inside the attention
figures for illustration only.
