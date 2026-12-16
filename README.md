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

- **CIDEr 0.863 on Flickr8k**, above a human caption scored the same way (0.821), and above the published
  Show, Attend and Tell numbers on this dataset (not a like-for-like comparison).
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
- [Full details](#full-details): [all runs](#all-runs), [statistics](#statistics), [method](#method),
  [ablations](#ablations), [what didn't work](#what-didnt-work), [limitations](#limitations),
  [reproduce](#reproduce)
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
are in [`results/runs/`](results/runs/). The GPU-node workflow is under [Reproduce](#reproduce).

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

The exact equations, training settings and evaluation are in [Method](#method).

The project followed [PROJECT_SPEC.md](PROJECT_SPEC.md) phase by phase; every change to the plan, and why, is in
its Appendix A. Training ran on rented GPU nodes over SSH ([PLAN_E2E.md](PLAN_E2E.md)); coding and testing
happened on a laptop.

---

# Full details

The sections below are the complete record. Tables marked *generated* are rebuilt from `results/` by
`scripts/build_readme_tables.py`; no number in them is typed by hand.

## All runs

*Generated from [`results/summary.csv`](results/summary.csv).*

<details><summary><b>Show all 40 runs (one row per run, mean ± sd where there are 3 seeds)</b></summary>

<!-- BEGIN results -->
| Run | Model | Encoder | Seeds | CIDEr | BLEU-4 | Note |
|---|---|---|---|---|---|---|
| `baseline-frozen` | CNN-LSTM, no attention (baseline) | ResNet-101, frozen | 0, 1, 2 | 0.5504 ± 0.0177 | 0.2232 ± 0.0058 | mean ± sd over 3 seeds; 95 % CI in Statistics |
| `sat-frozen` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0, 1, 2 | 0.6076 ± 0.0108 | 0.2358 ± 0.0023 | mean ± sd over 3 seeds; 95 % CI in Statistics |
| `sat-ft` | Show, Attend and Tell (Model A) | ResNet-101, layer4 fine-tuned | 0, 1, 2 | 0.6393 ± 0.0113 | 0.2480 ± 0.0036 | mean ± sd over 3 seeds; 95 % CI in Statistics |
| `tf3-frozen` | Transformer (Model B) | ResNet-101, frozen | 0, 1, 2 | 0.5720 ± 0.0056 | 0.2233 ± 0.0047 | mean ± sd over 3 seeds; 95 % CI in Statistics |
| `tf3-ft` | Transformer (Model B) | ResNet-101, layer4 fine-tuned | 0, 1, 2 | 0.6152 ± 0.0132 | 0.2298 ± 0.0053 | mean ± sd over 3 seeds; 95 % CI in Statistics |
| `tf3-clip` | Transformer (Model B) | CLIP ViT-B/16 patches, frozen | 0, 1, 2 | 0.7786 ± 0.0119 | 0.2838 ± 0.0038 | mean ± sd over 3 seeds; 95 % CI in Statistics |
| `tf3-clip-scst-mean` | Transformer (Model B) | CLIP ViT-B/16 patches, frozen | 0 | 0.8630 | 0.3148 | seed 0 only |
| `tf3-ft-scst-mean` | Transformer (Model B) | ResNet-101, layer4 fine-tuned | 0 | 0.7021 | 0.2620 | seed 0 only |
| `hp-tf3-t0` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5599 | 0.2188 | seed 0 only |
| `hp-tf3-t1` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.4605 | 0.1913 | seed 0 only |
| `hp-tf3-t2` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5736 | 0.2241 | seed 0 only |
| `hp-tf3-t3` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5613 | 0.2135 | seed 0 only |
| `hp-tf3-t4` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.6039 | 0.2319 | seed 0 only |
| `hp-tf3-t5` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.4813 | 0.1881 | seed 0 only |
| `hp-tf3-t6` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5849 | 0.2272 | seed 0 only |
| `hp-tf3-t7` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5900 | 0.2266 | seed 0 only |
| `sat-ft-aug` | Show, Attend and Tell (Model A) | ResNet-101, layer4 fine-tuned | 0 | 0.6381 | 0.2487 | seed 0 only |
| `sat-ft-unfreeze` | Show, Attend and Tell (Model A) | ResNet-101, layer4 fine-tuned | 0 | 0.6349 | 0.2400 | seed 0 only |
| `sat-glove-frozen` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.6221 | 0.2420 | seed 0 only |
| `sat-glove-ft` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.6151 | 0.2416 | seed 0 only |
| `sat-gru` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.5946 | 0.2305 | seed 0 only |
| `sat-nobeta` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.6149 | 0.2464 | seed 0 only |
| `sat-nolambda` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.6127 | 0.2366 | seed 0 only |
| `sat-rmsprop` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.6110 | 0.2362 | seed 0 only |
| `sat-scratch` | Show, Attend and Tell (Model A) | ResNet-101, random init, trained | 0 | 0.2637 | 0.1276 | seed 0 only |
| `sat-sgd` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.5913 | 0.2249 | seed 0 only |
| `sat-ss` | Show, Attend and Tell (Model A) | ResNet-101, frozen | 0 | 0.6040 | 0.2401 | seed 0 only |
| `tf2-small-distill` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5825 | 0.2302 | seed 0 only |
| `tf3-aux` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5934 | 0.2366 | seed 0 only |
| `tf3-definit` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.4846 | 0.1879 | seed 0 only |
| `tf3-frac25` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.4102 | 0.1632 | seed 0 only |
| `tf3-frac50` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.4791 | 0.1859 | seed 0 only |
| `tf3-ft-scst` | Transformer (Model B) | ResNet-101, layer4 fine-tuned | 0 | 0.4858 | 0.1924 | seed 0 only; **superseded by `tf3-ft-scst-mean`: greedy-baseline SCST collapsed (see What didn't work)** |
| `tf3-nols` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5674 | 0.2149 | seed 0 only |
| `tf3-notie` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5519 | 0.2146 | seed 0 only |
| `tf3-postln-nowarmup` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5728 | 0.2204 | seed 0 only |
| `tf3-r50` | Transformer (Model B) | ResNet-50, frozen | 0 | 0.5619 | 0.2205 | seed 0 only |
| `tf3-sinpos` | Transformer (Model B) | ResNet-101, frozen | 0 | 0.5529 | 0.2150 | seed 0 only |
| Human (reference) | one human caption scored against the other 4 | – | – | 0.8205 | 0.2136 | [1000 test images](results/human_baseline/metrics.json); 4 references instead of 5 |

Test split of Flickr8k (Karpathy split, 1,000 images), beam search k = 3, all 5 references.

**Published Flickr8k results** (numbers as printed in each paper's table, divided by 100). **They are not like-for-like:** different encoders, training setups, beam sizes and, for Wu et al., possibly a different split. Large models pretrained on millions of image-text pairs (e.g. BLIP) score higher but are not listed: no peer-reviewed Flickr8k numbers under a comparable protocol were found.

| Published model | Source | Encoder | CIDEr | BLEU-4 | Note |
|---|---|---|---|---|---|
| Xu et al. 2015, soft attention | Table 1 | VGG | – | 0.195 | BLEU-4 19.5; no CIDEr reported |
| Xu et al. 2015, hard attention | Table 1 | VGG | – | 0.213 | BLEU-4 21.3; no CIDEr reported |
| Wu et al. 2016, Att-RegionCNN+LSTM | Table 1 | VGG + predicted attributes | – | 0.27 | 2 decimals as printed; split "pre-defined" (not stated as Karpathy); beam 5 |
| Fusion models (arXiv 2010.15251), SAT baseline | Table 1 | as in paper | 0.551 | 0.213 | Karpathy split, mean of 3 runs, beam 5 |
| Fusion models (arXiv 2010.15251), best (simple fusion) | Table 1 | as in paper | 0.569 | 0.228 | Karpathy split, mean of 3 runs, beam 5 |

<details><summary>All metrics per run (from <code>results/summary.csv</code>)</summary>

| Run id | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr | Train min | GPU | Commit |
|---|---|---|---|---|---|---|---|---|---|---|
| [`2026-12-14_baseline-frozen_s0`](results/runs/2026-12-14_baseline-frozen_s0/) | 0.6395 | 0.4585 | 0.3220 | 0.2252 | 0.2076 | 0.4695 | 0.5371 | 5.5 | NVIDIA L4 | `5113a2e` |
| [`2026-12-14_baseline-frozen_s1`](results/runs/2026-12-14_baseline-frozen_s1/) | 0.6407 | 0.4580 | 0.3184 | 0.2166 | 0.2095 | 0.4754 | 0.5436 | 4.5 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_baseline-frozen_s2`](results/runs/2026-12-14_baseline-frozen_s2/) | 0.6392 | 0.4616 | 0.3275 | 0.2277 | 0.2155 | 0.4748 | 0.5704 | 4.2 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-frozen_s0`](results/runs/2026-12-14_sat-frozen_s0/) | 0.6573 | 0.4782 | 0.3409 | 0.2375 | 0.2150 | 0.4847 | 0.6000 | 11.7 | NVIDIA L4 | `a60f5f0` |
| [`2026-12-14_sat-frozen_s1`](results/runs/2026-12-14_sat-frozen_s1/) | 0.6502 | 0.4764 | 0.3388 | 0.2368 | 0.2199 | 0.4906 | 0.6200 | 15.2 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-frozen_s2`](results/runs/2026-12-14_sat-frozen_s2/) | 0.6449 | 0.4688 | 0.3344 | 0.2332 | 0.2162 | 0.4867 | 0.6028 | 14.1 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-ft_s0`](results/runs/2026-12-14_sat-ft_s0/) | 0.6636 | 0.4892 | 0.3528 | 0.2495 | 0.2225 | 0.4968 | 0.6365 | 12.4 | NVIDIA L4 | `a60f5f0` |
| [`2026-12-14_sat-ft_s1`](results/runs/2026-12-14_sat-ft_s1/) | 0.6592 | 0.4842 | 0.3461 | 0.2439 | 0.2256 | 0.4956 | 0.6297 | 13.9 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-ft_s2`](results/runs/2026-12-14_sat-ft_s2/) | 0.6634 | 0.4896 | 0.3550 | 0.2505 | 0.2256 | 0.4977 | 0.6517 | 26.9 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_tf3-frozen_s0`](results/runs/2026-12-14_tf3-frozen_s0/) | 0.6286 | 0.4513 | 0.3160 | 0.2186 | 0.2133 | 0.4741 | 0.5655 | 12.5 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-frozen_s1`](results/runs/2026-12-14_tf3-frozen_s1/) | 0.6348 | 0.4570 | 0.3215 | 0.2233 | 0.2119 | 0.4765 | 0.5756 | 9.4 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-frozen_s2`](results/runs/2026-12-14_tf3-frozen_s2/) | 0.6374 | 0.4608 | 0.3253 | 0.2280 | 0.2087 | 0.4724 | 0.5748 | 7.9 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-ft_s0`](results/runs/2026-12-14_tf3-ft_s0/) | 0.6580 | 0.4787 | 0.3391 | 0.2354 | 0.2212 | 0.4854 | 0.6304 | 22.3 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-ft_s1`](results/runs/2026-12-14_tf3-ft_s1/) | 0.6448 | 0.4654 | 0.3313 | 0.2293 | 0.2191 | 0.4809 | 0.6066 | 17.5 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-ft_s2`](results/runs/2026-12-14_tf3-ft_s2/) | 0.6400 | 0.4608 | 0.3246 | 0.2248 | 0.2213 | 0.4813 | 0.6087 | 16.7 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_tf3-clip_s0`](results/runs/2026-12-14_tf3-clip_s0/) | 0.7093 | 0.5362 | 0.3921 | 0.2803 | 0.2472 | 0.5280 | 0.7651 | 8.1 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-15_tf3-clip_s1`](results/runs/2026-12-15_tf3-clip_s1/) | 0.7082 | 0.5378 | 0.3945 | 0.2831 | 0.2537 | 0.5354 | 0.7835 | 14.0 | NVIDIA L4 | `27b93d4` |
| [`2026-12-15_tf3-clip_s2`](results/runs/2026-12-15_tf3-clip_s2/) | 0.7038 | 0.5384 | 0.3973 | 0.2879 | 0.2553 | 0.5378 | 0.7873 | 15.0 | NVIDIA L4 | `27b93d4` |
| [`2026-12-15_tf3-clip-scst-mean_s0`](results/runs/2026-12-15_tf3-clip-scst-mean_s0/) | 0.7543 | 0.5860 | 0.4369 | 0.3148 | 0.2558 | 0.5521 | 0.8630 | 32.5 | NVIDIA L4 | `27b93d4` |
| [`2026-12-15_tf3-ft-scst-mean_s0`](results/runs/2026-12-15_tf3-ft-scst-mean_s0/) | 0.6903 | 0.5101 | 0.3693 | 0.2620 | 0.2273 | 0.5024 | 0.7021 | 85.1 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_hp-tf3-t0_s0`](results/runs/2026-12-14_hp-tf3-t0_s0/) | 0.6249 | 0.4490 | 0.3146 | 0.2188 | 0.2115 | 0.4677 | 0.5599 | 5.6 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_hp-tf3-t1_s0`](results/runs/2026-12-14_hp-tf3-t1_s0/) | 0.6056 | 0.4195 | 0.2837 | 0.1913 | 0.1927 | 0.4443 | 0.4605 | 6.3 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_hp-tf3-t2_s0`](results/runs/2026-12-14_hp-tf3-t2_s0/) | 0.6309 | 0.4531 | 0.3212 | 0.2241 | 0.2101 | 0.4691 | 0.5736 | 6.5 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_hp-tf3-t3_s0`](results/runs/2026-12-14_hp-tf3-t3_s0/) | 0.6254 | 0.4455 | 0.3116 | 0.2135 | 0.2126 | 0.4699 | 0.5613 | 5.5 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_hp-tf3-t4_s0`](results/runs/2026-12-14_hp-tf3-t4_s0/) | 0.6483 | 0.4706 | 0.3338 | 0.2319 | 0.2159 | 0.4794 | 0.6039 | 6.4 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_hp-tf3-t5_s0`](results/runs/2026-12-14_hp-tf3-t5_s0/) | 0.5895 | 0.4119 | 0.2806 | 0.1881 | 0.1977 | 0.4462 | 0.4813 | 11.3 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_hp-tf3-t6_s0`](results/runs/2026-12-14_hp-tf3-t6_s0/) | 0.6335 | 0.4556 | 0.3228 | 0.2272 | 0.2135 | 0.4741 | 0.5849 | 5.7 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_hp-tf3-t7_s0`](results/runs/2026-12-14_hp-tf3-t7_s0/) | 0.6405 | 0.4607 | 0.3256 | 0.2266 | 0.2156 | 0.4762 | 0.5900 | 7.0 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-ft-aug_s0`](results/runs/2026-12-14_sat-ft-aug_s0/) | 0.6634 | 0.4896 | 0.3526 | 0.2487 | 0.2240 | 0.4958 | 0.6381 | 23.2 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-ft-unfreeze_s0`](results/runs/2026-12-14_sat-ft-unfreeze_s0/) | 0.6599 | 0.4827 | 0.3437 | 0.2400 | 0.2250 | 0.4948 | 0.6349 | 22.1 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-glove-frozen_s0`](results/runs/2026-12-14_sat-glove-frozen_s0/) | 0.6526 | 0.4805 | 0.3438 | 0.2420 | 0.2199 | 0.4895 | 0.6221 | 18.8 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-glove-ft_s0`](results/runs/2026-12-14_sat-glove-ft_s0/) | 0.6584 | 0.4843 | 0.3453 | 0.2416 | 0.2175 | 0.4914 | 0.6151 | 20.3 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-gru_s0`](results/runs/2026-12-14_sat-gru_s0/) | 0.6417 | 0.4645 | 0.3301 | 0.2305 | 0.2170 | 0.4853 | 0.5946 | 11.9 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-nobeta_s0`](results/runs/2026-12-14_sat-nobeta_s0/) | 0.6682 | 0.4895 | 0.3501 | 0.2464 | 0.2195 | 0.4895 | 0.6149 | 12.3 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-nolambda_s0`](results/runs/2026-12-14_sat-nolambda_s0/) | 0.6602 | 0.4812 | 0.3408 | 0.2366 | 0.2154 | 0.4887 | 0.6127 | 13.7 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_sat-rmsprop_s0`](results/runs/2026-12-14_sat-rmsprop_s0/) | 0.6553 | 0.4766 | 0.3390 | 0.2362 | 0.2180 | 0.4882 | 0.6110 | 12.2 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-scratch_s0`](results/runs/2026-12-14_sat-scratch_s0/) | 0.5103 | 0.3183 | 0.1986 | 0.1276 | 0.1555 | 0.3798 | 0.2637 | 56.4 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-sgd_s0`](results/runs/2026-12-14_sat-sgd_s0/) | 0.6410 | 0.4625 | 0.3246 | 0.2249 | 0.2158 | 0.4830 | 0.5913 | 14.3 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_sat-ss_s0`](results/runs/2026-12-14_sat-ss_s0/) | 0.6655 | 0.4881 | 0.3464 | 0.2401 | 0.2164 | 0.4904 | 0.6040 | 26.6 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf2-small-distill_s0`](results/runs/2026-12-14_tf2-small-distill_s0/) | 0.6433 | 0.4630 | 0.3289 | 0.2302 | 0.2125 | 0.4756 | 0.5825 | 10.2 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-aux_s0`](results/runs/2026-12-14_tf3-aux_s0/) | 0.6414 | 0.4645 | 0.3335 | 0.2366 | 0.2120 | 0.4778 | 0.5934 | 9.8 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-definit_s0`](results/runs/2026-12-14_tf3-definit_s0/) | 0.6025 | 0.4182 | 0.2834 | 0.1879 | 0.1993 | 0.4464 | 0.4846 | 22.7 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-frac25_s0`](results/runs/2026-12-14_tf3-frac25_s0/) | 0.5642 | 0.3853 | 0.2530 | 0.1632 | 0.1858 | 0.4261 | 0.4102 | 8.0 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_tf3-frac50_s0`](results/runs/2026-12-14_tf3-frac50_s0/) | 0.5933 | 0.4103 | 0.2806 | 0.1859 | 0.1974 | 0.4448 | 0.4791 | 6.7 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-ft-scst_s0`](results/runs/2026-12-14_tf3-ft-scst_s0/) | 0.6322 | 0.4336 | 0.2883 | 0.1924 | 0.1919 | 0.4381 | 0.4858 | 103.6 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-nols_s0`](results/runs/2026-12-14_tf3-nols_s0/) | 0.6417 | 0.4562 | 0.3158 | 0.2149 | 0.2132 | 0.4738 | 0.5674 | 9.6 | NVIDIA L4 | `d4d8ca3` |
| [`2026-12-14_tf3-notie_s0`](results/runs/2026-12-14_tf3-notie_s0/) | 0.6272 | 0.4463 | 0.3125 | 0.2146 | 0.2121 | 0.4677 | 0.5519 | 10.0 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-postln-nowarmup_s0`](results/runs/2026-12-14_tf3-postln-nowarmup_s0/) | 0.6365 | 0.4568 | 0.3204 | 0.2204 | 0.2079 | 0.4720 | 0.5728 | 6.7 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-r50_s0`](results/runs/2026-12-14_tf3-r50_s0/) | 0.6199 | 0.4464 | 0.3159 | 0.2205 | 0.2119 | 0.4718 | 0.5619 | 12.1 | NVIDIA L4 | `32acbff` |
| [`2026-12-14_tf3-sinpos_s0`](results/runs/2026-12-14_tf3-sinpos_s0/) | 0.6486 | 0.4614 | 0.3168 | 0.2150 | 0.2076 | 0.4747 | 0.5529 | 16.4 | NVIDIA L4 | `32acbff` |

</details>
<!-- END results -->

</details>

## Detailed findings

Numbers are quoted from the generated tables (Current results, Statistics, Ablations). "Significant" means the
paired bootstrap over the 1,000 test images, Holm-corrected over all 29 comparisons (α = 0.05).

- **Best model: Transformer on CLIP ViT-B/16 patch features + SCST**, test CIDEr 0.863 / BLEU-4 0.315 (1 seed).
  Without SCST the CLIP model scores 0.779 ± 0.029 CIDEr over 3 seeds. Both are above the human reference
  (0.821 / 0.214), which is computed with 4 references instead of 5 and is therefore slightly pessimistic.
- **The image features matter most.** CLIP instead of ResNet-101 features, same Transformer and settings:
  +0.209 CIDEr [+0.180, +0.239] over 3 seeds, the largest effect measured. CLIP was trained on image–text pairs,
  so its features already align with language.
- **Attention and fine-tuning both help (3 seeds, significant).** Soft attention adds +0.055 CIDEr over the
  no-attention baseline; fine-tuning ResNet-101's `layer4` adds +0.033 (Model A) and +0.046 (Model B).
- **The Transformer does not beat the LSTM on Flickr8k.** With frozen features Model B is 0.036 CIDEr below
  Model A (significant); fine-tuned, 0.023 below (not significant after correction). With 6,000 training images
  the LSTM with attention is at least as good.
- **SCST works once its baseline is fixed.** With 5 samples per image and a mean-of-the-others baseline,
  SCST adds +0.074 CIDEr to the fine-tuned Transformer and +0.096 to the CLIP model (both significant, 1 seed
  each). The first attempt, with a greedy baseline, collapsed (see What didn't work).
- **Clear negative effects:** no transfer learning (random-init encoder, −0.338), less data (−0.081 at 50 %,
  −0.151 at 25 %), and PyTorch's default initialisation for the Transformer (−0.079).
- **No significant effect on CIDEr for 17 of the 23 ablations:** λ_att = 0, no β gate, RMSprop, SGD, GloVe
  (frozen or fine-tuned), GRU, scheduled sampling, augmentation, gradual unfreezing, sinusoidal positions, no
  weight tying, post-LN without warmup, no label smoothing, ResNet-50 features, the distilled small model, and the
  auxiliary tag head (significant on BLEU-4 only, +0.019). On 6,000 images these design choices matter less than the features, the data and the training objective.
- **Hyperparameter search** (8 random trials of learning rate and dropout for Model B,
  [`results/hparam_search.csv`](results/hparam_search.csv)): the best trial's validation BLEU-4 (0.200) is within
  the defaults' range over 3 seeds (0.192–0.200), so the defaults were kept. Trials were ranked on validation only.
- **Against published Flickr8k results** (table above, not like-for-like): every 3-seed model here is above
  Show, Attend and Tell's published BLEU-4 (0.195 soft / 0.213 hard), and the CLIP models are above the best
  comparable published numbers found (BLEU-4 up to 0.27, CIDEr up to 0.569).
- Model selection used greedy-decoding validation scores only; the test split was evaluated once per run, at
  the end, with beam search.

## Statistics

*Generated from [`results/seed_ci.csv`](results/seed_ci.csv) and
[`results/paired_tests.csv`](results/paired_tests.csv) by `scripts/bootstrap_ci.py`.* Per-image test captions
were re-decoded from each run's checkpoint (`scripts/decode_test.py`, `results/runs/*/test_captions.json`);
every run reproduces its recorded test CIDEr within 0.006.

<!-- BEGIN statistics -->
**Test scores over seeds** (mean ± half-width of the 95 % t interval; [`results/seed_ci.csv`](results/seed_ci.csv))

| Model | Seeds | CIDEr | BLEU-4 |
|---|---|---|---|
| No attention (baseline) | 3 | 0.550 ± 0.044 | 0.223 ± 0.015 |
| Model A, frozen | 3 | 0.608 ± 0.027 | 0.236 ± 0.006 |
| Model A, fine-tuned | 3 | 0.639 ± 0.028 | 0.248 ± 0.009 |
| Model B, frozen | 3 | 0.572 ± 0.014 | 0.223 ± 0.012 |
| Model B, fine-tuned | 3 | 0.615 ± 0.033 | 0.230 ± 0.013 |
| Model B, CLIP features | 3 | 0.779 ± 0.029 | 0.284 ± 0.009 |

**Paired bootstrap over the 1,000 test images** ([`results/paired_tests.csv`](results/paired_tests.csv)): **11 of 29** comparisons significant on CIDEr and **10 of 29** on BLEU-4 after Holm's correction (α = 0.05). Δ = A − B; ✓ = significant.

| Comparison | A | B | Seeds | Δ CIDEr [95 % CI] | p (Holm) | Δ BLEU-4 [95 % CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| attention (Model A vs no-attention baseline) | `sat-frozen` | `baseline-frozen` | 0 1 2 | +0.055 [+0.036, +0.074] | 0.029 ✓ | +0.012 [+0.004, +0.020] | 0.042 ✓ |
| fine-tune layer4, Model A | `sat-ft` | `sat-frozen` | 0 1 2 | +0.033 [+0.015, +0.050] | 0.029 ✓ | +0.010 [+0.003, +0.018] | 0.108 |
| fine-tune layer4, Model B | `tf3-ft` | `tf3-frozen` | 0 1 2 | +0.046 [+0.030, +0.062] | 0.029 ✓ | +0.008 [+0.001, +0.015] | 0.544 |
| Transformer vs LSTM, frozen | `tf3-frozen` | `sat-frozen` | 0 1 2 | -0.036 [-0.054, -0.016] | 0.029 ✓ | -0.013 [-0.021, -0.004] | 0.076 |
| Transformer vs LSTM, fine-tuned | `tf3-ft` | `sat-ft` | 0 1 2 | -0.023 [-0.043, -0.001] | 0.612 | -0.015 [-0.023, -0.007] | 0.029 ✓ |
| CLIP vs ResNet-101 features, Model B frozen | `tf3-clip` | `tf3-frozen` | 0 1 2 | +0.209 [+0.180, +0.239] | 0.029 ✓ | +0.061 [+0.050, +0.072] | 0.029 ✓ |
| A1: λ_att = 0 (no doubly stochastic regulariser) | `sat-nolambda` | `sat-frozen` | 0 | +0.014 [-0.005, +0.034] | 1.000 | -0.000 [-0.009, +0.008] | 1.000 |
| A2: no gate β | `sat-nobeta` | `sat-frozen` | 0 | +0.014 [-0.006, +0.033] | 1.000 | +0.007 [-0.002, +0.016] | 1.000 |
| A3: random-init encoder, trained from scratch (no transfer) | `sat-scratch` | `sat-frozen` | 0 | -0.338 [-0.374, -0.302] | 0.029 ✓ | -0.111 [-0.124, -0.096] | 0.029 ✓ |
| A4: RMSprop instead of Adam | `sat-rmsprop` | `sat-frozen` | 0 | +0.013 [-0.009, +0.036] | 1.000 | -0.002 [-0.012, +0.008] | 1.000 |
| A4b: SGD + momentum instead of Adam | `sat-sgd` | `sat-frozen` | 0 | -0.011 [-0.038, +0.015] | 1.000 | -0.013 [-0.024, -0.000] | 0.720 |
| A5: GloVe-300 embeddings, frozen | `sat-glove-frozen` | `sat-frozen` | 0 | +0.021 [-0.004, +0.048] | 1.000 | +0.002 [-0.009, +0.014] | 1.000 |
| A5b: GloVe-300 embeddings, fine-tuned | `sat-glove-ft` | `sat-frozen` | 0 | +0.016 [-0.010, +0.041] | 1.000 | +0.003 [-0.009, +0.014] | 1.000 |
| –: GRU instead of LSTM | `sat-gru` | `sat-frozen` | 0 | -0.008 [-0.035, +0.017] | 1.000 | -0.008 [-0.019, +0.004] | 1.000 |
| A15: scheduled sampling (up to 0.25) | `sat-ss` | `sat-frozen` | 0 | +0.006 [-0.014, +0.025] | 1.000 | +0.003 [-0.007, +0.013] | 1.000 |
| #27: image augmentation, fine-tuned encoder | `sat-ft-aug` | `sat-ft` | 0 | +0.006 [-0.024, +0.036] | 1.000 | +0.002 [-0.010, +0.013] | 1.000 |
| A11: gradual unfreezing (+layer3 at epoch 3) | `sat-ft-unfreeze` | `sat-ft` | 0 | +0.001 [-0.029, +0.032] | 1.000 | -0.008 [-0.019, +0.004] | 1.000 |
| A6: sinusoidal instead of learned positions | `tf3-sinpos` | `tf3-frozen` | 0 | -0.007 [-0.034, +0.021] | 1.000 | -0.003 [-0.014, +0.008] | 1.000 |
| A6b: no weight tying | `tf3-notie` | `tf3-frozen` | 0 | -0.005 [-0.032, +0.022] | 1.000 | -0.002 [-0.014, +0.010] | 1.000 |
| A7: post-LN and no warmup | `tf3-postln-nowarmup` | `tf3-frozen` | 0 | +0.011 [-0.017, +0.041] | 1.000 | +0.003 [-0.011, +0.014] | 1.000 |
| A8: no label smoothing | `tf3-nols` | `tf3-frozen` | 0 | +0.008 [-0.016, +0.035] | 1.000 | -0.002 [-0.013, +0.009] | 1.000 |
| A9: default PyTorch init | `tf3-definit` | `tf3-frozen` | 0 | -0.079 [-0.108, -0.050] | 0.029 ✓ | -0.031 [-0.045, -0.018] | 0.029 ✓ |
| A10: 25 % of training images | `tf3-frac25` | `tf3-frozen` | 0 | -0.151 [-0.180, -0.122] | 0.029 ✓ | -0.053 [-0.065, -0.041] | 0.029 ✓ |
| A10b: 50 % of training images | `tf3-frac50` | `tf3-frozen` | 0 | -0.081 [-0.107, -0.056] | 0.029 ✓ | -0.030 [-0.042, -0.020] | 0.029 ✓ |
| A12: ResNet-50 features | `tf3-r50` | `tf3-frozen` | 0 | +0.000 [-0.027, +0.026] | 1.000 | +0.002 [-0.010, +0.013] | 1.000 |
| A13: auxiliary tag-prediction head (weight 0.5) | `tf3-aux` | `tf3-frozen` | 0 | +0.032 [+0.007, +0.057] | 0.324 | +0.019 [+0.007, +0.029] | 0.042 ✓ |
| #45: 2-layer d=256 student distilled from tf3-frozen | `tf2-small-distill` | `tf3-frozen` | 0 | +0.021 [-0.003, +0.044] | 1.000 | +0.013 [+0.002, +0.024] | 0.340 |
| #41: SCST, 5 samples, mean-of-others baseline | `tf3-ft-scst-mean` | `tf3-ft` | 0 | +0.074 [+0.049, +0.100] | 0.029 ✓ | +0.027 [+0.016, +0.038] | 0.029 ✓ |
| #41b: SCST (as #41) on CLIP features | `tf3-clip-scst-mean` | `tf3-clip` | 0 | +0.096 [+0.065, +0.127] | 0.029 ✓ | +0.035 [+0.021, +0.048] | 0.029 ✓ |

The image bootstrap measures test-set sampling error, not seed-to-seed variance; single-seed comparisons can still flip with another seed. With 1,000 resamples the smallest p is 0.001, so the smallest Holm-adjusted p is about 0.03.
<!-- END statistics -->

![Test CIDEr over seeds](results/figures/seed_ci.png)

![Paired comparisons](results/figures/paired_tests.png)

## Training curves, learning curve, bias and variance

![Validation BLEU-4 per epoch](results/figures/training_curves.png)

**Learning curve** (Model B, frozen features): test CIDEr rises steadily with the number of training images and
has not flattened at 6,000, so more data would still help.

![Learning curve](results/figures/learning_curve.png)

**Bias and variance** ([`results/bias_variance.csv`](results/bias_variance.csv)): CIDEr on 1,000 training images
against the test split, with the human reference as a proxy for the best achievable score. Every model with
attention scores *above* the human reference on training images (1.0–1.45 CIDEr) and well below it on test
images (0.60–0.86), so **avoidable bias is about zero and the dominant problem is variance** (overfitting to the
training captions). The fine-tuned encoders have the largest gap (0.81 for Model A); CLIP features and SCST shrink
it (0.49 and 0.34). The remedies this points to are more data, stronger pretrained features and regularisation,
not a bigger decoder. Caveat: the human reference uses 4 references, the model scores 5.

![Bias and variance](results/figures/bias_variance.png)

## Embedding analysis

Nearest neighbours ([`results/embedding_neighbours.md`](results/embedding_neighbours.md)) and a PCA of 50 words
in 5 groups. **Model B's word embeddings, tied to its output layer, are well organised** (dog → dogs, puppy,
animal; red → green, blue, black), close to GloVe. **Model A's input embeddings, untied, barely moved from their
random initialisation**: their norms are nearly uncorrelated with word frequency (r = 0.15, against 0.83 for
Model B) and their neighbours are unrelated words. The output layer gets a strong gradient for every word at every
step; Model A's input embedding gets a weak one through the LSTM, and the model still captions well, so its
attention and LSTM carry the information instead.

![Word embeddings](results/figures/embeddings.png)

## Method

### Data
- **Flickr8k** images and captions (Kaggle `adityajn105/flickr8k`) with the **Karpathy split**
  (`dataset_flickr8k.json`): 6,000 train / 1,000 val / 1,000 test images, 5 captions each, split **by image**
  so all captions of an image are in one split (checked in `tests/test_data.py`).
- Captions: lowercase, punctuation removed, whitespace tokens; `<pad>`=0, `<start>`=1, `<end>`=2, `<unk>`=3;
  at most 30 words. Vocabulary from **training captions only**, words seen ≥ 5 times. The training logs record
  the result: `vocab 2541 | train captions 30000 | truncated 7`
  ([train.log](results/runs/2026-12-14_sat-frozen_s0/train.log)).
- Images: resized to 256 × 256, ImageNet mean/std normalisation, no flip (see Appendix A #5 of the spec).

### Encoder
torchvision ResNet-101 (`IMAGENET1K_V2` weights) without its pooling and classifier, then
`AdaptiveAvgPool2d(14, 14)` → 196 vectors of 2048 dimensions per image ([src/models/encoder.py](src/models/encoder.py)).
- **Frozen** runs read features cached once for all 8,000 split images (float16,
  [src/features.py](src/features.py)).
- **Fine-tune** runs (`*-ft`) start from the matching frozen run's best checkpoint and train `layer4` with a
  learning rate 4 × smaller than the decoder's (values in each run's `config.json`).

### Baseline: CNN-LSTM without attention
The mean of the 196 vectors initialises an LSTM's state; the LSTM input is the previous word's embedding only
([src/models/baseline.py](src/models/baseline.py)).

### Model A: Show, Attend and Tell (soft attention)
With grid features $a_i$ ($i = 1..196$), LSTM state $h_{t-1}$ and previous word $y_{t-1}$
([src/models/sat.py](src/models/sat.py)):

$$e_{t,i} = w^\top \tanh(W_a a_i + W_h h_{t-1}), \qquad \alpha_t = \mathrm{softmax}(e_t), \qquad z_t = \sum_i \alpha_{t,i}\, a_i$$

$$\beta_t = \sigma(W_\beta h_{t-1}), \qquad z_t \leftarrow \beta_t \odot z_t$$

$$h_0 = \tanh(W_{h0}\, \bar a), \quad c_0 = \tanh(W_{c0}\, \bar a), \qquad (h_t, c_t) = \mathrm{LSTM}([E y_{t-1};\, z_t],\ (h_{t-1}, c_{t-1}))$$

$$p(y_t) = \mathrm{softmax}(W_o\, \mathrm{dropout}(h_t))$$

Loss: cross-entropy over non-padding words plus the doubly stochastic attention regulariser

$$\mathcal{L} = \mathrm{CE} + \lambda \cdot \frac{1}{196} \sum_i \Big(1 - \sum_t \alpha_{t,i}\Big)^2, \qquad \lambda = 1,$$

averaged over the 196 positions rather than summed as in the spec (Appendix A #1; evidence in
[results/experiments/2026-12-14_att-reg-subset/](results/experiments/2026-12-14_att-reg-subset/)).
The attention softmax is computed in float32.

### Model B: Transformer decoder
([src/models/attention.py](src/models/attention.py), [src/models/transformer.py](src/models/transformer.py))
Multi-head attention written by hand (Q/K/V/O projections, scaled dot product, masking; checked against
PyTorch's `F.scaled_dot_product_attention` and with `gradcheck`). Image tokens: `Linear(2048 → 512)` plus a
learned 196 × 512 position table. Word tokens: embedding plus learned (or sinusoidal) positions. Each of the 3
pre-LayerNorm blocks applies masked self-attention, cross-attention to the 196 image tokens and a GELU
feed-forward layer; output weights are tied to the embedding. Trained with AdamW, label smoothing, linear
warmup then cosine decay (values in each run's `config.json`). Heatmaps use the last layer's cross-attention
averaged over heads.

### Training
([src/train.py](src/train.py)) Adam; batch 64; dropout 0.5; gradient clipping at norm 5; learning rate × 0.8
after 3 epochs without validation BLEU-4 improvement; early stop after 8. bf16 mixed precision on the GPU.
Every epoch saves `last.pt` (and `best.pt` when validation improves) and rewrites `metrics.json`, so a lost
node costs at most one epoch; re-running a finished run only repeats the final evaluation.

### Decoding
([src/decode.py](src/decode.py)) Greedy decoding for per-epoch validation; **beam search** (k = 3) for all
reported metrics, scored as $\sum \log p / \mathrm{len}^{0.7}$, immediate word repetition blocked, at most 30 words.

### Evaluation
([src/evaluate.py](src/evaluate.py)) `pycocoevalcap` BLEU-1..4, METEOR (needs Java; skipped and recorded as
missing if Java is absent), ROUGE-L and CIDEr, on the cleaned generated caption against all 5 references.
**CIDEr** is the main metric, BLEU-4 the secondary one.

## Techniques used

*Generated from [TECHNIQUES.md](TECHNIQUES.md) and [docs/techniques_status.md](docs/techniques_status.md).*

<details><summary><b>Show all 48 techniques and their status</b></summary>

<!-- BEGIN techniques -->
| # | Technique | Course | Tier | Status | Where in code | Result / evidence |
|---|---|---|---|---|---|---|
| 1 | Vectorised forward/backward, batching, masking | 1–2 | CORE | done | `src/data.py` `collate`, `src/models/sat.py` | `tests/test_data.py`, `tests/test_sat.py` |
| 2 | Manual gradient check of the attention layer vs autograd | 1–2 | CORE | done (float64 `gradcheck` passes) | `tests/test_gradcheck.py` | – |
| 3 | Weight initialisation: Xavier for linear/attention, He for ReLU/GELU paths, LSTM orthogonal recurrent weights, forget-gate bias = 1 | 1–2 | CORE | **measured** (A9: default init −0.087 CIDEr) | `src/utils.py` `init_weights`, `init: default\ | custom` |
| 4 | Optimisers implemented by PyTorch but compared: SGD+momentum, RMSprop, Adam, AdamW | 1–2 | CORE | **measured** (A4: RMSprop ≈ Adam, SGD −0.016) | `src/utils.py` `build_optimizer`, `optimizer` | ablation A4 `sat-rmsprop`, `sat-sgd` |
| 5 | Learning-rate schedules: step-on-plateau (Model A), linear warmup + cosine (Model B) | 1–2 | CORE | **measured** (plateau for A; warmup-cosine for B; A7) | `schedule: plateau\ | warmup_cosine\ |
| 6 | LR range test (find a good LR before full runs) | 1–2 | CORE | **measured** (suggested LR: SAT 2.2e-3, Transformer 4.6e-4) | `lr_finder: true` in `src/train.py` | `sat-lrfind`, `tf3-lrfind` → `lr_finder.png` |
| 7 | Mini-batch training, gradient clipping (norm) | 1–2 | CORE | done (grad norm logged) | `grad_clip`; `grad_norm` column | `train_log.csv` |
| 8 | Regularisation: dropout, weight decay (L2), label smoothing, doubly stochastic attention reg. | 1–2 | CORE | **measured** (A1, A8) | `dropout`, `weight_decay`, `label_smoothing`, `lambda_att`, `att_reg_reduce` | ablations A1, A8 |
| 9 | Normalisation: BatchNorm (in ResNet), LayerNorm (Transformer), pre-LN vs post-LN | 1–2 | CORE | **measured** (A7) | `ln_position: pre\ | post` (Model B) |
| 10 | Early stopping on val BLEU-4, best-checkpoint selection | 1–2 | CORE | **measured** (S2: early stops at epochs 13–14) | `patience` | `results/runs/*/train_log.csv` |
| 11 | Mixed precision (bf16 on L4/L40S, fp16+GradScaler on T4) | 1–2 | CORE | done (throughput logged) | `precision`; `samples_per_s` column | `train_log.csv` |
| 12 | Reproducibility: seeds, deterministic data order, config+commit saved | 1–2 | CORE | done | `seed`; `config.json`, `metrics.json` | every run folder |
| 13 | Random hyperparameter search on a log scale (small budget: 8 short trials, Model B LR × dropout) | 1–2 | EXTRA-1 | **measured** (8 trials; no gain over defaults beyond seed noise) | `scripts/hparam_search.py` (8 configs) | `results/hparam_search.csv` |
| 14 | Train/dev/test split by image (Karpathy), dev = model selection, test touched once at the end | 3 | CORE | done | `src/data.py` | `tests/test_data.py` |
| 15 | Single-number metric (CIDEr) + satisficing metrics (BLEU-4, inference ms/image) | 3 | CORE | done (ms/image logged) | `src/evaluate.py`; `ms_per_image_beam` | `metrics.json` |
| 16 | Baseline first (no-attention CNN-LSTM) and human-level reference (score one reference caption against the other 4 = "human" CIDEr/BLEU) | 3 | CORE | **measured** (human: one reference vs the other 4) | `scripts/human_baseline.py` | `results/human_baseline/metrics.json` |
| 17 | Bias/variance diagnosis: train vs val loss and metrics; avoidable bias vs variance written up | 3 | CORE | **measured** (variance dominates: train CIDEr above human, test well below) | `make_figures.py` | `bias_variance.png` |
| 18 | Error analysis on 100 lowest-CIDEr test images, error categories counted | 3 | CORE | sheet **ready** (100 lowest-CIDEr, CLIP s0); categories to be filled by hand | `results/error_analysis.csv` | README |
| 19 | Learning curve: train on 25 / 50 / 100% of training images (Model B) — "would more data help?" | 3 | CORE | **measured** (A10: −0.16 at 25 %, −0.09 at 50 %) | `train_fraction` | ablation A10 `tf3-frac25`, `tf3-frac50` |
| 20 | Transfer learning (see section 3) | 3 | CORE | see 22–26 | – | – |
| 21 | Multi-task learning: auxiliary head predicting which vocabulary words appear in the image (multi-label BCE from the encoder) added to the caption loss | 3 | EXTRA-3 | **measured** (A13, 1 seed) | `aux_tags_weight` (`src/models/transformer.py` aux head) | ablation A13 `tf3-aux` |
| 22 | ImageNet-pretrained ResNet-101 encoder, **frozen** (feature extraction) | 4 | CORE | **measured** (`sat-frozen_s0`, `baseline-frozen_s0`) | `encoder: frozen` (= `encoder_trainable: none`) | `summary.csv` |
| 23 | **Fine-tuning** the last block (layer4) with a 4× smaller LR (discriminative learning rates) | 4 | CORE | **measured** (`sat-ft_s0`: CIDEr 0.637 vs 0.600 frozen) | `encoder: finetune` (= `encoder_trainable: layer4`), `encoder_lr` 1e-4 vs `lr` 4e-4 | `summary.csv` |
| 24 | **Gradual unfreezing**: layer4 → layer3 over epochs | 4 | EXTRA-2 | **measured** (A11, within noise) | `unfreeze_schedule`, `Encoder.set_trainable` | ablation A11 `sat-ft-unfreeze` |
| 25 | **Encoder comparison** (transfer from different pretrained models): ResNet-50 vs ResNet-101 (CNN) vs CLIP ViT-B/16 patch features (vision Transformer) | 4 | CORE (R50, R101) / EXTRA-2 (CLIP) | **measured** (R50 −0.010; CLIP +0.193 CIDEr, 1 seed) | `src/features.py --encoder resnet101\ | resnet50\ |
| 26 | **Random-init encoder** (no transfer) trained from scratch, short run — shows why transfer matters | 4 | CORE | **measured** (A3: −0.34 CIDEr) | `encoder: scratch` | ablation A3 `sat-scratch` |
| 27 | Data augmentation: random resized crop (mild), horizontal flip (note left/right caveat), colour jitter — only when the encoder is trainable | 4 | CORE | **measured** (`sat-ft-aug`, within noise) | `augment` (crop 0.8–1, flip, colour jitter; trainable encoders only) | `sat-ft-aug` |
| 28 | Feature caching (frozen encoder computed once) — engineering for speed | 4 | CORE | **measured** (8000 images in 70 s on an L4; zstd 6.4 GB → 0.8 GB) | `src/features.py` | `features/meta.json` |
| 29 | Attention maps as visual explanation + Grad-CAM on the encoder for a predicted word (compare where attention vs gradients point) | 4 | CORE (attention) / EXTRA-3 (Grad-CAM) | attention **measured** (5 PNGs per SAT run); Grad-CAM todo | `src/visualize.py` | `results/runs/*/attention/` |
| 30 | Word embeddings learned from scratch | 5 | CORE | **measured** (all S2 runs) | `embedding: learned` (implicit) | – |
| 31 | **Transfer learning for text: pretrained GloVe embeddings** (frozen vs fine-tuned) | 5 | CORE | **measured** (A5, within noise) | `embedding: glove_frozen\ | glove_ft`, `scripts/glove.py` |
| 32 | Embedding analysis: nearest neighbours + 2-D t-SNE/PCA of learned vs GloVe embeddings | 5 | CORE | **measured** (tied Model B embeddings organised; untied Model A barely moved from init) | `make_figures.py` | `embeddings.png` |
| 33 | LSTM decoder, teacher forcing | 5 | CORE | **measured** | `src/models/sat.py` | S2 |
| 34 | GRU vs LSTM decoder | 5 | EXTRA-2 | **measured** (GRU −0.013, within noise) | `rnn_cell: gru` | ablation A14 `sat-gru` |
| 35 | Additive (Bahdanau) attention + gating β | 5 | CORE | **measured** (A2, within noise) | `use_beta` | ablation A2 |
| 36 | Scaled dot-product, multi-head, masked self-attention, cross-attention (own implementation) | 5 | CORE | done | `src/models/attention.py` (matches `F.scaled_dot_product_attention` to 1e-5) | `tests/test_attention.py`, `tests/test_transformer.py` |
| 37 | Positional encodings: learned vs sinusoidal | 5 | CORE | **measured** (A6) | `pos_enc: learned\ | sinusoidal` |
| 38 | Weight tying (embedding ↔ output) | 5 | CORE | **measured** (A6b) | `tie_weights` | ablation A6b `tf3-notie` |
| 39 | Beam search with length normalisation, no-repeat; greedy vs beam | 5 | CORE | done (beam 3 used for all metrics); sweep todo | `beam_size`, `length_penalty` (= `length_alpha`) | decoding sweep |
| 40 | Scheduled sampling (reduce exposure bias) for Model A | 5 | EXTRA-3 | **measured** (A15, within noise) | `scheduled_sampling`, `ss_ramp_epochs` | ablation A15 `sat-ss` |
| 41 | **Self-critical sequence training (SCST)**: REINFORCE fine-tuning on CIDEr with greedy baseline, starting from the best Model B checkpoint | 5 | EXTRA-1 | **measured** (greedy baseline collapsed; 5-sample mean baseline +0.072 CIDEr over its start) | `scst: true` in `src/train.py`; CIDEr-D reward `src/cider.py` (matches pycocoevalcap) | rows `tf3-ft-scst`, `tf3-ft-scst-mean` |
| 42 | BLEU/METEOR/ROUGE/CIDEr metrics, and their limits (CIDEr vs human judgement discussion) | 5 | CORE | metrics **measured** (METEOR works on the node); discussion todo | `src/evaluate.py` | README |
| 43 | ONNX export of encoder + decoder step | beyond | CORE | **measured** (fp32 captions identical to PyTorch on 200/200 test images) | `scripts/export_onnx.py` | `results/onnx_export.json` |
| 44 | Post-training **int8 dynamic quantisation**; size + latency + CIDEr before/after | beyond | CORE | **measured** (401 → 109 MB, 210 → 91 ms, CIDEr 0.870 → 0.868) | `scripts/export_onnx.py --quantize-only` | `results/onnx_export.json` |
| 45 | **Knowledge distillation**: small Transformer (2 layers, d=256) trained to match the best model's soft outputs; size/speed vs CIDEr | beyond | EXTRA-2 | **measured** (`tf2-small-distill`) | `distill_from`, `distill_alpha`, `distill_temperature` | row `tf2-small-distill` |
| 46 | **Ensembling**: average log-probs of the 3 seeds at decode time | beyond | EXTRA-1 | todo (approved; decode only) | `decode.py ensemble` | row "tf3-ft ×3 ensemble" |
| 47 | Checkpoint averaging (last 3 epochs) | beyond | EXTRA-1 | todo (approved; decode only) | `scripts/avg_ckpt.py` | row |
| 48 | Browser demo (ONNX Runtime Web) with per-word attention heatmaps | beyond | CORE | done (runs locally; screenshots in README) | `demo/` | `docs/screenshots/` |

Generated from [TECHNIQUES.md](TECHNIQUES.md) and [docs/techniques_status.md](docs/techniques_status.md). *measured* = has a result in `results/`.
<!-- END techniques -->

</details>

## Ablations

*Generated from [`results/summary.csv`](results/summary.csv).* Test split, beam search k = 3; each change is
made to the model named in "Reference" and nothing else (configs in [`configs/`](configs/)).

<!-- BEGIN ablations -->
| Id | Change | Run | Reference | CIDEr | Δ CIDEr | BLEU-4 | Δ BLEU-4 | Reference seed sd (CIDEr) |
|---|---|---|---|---|---|---|---|---|
| A1 | λ_att = 0 (no doubly stochastic regulariser) | `sat-nolambda` (1 seed) | `sat-frozen` | 0.6127 | +0.0051 | 0.2366 | +0.0008 | 0.0108 (3 seeds) |
| A2 | no gate β | `sat-nobeta` (1 seed) | `sat-frozen` | 0.6149 | +0.0073 | 0.2464 | +0.0106 | 0.0108 (3 seeds) |
| A3 | random-init encoder, trained from scratch (no transfer) | `sat-scratch` (1 seed) | `sat-frozen` | 0.2637 | -0.3439 | 0.1276 | -0.1082 | 0.0108 (3 seeds) |
| A4 | RMSprop instead of Adam | `sat-rmsprop` (1 seed) | `sat-frozen` | 0.6110 | +0.0034 | 0.2362 | +0.0004 | 0.0108 (3 seeds) |
| A4b | SGD + momentum instead of Adam | `sat-sgd` (1 seed) | `sat-frozen` | 0.5913 | -0.0163 | 0.2249 | -0.0109 | 0.0108 (3 seeds) |
| A5 | GloVe-300 embeddings, frozen | `sat-glove-frozen` (1 seed) | `sat-frozen` | 0.6221 | +0.0145 | 0.2420 | +0.0062 | 0.0108 (3 seeds) |
| A5b | GloVe-300 embeddings, fine-tuned | `sat-glove-ft` (1 seed) | `sat-frozen` | 0.6151 | +0.0075 | 0.2416 | +0.0058 | 0.0108 (3 seeds) |
| A14 | GRU instead of LSTM | `sat-gru` (1 seed) | `sat-frozen` | 0.5946 | -0.0130 | 0.2305 | -0.0053 | 0.0108 (3 seeds) |
| A15 | scheduled sampling (up to 0.25) | `sat-ss` (1 seed) | `sat-frozen` | 0.6040 | -0.0036 | 0.2401 | +0.0043 | 0.0108 (3 seeds) |
| #27 | image augmentation, fine-tuned encoder | `sat-ft-aug` (1 seed) | `sat-ft` | 0.6381 | -0.0012 | 0.2487 | +0.0007 | 0.0113 (3 seeds) |
| A11 | gradual unfreezing (+layer3 at epoch 3) | `sat-ft-unfreeze` (1 seed) | `sat-ft` | 0.6349 | -0.0044 | 0.2400 | -0.0080 | 0.0113 (3 seeds) |
| A6 | sinusoidal instead of learned positions | `tf3-sinpos` (1 seed) | `tf3-frozen` | 0.5529 | -0.0191 | 0.2150 | -0.0083 | 0.0056 (3 seeds) |
| A6b | no weight tying | `tf3-notie` (1 seed) | `tf3-frozen` | 0.5519 | -0.0201 | 0.2146 | -0.0087 | 0.0056 (3 seeds) |
| A7 | post-LN and no warmup | `tf3-postln-nowarmup` (1 seed) | `tf3-frozen` | 0.5728 | +0.0008 | 0.2204 | -0.0029 | 0.0056 (3 seeds) |
| A8 | no label smoothing | `tf3-nols` (1 seed) | `tf3-frozen` | 0.5674 | -0.0046 | 0.2149 | -0.0084 | 0.0056 (3 seeds) |
| A9 | default PyTorch init | `tf3-definit` (1 seed) | `tf3-frozen` | 0.4846 | -0.0874 | 0.1879 | -0.0354 | 0.0056 (3 seeds) |
| A10 | 25 % of training images | `tf3-frac25` (1 seed) | `tf3-frozen` | 0.4102 | -0.1618 | 0.1632 | -0.0601 | 0.0056 (3 seeds) |
| A10b | 50 % of training images | `tf3-frac50` (1 seed) | `tf3-frozen` | 0.4791 | -0.0929 | 0.1859 | -0.0374 | 0.0056 (3 seeds) |
| A12 | ResNet-50 features | `tf3-r50` (1 seed) | `tf3-frozen` | 0.5619 | -0.0101 | 0.2205 | -0.0028 | 0.0056 (3 seeds) |
| A12b | CLIP ViT-B/16 patch features | `tf3-clip` (3 seeds) | `tf3-frozen` | 0.7786 | +0.2067 | 0.2838 | +0.0605 | 0.0056 (3 seeds) |
| A13 | auxiliary tag-prediction head (weight 0.5) | `tf3-aux` (1 seed) | `tf3-frozen` | 0.5934 | +0.0214 | 0.2366 | +0.0133 | 0.0056 (3 seeds) |
| #45 | 2-layer d=256 student distilled from tf3-frozen | `tf2-small-distill` (1 seed) | `tf3-frozen` | 0.5825 | +0.0105 | 0.2302 | +0.0069 | 0.0056 (3 seeds) |
| #41 | SCST, 5 samples, mean-of-others baseline | `tf3-ft-scst-mean` (1 seed) | `tf3-ft` | 0.7021 | +0.0869 | 0.2620 | +0.0322 | 0.0132 (3 seeds) |
| #41b | SCST (as #41) on CLIP features | `tf3-clip-scst-mean` (1 seed) | `tf3-clip` | 0.8630 | +0.0844 | 0.3148 | +0.0310 | 0.0119 (3 seeds) |

Δ = run minus the reference's mean over its seeds. Most ablations have 1 seed: a Δ smaller than about 2 × the reference's seed sd is within seed noise and is not evidence of an effect.
<!-- END ablations -->

## Error analysis

The 100 test images with the lowest CIDEr for the CLIP model (seed 0) are in
[`results/error_analysis.csv`](results/error_analysis.csv), with the generated caption and the 5 references.
The `category` column is to be filled in by hand (PROJECT_SPEC.md Phase 8); the counts per category will go here.

## Attention examples

*Generated.*

<!-- BEGIN attention -->
From [`2026-12-14_sat-ft_s2`](results/runs/2026-12-14_sat-ft_s2/) (test images, beam search; one panel per generated word, its 14 × 14 attention map upsampled over the image, one colour scale per image).

**1056338697_4f7d7ce270.jpg**  
Generated: *a woman in a blue shirt is standing in front of a crowd*  
Reference: *a blond woman in a blue shirt appears to wait for a ride*

![attention for 1056338697_4f7d7ce270](results/figures/attention_2026-12-14_sat-ft_s2_1056338697_4f7d7ce270.png)

**106490881_5a2dd9b7bd.jpg**  
Generated: *a young boy in shorts and a blue shirt is jumping into the water*  
Reference: *a boy in his blue swim shorts at the beach*

![attention for 106490881_5a2dd9b7bd](results/figures/attention_2026-12-14_sat-ft_s2_106490881_5a2dd9b7bd.png)

**1082379191_ec1e53f996.jpg**  
Generated: *a man and a woman sitting on a bench in front of a lake*  
Reference: *a lady and a man with no shirt sit on a dock*

![attention for 1082379191_ec1e53f996](results/figures/attention_2026-12-14_sat-ft_s2_1082379191_ec1e53f996.png)
<!-- END attention -->

## What didn't work

- **Missing packages on the GPU node.** `pycocoevalcap` and later `matplotlib` were installed on the laptop but
  not listed in `requirements.txt`. The first S2 attempt crashed at the first validation; `sat-frozen` then
  finished training but crashed while drawing heatmaps. Fix: a test that imports every library the code uses,
  run on the node before any run is queued ([tests/test_imports.py](tests/test_imports.py)).
- **Re-evaluation of `sat-frozen`.** It was trained at commit `5113a2e`; its final evaluation was re-run from the
  saved checkpoints at `a60f5f0`, whose only code change skips training for a run that had already finished.
  Its `metrics.json` records the evaluation commit; see
  [NOTE.md](results/runs/2026-12-14_sat-frozen_s0/NOTE.md).
- **The spec's attention regulariser (sum over 196 positions, λ = 1)** dwarfed the caption loss and pushed
  attention towards uniform in a small local test; replaced by the mean
  ([experiment](results/experiments/2026-12-14_att-reg-subset/README.md)).
- **Wrong PyTorch build on the node.** The newest PyTorch wheel needed a newer NVIDIA driver than the node had,
  so the GPU was invisible; setup now installs the build matching the driver's CUDA version and stops if no GPU
  is found.
- **SCST with a greedy baseline collapsed** (`tf3-ft-scst`). With one sampled caption per image, scored
  against the greedy caption, sampled captions scored far lower (training CIDEr-D 0.16 vs 0.50), so almost every
  update pushed probabilities down; validation CIDEr fell after the first epoch and collapsed at epoch 8 (test
  CIDEr 0.486, below its 0.630 starting point). Fixed in `tf3-ft-scst-mean`: 5 samples per image, each compared
  with the mean reward of the other 4 (Luo 2020), and the starting model is scored first as epoch 0 so SCST can
  only be selected if it improves on it.
- **The T7 drive disconnected during a session.** The auto-fetch loop kept running in a folder that no longer
  existed and fetched nothing for about 40 minutes (the runs were safe on the node). It now re-enters the
  project folder every round and pushes any commit left unpushed by a network drop.
- **Kaggle as the GPU platform.** Runs waited in Kaggle's queue for over an hour without starting; training
  moved to rented E2E Networks nodes. The Kaggle scripts are kept as a backup.

## Limitations

- **Coarse attention grid.** At 256 × 256 input, ResNet-101's last block produces an 8 × 8 grid; pooling it
  to 14 × 14 interpolates rather than adds detail, so the ResNet models' heatmaps are coarse. CLIP's grid is a
  true 14 × 14 (16-pixel patches), but each patch still covers a large part of the photo.
- **Heatmaps are not explanations.** They show the last layer's cross-attention, averaged over heads; the
  word can also depend on earlier layers and on the words already written.
- **Demo vs Python.** The browser resizes photos with canvas scaling, not torchvision's resize, so a caption in
  the demo can occasionally differ from the one in `results/`. The demo is not hosted online yet; it runs locally.
- **Small dataset, few seeds.** Flickr8k has 6,000 training images. The 5 main models and the CLIP model have
  3 seeds; ablations and SCST have 1 seed, so their paired tests cover test-set sampling error but not
  seed-to-seed variance.
- **Metrics.** BLEU and CIDEr reward n-gram overlap with 5 references; a correct caption worded differently
  scores low, and they do not measure factual correctness (e.g. the first attention example above says
  "a man" where the references say "a blond woman").
- **Pretrained encoder.** ImageNet features carry ImageNet's biases; only `layer4` is ever fine-tuned.
- **No flip augmentation.** Turned off for comparability (frozen runs use cached features) and because flips
  contradict "left/right" in captions.
- **Not like-for-like with the paper.** Different encoder (ResNet-101 vs VGG), preprocessing and training
  details.

## Written by me vs library

| Written in this project | From a library |
|---|---|
| Caption cleaning, vocabulary, Karpathy-split loading, datasets, padding/collate ([src/data.py](src/data.py)) | PyTorch (tensors, autograd, `nn.LSTMCell`, `nn.Linear`, optimisers, AMP) |
| Soft attention, gate β, Show-Attend-Tell decoder, baseline decoder, attention regulariser ([src/models/](src/models/)) | torchvision ResNet-101 architecture and ImageNet weights |
| Training loop: early stopping, LR decay, checkpoint/resume, fine-tune from checkpoint ([src/train.py](src/train.py)) | `pycocoevalcap` metric implementations (BLEU, METEOR, ROUGE-L, CIDEr) |
| Greedy and beam search with length normalisation and no-repeat ([src/decode.py](src/decode.py)) | matplotlib (figures), Pillow (image loading), NumPy |
| Feature caching with a self-check ([src/features.py](src/features.py)) | Kaggle CLI (dataset download) |
| GPU-node tooling: setup, run queue with dependencies and GPU slots, fetch + verification ([scripts/](scripts/)) | rsync, tmux, zstd |
| Statistics: per-image CIDEr-D, paired bootstrap, Holm correction ([scripts/bootstrap_ci.py](scripts/bootstrap_ci.py), [src/cider.py](src/cider.py)) | NumPy |
| ONNX export wrappers, int8 check against PyTorch ([scripts/export_onnx.py](scripts/export_onnx.py)) | `torch.onnx`, ONNX Runtime quantisation |
| Browser demo: page, preprocessing, beam search ported to JavaScript, heatmaps ([demo/](demo/)) | ONNX Runtime Web (wasm), CLIP weights via Hugging Face `transformers` |
| Tests ([tests/](tests/)) | pytest |

## Reproduce

```bash
# 1. Laptop: environment and data
python3 -m venv ~/venvs/captioning && source ~/venvs/captioning/bin/activate
pip install -r requirements.txt kaggle            # Kaggle API key in ~/.kaggle/kaggle.json
kaggle datasets download adityajn105/flickr8k -p data/flickr8k --unzip
kaggle datasets download shtvkumar/karpathy-splits -f dataset_flickr8k.json -p data/karpathy
python scripts/make_small_subset.py               # 200-image subset for tests
python -m src.data --data data                    # split counts and vocabulary size
pytest -q

# 2. GPU node session (node address in configs/env.local.json: {"e2e_host": "root@<ip>"})
scripts/remote_setup.sh                           # packages, code, PyTorch for the node's CUDA, data, features
scripts/remote_run.sh configs/2026-12-14_sat-frozen_s0.json \
                      configs/2026-12-14_baseline-frozen_s0.json \
                      configs/2026-12-14_sat-ft_s0.json   # queued on the node; sat-ft waits for sat-frozen
scripts/remote_status.sh                          # progress, GPU use

# 3. Fetch, verify, commit, push (also regenerates this README's tables), then close the session
scripts/remote_fetch.sh 2026-12-14_sat-frozen_s0
scripts/remote_end_session.sh                     # prints "Safe to delete the node now."

# 4. Statistics, figures, demo (after all runs are fetched)
python scripts/decode_test.py                     # per-image test captions from each checkpoint
python scripts/bootstrap_ci.py                    # seed CIs and paired tests
python scripts/make_figures.py                    # figures in results/figures/
python scripts/export_onnx.py                     # ONNX fp32 + int8 for the demo, checked against PyTorch
python3 -m http.server 8000 -d demo               # open http://localhost:8000
```

Single run without the node tooling: `python -m src.train --config configs/<id>.json --data <data dir> --out <dir>`.

## References

- K. Xu et al., "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention," ICML 2015.
- O. Vinyals et al., "Show and Tell: A Neural Image Caption Generator," CVPR 2015.
- A. Karpathy and L. Fei-Fei, "Deep Visual-Semantic Alignments for Generating Image Descriptions," CVPR 2015 (data split).
- M. Hodosh, P. Young and J. Hockenmaier, "Framing Image Description as a Ranking Task," JAIR 2013 (Flickr8k).
- K. He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
- A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017.
- K. Papineni et al., "BLEU: a Method for Automatic Evaluation of Machine Translation," ACL 2002.
- R. Vedantam, C. L. Zitnick and D. Parikh, "CIDEr: Consensus-based Image Description Evaluation," CVPR 2015.
- S. Banerjee and A. Lavie, "METEOR," ACL Workshop 2005; C.-Y. Lin, "ROUGE," ACL Workshop 2004.
- A. Radford et al., "Learning Transferable Visual Models From Natural Language Supervision," ICML 2021 (CLIP).
- S. Rennie et al., "Self-critical Sequence Training for Image Captioning," CVPR 2017 (SCST).
- R. Luo, "A Better Variant of Self-Critical Sequence Training," arXiv:2003.09971, 2020 (mean-of-others baseline).
- J. Pennington, R. Socher and C. Manning, "GloVe: Global Vectors for Word Representation," EMNLP 2014.
- ONNX Runtime and ONNX Runtime Web, https://onnxruntime.ai.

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
ResNet and CLIP weights, keep their own licences and terms of use; they are not covered by this licence and are
not included in the repository.
