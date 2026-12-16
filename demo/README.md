# Browser demo

Captions a photo entirely in the browser with ONNX Runtime Web and shows, for every word, where the model looked
(last-layer cross-attention of the Transformer decoder, averaged over heads, on CLIP's 14 × 14 patch grid).

Model: `2026-12-15_tf3-clip-scst-mean_s0`, a Transformer decoder on CLIP ViT-B/16 patch features, fine-tuned
with SCST (test CIDEr 0.863 in PyTorch). The page loads the int8 graphs by default (103 MB); add `?fp32` to the
URL for the fp32 graphs (401 MB), which give captions identical to PyTorch.

## Run it

```bash
python scripts/export_onnx.py          # once: writes demo/model/*.onnx (git-ignored) and checks them
python3 -m http.server 8000 -d demo    # then open http://localhost:8000
```

The page must be served over http (browsers do not load models from `file://`). The ONNX Runtime library is
loaded from the jsDelivr CDN, so the first load needs internet; the photo itself never leaves the page.

## Accuracy (from `results/onnx_export.json`, 200 test images)

| Graphs | CIDEr | Captions identical to PyTorch | Size |
|---|---|---|---|
| PyTorch fp32 | 0.870 | – | – |
| ONNX fp32 (`?fp32`) | 0.870 | 200 / 200 | 401 MB |
| ONNX int8 (default) | 0.856 | 100 / 200 | 103 MB |
| int8 decoder, fp32 encoder | 0.872 | 195 / 200 | 361 MB |

int8 dynamic quantisation of the CLIP encoder causes the whole loss; the int8 decoder alone loses nothing.

## Differences from the Python evaluation

- **Resizing.** Python uses torchvision's antialiased bilinear resize; the page uses the browser's canvas
  scaling, so pixels, and occasionally captions, can differ slightly.
- **Beam search.** `beam.js` is a line-by-line port of `src/decode.py` (beam 3, length penalty 0.7, no immediate
  repeats, at most 30 words). Ties between equal scores may be broken differently.
