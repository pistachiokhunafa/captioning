// Demo page: load the two ONNX graphs, caption a photo with beam search, show per-word attention heatmaps.
// Models are produced by scripts/export_onnx.py into demo/model/ (int8 by default; ?fp32 for the fp32 pair).
import { beamSearch } from "./beam.js";

const $ = id => document.getElementById(id);
const status = msg => { $("status").textContent = msg; };
const fp32 = new URLSearchParams(location.search).has("fp32");
const files = fp32 ? ["model/encoder.onnx", "model/decoder.onnx"] : ["model/encoder.int8.onnx", "model/decoder.int8.onnx"];

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let encoder, decoder, itos, pre, current = null;

async function load() {
  [pre, itos] = await Promise.all([fetch("model/preprocess.json").then(r => r.json()),
                                   fetch("model/vocab.json").then(r => r.json())]);
  const opts = { executionProviders: ["wasm"] };
  [encoder, decoder] = await Promise.all(files.map(f => ort.InferenceSession.create(f, opts)));
  $("modelinfo").textContent = `Model: ${pre.run} (${fp32 ? "fp32" : "int8"}), beam ${pre.beam_size}, ` +
    `length penalty ${pre.length_penalty}. ${fp32 ? "" : "Add ?fp32 to the URL for the full-precision model."}`;
  status("Ready. Choose a photo.");
}

// Whole image resized to 224 x 224 (no crop), RGB in [0, 1], CLIP mean/std, CHW float32.
function preprocess(img) {
  const s = pre.image_size;
  const c = new OffscreenCanvas(s, s);
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, s, s);
  const rgba = g.getImageData(0, 0, s, s).data;
  const out = new Float32Array(3 * s * s);
  for (let i = 0; i < s * s; i++)
    for (let ch = 0; ch < 3; ch++)
      out[ch * s * s + i] = (rgba[4 * i + ch] / 255 - pre.mean[ch]) / pre.std[ch];
  return new ort.Tensor("float32", out, [1, 3, s, s]);
}

async function caption(img) {
  status("Captioning…");
  const t0 = performance.now();
  const { memory } = await encoder.run({ images: preprocess(img) });
  const per = memory.data.length;                        // 196 * d for one image
  const step = async tokens => {
    const live = tokens.length, T = tokens[0].length;
    const ids = new BigInt64Array(live * T);
    tokens.forEach((seq, r) => seq.forEach((w, j) => { ids[r * T + j] = BigInt(w); }));
    const mem = new Float32Array(live * per);
    for (let r = 0; r < live; r++) mem.set(memory.data, r * per);
    const out = await decoder.run({ tokens: new ort.Tensor("int64", ids, [live, T]),
                                    memory: new ort.Tensor("float32", mem, [live, ...memory.dims.slice(1)]) });
    const V = out.logp.dims[1], N = out.attention.dims[1];
    return { logp: [...Array(live).keys()].map(r => out.logp.data.slice(r * V, (r + 1) * V)),
             att: [...Array(live).keys()].map(r => out.attention.data.slice(r * N, (r + 1) * N)) };
  };
  const { words, att } = await beamSearch(step, { k: pre.beam_size, maxLen: pre.max_len,
    lengthPenalty: pre.length_penalty, blockRepeat: pre.block_repeat, start: pre.start, end: pre.end });
  status(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
  return { words: words.map(w => itos[w]), att };
}

function draw(img) {
  const stage = $("stage"), max = 448;
  const scale = Math.min(max / img.width, max / img.height);
  const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
  stage.style.width = `${w}px`; stage.style.aspectRatio = `${w} / ${h}`;
  for (const id of ["img", "heat"]) { $(id).width = w; $(id).height = h; }
  $("img").getContext("2d").drawImage(img, 0, 0, w, h);
  $("heat").getContext("2d").clearRect(0, 0, w, h);
}

// One colour scale per image (as src/visualize.py): 0 .. max attention over all words of the caption.
function heatmap(a, vmax) {
  const n = pre.grid, small = new OffscreenCanvas(n, n), g = small.getContext("2d");
  const im = g.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const v = Math.min(1, a[i] / vmax);
    im.data[4 * i] = 255; im.data[4 * i + 1] = Math.round(220 * (1 - v)); im.data[4 * i + 2] = 0;
    im.data[4 * i + 3] = Math.round(200 * v);
  }
  g.putImageData(im, 0, 0);
  const heat = $("heat"), hg = heat.getContext("2d");
  hg.clearRect(0, 0, heat.width, heat.height);
  hg.imageSmoothingEnabled = true;
  hg.drawImage(small, 0, 0, heat.width, heat.height);
}

function show({ words, att }) {
  const box = $("caption");
  box.replaceChildren();
  const vmax = Math.max(...att.map(a => Math.max(...a)));
  words.forEach((w, i) => {
    const b = document.createElement("button");
    b.textContent = w;
    b.onclick = () => {
      const on = !b.classList.contains("on");
      box.querySelectorAll("button").forEach(x => x.classList.remove("on"));
      if (on) { b.classList.add("on"); heatmap(att[i], vmax); }
      else $("heat").getContext("2d").clearRect(0, 0, $("heat").width, $("heat").height);
    };
    box.append(b);
  });
}

async function handle(file) {
  if (!file || !file.type.startsWith("image/") || !encoder) return;
  const img = await createImageBitmap(file);
  current = file;
  draw(img);
  $("caption").replaceChildren();
  const result = await caption(img);
  if (current === file) show(result);
}

$("file").onchange = e => handle(e.target.files[0]);
const drop = document.body;
drop.ondragover = e => { e.preventDefault(); $("drop").classList.add("over"); };
drop.ondragleave = () => $("drop").classList.remove("over");
drop.ondrop = e => { e.preventDefault(); $("drop").classList.remove("over"); handle(e.dataTransfer.files[0]); };

load().catch(e => status(`Could not load the model: ${e.message}. Run scripts/export_onnx.py first, ` +
                         "and serve this folder over http (see demo/README.md)."));
