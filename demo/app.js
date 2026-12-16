// Demo page: load the two ONNX graphs, caption a photo with beam search, show per-word attention heatmaps.
// Models are produced by scripts/export_onnx.py into demo/model/ (int8 by default; ?fp32 for the fp32 pair).
import { beamSearch } from "./beam.js";

const $ = id => document.getElementById(id);
const fp32 = new URLSearchParams(location.search).has("fp32");
const files = fp32 ? ["model/encoder.onnx", "model/decoder.onnx"] : ["model/encoder.int8.onnx", "model/decoder.int8.onnx"];
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

let encoder, decoder, itos, pre;
let photo = null, result = null, active = -1, pinned = -1, token = 0;
const GRID = 14;

function status(msg, { busy = false, error = false } = {}) {
  const el = $("status");
  el.className = "status" + (error ? " error" : "");
  el.innerHTML = (busy ? '<span class="spinner"></span>' : "") + msg;
}

// ---------------------------------------------------------------------------------------------- colours
const STOPS = [[0, 0, 4], [66, 10, 104], [147, 38, 103], [221, 81, 58], [252, 165, 10], [252, 255, 164]];  // inferno
function inferno(v) {
  const x = Math.max(0, Math.min(1, v)) * (STOPS.length - 1), i = Math.min(STOPS.length - 2, Math.floor(x)), f = x - i;
  return STOPS[i].map((c, k) => Math.round(c + f * (STOPS[i + 1][k] - c)));
}
function heatTexture(a, vmax, alpha = [0.18, 0.62]) {
  const small = new OffscreenCanvas(GRID, GRID), g = small.getContext("2d"), im = g.createImageData(GRID, GRID);
  for (let i = 0; i < GRID * GRID; i++) {
    const v = a[i] / vmax, [r, gg, b] = inferno(v);
    im.data.set([r, gg, b, Math.round(255 * (alpha[0] + alpha[1] * v))], 4 * i);
  }
  g.putImageData(im, 0, 0);
  return small;
}

// ---------------------------------------------------------------------------------------------- hero canvas
const canvas = $("hero-canvas"), ctx = canvas.getContext("2d");
function fit() {
  const dpr = Math.min(2, devicePixelRatio || 1), r = canvas.getBoundingClientRect();
  canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
  render();
}
// rectangle that covers the canvas with the photo (like object-fit: cover), biased to the right of the copy
function coverRect(w, h) {
  const s = Math.max(canvas.width / w, canvas.height / h), dw = w * s, dh = h * s;
  return [(canvas.width - dw) * 0.6, (canvas.height - dh) * 0.45, dw, dh];
}

let t0 = performance.now(), raf = 0;
function idleFrame(now) {
  const t = (now - t0) / 1000, W = canvas.width, H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  // attention field over a 14 x 14 grid on the right of the hero: two drifting Gaussian blobs
  const size = Math.min(H * 0.82, W * 0.55), x0 = W - size - W * 0.07, y0 = (H - size) * 0.48, cell = size / GRID;
  const bx = [7 + 4.5 * Math.sin(t * 0.21), 6 + 3.5 * Math.cos(t * 0.17 + 1)];
  const by = [6 + 4 * Math.cos(t * 0.19), 8 + 3.5 * Math.sin(t * 0.23 + 2)];
  for (let i = 0; i < GRID; i++)
    for (let j = 0; j < GRID; j++) {
      let v = 0;
      for (let k = 0; k < 2; k++) v += Math.exp(-((j - bx[k]) ** 2 + (i - by[k]) ** 2) / (k ? 7 : 11)) * (k ? 0.7 : 1);
      const [r, g, b] = inferno(Math.min(1, v));
      ctx.fillStyle = `rgba(${r},${g},${b},${0.08 + 0.72 * Math.min(1, v)})`;
      ctx.fillRect(x0 + j * cell + 1, y0 + i * cell + 1, cell - 2, cell - 2);
    }
  ctx.strokeStyle = "rgba(255,255,255,0.06)";
  ctx.strokeRect(x0, y0, size, size);
  if (!photo && !reduceMotion) raf = requestAnimationFrame(idleFrame);
}

function render() {
  cancelAnimationFrame(raf);
  if (!photo) { idleFrame(performance.now()); return; }
  const [x, y, w, h] = coverRect(photo.width, photo.height);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(photo, x, y, w, h);
  if (result && active >= 0) {
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = "high";
    ctx.drawImage(heatTexture(result.att[active], result.vmax), x, y, w, h);
  }
}
addEventListener("resize", fit);

// ---------------------------------------------------------------------------------------------- loading
async function fetchWithProgress(urls, onProgress) {
  const heads = await Promise.all(urls.map(u => fetch(u, { method: "HEAD" })));
  const total = heads.reduce((s, r) => s + Number(r.headers.get("content-length") || 0), 0);
  let loaded = 0;
  return Promise.all(urls.map(async u => {
    const res = await fetch(u);
    if (!res.ok) throw new Error(`${u}: HTTP ${res.status}`);
    const reader = res.body.getReader(), chunks = [];
    let n = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); n += value.length; loaded += value.length;
      onProgress(loaded, total);
    }
    const buf = new Uint8Array(n);
    let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    return buf;
  }));
}

async function load() {
  $("switch").href = fp32 ? "./" : "?fp32";
  $("switch").textContent = fp32 ? "Use the smaller int8 model (109 MB)" : "Use the full-precision model (401 MB)";
  [pre, itos] = await Promise.all([fetch("model/preprocess.json").then(r => r.json()),
                                   fetch("model/vocab.json").then(r => r.json())]);
  const bufs = await fetchWithProgress(files, (got, total) => {
    $("load-bar").style.width = `${total ? Math.round(100 * got / total) : 0}%`;
    $("load-label").textContent = `Loading the model · ${(got / 1e6).toFixed(0)} of ${(total / 1e6).toFixed(0)} MB`;
  });
  $("load-label").textContent = "Preparing the model…";
  const opts = { executionProviders: ["wasm"] };
  [encoder, decoder] = await Promise.all(bufs.map(b => ort.InferenceSession.create(b, opts)));
  $("loader").classList.add("done");
  $("modelinfo").textContent = `Running checkpoint ${pre.run} (${fp32 ? "fp32" : "int8 MatMul weights"}), ` +
    `beam ${pre.beam_size}, length penalty ${pre.length_penalty}, ${itos.length.toLocaleString()}-word vocabulary.`;
  if (photo) run(photo); else status("Model ready. Choose a photo, or drop one anywhere on the page.");
}

// ---------------------------------------------------------------------------------------------- model
function preprocess(img) {     // whole image -> 224 x 224 (no crop), CLIP mean/std, CHW float32
  const s = pre.image_size, c = new OffscreenCanvas(s, s), g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(img, 0, 0, s, s);
  const rgba = g.getImageData(0, 0, s, s).data, out = new Float32Array(3 * s * s);
  for (let i = 0; i < s * s; i++)
    for (let ch = 0; ch < 3; ch++) out[ch * s * s + i] = (rgba[4 * i + ch] / 255 - pre.mean[ch]) / pre.std[ch];
  return new ort.Tensor("float32", out, [1, 3, s, s]);
}

async function caption(img) {
  const { memory } = await encoder.run({ images: preprocess(img) });
  const per = memory.data.length;
  const step = async tokens => {
    const live = tokens.length, T = tokens[0].length, ids = new BigInt64Array(live * T);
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
  return { words: words.map(w => itos[w]), att, vmax: Math.max(...att.map(a => Math.max(...a))) };
}

// ---------------------------------------------------------------------------------------------- UI
function setActive(i) {
  active = i;
  document.querySelectorAll("[data-i]").forEach(el => el.classList.toggle("on", Number(el.dataset.i) === i));
  render();
}

function showResult() {
  const h1 = $("headline"), strip = $("strip");
  h1.className = "caption";
  h1.replaceChildren();
  strip.replaceChildren();
  const tw = 156, th = Math.round(tw * photo.height / photo.width);
  result.words.forEach((w, i) => {
    const s = document.createElement("span");
    s.className = "word"; s.textContent = (i === 0 ? w[0].toUpperCase() + w.slice(1) : w); s.dataset.i = i;
    s.onmouseenter = () => setActive(i);
    s.onmouseleave = () => setActive(pinned);
    s.onclick = () => { pinned = pinned === i ? -1 : i; setActive(pinned); };
    h1.append(s, " ");

    const t = document.createElement("button");
    t.className = "thumb"; t.dataset.i = i; t.title = `Where it looked for "${w}"`;
    const c = document.createElement("canvas");
    c.width = tw; c.height = th;
    const g = c.getContext("2d");
    g.drawImage(photo, 0, 0, tw, th);
    g.imageSmoothingEnabled = true;
    g.drawImage(heatTexture(result.att[i], result.vmax), 0, 0, tw, th);
    const label = document.createElement("span");
    label.textContent = w;
    t.append(c, label);
    t.onmouseenter = s.onmouseenter; t.onmouseleave = s.onmouseleave; t.onclick = s.onclick;
    strip.append(t);
  });
  h1.lastChild.remove();                                    // trailing space
  h1.append(".");
  $("eyebrow").textContent = "The model says";
  $("sub").textContent = "Hover a word, or a thumbnail below, to see where the model looked when it wrote it. Click to keep it on.";
  $("btn-label").textContent = "Try another photo";
}

async function run(img) {
  const mine = ++token;
  result = null; active = pinned = -1;
  $("strip").replaceChildren();
  $("eyebrow").textContent = "Reading your photo";
  $("headline").className = "";
  $("headline").innerHTML = "<span>Looking…</span>";
  if (!encoder) { status("Waiting for the model to finish loading…", { busy: true }); return; }
  status("Looking at the photo and writing a caption…", { busy: true });
  await new Promise(r => setTimeout(r, 30));
  const start = performance.now();
  try {
    const r = await caption(img);
    if (mine !== token) return;
    result = r;
    showResult();
    status(`Captioned in ${((performance.now() - start) / 1000).toFixed(1)} s, entirely on this device.`);
    render();
  } catch (e) {
    if (mine === token) status(`Captioning failed: ${e.message}`, { error: true });
  }
}

async function handle(file) {
  if (!file || !file.type.startsWith("image/")) return;
  photo = await createImageBitmap(file);
  render();
  run(photo);
  scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
}

// ?img=<url> captions that image on load and &word=<i> keeps word i highlighted (used for the README screenshots)
const qs = new URLSearchParams(location.search);
if (qs.get("img")) fetch(qs.get("img")).then(r => r.blob()).then(async b => {
  const bmp = await createImageBitmap(b);
  await ready;
  photo = bmp;
  render();
  await run(photo);
  if (result && qs.has("word")) { pinned = Math.min(result.words.length - 1, Number(qs.get("word"))); setActive(pinned); }
});

$("file").onchange = e => { handle(e.target.files[0]); e.target.value = ""; };
let depth = 0;
document.addEventListener("dragenter", e => { e.preventDefault(); depth++; document.body.classList.add("dragging"); });
document.addEventListener("dragover", e => e.preventDefault());
document.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; document.body.classList.remove("dragging"); } });
document.addEventListener("drop", e => {
  e.preventDefault(); depth = 0; document.body.classList.remove("dragging"); handle(e.dataTransfer.files[0]);
});

fit();
const ready = load().catch(e => {
  $("load-label").textContent = "Could not load the model";
  status(`${e.message}. Run scripts/export_onnx.py first and serve the demo folder over http (see demo/README.md).`,
         { error: true });
});
