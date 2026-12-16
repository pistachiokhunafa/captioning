// Beam search, a line-by-line port of src/decode.py beam_search (keep the two in step).
// Score = sum log p / len^lengthPenalty, len counting <end>. Immediate word repetition is blocked.
// step(tokens: number[][]) -> Promise<{logp: Float32Array[] (per beam, V), att: Float32Array[] (per beam, 196)}>
// tokens are the full prefixes incl. <start>, one per live beam.
// Returns {words: number[] (no <start>/<end>), att: Float32Array[] (one row per word)}.

export async function beamSearch(step, { k = 3, maxLen = 30, lengthPenalty = 0.7, blockRepeat = true,
                                         start = 1, end = 2 } = {}) {
  let scores = [0];
  let seqs = [[]];
  let atts = [[]];
  let prev = [start];
  const finished = [];

  for (let t = 0; t <= maxLen; t++) {
    const live = seqs.length;
    const { logp, att } = await step(seqs.map(s => [start, ...s]));
    const V = logp[0].length;
    for (let r = 0; r < live; r++) {
      if (blockRepeat && t > 0) logp[r][prev[r]] = -Infinity;
      if (t === maxLen) {                                   // out of room: only <end> is allowed
        const e = Math.max(logp[r][end], -1e4);
        logp[r].fill(-Infinity);
        logp[r][end] = e;
      }
    }
    // top 2k of scores[r] + logp[r][w] over all (r, w), highest first
    const want = Math.min(2 * k, live * V);
    const top = [];                                          // [score, flat] sorted descending
    for (let r = 0; r < live; r++) {
      const row = logp[r];
      for (let w = 0; w < V; w++) {
        const s = scores[r] + row[w];
        if (top.length < want) {
          top.push([s, r * V + w]);
          if (top.length === want) top.sort((a, b) => b[0] - a[0]);
        } else if (s > top[want - 1][0]) {
          let i = want - 1;
          while (i > 0 && top[i - 1][0] < s) i--;
          top.splice(i, 0, [s, r * V + w]);
          top.pop();
        }
      }
    }
    if (top.length < want) top.sort((a, b) => b[0] - a[0]);

    const newRows = [], newWords = [], newScores = [];
    for (const [s, flat] of top) {
      const row = Math.floor(flat / V), word = flat % V;
      if (s === -Infinity) break;
      if (word === end) {
        const words = seqs[row];
        finished.push([s / Math.pow(words.length + 1, lengthPenalty), words, [...atts[row], att[row]]]);
      } else {
        newRows.push(row); newWords.push(word); newScores.push(s);
      }
      if (newRows.length + finished.length >= k) break;     // each finished caption uses up one of the k beams
    }
    if (newRows.length === 0 || finished.length >= k) break;
    seqs = newRows.map((r, i) => [...seqs[r], newWords[i]]);
    atts = newRows.map(r => [...atts[r], att[r]]);
    prev = newWords;
    scores = newScores;
  }
  if (finished.length === 0) finished.push([scores[0] / Math.pow(seqs[0].length + 1, lengthPenalty), seqs[0], atts[0]]);
  let best = finished[0];
  for (const f of finished) if (f[0] > best[0]) best = f;
  return { words: best[1], att: best[2].slice(0, best[1].length) };
}
