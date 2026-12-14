# PLAN_E2E.md — New compute plan: E2E Networks GPU over SSH (replaces Kaggle)

This file overrides the Kaggle parts of PROJECT_SPEC.md (section 7 and the "Runs on" column of section 9).
Everything else in PROJECT_SPEC.md (models, data, tests, metrics, run ids, README) stays the same.

---

## 1. Why and the one rule

Kaggle's queue is too slow. Training now runs on an **E2E Networks NVIDIA L40S (48 GB)** node over SSH,
paid from my ₹2,000 free infra credit (~₹110/hr incl. GST ≈ 18 hours total).

**The one rule: a node exists only while something is running on it.**
- Claude Code never creates or deletes E2E nodes. It tells me when a session is ready to start, and I create
  the node in MyAccount and paste the IP.
- At the end of every session Claude Code fetches everything, verifies it is on the T7 and pushed to GitHub,
  then tells me: "Safe to delete the node now." I delete it in MyAccount → Nodes → Delete.
- Before each session, print the estimated GPU time and the credit it will use.

---

## 2. Connection details

| Item | Value |
|---|---|
| SSH key | `~/.ssh/e2e_ed25519` (already added in E2E MyAccount as `vishal-macbook-m2`) |
| User | `root` (fall back to `ubuntu` if refused) |
| Host | given by me each session → store in `configs/env.json` as `e2e_host` (not committed if it changes often; use `configs/env.local.json`, add to .gitignore) |
| Remote project dir | `/root/captioning` |
| Remote data dir | `/root/data` (Flickr8k, Karpathy split, cached features) |
| Remote outputs | `/root/captioning/outputs/<run-id>/` |
| SSH options | `-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=60` |

Each new node gets a new host key; that's expected. Never disable host-key checking globally.

---

## 3. Scripts to write (replace the Kaggle launch/fetch flow; keep Kaggle scripts as backup)

### `scripts/remote_setup.sh`
1. `nvidia-smi` and print GPU name, driver, CUDA version.
2. Install system packages: `tmux rsync default-jre` (Java for METEOR).
3. rsync the repo at the current pushed commit to `/root/captioning` (exclude data/, checkpoints/,
   kaggle_outputs/, .git is fine to include so the commit is known).
4. Create a venv or use the image's Python; `pip install -r requirements.txt`.
5. Copy `~/.kaggle/kaggle.json` to the node (chmod 600) and download Flickr8k + the Karpathy split into
   `/root/data` with the Kaggle CLI. Delete kaggle.json from the node at the end of the session.
6. If `/root/data/features` is missing, run feature caching (Phase 2) on the node.
7. Print a one-line "setup OK" summary with timing.

Target: setup ≤ 15 minutes on a fresh node.

### `scripts/remote_run.sh <config> [<config> ...]`
- Refuse if the working tree is dirty or main is not pushed; run pytest locally first.
- rsync code to the node (current commit).
- Start each config in its **own tmux session** named after the run id:
  `python -m src.train --config ... --data /root/data --out /root/captioning/outputs/<run-id>`
- Up to **4 runs in parallel** on the L40S. Before starting each extra run, check `nvidia-smi`; don't start
  another if used memory > 40 GB.
- Print the tmux session names and how to watch them.

### `scripts/remote_status.sh`
- List tmux sessions, tail the last 5 lines of each run's log, show `nvidia-smi` memory/utilisation.

### `scripts/remote_fetch.sh <run-id> [...]`
1. rsync `/root/captioning/outputs/<run-id>/` → `kaggle_outputs/<run-id>/` on the T7 (rename folder to
   `remote_outputs/` and add to .gitignore).
2. Move `*.pt` to `checkpoints/<run-id>/`; copy small result files to `results/runs/<run-id>/`.
3. `scripts/update_summary.py`; pytest; commit `run <id>: CIDEr x, BLEU-4 y`; push.
4. Verify: file counts match, checkpoint sizes match, `git status` clean, push succeeded.

### `scripts/remote_end_session.sh`
- Fetch every finished run, confirm nothing is still running (or list what is), delete kaggle.json on the
  node, print total session time and estimated credit used, then print: **"Safe to delete the node now."**

Training code requirements (already in spec, re-check): save `last.pt` + `metrics.json` every epoch so a lost
node loses at most one epoch; use **bf16 autocast** on the L40S (no GradScaler needed).

---

## 4. Session plan (≈ 4 sessions, ≈ 10–13 GPU-hours, ≈ ₹1,100–1,450)

| Session | When | What runs on the node | Est. node time |
|---|---|---|---|
| **S1** | After Phase 1 (data.py + tests) is done on the Mac | remote_setup.sh; smoke test (GPU name + commit); Phase 2 feature caching → keep a tar of features on the T7 so later sessions just upload it | ~45 min |
| **S2** | After Phase 3–4 code works on the Mac (Model A, beam search, evaluate, overfit tests pass) | `sat-frozen_s0`, `baseline-frozen_s0`, `sat-ft_s0` in parallel; full evaluation | ~2–3 h |
| **S3** | After Phase 6 code works on the Mac (Transformer + tests) | `tf3-frozen_s0`, `tf3-ft_s0`, plus seeds 1–2 of `baseline-frozen`, `sat-frozen` in parallel | ~3–4 h |
| **S4** | Right after S3 results look sane | remaining seeds (`sat-ft`, `tf3-frozen`, `tf3-ft` × s1, s2) + all 8 ablations + decoding sweep, 4 at a time | ~4–5 h |

Between sessions all work (coding, tests, debugging, analysis, demo) happens on the Mac — no node running.

Speed-ups:
- After S1, upload cached features from the T7 (`rsync` ~6.4 GB) instead of recomputing; compare speed with
  re-downloading images + recomputing and use the faster.
- Batch as many independent runs as fit into one session.
- If a session will run > 3 h unattended, tell me the expected finish time so I can come back and delete.

---

## 4b. Session plan, updated 2026-12-14 (after S2; includes TECHNIQUES.md)

Measured on the L4 in S2: SAT frozen ≈ 12 min per run (65 s/epoch, early stop ≈ epoch 13), baseline ≈ 4 min,
`sat-ft` (5 image epochs) ≈ 12 min, setup ≈ 8 min (features upload 3.5 min; recomputing them takes ≈ 75 s, so
later sessions recompute). Transformer times are not measured yet (TECHNIQUES.md estimates used). Runs are
packed 2 at a time on an L4 (4 on an L40S). **EXTRA = approved to build, but ask before running.**

| Session | When | Runs (2 at a time on an L4) | Est. node time | ≈ ₹ at 49/h |
|---|---|---|---|---|
| **S1** ✅ | done | setup, smoke, R101 feature caching | 19 min measured | 16 |
| **S2** ✅ | done | `baseline-frozen_s0`, `sat-frozen_s0`, `sat-ft_s0` | 62 min measured | 51 |
| **S3** | Phase 3 CORE flags + Phase 6 Transformer done on the Mac | R50 feature caching (#25); LR range test (#6); `tf3-frozen_s0` → `tf3-ft_s0`; seeds 1–2 of `baseline-frozen`, `sat-frozen` | ≈ 1–1.5 h | ≈ 50–75 |
| S3 + EXTRA-1 | ask first | random hparam search, 8 short Model B trials (#13) | + ≈ 0.5 h | + ≈ 25 |
| **S4** | S3 results look sane | seeds 1–2 of `sat-ft`, `tf3-frozen`, `tf3-ft`; CORE ablations A1–A10, A12 (R50) | ≈ 3–4 h | ≈ 150–200 |
| S4 + EXTRA-2 | ask first | CLIP ViT-B/16 feature caching + A12-CLIP, A11 gradual unfreezing, A14 GRU, distilled-small | + ≈ 1 h | + ≈ 50 |
| S4 + EXTRA-3 | ask first | A13 aux tag head, A15 scheduled sampling | + ≈ 0.5 h | + ≈ 25 |
| **S5** (EXTRA-1, ask first) | best Model B checkpoint exists | SCST on `tf3-ft` (#41) | ≈ 1.5 h | ≈ 75 |
| Mac only | any time | decoding sweep, seed ensemble (#46), checkpoint averaging (#47), Grad-CAM figures (#29): decode/inference only, run on the Mac to save credit | – | 0 |

Rough remaining total: CORE ≈ 4.5–5.5 h (≈ ₹220–270); all EXTRA ≈ 3.5 h (≈ ₹175). Spent so far (S1+S2):
≈ 81 min measured (≈ ₹66; the E2E bill also includes node creation/deletion minutes). TECHNIQUES.md's own
estimates are higher (CORE ablations 8–9 L4-hours); the exact list, hours and ₹ are shown before each session.

## 5. Updated phase table

| Phase | Where | Notes |
|---|---|---|
| 0 | Mac | Kaggle smoke run cancelled; E2E smoke test happens in S1 |
| 1 | Mac | data.py + tests + 200-image local subset |
| 2 | **S1** | feature caching on L40S |
| 3–4 | Mac → **S2** | write + test locally, train in S2 |
| 5 | **S2** | baseline + fine-tune |
| 6 | Mac → **S3** | Transformer |
| 7 | **S3 + S4** | seeds + ablations |
| 8–9 | Mac | stats, figures, error analysis, ONNX, demo, README |

---

## 6. Immediate actions for Claude Code

1. Stop the background Kaggle queue script; cancel any queued/running `captioning-run` versions via the
   Kaggle CLI if possible (otherwise tell me which to cancel in the browser).
2. Add this file to the repo root, add a line to CLAUDE.md: "Compute: follow PLAN_E2E.md (E2E over SSH);
   Kaggle is backup only." Update section 7 of PROJECT_SPEC.md to point here.
3. Write the five scripts above + tests for anything testable locally (e.g. run-id parsing, summary update).
4. Continue Phase 1 on the Mac.
5. When Phase 1 is done, tell me: "Ready for session S1 — please create an L40S node and paste its IP."
