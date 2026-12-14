#!/usr/bin/env bash
# Run several configs one after another on the Kaggle notebook: launch (waiting while Kaggle's
# GPU session limit is reached), wait for the run to finish, fetch + commit + push, then the next.
# Usage: scripts/queue_kaggle.sh configs/<id1>.json [configs/<id2>.json ...]
# Stops at the first real error (tests, dirty tree, failed run). Meant to run in the background;
# don't edit the repo while it runs, because launching needs a clean, pushed tree.
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo "usage: scripts/queue_kaggle.sh configs/<id>.json ..." >&2; exit 1; }

VENV="$HOME/venvs/captioning"
KAGGLE="$VENV/bin/kaggle"
log() { echo "$(date '+%F %T') $*"; }

for CONFIG in "$@"; do
  RUN_ID="$(basename "$CONFIG" .json)"

  # 1. Launch; retry while Kaggle's GPU sessions are all in use.
  while true; do
    OUT="$(scripts/launch_kaggle.sh "$CONFIG" 2>&1)"; CODE=$?
    if [ $CODE -eq 0 ]; then log "launched $RUN_ID"; break; fi
    if grep -qi "session count" <<<"$OUT"; then
      log "$RUN_ID: Kaggle GPU sessions full, retrying in 2 min"; sleep 120; continue
    fi
    if grep -qiE "could not resolve|timed out|connection (refused|reset)|max retries|network is unreachable" <<<"$OUT"; then
      log "$RUN_ID: network error, retrying in 2 min"; sleep 120; continue
    fi
    echo "$OUT"; log "$RUN_ID: launch failed, stopping the queue"; exit 1
  done
  KERNEL="$("$VENV/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["kernel"])' "kaggle_outputs/$RUN_ID.launch.json")"

  # 2. Wait for a final status (network errors just mean: check again later).
  while true; do
    STATUS="$("$KAGGLE" kernels status "$KERNEL" 2>&1 | tail -1)"
    grep -qiE 'status ".*(complete|error|cancel)' <<<"$STATUS" && break
    sleep 60
  done
  log "$RUN_ID: $STATUS"

  # 3. Fetch, commit, push.
  # Retry on network errors only (up to 10 times); any other failure stops the queue.
  for TRY in $(seq 1 10); do
    OUT="$(scripts/fetch_kaggle.sh "$RUN_ID" 2>&1)"; CODE=$?
    echo "$OUT"
    [ $CODE -eq 0 ] && break
    if [ "$TRY" -lt 10 ] && grep -qiE "could not resolve|timed out|connection (refused|reset)|max retries|network is unreachable|Kaggle unreachable" <<<"$OUT"; then
      log "$RUN_ID: network error while fetching, retrying in 2 min"; sleep 120; continue
    fi
    log "$RUN_ID: fetch failed, stopping the queue"; exit 1
  done
  log "$RUN_ID: done"
done
log "queue finished"
