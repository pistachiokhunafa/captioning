#!/usr/bin/env bash
# Download a finished Kaggle run, sort it into results/ and checkpoints/, update the summary, commit, push.
# Usage: scripts/fetch_kaggle.sh [run-id]   (default: the last launched run)
set -euo pipefail
cd "$(dirname "$0")/.."

VENV="$HOME/venvs/captioning"
PY="$VENV/bin/python"
KAGGLE="$VENV/bin/kaggle"
RUN_ID="${1:-$(cat kaggle_outputs/last_run 2>/dev/null || true)}"
[ -n "$RUN_ID" ] || { echo "No run id given and no kaggle_outputs/last_run." >&2; exit 1; }
LAUNCH="kaggle_outputs/$RUN_ID.launch.json"
[ -f "$LAUNCH" ] || { echo "No $LAUNCH: was $RUN_ID launched from this machine?" >&2; exit 1; }
json_get() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }
KERNEL="$(json_get "$LAUNCH" kernel)"
COMMIT="$(json_get "$LAUNCH" commit)"

# 1. Only continue on a final status (queued, running or a network error mean: wait).
STATUS="$("$KAGGLE" kernels status "$KERNEL" 2>&1 || true)"
echo "$STATUS"
if ! grep -qiE 'status ".*(complete|error|cancel)' <<<"$STATUS"; then
  echo "Run not finished (or Kaggle unreachable). Try again later." >&2; exit 1
fi

# 2. Download everything into the git-ignored kaggle_outputs/<run-id>/.
DL="kaggle_outputs/$RUN_ID"
mkdir -p "$DL"
"$KAGGLE" kernels output "$KERNEL" -p "$DL" -o
LOG="$(ls "$DL"/*.log 2>/dev/null | head -1 || true)"
if ! grep -qi complete <<<"$STATUS"; then
  echo "Run did not complete. End of the Kaggle log:" >&2
  [ -n "$LOG" ] && tail -40 "$LOG" >&2
  exit 1
fi

# Check the output belongs to this run and commit.
OUT="$DL/output"
[ -f "$OUT/metrics.json" ] || { echo "No $OUT/metrics.json. See $DL/." >&2; exit 1; }
GOT_ID="$(json_get "$OUT/metrics.json" run_id)"
GOT_COMMIT="$(json_get "$OUT/metrics.json" commit)"
[ "$GOT_ID" = "$RUN_ID" ] || { echo "Output is from run $GOT_ID, not $RUN_ID." >&2; exit 1; }
[ "$GOT_COMMIT" = "$COMMIT" ] || { echo "Output commit ${GOT_COMMIT:0:7} != launched ${COMMIT:0:7}." >&2; exit 1; }

# 3. Sort: weights to checkpoints/, everything else to results/runs/. Never overwrite.
DEST="results/runs/$RUN_ID"
[ ! -e "$DEST" ] || { echo "$DEST already exists. Not overwriting; download is in $DL/." >&2; exit 1; }
mkdir -p "$DEST"
rsync -a --exclude '*.pt' --exclude '*.pth' --exclude '._*' "$OUT/" "$DEST/"
[ -n "$LOG" ] && cp "$LOG" "$DEST/kaggle.log"
if [ -n "$(find "$OUT" \( -name '*.pt' -o -name '*.pth' \) -print -quit)" ]; then
  mkdir -p "checkpoints/$RUN_ID"
  find "$OUT" \( -name '*.pt' -o -name '*.pth' \) -exec mv -n {} "checkpoints/$RUN_ID/" \;
fi
echo "Results in $DEST:"; ls "$DEST"

# 4. Summary, tests, commit, push.
HEADLINE="$("$PY" scripts/update_summary.py "$DEST" | tail -1)"
"$PY" -m pytest -q
if ! git diff --cached --quiet; then
  echo "Other changes are already staged; commit them first. Results are in $DEST." >&2; exit 1
fi
git add "$DEST" results/summary.csv
git commit -q -m "run $RUN_ID: $HEADLINE"
git push -q
echo "Committed and pushed: run $RUN_ID: $HEADLINE"
