#!/usr/bin/env bash
# Download a finished Kaggle run and copy it to results/runs/<run_id>/.
# Usage: scripts/fetch.sh [run_id]   (default: the last launched run)
set -euo pipefail
cd "$(dirname "$0")/.."

KAGGLE="${KAGGLE:-$HOME/venvs/captioning/bin/kaggle}"
KERNEL="$(python3 -c 'import json; print(json.load(open("kaggle/kernel-metadata.json"))["id"])')"
RUN_ID="${1:-$(cat kaggle_outputs/last_run 2>/dev/null || true)}"
[ -n "$RUN_ID" ] || { echo "No run id given and no kaggle_outputs/last_run." >&2; exit 1; }

STATUS="$("$KAGGLE" kernels status "$KERNEL")"
echo "$STATUS"
if grep -qiE 'running|queued' <<<"$STATUS"; then
  echo "Still running. Try again later." >&2; exit 1
fi

# Download everything into the git-ignored kaggle_outputs/ first.
DL="kaggle_outputs/$RUN_ID"
mkdir -p "$DL"
"$KAGGLE" kernels output "$KERNEL" -p "$DL" -o

if [ ! -d "$DL/$RUN_ID" ]; then
  echo "The Kaggle output has no $RUN_ID/ folder (failed run, or a newer launch replaced it)." >&2
  echo "Look in $DL/ for the log." >&2; exit 1
fi

DEST="results/runs/$RUN_ID"
if [ -e "$DEST" ]; then
  echo "$DEST already exists. Not overwriting. The download is in $DL/." >&2; exit 1
fi
cp -R "$DL/$RUN_ID" "$DEST"
cp "$DL"/*.log "$DEST/kaggle.log" 2>/dev/null || true

echo "Copied to $DEST:"
ls "$DEST"
echo "Next: update results/summary.csv, run pytest, commit with the main metric, push."
