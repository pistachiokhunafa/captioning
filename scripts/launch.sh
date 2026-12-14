#!/usr/bin/env bash
# Launch a training run on a Kaggle T4.
# Usage: scripts/launch.sh configs/debug.json
# Kaggle clones the repo at the current commit, so it must be committed and pushed first.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:?usage: scripts/launch.sh <config.json>}"
KAGGLE="${KAGGLE:-$HOME/venvs/captioning/bin/kaggle}"
[ -f "$CONFIG" ] || { echo "No such config: $CONFIG" >&2; exit 1; }

if [ -n "$(git status --porcelain)" ]; then
  echo "Uncommitted changes. Commit and push before launching." >&2; exit 1
fi
git fetch -q origin
COMMIT="$(git rev-parse HEAD)"
if [ -z "$(git branch -r --contains "$COMMIT")" ]; then
  echo "Commit ${COMMIT:0:7} is not pushed to GitHub. Push before launching." >&2; exit 1
fi

read -r NAME SEED < <(python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c["name"], c["seed"])' "$CONFIG")
RUN_ID="$(date +%F)_${NAME}_s${SEED}"
if [ -e "results/runs/$RUN_ID" ]; then
  echo "results/runs/$RUN_ID already exists. Change the name or seed in $CONFIG." >&2; exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
cp kaggle/kernel-metadata.json "$STAGE/"
sed -e "s|__COMMIT__|$COMMIT|" -e "s|__CONFIG__|$CONFIG|" -e "s|__RUN_ID__|$RUN_ID|" \
  kaggle/run.py > "$STAGE/run.py"

echo "Launching $RUN_ID (commit ${COMMIT:0:7}, $CONFIG) on a T4..."
"$KAGGLE" kernels push -p "$STAGE" --accelerator NvidiaTeslaT4

mkdir -p kaggle_outputs
echo "$RUN_ID" > kaggle_outputs/last_run
echo "Launched. When it finishes: scripts/fetch.sh $RUN_ID"
