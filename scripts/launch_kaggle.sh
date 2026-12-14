#!/usr/bin/env bash
# Push one run to Kaggle (T4) at the current commit.
# Usage: scripts/launch_kaggle.sh configs/<run-id>.json
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${1:?usage: scripts/launch_kaggle.sh configs/<run-id>.json}"
VENV="$HOME/venvs/captioning"
PY="$VENV/bin/python"
KAGGLE="$VENV/bin/kaggle"
[ -f "$CONFIG" ] || { echo "No such config: $CONFIG" >&2; exit 1; }
RUN_ID="$(basename "$CONFIG" .json)"

env_get() { "$PY" -c 'import json,sys; v=json.load(open("configs/env.json"))[sys.argv[1]]; print("" if v is None else v)' "$1"; }
USER_NAME="$(env_get kaggle_username)"
KERNEL="$(env_get kaggle_kernel)"
REPO="$(env_get github_repo)"
DATA="$(env_get kaggle_data_dir)"
HOURS_LEFT="$(env_get gpu_hours_left_this_week)"

# 1. Clean tree, pushed commit, new run id.
if [ -n "$(git status --porcelain)" ]; then
  echo "Uncommitted changes. Commit and push before launching." >&2; exit 1
fi
git fetch -q origin
COMMIT="$(git rev-parse HEAD)"
if ! git merge-base --is-ancestor "$COMMIT" origin/main; then
  echo "Commit ${COMMIT:0:7} is not pushed to origin/main. Push before launching." >&2; exit 1
fi
if [ -e "results/runs/$RUN_ID" ]; then
  echo "results/runs/$RUN_ID already exists. Use a new config name." >&2; exit 1
fi

# 2. Tests.
"$PY" -m pytest -q

# 3. Fill in the templates (inside the project: kaggle_outputs/ is git-ignored).
mkdir -p kaggle_outputs
STAGE="$(mktemp -d kaggle_outputs/.stage-XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT
sed -e "s|KAGGLE_USERNAME|$USER_NAME|" -e "s|KERNEL_SLUG|$KERNEL|g" \
  kaggle/kernel-metadata.json > "$STAGE/kernel-metadata.json"
sed -e "s|__COMMIT__|$COMMIT|" -e "s|__CONFIG__|$CONFIG|" -e "s|__DATA__|$DATA|" -e "s|__REPO__|$REPO|" \
  kaggle/run.py > "$STAGE/run.py"

# 4. Push.
EST="$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("est_gpu_min", "?"))' "$CONFIG")"
echo "Run:      $RUN_ID"
echo "Commit:   ${COMMIT:0:7}"
echo "Kernel:   $USER_NAME/$KERNEL (GPU T4)"
echo "Estimate: $EST GPU-min. Weekly GPU hours left: ${HOURS_LEFT:-unknown (set gpu_hours_left_this_week in configs/env.json)}"
PUSH_OUT="$("$KAGGLE" kernels push -p "$STAGE" --accelerator NvidiaTeslaT4 2>&1 || true)"
echo "$PUSH_OUT"
# The CLI can exit 0 on errors (e.g. GPU session limit), so check its message.
if ! grep -qi "successfully pushed" <<<"$PUSH_OUT"; then
  echo "Push failed. Nothing was launched." >&2; exit 1
fi

echo "$RUN_ID" > kaggle_outputs/last_run
printf '{"run_id": "%s", "commit": "%s", "kernel": "%s/%s"}\n' "$RUN_ID" "$COMMIT" "$USER_NAME" "$KERNEL" \
  > "kaggle_outputs/$RUN_ID.launch.json"
echo "Status:   $KAGGLE kernels status $USER_NAME/$KERNEL"
echo "Fetch:    scripts/fetch_kaggle.sh $RUN_ID"
