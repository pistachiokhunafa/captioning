#!/usr/bin/env bash
# Start runs on the E2E node, each in its own tmux session named after the run id (PLAN_E2E.md §3).
# Usage: scripts/remote_run.sh configs/<id1>.json [configs/<id2>.json ...]
# At most e2e_max_parallel runs at once; a run is not started if GPU memory used > e2e_max_gpu_mem_gb.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_common.sh
[ $# -ge 1 ] || { echo "usage: scripts/remote_run.sh configs/<run-id>.json ..." >&2; exit 1; }

# Validate every config before touching the node.
IDS=()
for CONFIG in "$@"; do
  [ -f "$CONFIG" ] || { echo "No such config: $CONFIG" >&2; exit 1; }
  ID="$("$PY" scripts/runinfo.py run-id "$CONFIG")"
  [ ! -e "results/runs/$ID" ] || { echo "results/runs/$ID already exists." >&2; exit 1; }
  IDS+=("$ID")
done

require_clean_pushed
"$PY" -m pytest -q
echo "Estimate: $("$PY" scripts/runinfo.py estimate "$@")"
sync_code
COMMIT="$(git rev-parse HEAD)"

for ID in "${IDS[@]}"; do
  if rssh "tmux has-session -t '$ID' 2>/dev/null || test -e $RDIR/outputs/$ID"; then
    echo "$ID already exists on the node (tmux session or outputs/$ID)." >&2; exit 1
  fi
done

mkdir -p remote_outputs
STARTED=(); SKIPPED=()
for i in "${!IDS[@]}"; do
  ID="${IDS[$i]}"; CONFIG="configs/$ID.json"
  if [ ${#STARTED[@]} -gt 0 ]; then
    sleep 45   # let the previous run allocate its memory before measuring
  fi
  RUNNING="$(running_runs | grep -c . || true)"
  USED="$(rssh "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits" | tr '\n' ' ')"
  # shellcheck disable=SC2086
  if ! "$PY" scripts/runinfo.py can-start "$RUNNING" $USED; then
    SKIPPED+=("${IDS[@]:$i}")
    echo "Not starting more: $RUNNING run(s) active, GPU memory used (MiB): $USED"
    break
  fi

  OUT="$RDIR/outputs/$ID"
  rssh "mkdir -p $OUT && cat > $OUT/run.sh" <<EOF
#!/usr/bin/env bash
cd $RDIR
$RVENV/bin/python -m src.train --config $CONFIG --data $RDATA --out $OUT 2>&1 | tee $OUT/train.log
echo \${PIPESTATUS[0]} > $OUT/EXIT
EOF
  rssh "tmux new-session -d -s '$ID' 'bash $OUT/run.sh'"
  printf '{"run_id": "%s", "commit": "%s", "host": "%s", "started": %s}\n' "$ID" "$COMMIT" "$HOST" "$(date +%s)" \
    > "remote_outputs/$ID.launch.json"
  STARTED+=("$ID")
  echo "Started $ID (tmux session $ID, commit ${COMMIT:0:7})"
done

echo
echo "Started: ${STARTED[*]:-none}"
[ ${#SKIPPED[@]} -eq 0 ] || echo "Not started (no room yet, re-run later): ${SKIPPED[*]}"
echo "Watch:   scripts/remote_status.sh"
echo "Attach:  ssh -i $KEY $HOST -t tmux attach -t <run-id>   (detach: Ctrl-b d)"
echo "Fetch:   scripts/remote_fetch.sh <run-id>"
