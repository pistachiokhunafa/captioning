#!/usr/bin/env bash
# Show what is happening on the E2E node: runs, last log lines, GPU memory/utilisation. Read-only.
# Usage: scripts/remote_status.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_common.sh

rssh "RDIR=$RDIR bash -s" <<'EOF'
echo "== tmux sessions"
tmux ls 2>/dev/null || echo "(none)"
echo
for d in "$RDIR"/outputs/*/; do
  [ -d "$d" ] || { echo "(no runs in $RDIR/outputs)"; break; }
  id="$(basename "$d")"
  if [ -f "$d/EXIT" ]; then state="finished, exit $(cat "$d/EXIT")"
  elif tmux has-session -t "$id" 2>/dev/null; then state="$(cat "$d/STATE" 2>/dev/null || echo running)"
  else state="STOPPED without EXIT (crashed or node restarted?)"
  fi
  echo "== $id: $state"
  tail -n 5 "$d/train.log" 2>/dev/null | sed 's/^/   /'
done
echo
echo "== GPU"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
echo
echo "== GPU slots in use: $(ls "$RDIR/slots" 2>/dev/null | wc -l)"
EOF
