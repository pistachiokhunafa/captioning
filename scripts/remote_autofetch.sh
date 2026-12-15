#!/usr/bin/env bash
# Fetch runs from the E2E node as they finish, until every run on the node is finished and handled.
# Usage: scripts/remote_autofetch.sh [interval_seconds]     (log: remote_outputs/autofetch.log)
# - exit 0  -> scripts/remote_fetch.sh <id> (verify, commit, push)
# - exit !=0 -> outputs copied to remote_outputs/<id>-failed/, reported once
# Network errors only mean "try again next round". Stops when no run is waiting or running.
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"   # re-entered every round: if the T7 is unplugged and remounted, the old cwd is dead
source scripts/remote_common.sh
INTERVAL="${1:-120}"
LOG=remote_outputs/autofetch.log
mkdir -p remote_outputs
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
HANDLED_FILE=remote_outputs/autofetch_handled.txt   # bash 3.2 (macOS) has no associative arrays
touch "$HANDLED_FILE"
handled() { grep -qx "$1" "$HANDLED_FILE"; }
mark() { echo "$1" >> "$HANDLED_FILE"; }

log "autofetch started (every ${INTERVAL}s) for $HOST"
while true; do
  if ! cd "$ROOT" 2>/dev/null || [ ! -d remote_outputs ]; then
    echo "$(date '+%F %T') project folder not reachable (T7 disconnected?); retrying"
    sleep "$INTERVAL"; continue
  fi
  # a commit made just before a network drop may be unpushed: push it now
  if [ -n "$(git log --oneline @{u}.. 2>/dev/null)" ]; then
    if git push -q </dev/null >>"$LOG" 2>&1; then log "pushed commits left from an earlier round"; fi
  fi
  STATES="$(rssh "RDIR=$RDIR bash -s" <<'EOF' 2>/dev/null
for d in "$RDIR"/outputs/*/; do
  [ -d "$d" ] || continue
  id="$(basename "$d")"
  if [ -f "$d/EXIT" ]; then echo "$id finished $(cat "$d/EXIT")"; else echo "$id $(cat "$d/STATE" 2>/dev/null || echo unknown)"; fi
done
EOF
)"
  if [ $? -ne 0 ] || [ -z "$STATES" ]; then
    log "node not reachable or no runs yet; retrying"
    sleep "$INTERVAL"; continue
  fi
  pending=0; running=0; finished=0; failed=0
  while read -r ID STATE CODE <&3; do
    [ -n "${ID:-}" ] || continue
    if [ "$STATE" != finished ]; then
      pending=$((pending + 1)); [ "$STATE" = running ] && running=$((running + 1)); continue
    fi
    if handled "$ID"; then
      if [ "$CODE" = 0 ]; then finished=$((finished + 1)); else failed=$((failed + 1)); fi
      continue
    fi
    if [ "$CODE" = 0 ]; then
      if [ -e "results/runs/$ID" ]; then
        mark "$ID"; finished=$((finished + 1))
      elif scripts/remote_fetch.sh "$ID" </dev/null >>"$LOG" 2>&1; then
        mark "$ID"; finished=$((finished + 1)); log "fetched $ID: $(tail -1 results/summary.csv | cut -d, -f1,12,15)"
      else
        pending=$((pending + 1)); log "fetch of $ID failed (network?); will retry"
      fi
    else
      mkdir -p "remote_outputs/$ID-failed"
      rsync -a --exclude '._*' -e "$RSYNC_SSH" "$HOST:$RDIR/outputs/$ID/" "remote_outputs/$ID-failed/" </dev/null >/dev/null 2>&1
      mark "$ID"; failed=$((failed + 1))
      log "!! $ID FAILED (exit $CODE); logs in remote_outputs/$ID-failed/: $(tail -2 "remote_outputs/$ID-failed/train.log" 2>/dev/null | tr '\n' ' ')"
    fi
  done 3<<<"$STATES"
  log "status: $finished fetched, $failed failed, $running running, $((pending - running)) waiting"
  if [ "$pending" -eq 0 ]; then
    log "all runs finished and handled"
    exit 0
  fi
  sleep "$INTERVAL"
done
