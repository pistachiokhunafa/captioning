#!/usr/bin/env bash
# Re-decode finished runs on the E2E node (Phase 8): test captions for the bootstrap tests, train-subset
# captions for bias/variance. Uses slim checkpoints (scripts/slim_checkpoints.py) uploaded to $RDIR/deps_slim/.
#
#   scripts/remote_decode.sh start <run_id> ...      slim + upload checkpoints, decode in 2 tmux sessions
#   scripts/remote_decode.sh status                  progress lines from the node
#   scripts/remote_decode.sh fetch                   copy $RDIR/decoded/<id>/*_captions.json into results/runs/<id>/
#
# Every listed run gets test_captions.json; runs listed in TRAIN_RUNS (env, space-separated) also get
# train1000_captions.json. Results land in results/runs/<id>/ only through `fetch`.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_common.sh
CMD="${1:-}"; shift || true

case "$CMD" in
start)
  [ $# -ge 1 ] || { echo "usage: scripts/remote_decode.sh start <run_id> ..." >&2; exit 1; }
  require_clean_pushed
  for ID in "$@"; do [ -f "checkpoints/$ID/best.pt" ] || { echo "no checkpoints/$ID/best.pt" >&2; exit 1; }; done
  sync_code
  "$PY" scripts/slim_checkpoints.py "$@" || exit 1
  rssh "mkdir -p $RDIR/deps_slim $RDIR/decoded"
  for ID in "$@"; do
    rssh "mkdir -p $RDIR/deps_slim/$ID"
    rsync -a -e "$RSYNC_SSH" "checkpoints/slim/$ID/best.pt" "$HOST:$RDIR/deps_slim/$ID/best.pt" || exit 1
  done
  echo "Uploaded $# slim checkpoint(s)"
  # split the list in two halves -> two decode sessions
  IDS=("$@"); HALF=$(( (${#IDS[@]} + 1) / 2 ))
  A="${IDS[*]:0:$HALF}"; B="${IDS[*]:$HALF}"
  TRAIN="${TRAIN_RUNS:-}"
  i=0
  for LIST in "$A" "$B"; do
    [ -n "$LIST" ] || continue
    i=$((i + 1))
    TL=""
    for t in $TRAIN; do case " $LIST " in *" $t "*) TL="$TL $t";; esac; done
    CMDLINE="cd $RDIR && $RVENV/bin/python scripts/decode_test.py $LIST --data $RDATA --checkpoints deps_slim --out-root decoded --skip-existing"
    [ -n "$TL" ] && CMDLINE="$CMDLINE; $RVENV/bin/python scripts/decode_test.py $TL --data $RDATA --checkpoints deps_slim --out-root decoded --skip-existing --split train --limit 1000"
    rssh "tmux kill-session -t decode$i 2>/dev/null; tmux new-session -d -s decode$i \"($CMDLINE) > $RDIR/decoded/decode$i.log 2>&1; echo DONE >> $RDIR/decoded/decode$i.log\""
    echo "decode$i: $(echo $LIST | wc -w | tr -d ' ') run(s)$( [ -n "$TL" ] && echo ", train subset for:$TL")"
  done
  ;;
status)
  rssh "cd $RDIR/decoded 2>/dev/null && for f in decode*.log; do echo \"== \$f\"; grep -E 'CIDEr|DONE|Error|Traceback|outside' \$f | tail -40; done; echo; ls */test_captions.json 2>/dev/null | wc -l | xargs echo test files:; ls */train1000_captions.json 2>/dev/null | wc -l | xargs echo train files:"
  ;;
fetch)
  mkdir -p remote_outputs/decoded
  rsync -a --exclude '._*' -e "$RSYNC_SSH" "$HOST:$RDIR/decoded/" remote_outputs/decoded/ || exit 1
  n=0
  for f in remote_outputs/decoded/*/*_captions.json; do
    [ -f "$f" ] || continue
    ID="$(basename "$(dirname "$f")")"
    [ -d "results/runs/$ID" ] || { echo "skip $f: no results/runs/$ID" >&2; continue; }
    cp "$f" "results/runs/$ID/" && n=$((n + 1))
  done
  echo "copied $n caption file(s) into results/runs/ (logs in remote_outputs/decoded/)"
  grep -h "MISMATCH\|outside tolerance\|Traceback" remote_outputs/decoded/decode*.log 2>/dev/null && echo "!! see above"
  ;;
*)
  sed -n 2,10p "$0"; exit 1 ;;
esac
