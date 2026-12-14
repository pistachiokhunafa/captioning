#!/usr/bin/env bash
# End an E2E session (PLAN_E2E.md §3): fetch every finished run, rescue partial outputs, keep a features
# tar on the T7, delete kaggle.json from the node, report time/credit, and say whether the node can go.
# Usage: scripts/remote_end_session.sh
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_common.sh
SAFE=1
problem() { echo "!! $*"; SAFE=0; }

echo "== runs on the node"
STATES="$(rssh "RDIR=$RDIR bash -s" <<'EOF'
for d in "$RDIR"/outputs/*/; do
  [ -d "$d" ] || continue
  id="$(basename "$d")"
  if [ -f "$d/EXIT" ]; then echo "$id finished $(cat "$d/EXIT")"
  elif tmux has-session -t "$id" 2>/dev/null; then echo "$id running"
  else echo "$id stopped"
  fi
done
EOF
)" || { echo "cannot reach the node" >&2; exit 1; }
[ -n "$STATES" ] && echo "$STATES" || echo "(no runs)"

# fd 3: ssh inside the loop reads stdin and would otherwise swallow the rest of the list.
while read -r ID STATE CODE <&3; do
  [ -n "${ID:-}" ] || continue
  case "$STATE" in
    finished)
      if [ "$CODE" != 0 ]; then
        echo "$ID failed (exit $CODE): saving its outputs/logs to remote_outputs/$ID-failed/"
        mkdir -p "remote_outputs/$ID-failed"
        rsync -a --exclude '._*' -e "$RSYNC_SSH" "$HOST:$RDIR/outputs/$ID/" "remote_outputs/$ID-failed/" </dev/null \
          || problem "$ID: could not copy its logs"
      elif [ -e "results/runs/$ID" ]; then
        echo "$ID: already on the T7, re-verifying"
        scripts/remote_fetch.sh --verify "$ID" || problem "$ID: verification failed (see above)"
      elif ! scripts/remote_fetch.sh "$ID"; then problem "$ID: fetch failed (see above)"
      fi ;;
    running)
      problem "$ID is still running. Wait for it, or accept losing it." ;;
    stopped)
      echo "$ID stopped without finishing: copying what exists to remote_outputs/$ID-partial/"
      mkdir -p "remote_outputs/$ID-partial"
      rsync -a --exclude '._*' -e "$RSYNC_SSH" "$HOST:$RDIR/outputs/$ID/" "remote_outputs/$ID-partial/" \
        || problem "$ID: could not copy partial outputs" ;;
  esac
done 3<<<"$STATES"

echo "== cached features"
FEAT_TAR="data/features_resnet101_14x14.tar.zst"   # zstd: 6.4 GB -> ~0.8 GB
if rssh "test -f $RDATA/features/meta.json"; then
  if [ -f "$FEAT_TAR" ]; then
    echo "tar already on the T7 ($FEAT_TAR)"
  else
    echo "packing features on the node (zstd) and downloading to $FEAT_TAR (~0.8 GB)..."
    if rssh "cd $RDATA && tar -I 'zstd -T0 -3' -cf features_resnet101_14x14.tar.zst features" \
       && rsync -a --partial --progress -e "$RSYNC_SSH" "$HOST:$RDATA/features_resnet101_14x14.tar.zst" "$FEAT_TAR.part" \
       && mv "$FEAT_TAR.part" "$FEAT_TAR"; then
      echo "saved $FEAT_TAR ($(du -h "$FEAT_TAR" | cut -f1))"
    else
      problem "features tar not saved to the T7"
    fi
  fi
else
  echo "(no features on the node)"
fi

echo "== kaggle.json"
rssh "rm -f ~/.kaggle/kaggle.json" && echo "deleted from the node" || problem "could not delete ~/.kaggle/kaggle.json on the node"

echo "== git"
if [ -n "$(git status --porcelain -- results)" ]; then problem "uncommitted changes in results/"; fi
git fetch -q origin
if [ -n "$(git log origin/main..HEAD --oneline)" ]; then problem "local commits not pushed"; else echo "results committed and pushed"; fi

echo "== session"
if [ -f "$SESSION_FILE" ]; then
  START="$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["start"])' "$SESSION_FILE")"
  MIN=$(( ($(date +%s) - START) / 60 ))
  echo "node time so far: ${MIN} min, ~₹$("$PY" scripts/runinfo.py cost "$MIN") (plus the minutes until you delete it)"
else
  echo "(no session start recorded)"
fi

echo
if [ $SAFE -eq 1 ]; then
  [ -f "$SESSION_FILE" ] && { cat "$SESSION_FILE" >> remote_outputs/sessions.log; rm "$SESSION_FILE"; }
  echo "Safe to delete the node now."
else
  echo "NOT safe to delete the node yet: fix the items marked !! above."
  exit 1
fi
