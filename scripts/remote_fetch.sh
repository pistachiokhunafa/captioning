#!/usr/bin/env bash
# Fetch finished runs from the E2E node to the T7, update summary.csv, commit and push, then verify
# (PLAN_E2E.md §3). Runs that are still going are skipped.
# Usage: scripts/remote_fetch.sh <run-id> [<run-id> ...]
#        scripts/remote_fetch.sh --verify <run-id> ...   (only re-check runs already fetched)
# Exit code: 0 all fetched, 1 an error, 2 some runs still running.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_common.sh
[ $# -ge 1 ] || { echo "usage: scripts/remote_fetch.sh <run-id> ..." >&2; exit 1; }
json_get() { "$PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], ""))' "$1" "$2"; }

fetch_one() {
  local ID="$1" OUT="$RDIR/outputs/$1" DL="remote_outputs/$1" DEST="results/runs/$1" CK="checkpoints/$1"
  echo "== $ID"
  if ! rssh "test -d $OUT"; then echo "no $OUT on the node" >&2; return 1; fi
  if ! rssh "test -f $OUT/EXIT"; then echo "still running, skipped"; return 2; fi
  [ ! -e "$DEST" ] || { echo "$DEST already exists; not overwriting" >&2; return 1; }
  [ ! -e "$CK" ] || { echo "$CK already exists; not overwriting" >&2; return 1; }

  # 1. Download everything.
  mkdir -p "$DL"
  rsync -a --exclude '._*' -e "$RSYNC_SSH" "$HOST:$OUT/" "$DL/"
  local CODE; CODE="$(cat "$DL/EXIT")"
  if [ "$CODE" != 0 ]; then
    echo "run failed (exit $CODE). End of train.log:" >&2; tail -n 30 "$DL/train.log" >&2; return 1
  fi
  [ -f "$DL/metrics.json" ] || { echo "no metrics.json in $DL" >&2; return 1; }
  [ "$(json_get "$DL/metrics.json" run_id)" = "$ID" ] || { echo "metrics.json is from another run" >&2; return 1; }
  if [ -f "remote_outputs/$ID.launch.json" ]; then
    local WANT GOT; WANT="$(json_get "remote_outputs/$ID.launch.json" commit)"; GOT="$(json_get "$DL/metrics.json" commit)"
    [ "$WANT" = "$GOT" ] || { echo "output commit ${GOT:0:7} != launched ${WANT:0:7}" >&2; return 1; }
  fi

  # 2. Weights -> checkpoints/<id>/ (moved), everything else -> results/runs/<id>/.
  rsync -a --remove-source-files --include '*/' --include '*.pt' --include '*.pth' --exclude '*' \
    --prune-empty-dirs "$DL/" "$CK/"
  rsync -a --exclude '*.pt' --exclude '*.pth' --exclude 'run.sh' --exclude 'EXIT' --exclude 'STATE' "$DL/" "$DEST/"

  # 3. Summary, tests, commit, push.
  local HEADLINE; HEADLINE="$("$PY" scripts/update_summary.py "$DEST" | tail -1)"
  "$PY" scripts/build_readme_tables.py   # README results/techniques/attention tables
  "$PY" -m pytest -q
  git diff --cached --quiet || { echo "other changes are staged; commit them first (results are in $DEST)" >&2; return 1; }
  git add "$DEST" results/summary.csv README.md results/figures
  git commit -q -m "run $ID: $HEADLINE"
  git push -q

  # 4. Verify.
  verify_one "$ID"
  echo "committed and pushed: run $ID: $HEADLINE"
}

# Every file of the run on the node is on the T7 with the same size (weights in checkpoints/<id>/),
# results/runs/<id> is committed, and origin/main has it.
verify_one() {
  local ID="$1" OUT="$RDIR/outputs/$1" DEST="results/runs/$1" CK="checkpoints/$1"
  [ -d "$DEST" ] || { echo "$DEST missing" >&2; return 1; }
  # File list on the node: "<relative path>\t<size>" per line (python3: portable, unlike find -printf).
  local LISTING
  LISTING="$(rssh "cd $OUT && python3 -" <<'EOF'
import os
for root, _, files in os.walk("."):
    for f in files:
        if not f.startswith("._"):
            p = os.path.join(root, f)
            print(f"{os.path.relpath(p, '.')}\t{os.path.getsize(p)}")
EOF
)"
  printf '%s\n' "$LISTING" | "$PY" -c '
import os, sys
dest, ck = sys.argv[1], sys.argv[2]
bad, n_files, n_ckpt = [], 0, 0
for line in sys.stdin:
    if not line.strip():
        continue
    path, size = line.rstrip("\n").split("\t")
    if path in ("run.sh", "EXIT", "STATE"):
        continue
    is_ckpt = path.endswith((".pt", ".pth"))
    local = os.path.join(ck if is_ckpt else dest, path)
    if not os.path.isfile(local) or os.path.getsize(local) != int(size):
        bad.append(path)
    n_ckpt += is_ckpt
    n_files += not is_ckpt
if bad:
    sys.exit("MISSING or wrong size on the T7: " + ", ".join(bad))
if n_files == 0:
    sys.exit("verification saw no files from the node")
print(f"verified: {n_files} result file(s), {n_ckpt} checkpoint(s), sizes match")
' "$DEST" "$CK"
  [ -z "$(git status --porcelain -- "$DEST" results/summary.csv README.md results/figures)" ] || { echo "uncommitted changes in $DEST" >&2; return 1; }
  [ -n "$(git ls-files "$DEST")" ] || { echo "$DEST is not committed" >&2; return 1; }
  git fetch -q origin
  [ -z "$(git log origin/main..HEAD --oneline -- "$DEST")" ] || { echo "$DEST commit not pushed" >&2; return 1; }
}

if [ "$1" = "--verify" ]; then   # re-check runs that were already fetched
  shift
  for ID in "$@"; do
    set +e; ( set -e; verify_one "$ID" ); RC=$?; set -e
    [ $RC -eq 0 ] || { echo "$ID: verification failed" >&2; exit 1; }
  done
  exit 0
fi

STATUS=0
for ID in "$@"; do
  set +e; ( set -e; fetch_one "$ID" ); RC=$?; set -e   # subshell: any failing command stops this run
  if [ $RC -eq 2 ]; then STATUS=2; elif [ $RC -ne 0 ]; then echo "$ID: fetch failed" >&2; exit 1; fi
done
exit $STATUS
