# Shared settings and helpers for scripts/remote_*.sh (see PLAN_E2E.md). Source it from the project root.
# Node layout: $RDIR = /root/captioning (code incl. .git, outputs/<run-id>/), $RDATA = /root/data, $RVENV = /root/venv

VENV="$HOME/venvs/captioning"
PY="$VENV/bin/python"
env_get() { "$PY" scripts/runinfo.py env "$1"; }

HOST="${E2E_HOST:-$(env_get e2e_host)}"
if [ -z "$HOST" ]; then
  echo "No E2E node set. Create the node, then put its address in configs/env.local.json:" >&2
  echo '  {"e2e_host": "root@<ip>"}' >&2
  exit 1
fi
KEY="$(env_get e2e_ssh_key)"; KEY="${KEY/#\~/$HOME}"
[ -f "$KEY" ] || { echo "SSH key $KEY not found." >&2; exit 1; }
RDIR="$(env_get e2e_dir)"; RDATA="$(env_get e2e_data_dir)"; RVENV="$(env_get e2e_venv)"

# Fallback user (e.g. ubuntu@): same layout under the home folder, system installs via sudo.
RUSER="${HOST%@*}"; [ "$RUSER" = "$HOST" ] && RUSER=root
SUDO=""
if [ "$RUSER" != root ]; then
  SUDO=sudo
  RDIR="${RDIR/#\/root//home/$RUSER}"; RDATA="${RDATA/#\/root//home/$RUSER}"; RVENV="${RVENV/#\/root//home/$RUSER}"
fi

SSH_OPTS=(-i "$KEY" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=60 -o ConnectTimeout=20)
RSYNC_SSH="ssh ${SSH_OPTS[*]}"
rssh() { ssh "${SSH_OPTS[@]}" "$HOST" "$@"; }

# Refuse unless the tree is clean and HEAD is on origin/main (the node must run exactly a pushed commit).
require_clean_pushed() {
  if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes. Commit and push first." >&2; exit 1
  fi
  git fetch -q origin
  if ! git merge-base --is-ancestor HEAD origin/main; then
    echo "Commit $(git rev-parse --short HEAD) is not pushed to origin/main. Push first." >&2; exit 1
  fi
}

# Names of tmux sessions that are runs (run ids start with a date).
running_runs() { rssh "tmux ls -F '#S' 2>/dev/null | grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2}_' || true"; }

# rsync the working tree (= HEAD, since it is clean) incl. .git to $RDIR. outputs/ on the node is never touched.
sync_code() {
  local head remote_head
  head="$(git rev-parse HEAD)"
  remote_head="$(rssh "git -C $RDIR rev-parse HEAD 2>/dev/null || true")"
  if [ "$remote_head" = "$head" ]; then return; fi
  if [ -n "$remote_head" ] && [ -n "$(running_runs)" ]; then
    echo "Runs are still active on the node at ${remote_head:0:7}; not replacing their code with ${head:0:7}." >&2
    echo "Wait for them (scripts/remote_status.sh) or launch from commit ${remote_head:0:7}." >&2
    exit 1
  fi
  rssh "mkdir -p $RDIR/outputs"
  rsync -rlptz --delete -e "$RSYNC_SSH" \
    --exclude '/outputs/' --exclude '/slots/' --exclude '/deps/' --exclude '/deps_slim/' --exclude '/decoded/' --exclude '/data/' --exclude '/checkpoints/' --exclude '/kaggle_outputs/' \
    --exclude '/remote_outputs/' --exclude '/configs/env.local.json' --exclude '._*' --exclude '.DS_Store' \
    --exclude '__pycache__/' --exclude '.pytest_cache/' \
    ./ "$HOST:$RDIR/"
  echo "Synced code ${head:0:7} to $HOST:$RDIR"
}

# Session bookkeeping (local, git-ignored): when this node's session started.
SESSION_FILE="remote_outputs/session_${HOST//[^A-Za-z0-9]/_}.json"   # one per node
