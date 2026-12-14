#!/usr/bin/env bash
# Prepare a fresh E2E node (PLAN_E2E.md §3). Safe to re-run: finished steps are skipped.
# Usage: scripts/remote_setup.sh      (node address in configs/env.local.json)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/remote_common.sh
require_clean_pushed

T0=$(date +%s)
step() { echo; echo "== [$(( $(date +%s) - T0 ))s] $*"; }

# Session start (kept until remote_end_session.sh).
mkdir -p remote_outputs
if [ ! -f "$SESSION_FILE" ] || [ "$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["host"])' "$SESSION_FILE")" != "$HOST" ]; then
  printf '{"host": "%s", "start": %s}\n' "$HOST" "$T0" > "$SESSION_FILE"
fi

step "1/7 GPU"
rssh "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"

step "2/7 system packages (tmux rsync default-jre git unzip zstd)"
rssh "set -e
need=''
for p in tmux rsync git unzip zstd; do command -v \$p >/dev/null || need=\"\$need \$p\"; done
command -v java >/dev/null || need=\"\$need default-jre-headless\"
python3 -c 'import ensurepip' 2>/dev/null || need=\"\$need python3-venv\"
if [ -n \"\$need\" ]; then
  echo installing:\$need
  $SUDO apt-get update -qq && DEBIAN_FRONTEND=noninteractive $SUDO apt-get install -y -qq \$need >/dev/null
fi
echo ok"

step "3/7 code"
sync_code

step "4/7 python env ($RVENV)"
rssh "set -e
[ -x $RVENV/bin/python ] || python3 -m venv --system-site-packages $RVENV
$RVENV/bin/pip install -q --upgrade pip
# PyTorch built for the CUDA version the driver supports (the default wheel may need a newer driver).
tag=cu\$(nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | awk '{print \$3}' | tr -d .)
if ! $RVENV/bin/python -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
  echo \"installing torch/torchvision for \$tag\"
  $RVENV/bin/pip install -q --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/\$tag
fi
$RVENV/bin/pip install -q -r $RDIR/requirements.txt kaggle
$RVENV/bin/python -c 'import torch, sys; ok = torch.cuda.is_available(); print(\"torch\", torch.__version__, \"| cuda\", ok, \"| bf16\", ok and torch.cuda.is_bf16_supported()); sys.exit(0 if ok else 1)' \
  || { echo 'PyTorch cannot use the GPU: stopping' >&2; exit 1; }"

step "5/7 data into $RDATA (Kaggle CLI)"
rssh "mkdir -p ~/.kaggle $RDATA && chmod 700 ~/.kaggle"
rsync -q -e "$RSYNC_SSH" "$HOME/.kaggle/kaggle.json" "$HOST:.kaggle/kaggle.json"   # into the 700 folder
rssh "chmod 600 ~/.kaggle/kaggle.json"
rssh "set -e
cd $RDATA
K=$RVENV/bin/kaggle
if [ ! -f flickr8k/captions.txt ]; then
  \$K datasets download adityajn105/flickr8k -p flickr8k --unzip -q
fi
if [ ! -f karpathy/dataset_flickr8k.json ]; then
  \$K datasets download shtvkumar/karpathy-splits -f dataset_flickr8k.json -p karpathy -q
  for z in karpathy/*.zip; do [ -f \"\$z\" ] && unzip -oq \"\$z\" -d karpathy && rm \"\$z\"; done
fi
echo \"images: \$(ls flickr8k/Images | wc -l)  captions: \$(( \$(wc -l < flickr8k/captions.txt) - 1 ))  karpathy: \$(du -h karpathy/dataset_flickr8k.json | cut -f1)\""

step "6/7 cached features + GloVe"
# Recomputing on the node (~75 s per cache on an L4) beats uploading from the laptop (~3.5 min for R101 in S2).
for pair in "resnet101:features" "resnet50:features_resnet50" "clip_vitb16:features_clip"; do
  ENC="${pair%%:*}"; DIR="${pair##*:}"
  if rssh "test -f $RDATA/$DIR/meta.json"; then
    echo "$DIR: already present"
    continue
  fi
  echo "$DIR: computing with $ENC in tmux session 'features' (log: $RDATA/$DIR.log)"
  rssh "tmux new-session -d -s features 'cd $RDIR && $RVENV/bin/python -m src.features --encoder $ENC --data $RDATA --out $RDATA/$DIR 2>&1 | tee $RDATA/$DIR.log'"
  while rssh "tmux has-session -t features 2>/dev/null"; do sleep 20; done
  rssh "test -f $RDATA/$DIR/meta.json" || { echo "feature caching failed for $ENC, see $RDATA/$DIR.log" >&2; exit 1; }
  rssh "grep -h checked $RDATA/$DIR.log | tail -1"
done
rssh "cd $RDIR && $RVENV/bin/python scripts/glove.py --data $RDATA" || { echo "GloVe build failed" >&2; exit 1; }

step "7/7 done"
echo "setup OK: $HOST, commit $(git rev-parse --short HEAD), $(( $(date +%s) - T0 ))s"
