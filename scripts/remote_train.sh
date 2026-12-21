#!/usr/bin/env bash
# Start a training script in the background on the server; it keeps running after ssh disconnects.
#   bash scripts/remote_train.sh GPU RUN_NAME SCRIPT [args...]
#   bash scripts/remote_train.sh 2 wm_v1 train_world_model.py --data data/goopy_ppo_v1
# Log: runs/RUN_NAME/train.log. Uses the conda env "ant" unless PYTHON is set.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=$1; name=$2; script=$3; shift 3
mkdir -p "runs/$name"
CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$PWD nohup "${PYTHON:-$HOME/miniconda3/envs/ant/bin/python}" \
    "scripts/$script" --run-name "$name" "$@" > "runs/$name/train.log" 2>&1 < /dev/null &
echo "started $name on GPU $gpu (pid $!); log: runs/$name/train.log"
