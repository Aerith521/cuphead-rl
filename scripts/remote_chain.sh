#!/usr/bin/env bash
# Run several training jobs one after another on one GPU, in the background (survives ssh logout).
#   bash scripts/remote_chain.sh GPU "RUN1 script1.py args..." "RUN2 script2.py args..." ...
#   AFTER=RUN0 bash scripts/remote_chain.sh GPU ...   # first wait until job RUN0 (another chain) has finished
# Each job's log goes to runs/RUNx/train.log and it leaves runs/RUNx/DONE when it succeeds;
# a failing job (or a failed AFTER job) stops the chain.
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=$1; shift
py=${PYTHON:-$HOME/miniconda3/envs/ant/bin/python}
cmds=""
if [ -n "${AFTER:-}" ]; then
    cmds+="while [ ! -e runs/$AFTER/DONE ]; do grep -q Traceback runs/$AFTER/train.log 2>/dev/null && exit 1; sleep 30; done && "
fi
for job in "$@"; do
    read -r name script rest <<< "$job"
    mkdir -p "runs/$name"
    rm -f "runs/$name/DONE"
    cmds+="$py scripts/$script --run-name $name $rest > runs/$name/train.log 2>&1 && touch runs/$name/DONE && "
done
cmds+="true"
CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$PWD nohup bash -c "$cmds" > /dev/null 2>&1 < /dev/null &
echo "started a chain of $# job(s) on GPU $gpu (pid $!)${AFTER:+, waiting for $AFTER first}"
