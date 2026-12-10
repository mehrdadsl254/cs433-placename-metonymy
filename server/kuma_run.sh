#!/usr/bin/env bash
# Submit a job to Kuma (SCITAS, the course's GPU cluster) with Slurm, with a log
# like server/run.sh. The job waits in the queue, then runs on its own; it keeps
# running after you log out.
#
#   bash server/kuma_run.sh NAME [--time H:MM:SS] COMMAND...
#   bash server/kuma_run.sh check_mmbert --time 0:20:00 python scripts/check_setup.py --encoder jhu-clsp/mmBERT-base
#
# Each job gets one L40S GPU (46 GB usable) and 8 CPU cores. Kuma gives 5.9 GB of
# RAM per core and ignores --mem, so 8 cores also means about 47 GB of RAM (one
# core would be too little to load Qwen3-8B). The time limit is 4 hours unless
# --time says otherwise: shorter jobs start sooner, and the course allows at most
# 3 days per job and 4 GPUs at once per user. Jobs use only the models already in
# the cache (server/kuma_setup.sh downloads them).
#
# The output goes to logs/NAME.log, and the exit code to logs/NAME.exit at the end.
# See your jobs: squeue -u $USER    Cancel one: scancel JOBID
set -euo pipefail
cd "$(dirname "$0")/.."
usage="usage: bash server/kuma_run.sh NAME [--time H:MM:SS] COMMAND..."
[ $# -ge 2 ] || { echo "$usage"; exit 1; }
NAME="$1"; shift
case "$NAME" in
    *[!A-Za-z0-9_.-]*) echo "NAME may only use letters, digits, _ . -"; exit 1 ;;
esac
TIME="4:00:00"
if [ "$1" = "--time" ]; then
    [ $# -ge 3 ] || { echo "$usage"; exit 1; }
    TIME="$2"; shift 2
fi
if [ -e "logs/$NAME.log" ]; then
    echo "logs/$NAME.log already exists. Choose a new NAME, or delete the old log first."; exit 1
fi
mkdir -p logs
COMMAND="$(printf '%q ' "$@")"
cat > "logs/$NAME.sbatch" <<EOF
#!/bin/bash -l
#SBATCH --job-name=$NAME
#SBATCH --account=cs-433
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=$TIME
#SBATCH --output=$PWD/logs/$NAME.log
# Job $NAME, written by server/kuma_run.sh on $(date '+%a %d %b %Y %H:%M').
module load gcc python
source "\$HOME/venvs/metonymy/bin/activate"
cd "$PWD"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1
echo "\$ $COMMAND"
echo "node \$(hostname), GPU \$CUDA_VISIBLE_DEVICES; started \$(date '+%a %d %b %H:%M:%S')"
$COMMAND
status=\$?
echo "finished \$(date '+%a %d %b %H:%M:%S'), exit code \$status"
echo "\$status" > "logs/$NAME.exit"
EOF
sbatch --parsable "logs/$NAME.sbatch" | sed "s/^/Submitted job $NAME as Slurm job /"
echo "Log: ~/project2/logs/$NAME.log (see the queue: squeue -u \$USER)"
