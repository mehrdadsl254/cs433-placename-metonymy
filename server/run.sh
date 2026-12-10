#!/usr/bin/env bash
# Start a long job on the lab server in its own tmux session, with a log. It
# keeps running after you log out or close the laptop, and it shows up in
# server/status.sh (and in the live view from the Mac, server/watch_server.sh).
#
#   bash server/run.sh NAME [--gpu G] COMMAND...
#   bash server/run.sh tests python -m unittest discover -s tests
#   bash server/run.sh mmbert_seed42 --gpu 1 python scripts/train_encoder.py --train hipe_fr_train hipe_de_train ...
#
# Without --gpu the job sees no GPU (CPU only). GPU 3 is refused (lab rule).
# The output goes to logs/NAME.log, and the exit code to logs/NAME.exit at the end.
# Watch one job live: tmux attach -t NAME (leave with Ctrl-b d; Ctrl-C there stops the job).
set -euo pipefail
cd "$(dirname "$0")/.."
usage="usage: bash server/run.sh NAME [--gpu G] COMMAND..."
[ $# -ge 2 ] || { echo "$usage"; exit 1; }
NAME="$1"; shift
case "$NAME" in
    *[!A-Za-z0-9_.-]*) echo "NAME may only use letters, digits, _ . -"; exit 1 ;;
esac
GPU=""
if [ "$1" = "--gpu" ]; then
    [ $# -ge 3 ] || { echo "$usage"; exit 1; }
    GPU="$2"; shift 2
    case "$GPU" in
        ""|*[!0-9,]*) echo "--gpu takes GPU numbers, like 1 or 1,2"; exit 1 ;;
    esac
    case ",$GPU," in
        *,3,*) echo "GPU 3 is booked on the lab server (never use it). Choose another GPU."; exit 1 ;;
    esac
fi
if tmux has-session -t "=$NAME" 2>/dev/null; then
    echo "A job called $NAME is already running (watch it: tmux attach -t $NAME)."; exit 1
fi
if [ -e "logs/$NAME.log" ]; then
    echo "logs/$NAME.log already exists. Choose a new NAME, or delete the old log first."; exit 1
fi
mkdir -p logs
COMMAND="$(printf '%q ' "$@")"
cat > "logs/$NAME.sh" <<EOF
#!/usr/bin/env bash
# Job $NAME, written by server/run.sh on $(date '+%a %d %b %Y %H:%M').
source "\$HOME/venvs/metonymy/bin/activate"
cd "$PWD"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
{
    echo "\$ $COMMAND"
    echo "GPU: \${CUDA_VISIBLE_DEVICES:-none (CPU only)}; started \$(date '+%a %d %b %H:%M:%S')"
    $COMMAND
    status=\$?
    echo "finished \$(date '+%a %d %b %H:%M:%S'), exit code \$status"
    echo "\$status" > "logs/$NAME.exit"
} 2>&1 | tee "logs/$NAME.log"
EOF
tmux new-session -d -s "$NAME" "bash logs/$NAME.sh"
echo "Started job $NAME (GPU: ${GPU:-none, CPU only}). Log: ~/project2/logs/$NAME.log"
