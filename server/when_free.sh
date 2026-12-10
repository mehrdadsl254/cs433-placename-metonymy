#!/usr/bin/env bash
# Wait until a GPU is fully free, then start ONE job on it with server/run.sh,
# and exit. A GPU counts as free only if every sample over one minute reads it
# as idle: under 100 MiB used (an empty card shows about 4 MiB) and under 10%
# busy. A sample that cannot be read counts as busy. GPU 3 is never used.
# Run it as a CPU-only job, so it shows in the live view:
#
#   bash server/run.sh wait_NAME bash server/when_free.sh NAME COMMAND...
#
# It looks every 5 minutes and gives up after 24 hours (exit code 1).
# Cancel the waiting with: tmux kill-session -t wait_NAME
set -uo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { echo "usage: bash server/when_free.sh NAME COMMAND..."; exit 1; }
NAME="$1"; shift
CANDIDATES=(0 1 2)                  # never GPU 3 (lab rule)
MAX_USED_MB="${MAX_USED_MB:-100}"
MAX_BUSY="${MAX_BUSY:-10}"
SAMPLES="${SAMPLES:-6}"
GAP="${GAP:-10}"
PAUSE="${PAUSE:-300}"
MAX_HOURS="${MAX_HOURS:-24}"

# Sets FREE (the first fully free GPU, or "") and READINGS (highest values seen).
look() {
    local -A idle=() top_used=() top_busy=()
    local s index used busy
    for ((s = 0; s < SAMPLES; s++)); do
        while IFS=', ' read -r index used busy; do
            [[ "$index" =~ ^[0-9]+$ && "$used" =~ ^[0-9]+$ && "$busy" =~ ^[0-9]+$ ]] || continue
            [ "$used" -gt "${top_used[$index]:-0}" ] && top_used[$index]=$used
            [ "$busy" -gt "${top_busy[$index]:-0}" ] && top_busy[$index]=$busy
            if [ "$used" -lt "$MAX_USED_MB" ] && [ "$busy" -lt "$MAX_BUSY" ]; then
                idle[$index]=$(( ${idle[$index]:-0} + 1 ))
            fi
        done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null)
        [ "$s" -lt $((SAMPLES - 1)) ] && sleep "$GAP"
    done
    FREE=""
    READINGS=""
    for index in "${CANDIDATES[@]}"; do
        READINGS+="$index: ${top_used[$index]:-?}MiB ${top_busy[$index]:-?}% | "
        if [ -z "$FREE" ] && [ "${idle[$index]:-0}" -eq "$SAMPLES" ]; then FREE=$index; fi
    done
    READINGS="${READINGS% | }"
}

deadline=$(( $(date +%s) + MAX_HOURS * 3600 ))
echo "Waiting for a fully free GPU (one of ${CANDIDATES[*]}) to start $NAME: $*"
while true; do
    look
    if [ -n "$FREE" ]; then
        echo "$(date '+%H:%M') $READINGS -> GPU $FREE is free: starting $NAME on it."
        env -u TMUX bash server/run.sh "$NAME" --gpu "$FREE" "$@" || exit 1
        break
    fi
    if [ "$(date +%s)" -ge "$deadline" ]; then
        echo "$(date '+%H:%M') $READINGS -> no free GPU in $MAX_HOURS hours: giving up."
        exit 1
    fi
    echo "$(date '+%H:%M') $READINGS -> none free; next look at $(date -d "+$PAUSE seconds" '+%H:%M')."
    sleep "$PAUSE"
done

# Which GPU does the job's process really use? Checks that CUDA's numbering
# matches nvidia-smi's. Looks every second while the job runs.
me=$(id -u)
declare -A index_of_bus
while IFS=', ' read -r index bus; do index_of_bus[$bus]=$index; done \
    < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader)
seen=""
while tmux has-session -t "=$NAME" 2>/dev/null; do
    while IFS=', ' read -r bus pid used; do
        [ -n "$pid" ] || continue
        [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$me" ] || continue
        seen="${index_of_bus[$bus]:-?}"
        echo "$(date '+%H:%M:%S') the job's process $pid is on GPU $seen in nvidia-smi ($used MiB)."
        break
    done < <(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits 2>/dev/null)
    [ -n "$seen" ] && break
    sleep 1
done
if [ -z "$seen" ]; then
    echo "The job ended before its process was seen on a GPU (see logs/$NAME.log)."
elif [ "$seen" = "$FREE" ]; then
    echo "OK: GPU numbering matches (asked for GPU $FREE, runs on GPU $seen)."
else
    echo "WARNING: asked for GPU $FREE, but the job runs on GPU $seen. Stop and check."
fi
