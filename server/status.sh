#!/usr/bin/env bash
# One short screen with what is happening on the lab server: your jobs (started
# with server/run.sh) with their last log lines, the GPUs, and your GPU
# processes. Most important first and short lines, so it fits a small window.
# Read-only and cheap, so it can refresh every few seconds:
#   bash ~/project2/server/status.sh          on the server
#   bash server/watch_server.sh USER          from the Mac, live (every 5 s)
cd "$(dirname "$0")/.." || exit 1
ME="$(id -u)"

echo "$(date '+%H:%M:%S')  /home: $(df -h --output=avail /home | tail -1 | tr -d ' ') free"
echo "JOBS (running first, then newest)"
# Every running job, then the 4 newest other ones.
sessions=" $(tmux ls -F '#S' 2>/dev/null | tr '\n' ' ') "
running=""
others=""
for log in $(ls -t logs/*.log 2>/dev/null); do
    case "$sessions" in
        *" $(basename "$log" .log) "*) running+="$log " ;;
        *) others+="$log " ;;
    esac
done
logs="$running$(echo $others | tr ' ' '\n' | head -4 | tr '\n' ' ')"
[ -n "${logs// /}" ] || echo " none yet"
shown=0
for log in $logs; do
    name=$(basename "$log" .log)
    if [[ "$sessions" == *" $name "* ]]; then
        state="RUNNING"
    elif [ -f "logs/$name.exit" ]; then
        code=$(cat "logs/$name.exit")
        if [ "$code" = 0 ]; then state="done"; else state="FAILED, exit $code"; fi
    else
        state="STOPPED, no exit code"
    fi
    echo " $name: $state ($(date -r "$log" '+%H:%M'))"
    # The last lines of the newest two jobs and of every running or failed job.
    if [ "$shown" -lt 2 ] || [ "$state" != "done" ]; then
        tr '\r' '\n' < "$log" | grep -v '^[[:space:]]*$' | tail -2 | cut -c1-70 | sed 's/^/   /'
    fi
    shown=$((shown + 1))
done

echo "GPUs (used GB, busy %)"
declare -A GPU_OF_BUS
line=""
while IFS=', ' read -r index bus used total util; do
    GPU_OF_BUS[$bus]=$index
    if [ "$index" = 3 ]; then
        item="3: never use"
    else
        item="$index: $((used / 1024))/$((total / 1024))GB ${util}%"
    fi
    if [ -z "$line" ]; then line=$(printf "%-17s" " $item"); else echo "$line $item"; line=""; fi
done < <(nvidia-smi --query-gpu=index,pci.bus_id,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits)
[ -z "$line" ] || echo "$line"

mine=""
while IFS=', ' read -r bus pid used; do
    [ -n "$pid" ] || continue
    [ "$(ps -o uid= -p "$pid" 2>/dev/null | tr -d ' ')" = "$ME" ] || continue
    mine+=" GPU ${GPU_OF_BUS[$bus]:-?}: $((used / 1024)) GB, $(ps -o args= -p "$pid" | cut -c1-50)"$'\n'
done < <(nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader,nounits)
if [ -n "$mine" ]; then printf "YOUR GPU USE\n%s" "$mine"; else echo "YOUR GPU USE: none"; fi
echo "(watch a job: tmux attach -t NAME, leave: Ctrl-b d)"
