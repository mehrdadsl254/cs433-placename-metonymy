#!/usr/bin/env bash
# Live view of the lab server from the Mac, refreshed every 5 s: the GPUs, your
# GPU processes and your jobs with the end of each log (server/status.sh).
# Ctrl-C stops the watching only; the jobs keep running on the server.
# Off campus it needs the EPFL VPN. If the view stops (VPN drop), run it again.
#
#   bash server/watch_server.sh GASPAR_USERNAME
set -euo pipefail
USER_NAME="${1:?usage: bash server/watch_server.sh GASPAR_USERNAME}"
exec ssh -t -o ControlPath=none -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    "$USER_NAME@dhlabsrv1.epfl.ch" 'watch -n 5 -t -w bash ~/project2/server/status.sh'
