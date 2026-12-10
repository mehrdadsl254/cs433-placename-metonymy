#!/usr/bin/env bash
# Create the Python environment ~/venvs/metonymy on the lab server (run once).
#
#   cd ~/project2 && bash server/setup_env.sh          # PyTorch for CUDA 12.6
#   cd ~/project2 && bash server/setup_env.sh cu128    # another CUDA build
#
# Later, in every new shell: source ~/venvs/metonymy/bin/activate
#
# dhlabsrv1 (Ubuntu 24.04) has Python 3.12 but no ensurepip and no conda on the
# PATH. So the venv is made without pip, and pip is put into it by the pip of
# the lab's /opt/anaconda3. Everything stays in ~/venvs (no conda, no ~/.bashrc
# change, no licence to accept).
set -euo pipefail
CUDA_BUILD="${1:-cu126}"
VENV="$HOME/venvs/metonymy"
PYTHON="$VENV/bin/python"

python3 -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' \
    || { echo "python3 must be 3.12 (the tested version)."; exit 1; }

if python3 -c "import ensurepip" 2>/dev/null; then
    python3 -m venv "$VENV"
elif [ -x /opt/anaconda3/bin/python ]; then
    python3 -m venv --without-pip "$VENV"
    /opt/anaconda3/bin/python -m pip --python "$PYTHON" install pip
else
    echo "No ensurepip and no /opt/anaconda3: ask the admin for the python3.12-venv package."
    exit 1
fi

"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install torch==2.9.1 --index-url "https://download.pytorch.org/whl/$CUDA_BUILD"
"$PYTHON" -m pip install -r requirements.txt
"$PYTHON" scripts/check_setup.py
echo "Done. Activate with: source $VENV/bin/activate"
