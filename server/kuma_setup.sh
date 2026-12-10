#!/usr/bin/env bash
# Set up Kuma (SCITAS, the course's GPU cluster) once, on a login node: the
# Python environment ~/venvs/metonymy and the two models in the Hugging Face
# cache (~/.cache/huggingface, in /home, because /scratch is cleaned out).
#
#   cd ~/project2 && nohup bash -l server/kuma_setup.sh > logs/kuma_setup.log 2>&1 &
#
# Kuma has Python 3.11.7 (module python), not the 3.12 of the lab server; the
# packages are the same versions (requirements.txt). Jobs load the same modules
# before they activate the venv (server/kuma_run.sh).
set -eo pipefail
cd "$(dirname "$0")/.."
module load gcc python
set -u
QWEN_REVISION="b968826d9c46dd6066d109eabc6255188de91218"   # the same as on the lab server
VENV="$HOME/venvs/metonymy"
export HF_HUB_DISABLE_PROGRESS_BARS=1

python3 -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
[ -d "$VENV" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126
pip install --no-cache-dir -r requirements.txt

# mmBERT has no pinned revision: load it once, so that transformers picks the
# same files as on the lab server. Qwen3-8B: the pinned revision.
python - <<'EOF'
from transformers import AutoModel, AutoTokenizer
AutoTokenizer.from_pretrained("jhu-clsp/mmBERT-base")
AutoModel.from_pretrained("jhu-clsp/mmBERT-base")
print("mmBERT-base is in the cache")
EOF
hf download Qwen/Qwen3-8B --revision "$QWEN_REVISION" > /dev/null
echo "Qwen3-8B ($QWEN_REVISION) is in the cache"
python -c "import torch, transformers; print('torch', torch.__version__, 'CUDA build', torch.version.cuda, 'transformers', transformers.__version__)"
echo "Done. Activate with: module load gcc python && source $VENV/bin/activate"
