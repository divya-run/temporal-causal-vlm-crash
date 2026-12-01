#!/bin/bash
# T23 HPC setup - run ON the HPC head node (coe-hpc1 / coe-hpc3), NOT on your Mac.
# Steps: ssh in, copy this file up, then: bash setup_hpc.sh
# It is safe to run twice. It does NOT reinstall torch.
set -euo pipefail

BASE="/data/cmpe249-fa26/students/$USER"
echo "Student folder: $BASE"
mkdir -p "$BASE/cache/huggingface" "$BASE/cache/torch" "$BASE/t23/logs"

# 1. Caches + proxy in ~/.bashrc (only add lines that are not already there)
grep -q "HF_HOME=/data/cmpe249-fa26" ~/.bashrc 2>/dev/null || cat >> ~/.bashrc <<'EOF'
export http_proxy=http://172.16.1.2:3128
export https_proxy=http://172.16.1.2:3128
export HF_HOME=/data/cmpe249-fa26/students/$USER/cache/huggingface
export TORCH_HOME=/data/cmpe249-fa26/students/$USER/cache/torch
EOF
export http_proxy=http://172.16.1.2:3128
export https_proxy=http://172.16.1.2:3128
export HF_HOME="$BASE/cache/huggingface"
export TORCH_HOME="$BASE/cache/torch"

# 2. Qwen venv on top of the shared course env (reuses its torch 2.1.2+cu118).
#    Do NOT pip install torch here: a newer torch breaks the P100 (sm_60),
#    and the shared env is the one tested for this course.
if [ ! -d "$BASE/t23/venv" ]; then
  /data/cmpe249-fa26/envs/mmdet3d-cu118/bin/python -m venv --system-site-packages "$BASE/t23/venv"
fi
source "$BASE/t23/venv/bin/activate"

pip install --quiet -U pip
pip install --quiet transformers accelerate qwen-vl-utils pillow opencv-python-headless

echo "--- versions ---"
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda); print('arch list must contain sm_60:', torch.cuda.get_arch_list()); print('transformers', transformers.__version__)"
python -c "import cv2; print('opencv', cv2.__version__)"
echo "Setup done. Venv: $BASE/t23/venv"
echo "Next: copy the dataset and scripts in, then: cd $BASE/t23 && sbatch smoke.sbatch"
