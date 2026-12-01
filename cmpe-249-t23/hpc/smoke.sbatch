#!/bin/bash
# T23 smoke test: Qwen2.5-VL-7B on 5 clips. Submit from your t23 folder: sbatch smoke.sbatch
#SBATCH --job-name=t23-smoke
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# A100, not P100: Qwen2.5-VL-7B in bf16 is ~14 GB for weights alone,
# so it does not fit a 12 GB P100. The 3B model would fit a P100.
# Class rule is P100 by default, A100 only if the job does not fit:
# this is that case, say so in the report.
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# GPU nodes have no direct internet: use the proxy for model downloads.
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128
export HF_HOME=/data/cmpe249-fa26/students/$USER/cache/huggingface
export TORCH_HOME=/data/cmpe249-fa26/students/$USER/cache/torch

source /data/cmpe249-fa26/students/$USER/t23/venv/bin/activate
cd /data/cmpe249-fa26/students/$USER/t23

python run_qwen_smoke.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 5 --frames 8
echo "finished $(date)"
