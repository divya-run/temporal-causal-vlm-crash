#!/bin/bash
# Optional: the 7B model (bf16) on the core probes + letter relabel, for a second model size.
# Submit from the repo folder:  sbatch hpc/t23_7b.sbatch
#SBATCH --job-name=t23-7b
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128
BASE=/data/cmpe249-fa26/students/$USER
export HF_HOME=$BASE/cache/huggingface TORCH_HOME=$BASE/cache/torch
source $BASE/t23/env/bin/activate 2>/dev/null || export PATH="$BASE/t23/env/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
source hpc/pick_gpu.sh
python -m t23.run_eval --qa-dir data/M4R/land_space/short/easy --video-dir data/M4R/land_space/short/videos \
    --out results/runs --model Qwen/Qwen2.5-VL-7B-Instruct --quant bf16 --conds core,relabel4,orig4_mask,shuffle4_mask
echo "finished $(date)"
