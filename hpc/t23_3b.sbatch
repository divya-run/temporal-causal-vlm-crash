#!/bin/bash
# All 12 conditions with Qwen2.5-VL-3B, 4-bit (same setting as the Dec 1 E1 run).
# Submit from the repo folder:  sbatch hpc/t23_3b.sbatch
#SBATCH --job-name=t23-3b
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128
BASE=/data/cmpe249-fa26/students/$USER
export HF_HOME=$BASE/cache/huggingface TORCH_HOME=$BASE/cache/torch YOLO_CONFIG_DIR=$BASE/cache/ultralytics
source $BASE/t23/env/bin/activate 2>/dev/null || export PATH="$BASE/t23/env/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
source hpc/pick_gpu.sh
ARGS="--qa-dir data/M4R/land_space/short/easy --video-dir data/M4R/land_space/short/videos --out results/runs"
# core first, so the headline numbers exist even if the job is cut off; reruns resume
for tier in core ablation repair; do
  python -m t23.run_eval $ARGS --model Qwen/Qwen2.5-VL-3B-Instruct --quant 4bit --conds $tier
done
python -m t23.analyze --qa-dir data/M4R/land_space/short/easy
echo "finished $(date)"
