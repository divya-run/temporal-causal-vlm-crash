#!/bin/bash
# Three more model families on the same 180 questions and conditions as the 7B run, for the
# baseline comparison in the report. Uses the newer environment from hpc/x_setup.sh (transformers
# >= 4.57 is needed for Qwen3-VL). Submit from the folder that has data/M4R:
#   sbatch hpc/t23_more.sbatch                    # all three
#   sbatch hpc/t23_more.sbatch OpenGVLab/InternVL3-8B-hf
#SBATCH --job-name=t23-more
#SBATCH --partition=gpuqs
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -uo pipefail
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(Qwen/Qwen3-VL-8B-Instruct OpenGVLab/InternVL3-8B-hf llava-hf/llava-onevision-qwen2-7b-ov-hf)
echo "job $SLURM_JOB_ID on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128
BASE=/data/cmpe249-fa26/students/$USER
export HF_HOME=$BASE/cache/huggingface TORCH_HOME=$BASE/cache/torch
source $BASE/t23/envx/bin/activate
# Optional fused kernels (Hub "kernels", Liger) compile Triton code, which needs Python.h; the
# compute nodes don't have it (job 186244). Remove them so models use plain PyTorch layers.
pip uninstall -y -q kernels liger-kernel 2>/dev/null || true
export USE_HUB_KERNELS=0 TORCHDYNAMO_DISABLE=1 TRANSFORMERS_NO_KERNELS=1
# Backup: if anything still compiles Triton code, give gcc the Python 3.12 headers from a
# standalone Python (python-build-standalone via uv); the system has no python3-devel.
if [ ! -f /usr/include/python3.12/Python.h ]; then
  pip install -q uv; export UV_PYTHON_INSTALL_DIR=$BASE/cache/uv-python
  HDR=$(uv python find 3.12 --managed-python 2>/dev/null || (uv python install 3.12 -q && uv python find 3.12 --managed-python))
  INC=$(dirname "$(dirname "$HDR")")/include/python3.12
  [ -f "$INC/Python.h" ] && export CPATH="$INC${CPATH:+:$CPATH}" && echo "Python headers for Triton: $INC" \
    || echo "WARNING: no Python headers found; Triton kernels will fail"
fi
python -c "import torch, transformers, importlib.util as u; print('torch', torch.__version__, '| transformers', transformers.__version__, '| kernels installed:', u.find_spec('kernels') is not None)"
cd "$SLURM_SUBMIT_DIR"
source hpc/pick_gpu.sh
for m in "${MODELS[@]}"; do
  echo "=== $m $(date)"
  python -m t23.run_eval --qa-dir data/M4R/land_space/short/easy --video-dir data/M4R/land_space/short/videos \
      --out results/runs --model "$m" --arch auto --quant bf16 \
      --conds core,relabel4,orig4_mask,shuffle4_mask || echo "!!! $m FAILED"
done
python - <<'PY'
import json, glob, statistics as st
print("\nmodel | cond | answers | correct | mean letter_mass")
for d in sorted(glob.glob("results/runs/*")):
    for f in sorted(glob.glob(d + "/*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        if rows and "letter_mass" in rows[0]:
            print(d.split("/")[-1], f.split("/")[-1][:-6], len(rows), sum(r["correct"] for r in rows),
                  round(st.mean(r["letter_mass"] for r in rows), 3))
PY
echo "finished $(date)"
