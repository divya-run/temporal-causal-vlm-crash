#!/bin/bash
# T23 final-pipeline setup. Run ONCE on the HPC head node from the repo folder:
#   bash hpc/setup_t23.sh
# Safe to re-run. Builds its own Python env (does not touch the shared course env),
# downloads the 60 clips + QA files, and runs the unit tests. No GPU work here.
set -euo pipefail
export http_proxy=http://172.16.1.2:3128 https_proxy=http://172.16.1.2:3128
BASE="/data/cmpe249-fa26/students/$USER"
export HF_HOME="$BASE/cache/huggingface" TORCH_HOME="$BASE/cache/torch"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ENV="$BASE/t23/env"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$BASE/t23" "$REPO/logs"
echo "repo: $REPO   env: $ENV"

# 1. A Python >= 3.9 (transformers for Qwen2.5-VL needs it). Try system pythons, else micromamba.
PY=""
for c in python3.12 python3.11 python3.10 python3.9 python3; do
  if command -v $c >/dev/null && $c -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then PY=$(command -v $c); break; fi
done
if [ ! -x "$ENV/bin/python" ]; then
  if [ -n "$PY" ]; then
    echo "using $PY ($($PY --version))"
    $PY -m venv "$ENV"
  else
    echo "no Python >= 3.9 found: installing micromamba + Python 3.11 under $BASE/t23/mamba"
    mkdir -p "$BASE/t23/mamba" && cd "$BASE/t23/mamba"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
    ./bin/micromamba create -y -q -p "$ENV" -c conda-forge python=3.11 pip
    cd "$REPO"
  fi
fi
source "$ENV/bin/activate" 2>/dev/null || export PATH="$ENV/bin:$PATH"
python --version

# 2. Packages. Own torch build (cu118 wheels run on the A100 with an older driver too).
#    Versions pinned so the run is reproducible.
pip install -q -U pip
pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
pip install -q "transformers==4.51.3" "accelerate>=0.34" "bitsandbytes==0.45.5" qwen-vl-utils \
    opencv-python-headless pillow numpy matplotlib huggingface_hub pytest "ultralytics>=8.3"
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| transformers', transformers.__version__)"

# 3. Data: 60 clips + QA JSONs (~30 MB) into the repo's data/ folder
cd "$REPO"
python scripts/download_data.py --out data/M4R

# 4. Unit tests (CPU) and a no-GPU dry run of the whole pipeline
python -m pytest -q tests
python -m t23.run_eval --qa-dir data/M4R/land_space/short/easy --video-dir data/M4R/land_space/short/videos \
    --conds orig4 --limit 3 --out /tmp/t23_dry_$USER --dry-run
echo
echo "SETUP OK. Next:  sbatch hpc/t23_3b.sbatch   (and optionally  sbatch hpc/t23_7b.sbatch)"
