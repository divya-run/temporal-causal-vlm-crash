# Sourced by the .sbatch files. On cs002 the job sees all 4 A100s and Slurm does not
# isolate them, so GPU 0 can be held by another job ("busy or unavailable").
# Try GPUs from least to most used and keep the first one that accepts a CUDA context.
echo "CUDA_VISIBLE_DEVICES from Slurm: ${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
unset CUDA_VISIBLE_DEVICES
PICKED=""
for i in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | cut -d, -f1); do
  if CUDA_VISIBLE_DEVICES=$i python -c "import torch; torch.zeros(1).cuda(); print('ok')" >/dev/null 2>&1; then
    PICKED=$i; break
  fi
done
if [ -z "$PICKED" ]; then echo "No usable GPU on $(hostname) right now"; exit 1; fi
export CUDA_VISIBLE_DEVICES=$PICKED
echo "using physical GPU $PICKED"
