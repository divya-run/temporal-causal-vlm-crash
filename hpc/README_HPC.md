# Running the T23 experiments on SJSU HPC

Everything GPU-side is one batch job. Replace `020092735` with your SJSU ID if different.

## 1. Copy the project up (on your Mac, VPN on)

```bash
scp ~/Downloads/temporal-causal-vlm-crash-final.zip 020092735@coe-hpc1.sjsu.edu:/data/cmpe249-fa26/students/020092735/
```

## 2. Set up once (head node)

```bash
ssh 020092735@coe-hpc1.sjsu.edu
ssh coe-hpc3
cd /data/cmpe249-fa26/students/$USER
unzip -q -o temporal-causal-vlm-crash-final.zip
cd temporal-causal-vlm-crash
bash hpc/setup_t23.sh          # ~10 min: own Python env, data download, tests, dry run
```

It must end with `SETUP OK`. If it stops earlier, send the last 30 lines.

## 3. Submit

```bash
sbatch hpc/t23_3b.sbatch       # all 12 conditions, 3B 4-bit, ~1-2 h on an A100
sbatch hpc/t23_7b.sbatch       # optional, second model size, ~1 h
squeue -u $USER
tail -f logs/t23-3b-*.out      # Ctrl-C stops watching, not the job
```

The jobs write after every question, so if one is cut off, `sbatch` it again and it resumes.
The first run downloads the model weights (3B ~7.5 GB, 7B ~16 GB) into your cache, not your 20 GB home.

## 4. Bring results back (on your Mac)

```bash
ssh 020092735@coe-hpc1.sjsu.edu "cd /data/cmpe249-fa26/students/020092735/temporal-causal-vlm-crash && zip -qr ~/t23_results.zip results paper/generated paper/figures logs"
scp 020092735@coe-hpc1.sjsu.edu:~/t23_results.zip ~/Downloads/
```

Send `t23_results.zip` back to Claude; the paper's tables and figures fill in from it.

## Why A100

The class default is P100, but a 12 GB Pascal P100 cannot run current PyTorch builds of Qwen2.5-VL, and the 7B model needs ~16 GB in bf16. The job asks for `--gres=gpu:a100:1` for that reason.

The older `setup_hpc.sh`, `smoke.sbatch` and `run_qwen_smoke.py` are the Nov 17 smoke-test bundle, kept for history.
