# T23 HPC setup — CMPE 249, Dec 1 presentation

What I can and cannot do: I cannot log into the SJSU HPC from here.
It needs your SJSU account, the campus VPN, and your SJSU password,
none of which I have. Everything else is done for you below: the
setup script, the smoke-test script, and the Slurm job are ready.
Your part is copy-paste commands in your Mac terminal, in order.

## Files in this folder

- `setup_hpc.sh` — run once on the head node. Makes your student
  folder, sets the proxy and HF_HOME / TORCH_HOME in ~/.bashrc,
  builds a Qwen venv on top of the shared course env
  (`/data/cmpe249-fa26/envs/mmdet3d-cu118`, torch 2.1.2+cu118).
  It does NOT reinstall torch.
- `run_qwen_smoke.py` — Qwen2.5-VL-7B, 5 clips, 8 frames each,
  1 temporal question per clip, writes `results/smoke_*.jsonl`
  and prints accuracy. Data only proves the pipeline runs.
- `smoke.sbatch` — Slurm job, gpuqs, **A100** (see the comment in
  the file: 7B bf16 is ~14 GB of weights, it does not fit a 12 GB
  P100; the 3B model would). 1 hour, 32 GB RAM.

## Step 1 — from your Mac, upload these files + the dataset

On your Mac terminal, from this workspace folder
(`~/workspace/cmpe-249-t23` on my side, your local copy on yours):

```
# VPN on first, then:
scp -r hpc 020092735@coe-hpc1.sjsu.edu:/data/cmpe249-fa26/students/020092735/t23-tmp
scp -r datasets/M4R 020092735@coe-hpc1.sjsu.edu:/data/cmpe249-fa26/students/020092735/t23-tmp/datasets/
```

Dataset is 40 MB (60 clips + all land_space QA JSONs), already
downloaded and verified here. If scp is slow, the alternative is
downloading M4R again on the head node with the proxy, but scp
uses the copy we already checked.

## Step 2 — SSH in and set up (head node only, no GPU work here)

```
ssh 020092735@coe-hpc1.sjsu.edu
ssh -X coe-hpc3
cat /data/cmpe249-fa26/README.md
ls /data/cmpe249-fa26
mkdir -p /data/cmpe249-fa26/students/$USER/t23
mv /data/cmpe249-fa26/students/$USER/t23-tmp/hpc/* /data/cmpe249-fa26/students/$USER/t23/
mv /data/cmpe249-fa26/students/$USER/t23-tmp/datasets /data/cmpe249-fa26/students/$USER/t23/
cd /data/cmpe249-fa26/students/$USER/t23
bash setup_hpc.sh
```

If `setup_hpc.sh` prints torch 2.1.2+cu118 and an arch list
containing sm_60, the env is good. Paste me any error and I will
fix the script, not ask you to debug it.

## Step 3 — submit the 5-clip smoke test

```
cd /data/cmpe249-fa26/students/$USER/t23
mkdir -p logs results
sbatch smoke.sbatch
squeue -u $USER
```

Then watch it:
```
tail -f logs/t23-smoke-<jobid>.out
```

Expected: it downloads Qwen2.5-VL-7B-Instruct (~15 GB, first run
only, into your HF cache), runs 5 clips, prints
`SMOKE DONE: x/5 correct = ...` and writes
`results/smoke_Qwen2.5-VL-7B-Instruct_5clips.jsonl`.

## Step 4 — send me the output

Paste the last 20 lines of the `.out` file, or the results file.
That tells me whether the pipeline works, and then I build the
full E1 baseline (60 clips x 4 questions x 2 models) and the
E2 shuffle/reverse probes from the same script.

## Rules from the course tutorial (hpc3.md)

- Head node is for editing and submitting only. All GPU work is
  `sbatch`. Never run an interactive GPU session, it locks the GPU.
- P100 is the class default. A100 only if the job does not fit.
  7B is that case. 3B fits a P100.
- Home dir under 20 GB: that is why HF_HOME / TORCH_HOME point
  under `/data/cmpe249-fa26/students/$USER/cache`.
- GPU nodes have no direct internet: the proxy
  `http://172.16.1.2:3128` is set in the setup script and the job.
- Shared datasets in `/data/cmpe249-fa26/datasets/` are read-only:
  do not copy them, symlink if you need them. Our M4R data is
  our own copy in your student folder.
