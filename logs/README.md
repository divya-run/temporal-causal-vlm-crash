# Slurm job logs (SJSU HPC, Dec 3 2026)

All jobs ran on node cs002 (4x A100-PCIE-40GB). Failed attempts are kept on purpose.

| Job | Model | Outcome |
|---|---|---|
| 179076, 179077 | 3B, 7B | failed: `accelerate` too new for torch 2.4.1 (fixed by pinning accelerate 1.6.0) |
| 179080 | 3B | failed: `device_map="auto"` tried to offload to CPU (fixed: whole model on one GPU) |
| 179081 | 7B | ran orig4, shuffle4, reverse4 and part of single1, then cancelled |
| 179082, 179085 | 3B | failed: GPU 0 busy ("CUDA-capable device(s) is/are busy or unavailable") |
| 179083 | 7B | resumed and finished all 8 7B conditions |
| 179086 | 7B | failed: GPU 0 busy (fixed by `hpc/pick_gpu.sh`) |
| **179088** | **3B** | **all 14 3B conditions, 3B results in the paper** |
| 179089 | 7B | nothing left to run (all 7B rows already written by 179081/179083) |

Runs resume per question, so the 7B results come from 179081 plus 179083 with identical settings.
