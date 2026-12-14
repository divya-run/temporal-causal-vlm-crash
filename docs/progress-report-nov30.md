# CMPE 249 T23: Diagnosing Temporal-Causal Reasoning Failures in Compact VLMs for Roadside Crash Understanding

Solo project by Divya Rajasekar, SJSU MS Software Engineering, CMPE 249, Fall 2026.
Presentation: Tue Dec 1, 2026, 10 min, in class. Slides due Dec 3. Report + 2-min video due Dec 15, 2026.

## What this project asks

Compact vision-language models can describe a crash video fluently while getting the order, cause, or timing wrong. In a driving stack, a fluent wrong story is unsafe. This project diagnoses those temporal-causal failures with controlled probes, and tests whether simple repairs fix them.

Failures F1-F5: order blindness, outcome bias, cause hallucination, temporal mislocalisation, actor attribution error.
Probes P1-P5: shuffle, reverse, truncate, single-frame, drop.
Headline metric: Order Sensitivity Score = accuracy(original) - accuracy(shuffled). Near 0 means the model never reasoned about time.

Full plan: `T23-Project-Plan.txt`

## Data

AccidentBench / M4R, land_space, short/easy split: 60 clips, 180 QA (60 temporal, 60 spatial, 60 intent/goal).
CADP was the original primary dataset, but it has no public download, so M4R is used instead. See `DOWNLOAD_LOG.txt`.
Videos are not committed here; download them from Hugging Face `Open-Space-Reasoning/M4R`, `land_space/short/videos/000001.mp4` to `000060.mp4`, plus the QA JSONs in `land_space/short/easy/`.

## Models

Main: Qwen2.5-VL-7B-Instruct. Compact comparison: Qwen2.5-VL-3B-Instruct.
Smoke test below used the 3B model only, because of GPU limits on Colab.

## Preliminary result: 5-clip smoke test, Nov 30, 2026

Run on Google Colab, Tesla T4, Qwen2.5-VL-3B-Instruct, 4-bit, 4 frames resized 448x252, temporal QA only.

**3/5 correct = 60%**

| Scene | Question | Truth | Model | Correct |
|---|---|---|---|---|
| 000001 | How many cars are passed before collision? | A | A | Yes |
| 000002 | How many cars are observed in the opposite direction of big truck before collision? | B | B | Yes |
| 000003 | How many stationary cars are observed before collision? | C | A | No |
| 000004 | Which car violated the traffic rules? | A | A | Yes |
| 000005 | Which car violated the traffic rules? | B | A | No |

Raw results: `results/results_smoke.jsonl`

This is a 5-clip preliminary smoke test only. The model answered A in 4 of 5 clips, so 60% must not be presented as a general finding. It proves the pipeline runs end to end.

## Code

- `hpc/` - SJSU HPC bundle: `setup_hpc.sh`, `run_qwen_smoke.py`, `smoke.sbatch` (A100, 1 hr), `README_HPC.md` with copy-paste steps. SJSU HPC login was blocked Nov 30 by a VPN CSRF error and then an SJSU account lock, so the first run was done on Colab instead.
- `notebooks/t23-colab-smoke.ipynb` - the Colab smoke test that produced the result above.
- `notebooks/t23-colab-full-e1.ipynb` - full E1 run: 60 clips x 3 question types = 180 QA, plus a SHUFFLE flag for the E2 probe.

## Next steps

1. Full E1 baseline, 60 clips, 180 QA, per-type accuracy.
2. E2 probes, shuffle/reverse/truncate/single-frame/drop, Order Sensitivity Score.
3. Repairs R1 timeline-first prompting, R2 YOLO11 detector-evidence timeline. R3 LoRA is a stretch.
4. Report + slides + 2-min video, due Dec 15, 2026.
