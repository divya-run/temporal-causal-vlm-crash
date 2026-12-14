# Do Compact VLMs Watch the Crash?

**Blind baselines, option-letter bias and order probes for Qwen2.5-VL on dashcam accident video**

Divya Rajasekar · CMPE 249 Intelligent Autonomous Systems, San José State University, Fall 2026 (Team T23, solo)

📄 [Final report (PDF)](paper/main.pdf) · 📓 [Colab notebook](notebooks/T23_run_all_experiments.ipynb)

---

## The question

A compact vision-language model can answer crash-video questions above chance. Did it use the video to do that, and did it use the video's **order**? We test this on 180 multiple-choice questions (60 dashcam clips × temporal / spatial / intent) from [AccidentBench / M4R](https://huggingface.co/datasets/Open-Space-Reasoning/M4R) with five compact open models from four families (Qwen2.5-VL 3B and 7B, Qwen3-VL-8B, InternVL3-8B, LLaVA-OneVision-7B), 4 frames per clip, on an SJSU HPC A100.

## Results (SJSU HPC, one A100 40 GB, 8,280 answers)

Accuracy (%) on 60 questions per type. The text prior never sees a video.

| Type | Chance | Text prior | 3B no video | 3B 4 frames | 3B shuffled | 7B no video | 7B 4 frames | 7B shuffled |
|---|---|---|---|---|---|---|---|---|
| Temporal | 33 | 37 | 53 | 48 | 52 | 50 | 53 | 53 |
| Spatial | 50 | 53 | 52 | 50 | 48 | 47 | 45 | 43 |
| Intent | 33 | 67 | 62 | 57 | 60 | 47 | **63** | 62 |

All five models on the same questions (4 frames / no video / shuffled, %) are in `paper/generated/final_families.tex` (Table III of the report).

1. **No model uses frame order.** After Holm correction over 30 video and order tests, no model is more accurate with ordered than shuffled frames. Of 484 correct answers across the five models, 13 needed the frames in the right order; 337 were also given with no video.
2. **The 3B model doesn't need the video.** It is as accurate without it on every type. The 7B model does better with the picture on intent (63 vs. 47 without video, McNemar p = 0.03, not significant after Holm correction) and still does not beat the text prior (67). The only significant video effect is LLaVA-OneVision on intent (55 vs. 25), and only because it guesses below chance without the video; it also stays below the text prior.
3. **Option letters steer the 3B model.** Re-lettering options changes 47% of its temporal answers.
4. **Repairs failed.** Timeline-first prompting (R1) and YOLO11 + ByteTrack evidence (R2) did not make either model order-sensitive; R2 lowered intent accuracy from 57 to 43.
5. **Pitfalls found in raw outputs.** A prompt offering a non-existent option C (spatial 0/60 in E1), a letter "fix" that was wrong on 28/60 items, and burned-in clocks on 51/60 clips that leak frame order.

Models: Qwen2.5-VL-3B-Instruct (4-bit NF4) and Qwen2.5-VL-7B-Instruct (bf16) for every experiment; Qwen3-VL-8B-Instruct, InternVL3-8B-hf and LLaVA-OneVision-qwen2-7b-ov-hf (bf16) for the core probes, clock mask and re-lettering. Cost: 0.24 s and 2.9 GB per question (3B), 0.22 s and 16.9 GB (7B).

## Where every number in the paper comes from

| Paper item | Raw data | Produced by |
|---|---|---|
| Table I (video vs. no video vs. text prior) | `results/runs/*/orig4.jsonl`, `blind.jsonl`; QA pool | `python -m t23.report` → `paper/generated/final_blind.tex` |
| Table II, Fig. 2 (order probes, clock mask) | `results/runs/*/{orig4,shuffle4,reverse4,single1,orig4_mask,shuffle4_mask}.jsonl` | `t23.report` → `final_probes.tex`, `figures/final_probes.pdf` |
| Fig. 3 (blind-answerable / order-free / order-dependent) | same + `blind.jsonl` | `t23.report` → `figures/final_categories.pdf` |
| Table III (all five models; Holm-corrected tests) | `results/runs/{Qwen3-VL-8B-Instruct,InternVL3-8B-hf,llava-onevision-qwen2-7b-ov-hf}-bf16/*.jsonl` + the two Qwen2.5-VL runs | `t23.report` → `final_families.tex`, `final_holm.tex` (counts and adjusted p in `final_numbers.json` → `families`, `holm`) |
| Table IV (frames, re-lettering) | `results/runs/Qwen2.5-VL-3B-Instruct-4bit/{single1,orig2,orig4,orig8,shuffle8,relabel4}.jsonl` | `t23.report` → `final_ablation.tex` |
| Table V (repairs) | `.../{r1_orig4,r1_shuffle4,r2_orig4}.jsonl`, `detector_tracks.json` | `t23.report` → `final_repairs.tex` |
| Table VI (latency, memory) | `latency_s`, `peak_mem_gb`, `n_tokens` fields in every run file | `t23.report` → `final_cost.tex` |
| Sec. V (E1 bugs, letter bias) | `results/results_e1.jsonl` (Dec 1 Colab run) | `python -m t23.analyze` → `results/summary.json` |
| Clock overlay count (51/60) | `results/overlay_audit.json` (manual audit) | – |
| All quoted numbers | – | `results/final_numbers.json` |
| Job logs (incl. failed attempts) | `logs/` (see `logs/README.md`) | `hpc/t23_3b.sbatch`, `hpc/t23_7b.sbatch`, `hpc/t23_more.sbatch` |

## Repository layout

```
t23/                    the pipeline (Python package)
  data.py               M4R loader: explicit letter -> content maps
  prompts.py            prompts; answer instruction lists only the real letters
  parse.py              strict parser for free-text answers (E1 rescoring)
  probes.py             conditions: probes, ablations, repairs; seeded shuffles
  run_eval.py           GPU runner: constrained letter scoring, resumable JSONL, latency/memory
  detector.py           R2: YOLO11 + ByteTrack -> text evidence
  baselines.py          blind baselines fitted on held-out questions
  stats.py              Wilson CI, exact binomial and McNemar tests
  analyze.py            raw results -> paper tables (LaTeX), vector figures, summary.json
notebooks/
  T23_run_all_experiments.ipynb   one-click Colab T4 run of every experiment
  archive/              the Nov 30 smoke test, Dec 1 E1 run and the (buggy) spatial-fix draft
results/
  results_e1.jsonl      E1 raw outputs, 180 rows
  results_smoke.jsonl   5-clip smoke test (Nov 30)
  overlay_audit.json    which clips show a burned-in clock
  runs/<model>/<cond>.jsonl   E2/E3 outputs (written by run_eval)
  summary.json          every number in the paper
paper/                  LaTeX source (IEEEtran), generated tables, vector figures, main.pdf
scripts/download_data.py  fetch the 60 clips + QA JSONs from Hugging Face
tests/                  unit tests (no GPU, no data needed)
hpc/                    SJSU HPC Slurm bundle (prepared; HPC access was blocked)
docs/                   project plan, progress report, E1 notes
legacy/                 Sep 2026 CrashSight scaffold (dataset never released; not used)
```

## Reproduce

**What there is to run.** This is an evaluation study: no model is trained or fine-tuned, so there are
no checkpoints of our own. Every result is inference with the public Qwen2.5-VL weights, and the two
"repairs" (E3) change only the prompt. The steps below cover evaluation (step 2) and the analysis
that turns its raw answers into the paper's tables (step 1).

**Environment.** Python 3.12. Analysis: `pip install -r requirements.txt` (CPU is enough).
Model runs, as used for the paper: torch 2.4.1 + CUDA 11.8 wheels, transformers 4.51.3,
accelerate 1.6.0, bitsandbytes 0.45.5 on one A100 40 GB; `bash hpc/setup_t23.sh` builds exactly
this environment. Any GPU with 8 GB runs the 3B model; the 7B model needs about 17 GB.

**1. Analysis, figures and paper (CPU, 1 minute)**

```bash
pip install -r requirements.txt      # numpy, matplotlib, opencv, huggingface_hub, pytest
python scripts/download_data.py --out data/M4R
python -m pytest -q tests
python -m t23.analyze --qa-dir data/M4R/land_space/short/easy   # E1 analysis
python -m t23.report  --qa-dir data/M4R/land_space/short/easy   # all paper tables and figures
cd paper && latexmk -pdf main.tex    # needs a TeX Live with IEEEtran
```

**2. Model runs (GPU).** The reported results ran on SJSU HPC: `bash hpc/setup_t23.sh`, then `sbatch hpc/t23_3b.sbatch` and `sbatch hpc/t23_7b.sbatch` (see `hpc/README_HPC.md`). On Colab, open `notebooks/T23_run_all_experiments.ipynb` with a T4 and *Run all*. Or from a shell:

```bash
python -m t23.run_eval --qa-dir data/M4R/land_space/short/easy \
    --video-dir data/M4R/land_space/short/videos --conds core --out results/runs
# --conds: core | ablation | repair | all | comma-separated names (see t23/probes.py)
# --dry-run tests the whole pipeline without a GPU (fake model; never report its numbers)
```

| Tier | Conditions | What changes |
|---|---|---|
| core (E2) | `orig4` `shuffle4` `reverse4` `single1` `blind` | order, number of frames, no video |
| ablation | `orig2` `orig8` `shuffle8` `relabel4` `orig4_mask` `shuffle4_mask` | frame budget, option letters, clock mask |
| repair (E3) | `r1_orig4` `r1_shuffle4` `r2_orig4` | timeline-first prompting, detector evidence |

Models: `Qwen/Qwen2.5-VL-3B-Instruct` (run in 4-bit) and `Qwen/Qwen2.5-VL-7B-Instruct` (bf16) from Hugging Face, downloaded automatically (~7 GB and ~16 GB). Data: `Open-Space-Reasoning/M4R`, `land_space/short/easy`, scenes 000001–000060 (~30 MB).

**Success rule for repairs, fixed before running:** a repair counts only if accuracy rises **and** the Order Sensitivity Score (ordered − shuffled accuracy) rises.

## History

The proposal targeted CrashSight (never released) and then CADP (download link dead), so the study moved to AccidentBench/M4R; see `docs/T23-Project-Plan.txt` §11. The first experiment (E1, Dec 1) ran on a Colab T4 while the SJSU HPC account was locked; once access returned, all reported E2/E3 results ran on the SJSU HPC A100 for both models (Dec 3, `logs/`). These detours are kept in `docs/`, `hpc/` and `legacy/` rather than deleted.

## Contributions

Solo project (Team T23): all design, experiments, analysis and writing by Divya Rajasekar; every commit in this history is hers. AI assistance (Anthropic's Claude) was used for code, literature search and editing, as disclosed in the report; all numbers were checked against the logs and raw result files listed above.

## References

AccidentBench (Gu et al., arXiv:2509.26636) · Qwen2.5-VL (Bai et al., arXiv:2502.13923) · VBenchComp (Feng et al., arXiv:2505.14321) · Arrow of Time (Xue et al., NeurIPS 2025) · Single-frame bias (Lei et al., ACL 2023) · MCQ selection bias / PriDe (Zheng et al., ICLR 2024). Full list in `paper/references.bib`.
