# T23 — Dec 1 deck outline + sprint starter pack
Purpose, first line: for Divya's CMPE 249 T23 solo presentation, Tue Dec 1, 2026, 10 min in class — autonomous-systems framing she chose tonight (Sun Nov 23, 17:40 PT). Slides due Dec 3; final report + GitHub + 2-min video due Dec 15.
Prepared: Sun Nov 23, 2026, evening PT. No results exist yet — nothing below invents a score.

## What I verified just now (not assumed)
- Dataset on disk: `~/workspace/cmpe-249-t23/datasets/M4R/land_space/short/videos/` holds 60 clips, `000001.mp4`–`000060.mp4`, 40 MB total. Medium/long video folders are empty (0 files).
- QA coverage for those 60 scenes, short/easy: temporal 60/60, spatial 60/60, intent/goal 60/60 — exactly 1 question per type per clip, 180 QA total.
- CORRECTION to the v1 plan: the plan (T23-Project-Plan.txt §4/§8) says 4 questions per clip / 400 QA. On the M4R data actually downloaded, it is 3 types per clip, 180 QA. Do not claim 4-per-clip or 400 QA in the deck or report unless more questions are written.
- Smoke test is runnable as written: `hpc/run_qwen_smoke.py` reads the first 5 temporal questions (scenes 000001–000005, ground truths A, B, C, A, B — varied, not all one letter) and all 5 videos exist. No HPC run has happened yet; no `results/` output exists.
- HPC bundle unchanged since Nov 17: `hpc/README_HPC.md`, `setup_hpc.sh`, `run_qwen_smoke.py`, `smoke.sbatch` (A100, 1 hr, 32 GB). Login is hers only (VPN + SJSU password); nothing here logs in.
- No GitHub repo exists locally (`cmpe-249-t23` is not a git repo). Proposed name from tonight's chat: `cmpe-249-t23-vlm-crash-reasoning` — still unconfirmed by her.
- CMPE 253 final is the same day (Dec 1, Zoom, 20+5 min, Option B draft exists). Keep the two decks separate; this file is T23 only.

## 11-slide deck outline — 10 minutes, autonomous-systems framing
Timing adds to 10:00. Slides marked [RESULT] are placeholders until the HPC runs return numbers — do not fill them with invented scores.

1. Title (0:30) — Diagnosing temporal-causal failures in compact VLMs for roadside crash understanding. Autonomous systems hook: an ADAS / autonomous-driving model that narrates a crash fluently but gets order or cause wrong is unsafe.
2. Why time matters, not just captioning (1:00) — single-frame caption vs temporal-causal reasoning; a fluent wrong story is worse than a hedged one in a driving stack.
3. The 5 failures F1–F5 (1:00) — order blindness, outcome bias, cause hallucination, temporal mislocalisation, actor attribution error. One line + one example each.
4. The probes P1–P5 (1:00) — shuffle / reverse / truncate / single-frame / drop. The science: if answers don't change when frames are shuffled, the model never reasoned about time.
5. Data: AccidentBench / M4R land_space (0:45) — 60 clips, 180 QA (3 types × 60), short/easy split; why M4R not CADP (CADP has no public download; link dead). Published Qwen2.5-VL-7B baselines exist for comparison.
6. Models + HPC setup (0:45) — Qwen2.5-VL-7B-Instruct main, 3B compact comparison; 8 frames/clip; A100 because 7B bf16 (~14 GB) does not fit a 12 GB P100; Slurm sbatch, VPN first.
7. E1 baseline [RESULT] (1:00) — accuracy per question type (temporal / spatial / intent), 60 clips. Table + one failure example.
8. E2 probes [RESULT] (1:30) — headline number is the Order Sensitivity Score = accuracy(original) − accuracy(shuffled). Near 0 = the headline failure. Plus reverse/truncate/single-frame rows.
9. Repairs R1/R2 [RESULT, or plan if unrun] (1:00) — R1 timeline-first prompting (cheapest, do first); R2 YOLO11 detector-evidence timeline. Success rule, set in advance: causal accuracy rises AND Order Sensitivity Score rises.
10. What this means for autonomous systems (0:45) — which failure type is most dangerous in a driving stack, and what a repair must prove before deployment.
11. Limitations + next steps (0:45) — 60 clips, multiple-choice format, no fine-tune (R3 stretch) in this window; report + GitHub + 2-min video due Dec 15.

## The 8-day sprint (Nov 23–Dec 1)
- Nov 23–24 (tonight/tomorrow): confirm repo name; run HPC Step 1–3 from `hpc/README_HPC.md` (scp hpc + datasets, ssh, `bash setup_hpc.sh`, `sbatch smoke.sbatch`); paste back the last 20 lines of the `.out` file.
- Nov 25–28: E1 baseline (60 clips × 3 questions × 2 models) + E2 probes from the same script; headline is Order Sensitivity Score.
- Nov 29–Dec 1: R1/R2 repairs, then build this 11-slide deck and present. Campus closed Thu–Fri Nov 26–27 (Thanksgiving) — Mon–Wed Nov 23–25 are the last campus days before the Nov 30 Project 3 deadline.
- Only she can do: repo name confirmation + HPC login/run on her Mac. Everything else (E1/E2 runner, deck build) can be built from the smoke output once it lands.

## Open decisions for her (one line each)
1. Repo name: `cmpe-249-t23-vlm-crash-reasoning` — yes, or a different name?
2. Start with the 5-clip smoke test tonight, or go straight to the full E1 run after setup?
3. If the smoke test is slow: cut to 8 frames (already the plan) or fewer clips — her call, not mine.
