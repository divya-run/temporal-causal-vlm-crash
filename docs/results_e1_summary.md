# T23 E1 baseline, Colab T4, Dec 1 2026 ~02:06 PT
Model: Qwen2.5-VL-3B-Instruct, 4-bit, 4 frames 448x252, SHUFFLE=False
60 clips x 3 types = 180 QA, first 60 entries per QA file, 1 per scene 000001-000060

Overall: 63/180 = 35%
- temporal: 28/60 = 47%
- spatial: 0/60 = 0%
- intent: 35/60 = 58%

Progression in run:
10/180 temporal 5/10, 20/180 12/20, 30/180 15/30, 40/180 19/40, 50/180 23/50, 60/180 28/60
70/180 spatial 0/10, 80/180 0/20, 90/180 0/30, 100/180 0/40, 110/180 0/50, 120/180 0/60
130/180 intent 6/10, 140/180 12/20, 150/180 17/30, 160/180 24/40, 170/180 29/50, 180/180 35/60

Flag: spatial 0/60 cannot be chance. Binary A/B, chance ~50%, 0/60 is systematic.
Hypothesis: spatial options are A. left / B. right, model likely answers the word "left"/"right" instead of a letter, parse_letter() searches for a standalone A/B/C and returns None, so every spatial answer scores wrong. Need results_e1.jsonl raw outputs to confirm before running E2.
Do NOT run E2 shuffle yet until spatial parsing is fixed, or E2 spatial will also be 0 and Order Sensitivity Score will be meaningless for spatial.
