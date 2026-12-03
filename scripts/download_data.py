"""Download the T23 diagnostic set from Hugging Face (Open-Space-Reasoning/M4R).

Gets the land_space/short/easy QA JSONs (all ~1,500 questions per type: the
first 60 scenes are the evaluation set, the rest are the held-out pool used
for the blind baselines) and videos 000001-000060 (about 30 MB).

    python scripts/download_data.py --out data/M4R
"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "Open-Space-Reasoning/M4R"
QA = ["temporal_causal_reasoning", "spatial_reasoning", "intent_goal_reasoning"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/M4R")
ap.add_argument("--n-clips", type=int, default=60)
a = ap.parse_args()
out = Path(a.out)
for name in QA:
    dst = out / "land_space/short/easy" / f"{name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(REPO, f"land_space/short/easy/{name}.json", repo_type="dataset"), dst)
    print("ok", dst)
vdir = out / "land_space/short/videos"
vdir.mkdir(parents=True, exist_ok=True)
for i in range(1, a.n_clips + 1):
    f = f"{i:06d}.mp4"
    if not (vdir / f).exists():
        shutil.copy(hf_hub_download(REPO, f"land_space/short/videos/{f}", repo_type="dataset"), vdir / f)
print("videos:", len(list(vdir.glob("*.mp4"))))
