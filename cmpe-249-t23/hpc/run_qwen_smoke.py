"""T23 smoke test: Qwen2.5-VL on 5 AccidentBench (M4R) clips, temporal QA.

Run on an HPC GPU node via sbatch, NOT on the head node and NOT on a laptop.
  python run_qwen_smoke.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 5 --frames 8

What it does, per clip:
  - reads 1 temporal question from land_space/short/easy/temporal_causal_reasoning.json
  - extracts 8 evenly spaced frames from land_space/short/videos/<scene>.mp4 with OpenCV
  - asks Qwen2.5-VL the question with the 3 options, in frame order
  - writes one JSON line per clip to results/smoke_<model>_<n>clips.jsonl
    with clip id, scene, question, ground truth, raw model text, parsed letter,
    correct True/False, and prints accuracy at the end.

No result here is a paper result. This only proves the pipeline runs end to end.
"""
import argparse
import json
import os
import re
import sys

import cv2
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def extract_frames(video_path, n_frames):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"no frames readable in {video_path}")
    idxs = sorted(set(int(i * total / n_frames) for i in range(n_frames)))
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f"could not read any frame from {video_path}")
    return frames


def parse_letter(text):
    m = re.search(r"\b([ABC])\b", text or "")
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--data", default="datasets/M4R")
    ap.add_argument("--qa", default="datasets/M4R/land_space/short/easy/temporal_causal_reasoning.json")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    with open(args.qa) as f:
        questions = json.load(f)
    questions = questions[: args.n]
    print(f"model={args.model} clips={len(questions)} frames={args.frames}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    print(f"loaded on {torch.cuda.get_device_name(0)}", flush=True)

    out_path = args.out or f"results/smoke_{args.model.split('/')[-1]}_{len(questions)}clips.jsonl"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    correct = 0
    with open(out_path, "w") as out:
        for q in questions:
            scene = q["scene_name"]
            video = os.path.join(args.data, "land_space/short/videos", f"{scene}.mp4")
            frames = extract_frames(video, args.frames)
            from PIL import Image
            images = [Image.fromarray(fr) for fr in frames]
            options = "\n".join(q["options"])
            prompt = (
                "These are frames in order from a roadside crash video. "
                f"{q['question']}\n{options}\n"
                "Answer with only the letter A, B, or C."
            )
            messages = [{"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = None, None
            inputs = processor(text=[text], images=images, padding=True, return_tensors="pt")
            inputs = inputs.to(model.device)
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=10, do_sample=False)
            trimmed = generated[:, inputs.input_ids.shape[1]:]
            raw = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()
            letter = parse_letter(raw)
            ok = letter == q["ground_truth"]
            correct += int(ok)
            rec = {"id": q["id"], "scene": scene, "question": q["question"],
                   "options": q["options"], "ground_truth": q["ground_truth"],
                   "raw": raw, "parsed": letter, "correct": ok}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"scene {scene}: raw={raw!r} parsed={letter} truth={q['ground_truth']} correct={ok}", flush=True)

    print(f"SMOKE DONE: {correct}/{len(questions)} correct = {correct / len(questions):.2f} -> {out_path}")


if __name__ == "__main__":
    main()
