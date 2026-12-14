"""Run Qwen2.5-VL on the diagnostic set under one or more conditions.

Scoring is constrained: one forward pass, then the next-token logits are
compared only across the question's valid option letters. This removes
format failures (the E1 spatial bug cannot recur), gives a probability per
option for the order-sensitivity and debiasing analyses, and is faster than
free generation. The unconstrained top-1 token is logged too, so you can
check that the model would have answered with a letter anyway.

Results are appended one JSON line per question and the run resumes where
it stopped, so a Colab disconnect loses at most one question.

Example (Colab T4):
    python -m t23.run_eval --qa-dir data/M4R/land_space/short/easy \
        --video-dir data/M4R/land_space/short/videos --conds core --out results/runs
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .data import load_eval_set
from .probes import CONDITIONS, MASK_FRAC, TIERS, order_permutation, sample_indices
from .prompts import TIMELINE_PROMPT, answer_prompt, timeline_evidence

FRAME_W, FRAME_H = 448, 252  # E1 setting


def expand_conds(spec: str) -> list[str]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part in TIERS:
            out += TIERS[part]
        elif part == "all":
            out += [c for t in TIERS.values() for c in t]
        elif part in CONDITIONS:
            out.append(part)
        else:
            raise SystemExit(f"unknown condition {part!r}; choose from {list(CONDITIONS)} or {list(TIERS)}")
    return list(dict.fromkeys(out))


class FrameCache:
    def __init__(self, video_dir: str):
        self.video_dir = Path(video_dir)
        self._c: dict[str, tuple[int, list]] = {}

    def get(self, scene: str):
        if scene not in self._c:
            import cv2
            from PIL import Image
            cap = cv2.VideoCapture(str(self.video_dir / f"{scene}.mp4"))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                fr = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (FRAME_W, FRAME_H))
                frames.append(Image.fromarray(fr))
            cap.release()
            self._c[scene] = (total or len(frames), frames)
        return self._c[scene]

    def select(self, scene: str, n: int, order: str, seed: int, mask: bool = False):
        total, frames = self.get(scene)
        idx = [min(i, len(frames) - 1) for i in sample_indices(total, n)]
        perm = order_permutation(len(idx), order, scene, seed)
        idx = [idx[p] for p in perm]
        imgs = [frames[i] for i in idx]
        if mask:
            imgs = [mask_overlay(im) for im in imgs]
        return idx, imgs


def mask_overlay(im):
    """Black out the top and bottom strips where dashcams burn in date/time text."""
    from PIL import ImageDraw
    im = im.copy()
    w, h = im.size
    m = int(round(MASK_FRAC * h))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, m], fill=0)
    d.rectangle([0, h - m, w, h], fill=0)
    return im


class QwenScorer:
    def __init__(self, model_id: str, quant: str = "4bit"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        assert torch.cuda.is_available(), (
            "No GPU. Colab: Runtime > Change runtime type > T4 GPU > Save, then Runtime > Restart and run all."
        )
        self.torch = torch
        # whole model on the one GPU Slurm gave us; "auto" can spill to CPU when a shared node's GPU is busy
        kw = dict(device_map={"": 0})
        free, total = torch.cuda.mem_get_info(0)
        print(f"GPU 0 of CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}: "
              f"{free / 1e9:.1f} of {total / 1e9:.1f} GB free", flush=True)
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        elif quant == "fp16":
            kw["torch_dtype"] = torch.float16
        elif quant == "bf16":
            kw["torch_dtype"] = torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        tok = self.processor.tokenizer
        self.letter_ids = {}
        for L in "ABCDEFGH":
            ids = tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1, (L, ids)
            self.letter_ids[L] = ids[0]
        self.gpu = torch.cuda.get_device_name(0)

    def _inputs(self, images, text):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
        chat = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
        kw = dict(text=[chat], return_tensors="pt", padding=True)
        if images:
            kw["images"] = images
        return self.processor(**kw).to(self.model.device)

    def score(self, images, text, letters):
        torch = self.torch
        inputs = self._inputs(images, text)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        full = torch.softmax(logits, -1)
        sel = torch.tensor([self.letter_ids[L] for L in letters], device=logits.device)
        p = torch.softmax(logits[sel], -1).tolist()
        top1 = self.processor.tokenizer.decode([int(logits.argmax())])
        return dict(zip(letters, p)), top1, float(full[sel].sum()), int(inputs["input_ids"].shape[1])

    def generate(self, images, text, max_new_tokens=160):
        torch = self.torch
        inputs = self._inputs(images, text)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


class AutoScorer(QwenScorer):
    """Any Hugging Face image-text-to-text model (Qwen3-VL, InternVL3-hf, LLaVA-OneVision...).

    Same prompt, frames and scoring rule as QwenScorer; letters "A" and " A" are pooled because
    some tokenizers emit the answer letter with a leading space. Needs a recent transformers
    (>= 4.57 for Qwen3-VL); the course runs used QwenScorer with transformers 4.51.3.
    """

    def __init__(self, model_id: str, quant: str = "bf16"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        assert torch.cuda.is_available(), "No GPU visible."
        self.torch = torch
        # plain PyTorch attention; no Hub/Triton kernels (they need Python headers the cluster lacks)
        kw = dict(device_map={"": 0}, attn_implementation="sdpa")
        if quant == "4bit":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        else:
            kw["dtype"] = torch.bfloat16 if quant == "bf16" else torch.float16
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kw).eval()
        tok = self.processor.tokenizer
        self.letter_ids = {}
        for L in "ABCDEFGH":
            ids = {tok.encode(f, add_special_tokens=False)[0] for f in (L, " " + L)
                   if len(tok.encode(f, add_special_tokens=False)) == 1}
            assert ids, (L, "has no single-token form")
            self.letter_ids[L] = sorted(ids)
        self.gpu = torch.cuda.get_device_name(0)

    def _inputs(self, images, text):
        inputs = super()._inputs(images, text)
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(self.model.dtype)
        return inputs

    def score(self, images, text, letters):
        torch = self.torch
        inputs = self._inputs(images, text)
        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()
        logp = torch.log_softmax(logits, -1)
        per = torch.stack([torch.logsumexp(logp[self.letter_ids[L]], 0) for L in letters])
        top1 = self.processor.tokenizer.decode([int(logits.argmax())])
        return (dict(zip(letters, torch.softmax(per, 0).tolist())), top1, float(per.exp().sum()),
                int(inputs["input_ids"].shape[1]))


class DryScorer:
    """Fake model for testing the pipeline without a GPU (`--dry-run`). Never use its numbers."""

    def __init__(self):
        import random

        class _T:  # minimal torch stand-in
            class cuda:
                reset_peak_memory_stats = staticmethod(lambda: None)
                max_memory_allocated = staticmethod(lambda: 0)
        self.torch, self.gpu, self.rng = _T, "dry-run", random.Random(0)

    def score(self, images, text, letters):
        w = [self.rng.random() + (1.0 if L == "A" else 0) for L in letters]
        return {L: x / sum(w) for L, x in zip(letters, w)}, letters[0], 0.9, 100 + 144 * len(images)

    def generate(self, images, text, max_new_tokens=160):
        return "\n".join(f"Frame {i + 1}: a car." for i in range(len(images)))


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
            keys.add((r["qtype"], r["scene"]))
        except Exception:
            pass
    return keys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-dir", required=True)
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--conds", default="core")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "fp16", "bf16"])
    ap.add_argument("--arch", default="qwen25", choices=["qwen25", "auto"],
                    help="qwen25: Qwen2.5-VL class (course runs); auto: any HF image-text-to-text model")
    ap.add_argument("--n-clips", type=int, default=60)
    ap.add_argument("--seed", type=int, default=249)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N questions")
    ap.add_argument("--dry-run", action="store_true", help="fake model, to test the pipeline without a GPU")
    a = ap.parse_args(argv)

    conds = expand_conds(a.conds)
    qs = load_eval_set(a.qa_dir, a.n_clips)
    if a.limit:
        qs = qs[: a.limit]
    tag = ("DRYRUN-" if a.dry_run else "") + a.model.split("/")[-1] + f"-{a.quant}"
    out_dir = Path(a.out) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(qs)} questions, conditions: {conds} -> {out_dir}", flush=True)

    frames = FrameCache(a.video_dir)
    scorer = DryScorer() if a.dry_run else (AutoScorer if a.arch == "auto" else QwenScorer)(a.model, a.quant)
    torch = scorer.torch
    evidence = {}
    if any(CONDITIONS[c].get("repair") == "detector" for c in conds) and not a.dry_run:
        from .detector import build_evidence
        evidence = build_evidence(a.video_dir, sorted({q.scene for q in qs}), out_dir / "detector_tracks.json")

    for cond in conds:
        cfg = CONDITIONS[cond]
        path = out_dir / f"{cond}.jsonl"
        skip = done_keys(path)
        t_cond = time.time()
        correct = n = 0
        with open(path, "a") as fh:
            for q0 in qs:
                if (q0.qtype, q0.scene) in skip:
                    continue
                q = q0.relabelled() if cfg.get("relabel") else q0
                idx, imgs = frames.select(q.scene, cfg["n_frames"], cfg["order"], a.seed, cfg.get("mask", False))
                ev, timeline = None, None
                torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                if cfg.get("repair") == "timeline":
                    timeline = scorer.generate(imgs, f"These are {len(imgs)} frames sampled in temporal order "
                                                     f"from a roadside traffic-accident video.\n{TIMELINE_PROMPT}")
                    ev = timeline_evidence(timeline)
                elif cfg.get("repair") == "detector":
                    ev = evidence.get(q.scene, "Detector evidence: (dry run)")
                prompt = answer_prompt(q, cfg["n_frames"], ev)
                probs, top1, mass, n_tok = scorer.score(imgs, prompt, q.letters)
                lat = time.time() - t0
                pred = max(probs, key=probs.get)
                rec = dict(cond=cond, qtype=q.qtype, scene=q.scene, question=q.question,
                           listed=q.listed, content=q.content, gt=q.ground_truth, pred=pred,
                           correct=pred == q.ground_truth, probs=probs, top1=top1, letter_mass=mass,
                           frame_idx=idx, n_tokens=n_tok, latency_s=round(lat, 3),
                           peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
                           model=a.model, quant=a.quant, gpu=scorer.gpu, seed=a.seed)
                if timeline is not None:
                    rec["timeline"] = timeline
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                n += 1
                correct += rec["correct"]
                if n % 20 == 0:
                    print(f"  {cond}: {n} new, {correct}/{n} correct, {lat:.2f}s/q", flush=True)
        print(f"{cond} done in {time.time() - t_cond:.0f}s ({n} new rows)", flush=True)


if __name__ == "__main__":
    main()
