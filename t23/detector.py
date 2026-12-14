"""R2 repair: turn YOLO11 + ByteTrack tracks into a short text timeline.

The VLM gets this text as extra evidence next to the frames. Tracks are
computed once per clip on every video frame (the clips are 5 s at 10 fps)
and cached to JSON, so the VLM run does not repeat detection.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

COCO_KEEP = {0: "pedestrian", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def track_clip(video_path: str, model, min_len: int = 3) -> dict:
    tracks: dict[int, dict] = {}
    n_frames, width, height = 0, None, None
    for f_idx, res in enumerate(
        model.track(source=video_path, tracker="bytetrack.yaml", classes=list(COCO_KEEP),
                    stream=True, verbose=False, persist=True)
    ):
        n_frames += 1
        height, width = res.orig_shape
        if res.boxes is None or res.boxes.id is None:
            continue
        for box, tid, cls in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist(), res.boxes.cls.int().tolist()):
            x1, y1, x2, y2 = box
            t = tracks.setdefault(tid, {"cls": COCO_KEEP.get(cls, str(cls)), "frames": [], "cx": [], "area": []})
            t["frames"].append(f_idx)
            t["cx"].append((x1 + x2) / 2)
            t["area"].append((x2 - x1) * (y2 - y1))
    # reset tracker state between clips
    try:
        model.predictor.trackers[0].reset()
    except Exception:
        pass
    kept = {k: v for k, v in tracks.items() if len(v["frames"]) >= min_len}
    return {"n_frames": n_frames, "width": width, "height": height, "tracks": kept}


def describe(tr: dict, fps: float = 10.0, max_tracks: int = 10) -> str:
    tracks = sorted(tr["tracks"].values(), key=lambda t: t["frames"][0])
    counts = Counter(t["cls"] for t in tracks)
    W = tr.get("width") or 1
    lines = [
        f"Detector evidence (YOLO11 + ByteTrack over all {tr['n_frames']} frames, about "
        f"{tr['n_frames'] / fps:.1f} s): {len(tracks)} distinct road users tracked ("
        + ", ".join(f"{v} {k}{'s' if v > 1 else ''}" for k, v in counts.most_common()) + ")."
    ]
    for i, t in enumerate(tracks[:max_tracks], 1):
        dx = (t["cx"][-1] - t["cx"][0]) / W
        horiz = "moves left to right" if dx > 0.1 else "moves right to left" if dx < -0.1 else "stays at similar x"
        a0, a1 = t["area"][0], t["area"][-1]
        depth = "gets closer to camera" if a1 > 1.5 * a0 else "moves away from camera" if a1 < a0 / 1.5 else ""
        lines.append(
            f"- {t['cls']} #{i}: visible {t['frames'][0] / fps:.1f}-{t['frames'][-1] / fps:.1f} s, {horiz}"
            + (f", {depth}" if depth else "") + "."
        )
    if len(tracks) > max_tracks:
        lines.append(f"- ... and {len(tracks) - max_tracks} more short tracks.")
    lines.append("Detections can miss or split vehicles; use them as hints, not ground truth.")
    return "\n".join(lines)


def build_evidence(video_dir: str | Path, scenes: list[str], cache_path: str | Path,
                   weights: str = "yolo11n.pt") -> dict[str, str]:
    cache_path = Path(cache_path)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [s for s in scenes if s not in cache]
    if todo:
        from ultralytics import YOLO  # imported lazily: only R2 needs it
        model = YOLO(weights)
        for s in todo:
            cache[s] = track_clip(str(Path(video_dir) / f"{s}.mp4"), model)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache))
    return {s: describe(cache[s]) for s in scenes}
