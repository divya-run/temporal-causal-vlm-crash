"""Experimental conditions (probes, ablations, repairs) and frame selection.

Every condition changes one thing relative to `orig4`, the E1 setting
(4 uniformly sampled frames, shown in temporal order).
"""
from __future__ import annotations

import random
import zlib

CONDITIONS: dict[str, dict] = {
    # --- core diagnosis (E2) ---
    "orig4":     dict(n_frames=4, order="original", desc="4 frames, true order (E1 setting, fixed prompt)"),
    "shuffle4":  dict(n_frames=4, order="shuffle",  desc="P1: same 4 frames, random order"),
    "reverse4":  dict(n_frames=4, order="reverse",  desc="P2: same 4 frames, reversed"),
    "single1":   dict(n_frames=1, order="original", desc="P4: middle frame only"),
    "blind":     dict(n_frames=0, order="original", desc="no video: question + options only"),
    # --- ablations ---
    "orig2":     dict(n_frames=2, order="original", desc="P5: 2 frames"),
    "orig8":     dict(n_frames=8, order="original", desc="8 frames, true order"),
    "shuffle8":  dict(n_frames=8, order="shuffle",  desc="8 frames, random order"),
    "orig4_mask":    dict(n_frames=4, order="original", mask=True,
                          desc="4 frames, top/bottom 12% blacked out (removes burned-in timestamps)"),
    "shuffle4_mask": dict(n_frames=4, order="shuffle", mask=True,
                          desc="shuffled + timestamps masked: order cue only from scene content"),
    "relabel4":  dict(n_frames=4, order="original", relabel=True,
                      desc="option IDs re-lettered A,B,C in listed order (letter-bias ablation)"),
    # --- repairs (E3) ---
    "r1_orig4":    dict(n_frames=4, order="original", repair="timeline", desc="R1 timeline-first prompting"),
    "r1_shuffle4": dict(n_frames=4, order="shuffle",  repair="timeline", desc="R1 on shuffled frames"),
    "r2_orig4":    dict(n_frames=4, order="original", repair="detector", desc="R2 YOLO11+ByteTrack evidence"),
}

TIERS = {
    "core": ["orig4", "shuffle4", "reverse4", "single1", "blind"],
    "ablation": ["orig2", "orig8", "shuffle8", "relabel4", "orig4_mask", "shuffle4_mask"],
    "repair": ["r1_orig4", "r1_shuffle4", "r2_orig4"],
}


MASK_FRAC = 0.12  # most M4R dashcam clips burn a date/time overlay into the top or bottom strip


def sample_indices(total: int, n: int) -> list[int]:
    """Uniform sampling identical to E1: int(i * total / n). n=1 -> middle frame."""
    if n <= 0 or total <= 0:
        return []
    if n == 1:
        return [total // 2]
    return sorted({int(i * total / n) for i in range(n)})


def scene_seed(scene: str, base_seed: int = 249) -> int:
    return (zlib.crc32(scene.encode()) + base_seed) & 0xFFFFFFFF


def order_permutation(n: int, order: str, scene: str, base_seed: int = 249) -> list[int]:
    """Permutation of positions 0..n-1. Shuffles are seeded per scene and never identity."""
    idx = list(range(n))
    if order == "original" or n <= 1:
        return idx
    if order == "reverse":
        return idx[::-1]
    if order == "shuffle":
        rng = random.Random(scene_seed(scene, base_seed))
        perm = idx[:]
        while perm == idx:
            rng.shuffle(perm)
        return perm
    raise ValueError(order)
