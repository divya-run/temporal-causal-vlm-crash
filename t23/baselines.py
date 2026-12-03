"""Blind (no-video, no-model) baselines.

These answer every question without looking at the video. If a blind rule
matches the VLM, the benchmark score cannot be evidence of video reasoning.
All priors are estimated on the held-out part of the same split (questions
whose scenes are not in the 60-clip evaluation set), so nothing is fitted
on the evaluation items.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from .data import Question


def norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def chance(questions: list[Question]) -> float:
    return sum(1 / len(q.content) for q in questions) / len(questions)


def always_letter(questions: list[Question], letter: str = "A") -> list[str | None]:
    return [letter if letter in q.content else None for q in questions]


class ContentPrior:
    """Pick the option whose *text* was most often correct in the held-out pool.

    `conditioned=True` first looks only at held-out questions with the same
    (normalised) question wording, and falls back to the global prior.
    Ties break toward the earlier-listed option (deterministic).
    """

    def __init__(self, pool: list[Question], conditioned: bool = False, min_support: int = 5):
        self.conditioned = conditioned
        self.min_support = min_support
        self.glob = Counter(q.gt_content for q in pool)
        self.by_q: dict[str, Counter] = defaultdict(Counter)
        for q in pool:
            self.by_q[norm_q(q.question)][q.gt_content] += 1

    def _counter(self, q: Question) -> Counter:
        if self.conditioned:
            c = self.by_q.get(norm_q(q.question))
            if c and sum(c.values()) >= self.min_support:
                return c
        return self.glob

    def predict(self, q: Question) -> str:
        c = self._counter(q)
        best = max(q.listed, key=lambda L: (c.get(q.content[L], 0), -q.listed.index(L)))
        return best

    def predict_all(self, qs: list[Question]) -> list[str]:
        return [self.predict(q) for q in qs]


def accuracy(qs: list[Question], preds: list[str | None]) -> tuple[int, int]:
    k = sum(1 for q, p in zip(qs, preds) if p == q.ground_truth)
    return k, len(qs)
