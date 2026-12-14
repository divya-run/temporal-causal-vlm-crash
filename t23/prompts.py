"""Prompt construction.

Fix relative to E1: the answer instruction lists only the option letters
that exist for the question ("A or B" for spatial), instead of always
"A, B, or C". The E1 spatial prompt offered a non-existent option C and the
model chose it 60/60 times.

The spatial-fix notebook drafted on Dec 1 also said "A means left, B means
right". That mapping is wrong for this data: M4R scrambles letters, e.g.
scene 000002 lists "B. left" and "A. right". The prompt below never states
a letter->meaning mapping; it only shows the options as listed.
"""
from __future__ import annotations

from .data import Question


def letters_phrase(letters: list[str]) -> str:
    letters = sorted(letters)
    if len(letters) == 1:
        return letters[0]
    if len(letters) == 2:
        return f"{letters[0]} or {letters[1]}"
    return ", ".join(letters[:-1]) + f", or {letters[-1]}"


def header(n_frames: int) -> str:
    if n_frames == 0:
        return "Answer this question about a roadside traffic-accident video."
    if n_frames == 1:
        return "This is one frame from a roadside traffic-accident video."
    return f"These are {n_frames} frames sampled in temporal order from a roadside traffic-accident video."


def answer_prompt(q: Question, n_frames: int, evidence: str | None = None) -> str:
    parts = [header(n_frames)]
    if evidence:
        parts.append(evidence.strip())
    parts.append(q.question)
    parts.append(q.options_text())
    parts.append(f"Answer with only the letter of the correct option ({letters_phrase(q.letters)}).")
    return "\n".join(parts)


TIMELINE_PROMPT = (
    "Describe only what is visible, frame by frame, in order. One line per frame, "
    "starting 'Frame k:'. Mention each vehicle (colour/type), its position and direction "
    "of travel, and whether a collision is visible. Do not guess causes."
)


def timeline_evidence(timeline: str) -> str:
    return "Observed timeline (written from the frames before answering):\n" + timeline.strip()
