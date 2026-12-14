"""AccidentBench / M4R question loading.

M4R stores options as strings like "C. [8,11]" and lists them in a
scrambled order, so the option *letter* and the option *position* are
independent. Several analyses in this project depend on that, so every
question is normalised into an explicit letter -> content mapping.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

QA_FILES = {
    "temporal": "temporal_causal_reasoning.json",
    "spatial": "spatial_reasoning.json",
    "intent": "intent_goal_reasoning.json",
}
QTYPES = tuple(QA_FILES)

_OPT_RE = re.compile(r"^\s*([A-Z])\s*[.)]\s*(.*)$", re.S)


@dataclass
class Question:
    qtype: str
    scene: str
    question: str
    ground_truth: str
    listed: list[str]                       # letters in the order they are shown
    content: dict[str, str] = field(default_factory=dict)  # letter -> option text
    qid: int | None = None

    @property
    def letters(self) -> list[str]:
        return sorted(self.content)

    @property
    def gt_content(self) -> str:
        return self.content.get(self.ground_truth, "")

    def options_text(self) -> str:
        return "\n".join(f"{L}. {self.content[L]}" for L in self.listed)

    def relabelled(self) -> "Question":
        """Re-letter the options A, B, C... in the order they are listed.

        Content and listing order are unchanged; only the IDs move. Used for
        the option-ID (letter) bias ablation.
        """
        new_letters = [chr(ord("A") + i) for i in range(len(self.listed))]
        remap = dict(zip(self.listed, new_letters))
        return Question(
            qtype=self.qtype,
            scene=self.scene,
            question=self.question,
            ground_truth=remap[self.ground_truth],
            listed=new_letters,
            content={remap[L]: c for L, c in self.content.items()},
            qid=self.qid,
        )


def parse_options(options: list[str]) -> tuple[list[str], dict[str, str]]:
    listed, content = [], {}
    for o in options:
        m = _OPT_RE.match(o)
        if not m:
            raise ValueError(f"unparseable option: {o!r}")
        L, text = m.group(1), m.group(2).strip()
        listed.append(L)
        content[L] = text
    return listed, content


def to_question(raw: dict, qtype: str) -> Question:
    listed, content = parse_options(raw["options"])
    return Question(
        qtype=qtype,
        scene=raw["scene_name"],
        question=raw["question"].strip(),
        ground_truth=raw["ground_truth"].strip(),
        listed=listed,
        content=content,
        qid=raw.get("id"),
    )


def load_pool(qa_dir: str | Path, qtype: str) -> list[Question]:
    """All questions of one type in a split (e.g. land_space/short/easy)."""
    with open(Path(qa_dir) / QA_FILES[qtype]) as f:
        raw = json.load(f)
    out = []
    for r in raw:
        try:
            q = to_question(r, qtype)
        except ValueError:
            continue
        if q.ground_truth in q.content:
            out.append(q)
    return out


def load_eval_set(qa_dir: str | Path, n_clips: int = 60, qtypes=QTYPES) -> list[Question]:
    """The diagnostic set: the first question of each type for scenes 1..n_clips.

    This reproduces the E1 selection (first 60 entries per QA file, which is
    exactly one question per scene 000001-000060).
    """
    wanted = {f"{i:06d}" for i in range(1, n_clips + 1)}
    out = []
    for t in qtypes:
        seen = set()
        for q in load_pool(qa_dir, t):
            if q.scene in wanted and q.scene not in seen:
                out.append(q)
                seen.add(q.scene)
    return out


def held_out_pool(qa_dir: str | Path, qtype: str, eval_scenes: set[str]) -> list[Question]:
    """Questions of the same split whose scenes are NOT in the evaluation set."""
    return [q for q in load_pool(qa_dir, qtype) if q.scene not in eval_scenes]
