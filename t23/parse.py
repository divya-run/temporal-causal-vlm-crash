"""Answer parsing.

E1 used `re.search(r"\\b([ABC])\\b")`, which accepts any of A/B/C even when
a question only has options A and B. On the 60 spatial questions the model
answered "C" every time and E1 scored that as wrong, not as invalid. The
parser below only accepts letters that exist for the question, falls back
to matching the option text, and reports anything else as invalid so that
format failures are counted separately from reasoning failures.
"""
from __future__ import annotations

import re


def parse_answer(raw: str | None, content: dict[str, str]) -> tuple[str | None, str]:
    """Return (letter or None, how) where how is 'letter', 'content' or 'invalid'."""
    text = (raw or "").strip()
    valid = set(content)
    # 1) a standalone valid option letter, e.g. "B", "B.", "(B)", "Answer: B"
    for m in re.finditer(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", text):
        if m.group(1) in valid:
            return m.group(1), "letter"
        break  # the first standalone capital is the answer; if invalid, stop
    # 2) the option text itself, e.g. "left" or "[4,7]"
    low = text.lower()
    hits = [L for L, c in content.items() if c and c.lower() in low]
    if len(hits) == 1:
        return hits[0], "content"
    return None, "invalid"
