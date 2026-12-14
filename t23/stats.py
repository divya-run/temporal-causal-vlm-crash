"""Small-sample statistics with no SciPy dependency (n = 60 per type)."""
from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p): one-sided test against chance."""
    return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def binom_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial test (sum of outcomes no more likely than k)."""
    pk = math.comb(n, k) * p**k * (1 - p) ** (n - k)
    tot = 0.0
    for i in range(n + 1):
        pi = math.comb(n, i) * p**i * (1 - p) ** (n - i)
        if pi <= pk * (1 + 1e-9):
            tot += pi
    return min(1.0, tot)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar test on discordant pairs b (only A right) and c (only B right)."""
    n = b + c
    if n == 0:
        return 1.0
    return binom_two_sided(min(b, c), n, 0.5)


def fmt_p(p: float) -> str:
    if p != p:
        return "--"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"
