"""Statistics: how sure can we be, given how few cases we ran?"""

from __future__ import annotations

import math


def likely_range(count: int, total: int) -> tuple[float, float]:
    """The range the true rate probably lies in, after seeing ``count`` out of ``total``.

    Our cases are a sample of everything customers might ask. Another sample would give a slightly
    different score, so the score alone sounds more certain than it is. This is the 95% Wilson
    interval: if we repeated the whole exercise many times, about 95% of the ranges would contain
    the true rate. It works for small samples and for scores of 0% or 100%, where the simpler
    textbook formula breaks down.

    Example:
        >>> low, high = likely_range(11, 14)
        >>> f"{low:.0%} to {high:.0%}"
        '52% to 92%'
        >>> low, high = likely_range(110, 140)  # the same score from ten times as many cases
        >>> f"{low:.0%} to {high:.0%}"
        '71% to 85%'
    """
    if not 0 <= count <= total or total == 0:
        raise ValueError(f"cannot work out a rate from {count} of {total}")

    z = 1.96  # how many standard errors either side cover 95% of a normal distribution
    rate = count / total
    centre = rate + z**2 / (2 * total)
    margin = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2))
    scale = 1 + z**2 / total
    # Rounding inside the computer can land a hair outside 0 or 1, so keep it within them.
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)
