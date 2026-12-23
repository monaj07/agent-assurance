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


def chance_of_split(one_way: int, other_way: int) -> float:
    """How often chance alone would split the disagreements between two versions this unevenly.

    Two versions of the agent ran the same cases. Where both passed or both failed, the case says
    nothing about which is better. Only the disagreements do: ``one_way`` cases that only the first
    version passed, and ``other_way`` cases that only the second passed.

    If the versions were equally good, each disagreement would be like a fair coin: as likely to go
    one way as the other. This is the chance that fair coins give a split at least this uneven, in
    either direction. A small number means that luck is a poor explanation. It is called the exact
    McNemar test, and the result is its p-value.

    Example:
        >>> chance_of_split(2, 0)  # two coins land the same way half the time
        0.5
        >>> # (10 Heads, 0 Tails -> 1 way), (9 Heads, 1 Tail -> 10 ways),
        >>> # (1 Head, 9 Tails -> 10 ways), (0 Heads, 10 Tails -> 1 way)
        >>> chance_of_split(9, 1)
        0.021484375
    """
    if one_way < 0 or other_way < 0:
        raise ValueError(f"cannot split disagreements into {one_way} and {other_way}")

    coins = one_way + other_way
    # Of the 2**coins ways the coins can land, count those with this few, or fewer, on one side.
    ways = 0
    for number in range(min(one_way, other_way) + 1):
        ways += math.comb(coins, number)
    # Double it, because the split could have been as uneven in the other direction. An even split
    # is then counted twice, which can give more than 1.
    return min(1.0, 2 * ways / 2**coins)
