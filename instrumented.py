"""
instrumented.py
================================================================================
Machine-independent operation counting for v2 (naive D&C) and v3 (optimised D&C).

MOTIVATION
----------
Wall-clock time on CPython does NOT separate O(n log^2 n) from O(n log n) for
this pair of algorithms, and it is worth being precise about why:

  * v2's extra cost is  list.sort  on the strip -- executed by Timsort in
    compiled C, roughly 10-50 ns per comparison;
  * v3's extra cost is the linear partition of Py -- executed as interpreted
    Python bytecode, roughly 100-300 ns per element.

The asymptotic penalty v2 pays is a factor of log n, which grows only from
about 10 to 20 across the three decades of n a laptop can measure.  A constant
factor of ~50 in the opposite direction completely masks it.  Timing alone
would therefore produce a plot that appears to refute correct theory.

The fix is to count ELEMENTARY OPERATIONS instead of seconds.  Counts are
independent of interpreter, machine and compiler, so they test the recurrence
rather than the implementation:

    T_v2(n) = 2 T(n/2) + Theta(n log n)   ==>   Theta(n log^2 n)
    T_v3(n) = 2 T(n/2) + Theta(n)         ==>   Theta(n log n)

Three counters are maintained:

    dist_evals        squared-distance evaluations (identical in both, this is
                      the strip scan plus the base cases)
    sort_comparisons  EXACT count of element comparisons performed by the strip
                      sort, obtained by sorting wrapper objects whose __lt__
                      increments the counter.  Zero for v3 by construction.
    partition_ops     elements moved while splitting Py into Ly / Ry.
                      Zero for v2 by construction.

    total = dist_evals + sort_comparisons + partition_ops

Both algorithms are re-implemented here rather than reusing closest_pair.py, so
that the production code stays free of counter bookkeeping.  stress_test-style
agreement with the production versions is re-verified in self_check() below.
================================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Counters:
    dist_evals: int = 0
    sort_comparisons: int = 0
    partition_ops: int = 0

    @property
    def total(self) -> int:
        return self.dist_evals + self.sort_comparisons + self.partition_ops


class _CountingKey:
    """Wraps a y-coordinate so that every comparison made by list.sort is seen."""

    __slots__ = ("y", "ctr")

    def __init__(self, y: float, ctr: Counters):
        self.y = y
        self.ctr = ctr

    def __lt__(self, other: "_CountingKey") -> bool:
        self.ctr.sort_comparisons += 1
        return self.y < other.y


def _tag(points):
    return [(p[0], p[1], i) for i, p in enumerate(points)]


def _brute(pts, ctr: Counters):
    best, pair = float("inf"), None
    m = len(pts)
    for i in range(m - 1):
        a = pts[i]
        for j in range(i + 1, m):
            b = pts[j]
            ctr.dist_evals += 1
            dx = a[0] - b[0]
            dy = a[1] - b[1]
            d = dx * dx + dy * dy
            if d < best:
                best, pair = d, (a[2], b[2])
    return best, pair


def _scan(strip, best, pair, ctr: Counters):
    m = len(strip)
    for i in range(m):
        a = strip[i]
        for j in range(i + 1, m):
            b = strip[j]
            dy = b[1] - a[1]
            if dy * dy >= best:
                break
            ctr.dist_evals += 1
            dx = a[0] - b[0]
            d = dx * dx + dy * dy
            if d < best:
                best, pair = d, (a[2], b[2])
    return best, pair


# ---------------------------------------------------------------------------
# v2 -- strip re-sorted by y at every level
# ---------------------------------------------------------------------------

def dc_naive_counted(points):
    ctr = Counters()
    px = sorted(_tag(points))
    best, pair = _v2(px, ctr)
    return math.sqrt(best), pair, ctr


def _v2(px, ctr):
    n = len(px)
    if n <= 3:
        return _brute(px, ctr)
    mid = n >> 1
    mid_x = px[mid][0]
    d1, p1 = _v2(px[:mid], ctr)
    d2, p2 = _v2(px[mid:], ctr)
    best, pair = (d1, p1) if d1 <= d2 else (d2, p2)
    if best == 0.0:
        return best, pair
    strip = [p for p in px if (p[0] - mid_x) ** 2 < best]
    strip.sort(key=lambda p: _CountingKey(p[1], ctr))      # <-- counted exactly
    return _scan(strip, best, pair, ctr)


# ---------------------------------------------------------------------------
# v3 -- global pre-sort, linear partition, no strip sort at all
# ---------------------------------------------------------------------------

def dc_optimized_counted(points):
    ctr = Counters()
    pts = _tag(points)
    px = sorted(pts)
    py = sorted(pts, key=lambda p: (p[1], p[0]))
    side = bytearray(len(pts))
    best, pair = _v3(px, py, side, ctr)
    return math.sqrt(best), pair, ctr


def _v3(px, py, side, ctr):
    n = len(px)
    if n <= 3:
        return _brute(px, ctr)
    mid = n >> 1
    mid_x = px[mid][0]
    lx, rx = px[:mid], px[mid:]
    for p in lx:
        side[p[2]] = 0
    for p in rx:
        side[p[2]] = 1
    ly, ry = [], []
    for p in py:
        ctr.partition_ops += 1
        if side[p[2]] == 0:
            ly.append(p)
        else:
            ry.append(p)
    d1, p1 = _v3(lx, ly, side, ctr)
    d2, p2 = _v3(rx, ry, side, ctr)
    best, pair = (d1, p1) if d1 <= d2 else (d2, p2)
    if best == 0.0:
        return best, pair
    strip = [p for p in py if (p[0] - mid_x) ** 2 < best]
    return _scan(strip, best, pair, ctr)


# ---------------------------------------------------------------------------

def self_check(trials: int = 200) -> None:
    """Confirm the counted variants return the same optima as production code."""
    import random
    from closest_pair import brute_force

    rng = random.Random(99)
    for _ in range(trials):
        n = rng.randint(2, 40)
        pts = [(rng.randint(-200, 200), rng.randint(-200, 200)) for _ in range(n)]
        expected, _ = brute_force(pts)
        for fn in (dc_naive_counted, dc_optimized_counted):
            got, _, _ = fn(pts)
            assert got == expected, f"{fn.__name__}: {got} != {expected}"
    print(f"self_check: {trials} instances agree with the brute-force oracle")


if __name__ == "__main__":
    self_check()
