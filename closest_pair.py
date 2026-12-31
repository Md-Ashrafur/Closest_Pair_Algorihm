"""
closest_pair.py
================================================================================
Closest Pair of Points in the Plane -- four successive algorithms.

    v1  brute_force      O(n^2)                exhaustive enumeration
    v2  dc_naive         O(n log^2 n)          divide & conquer, strip re-sorted
                                               by y at every recursion level
    v3  dc_optimized     O(n log n)            divide & conquer, global pre-sort
                                               + linear-time y-order maintenance
    v4  randomized_grid  O(n) expected         randomized incremental construction
                                               with a hashed uniform grid
                                               (Rabin 1976; Khuller & Matias 1995)

All four return the pair of *indices* into the input sequence, so the caller can
recover the actual points.  Comparisons are performed on SQUARED distances
throughout; the square root is taken exactly once, on return.  This removes
n^2/2 transcendental calls and -- more importantly -- makes every comparison
exact for integer inputs, so the reported optimum is not perturbed by
floating-point rounding.

Course:  Algorithm II (A(II)), 2026 Autumn, Wuhan Textile University
--------------------------------------------------------------------------------
"""

from __future__ import annotations

import math
import random
from typing import Sequence

Point = tuple[float, float]
Result = tuple[float, tuple[int, int]]

INF = float("inf")

# A point is carried internally as (x, y, original_index) so that the index
# survives the two independent sorts used by v3.
_Tagged = tuple[float, float, int]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _sq(a: _Tagged, b: _Tagged) -> float:
    """Squared Euclidean distance.  No sqrt: order-preserving and exact on ints."""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy


def _tag(points: Sequence[Point]) -> list[_Tagged]:
    return [(p[0], p[1], i) for i, p in enumerate(points)]


def _check(points: Sequence[Point]) -> None:
    if len(points) < 2:
        raise ValueError("closest pair is undefined for fewer than 2 points")


def _brute_tagged(pts: Sequence[_Tagged]) -> tuple[float, tuple[int, int] | None]:
    """Brute force on tagged points; returns (squared distance, index pair)."""
    best, pair = INF, None
    m = len(pts)
    for i in range(m - 1):
        a = pts[i]
        ax, ay = a[0], a[1]
        for j in range(i + 1, m):
            b = pts[j]
            dx = ax - b[0]
            dy = ay - b[1]
            d = dx * dx + dy * dy
            if d < best:
                best, pair = d, (a[2], b[2])
    return best, pair


# ---------------------------------------------------------------------------
# v1  --  brute force,  Theta(n^2)
# ---------------------------------------------------------------------------

def brute_force(points: Sequence[Point]) -> Result:
    """Examine all C(n,2) pairs.  Serves as the correctness oracle for v2-v4."""
    _check(points)
    best, pair = _brute_tagged(_tag(points))
    return math.sqrt(best), pair


# ---------------------------------------------------------------------------
# v2  --  naive divide & conquer,  O(n log^2 n)
# ---------------------------------------------------------------------------
#
# Recurrence:  T(n) = 2 T(n/2) + O(n log n)  ==>  T(n) = O(n log^2 n)
#
# The O(n log n) combine term is entirely due to re-sorting the strip by y
# inside every recursive call.  v3 removes exactly this term and nothing else,
# which is what makes the v2 -> v3 comparison a clean, isolated experiment.
# ---------------------------------------------------------------------------

def dc_naive(points: Sequence[Point]) -> Result:
    _check(points)
    px = sorted(_tag(points))               # lexicographic by (x, y, index)
    best, pair = _dc_naive_rec(px)
    return math.sqrt(best), pair


def _dc_naive_rec(px: list[_Tagged]) -> tuple[float, tuple[int, int] | None]:
    n = len(px)
    if n <= 3:                              # base case: 1 or 3 comparisons
        return _brute_tagged(px)

    mid = n >> 1
    mid_x = px[mid][0]

    d_left, pair_left = _dc_naive_rec(px[:mid])
    d_right, pair_right = _dc_naive_rec(px[mid:])

    if d_left <= d_right:
        best, pair = d_left, pair_left
    else:
        best, pair = d_right, pair_right

    if best == 0.0:                         # duplicate found: nothing can beat 0
        return best, pair

    # --- combine: only points within delta of the dividing line can matter ----
    strip = [p for p in px if (p[0] - mid_x) ** 2 < best]
    strip.sort(key=lambda p: p[1])          # <<< the O(k log k) penalty

    best, pair = _scan_strip(strip, best, pair)
    return best, pair


# ---------------------------------------------------------------------------
# v3  --  optimized divide & conquer,  O(n log n)
# ---------------------------------------------------------------------------
#
# Recurrence:  T(n) = 2 T(n/2) + O(n)  ==>  T(n) = O(n log n)   (Master theorem,
# case 2:  a = 2, b = 2, f(n) = Theta(n) = Theta(n^{log_b a})).
#
# Two arrays are sorted ONCE, before the recursion starts:
#     Px -- all points by x,   Py -- all points by y.
# At each level Py is split into Ly / Ry by a single linear scan, which
# preserves y-order in both halves.  The strip is therefore already sorted by y
# and needs no sort at all.
#
# Side lookup uses a bytearray indexed by the original point index, giving O(1)
# WORST-CASE membership.  A hash set would give O(1) only in expectation and
# would leak randomization into an algorithm we want to claim is deterministic
# and comparison-based -- which matters for the Omega(n log n) optimality
# argument in the report.
# ---------------------------------------------------------------------------

def dc_optimized(points: Sequence[Point]) -> Result:
    _check(points)
    pts = _tag(points)
    px = sorted(pts)                                  # by (x, y, index)
    py = sorted(pts, key=lambda p: (p[1], p[0]))      # by (y, x)
    side = bytearray(len(pts))                        # scratch: 0 = left, 1 = right
    best, pair = _dc_opt_rec(px, py, side)
    return math.sqrt(best), pair


def _dc_opt_rec(
    px: list[_Tagged], py: list[_Tagged], side: bytearray
) -> tuple[float, tuple[int, int] | None]:
    n = len(px)
    if n <= 3:
        return _brute_tagged(px)

    mid = n >> 1
    mid_x = px[mid][0]
    lx, rx = px[:mid], px[mid:]

    # Partition Py in Theta(n) while preserving the y-order of both halves.
    for p in lx:
        side[p[2]] = 0
    for p in rx:
        side[p[2]] = 1
    ly: list[_Tagged] = []
    ry: list[_Tagged] = []
    for p in py:
        if side[p[2]] == 0:
            ly.append(p)
        else:
            ry.append(p)

    d_left, pair_left = _dc_opt_rec(lx, ly, side)
    d_right, pair_right = _dc_opt_rec(rx, ry, side)

    if d_left <= d_right:
        best, pair = d_left, pair_left
    else:
        best, pair = d_right, pair_right

    if best == 0.0:
        return best, pair

    # py is already y-sorted, so the strip inherits that order for free.
    strip = [p for p in py if (p[0] - mid_x) ** 2 < best]
    best, pair = _scan_strip(strip, best, pair)
    return best, pair


# ---------------------------------------------------------------------------
# shared strip scan  --  the geometric packing argument, in code
# ---------------------------------------------------------------------------

def _scan_strip(
    strip: list[_Tagged], best: float, pair: tuple[int, int] | None
) -> tuple[float, tuple[int, int] | None]:
    """
    Scan a y-sorted strip of width 2*delta.

    The inner loop breaks as soon as the y-gap alone reaches delta.  By the
    packing lemma (a delta/2 x delta/2 box has diagonal delta/sqrt(2) < delta,
    so it holds at most one point of the already-solved halves), at most 7
    successors of any point survive that test.  The loop is therefore O(1)
    amortised per point and the whole scan is O(|strip|) -- NOT O(|strip|^2).
    """
    m = len(strip)
    for i in range(m):
        a = strip[i]
        ax, ay = a[0], a[1]
        for j in range(i + 1, m):
            b = strip[j]
            dy = b[1] - ay
            if dy * dy >= best:
                break                       # no later point can be closer either
            dx = ax - b[0]
            d = dx * dx + dy * dy
            if d < best:
                best, pair = d, (a[2], b[2])
    return best, pair


# ---------------------------------------------------------------------------
# v4  --  randomized incremental with a hashed grid,  O(n) expected
# ---------------------------------------------------------------------------
#
# Insert the points in uniformly random order, maintaining
#     delta_i = closest-pair distance among the first i points
# and a hash grid of cell size delta_i, keyed by (floor(x/delta), floor(y/delta)).
#
# * Query.  Any point closer than delta_i to a new point p must lie in p's own
#   cell or one of its 8 neighbours.  Every cell holds O(1) points, because all
#   inserted points are pairwise >= delta_i apart and a delta x delta square
#   admits at most 4 such points.  So a query costs O(1).
#
# * Rebuild.  delta only shrinks when point i is itself part of the new closest
#   pair.  Under a random insertion order that happens with probability <= 2/i
#   (backwards analysis: of the i points present, only the 2 endpoints of the
#   current optimum could have caused it).  Rebuilding costs O(i), so the total
#   expected rebuild cost is  sum_{i<=n} (2/i) * O(i) = O(n).
#
# This beats the Omega(n log n) comparison lower bound precisely because it is
# NOT a comparison algorithm: the floor function and hashing are algebraic
# operations outside that model.
# ---------------------------------------------------------------------------

def randomized_grid(points: Sequence[Point], seed: int | None = None) -> Result:
    _check(points)
    rng = random.Random(seed)
    pts = _tag(points)
    rng.shuffle(pts)
    n = len(pts)

    best = _sq(pts[0], pts[1])
    pair: tuple[int, int] = (pts[0][2], pts[1][2])
    if best == 0.0:
        return 0.0, pair

    cell = math.sqrt(best)
    grid: dict[tuple[int, int], list[_Tagged]] = {}
    for q in pts[:2]:
        grid.setdefault((math.floor(q[0] / cell), math.floor(q[1] / cell)), []).append(q)

    for i in range(2, n):
        p = pts[i]
        cx = math.floor(p[0] / cell)
        cy = math.floor(p[1] / cell)

        # --- query the 3 x 3 neighbourhood ----------------------------------
        found_d, found_pair = best, None
        for ax in (cx - 1, cx, cx + 1):
            for ay in (cy - 1, cy, cy + 1):
                bucket = grid.get((ax, ay))
                if bucket is None:
                    continue
                for q in bucket:
                    d = _sq(p, q)
                    if d < found_d:
                        found_d, found_pair = d, (p[2], q[2])

        if found_pair is None:
            # delta unchanged: p just joins the grid, O(1)
            grid.setdefault((cx, cy), []).append(p)
        else:
            # delta shrank: rebuild the grid at the finer resolution, O(i)
            best, pair = found_d, found_pair
            if best == 0.0:
                return 0.0, pair
            cell = math.sqrt(best)
            grid = {}
            for q in pts[: i + 1]:
                grid.setdefault(
                    (math.floor(q[0] / cell), math.floor(q[1] / cell)), []
                ).append(q)

    return math.sqrt(best), pair


# ---------------------------------------------------------------------------
# registry, used by stress_test.py and benchmark.py
# ---------------------------------------------------------------------------

ALGORITHMS = {
    "v1_brute_force":    brute_force,
    "v2_dc_naive":       dc_naive,
    "v3_dc_optimized":   dc_optimized,
    "v4_randomized":     randomized_grid,
}

COMPLEXITY = {
    "v1_brute_force":  "O(n^2)",
    "v2_dc_naive":     "O(n log^2 n)",
    "v3_dc_optimized": "O(n log n)",
    "v4_randomized":   "O(n) expected",
}


if __name__ == "__main__":
    demo = [(2, 3), (12, 30), (40, 50), (5, 1), (12, 10), (3, 4)]
    for name, fn in ALGORITHMS.items():
        d, (i, j) = fn(demo)
        print(f"{name:18s} {COMPLEXITY[name]:16s} d = {d:.6f}  pair = {demo[i]}, {demo[j]}")
