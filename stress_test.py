"""
stress_test.py
================================================================================
Correctness validation for v2, v3 and v4 against the v1 brute-force oracle.

Two things are checked on every instance:

  1. the reported minimum DISTANCE matches the oracle exactly
     (exact equality is legitimate here: all comparisons are made on squared
     distances, which are exact in IEEE-754 for the integer inputs used below);

  2. the reported PAIR actually realises that distance -- a value-only check
     would silently accept an algorithm that returns the right number attached
     to the wrong pair of indices.

Families covered:
    random_int        generic position, integer coordinates
    random_float      generic position, real coordinates
    duplicates        forces delta = 0 (the division-by-zero trap in v4)
    collinear_x       all points on one vertical line -- every x-tie at once,
                      the case that breaks a naive "split Py by x < mid_x"
    collinear_y       all points on one horizontal line
    clustered         two tight clusters far apart: the optimum is inside a
                      cluster, so the strip is almost always empty
    cross_pair        optimum deliberately straddles the dividing line, which
                      is the only situation the strip scan exists to catch
    grid              dense lattice: massive numbers of equal distances
    tiny              n = 2, 3, 4 -- the recursion base cases

Usage:  python3 stress_test.py [trials_per_family]
================================================================================
"""

from __future__ import annotations

import math
import random
import sys

from closest_pair import brute_force, dc_naive, dc_optimized, randomized_grid

UNDER_TEST = {
    "v2_dc_naive": dc_naive,
    "v3_dc_optimized": dc_optimized,
    "v4_randomized": randomized_grid,
}


# ---------------------------------------------------------------------------
# instance generators
# ---------------------------------------------------------------------------

def random_int(rng, n):
    return [(rng.randint(-500, 500), rng.randint(-500, 500)) for _ in range(n)]


def random_float(rng, n):
    return [(rng.uniform(-1e3, 1e3), rng.uniform(-1e3, 1e3)) for _ in range(n)]


def duplicates(rng, n):
    pts = [(rng.randint(-50, 50), rng.randint(-50, 50)) for _ in range(max(1, n // 2))]
    while len(pts) < n:
        pts.append(rng.choice(pts))
    rng.shuffle(pts)
    return pts


def collinear_x(rng, n):
    x = rng.randint(-100, 100)
    return [(x, rng.randint(-500, 500)) for _ in range(n)]


def collinear_y(rng, n):
    y = rng.randint(-100, 100)
    return [(rng.randint(-500, 500), y) for _ in range(n)]


def clustered(rng, n):
    pts = []
    for cx, cy in ((0, 0), (10_000, 10_000)):
        for _ in range(n // 2):
            pts.append((cx + rng.randint(0, 20), cy + rng.randint(0, 20)))
    while len(pts) < n:
        pts.append((rng.randint(0, 20), rng.randint(0, 20)))
    rng.shuffle(pts)
    return pts


def cross_pair(rng, n):
    """Spread points out, then plant one very close pair across x = 0."""
    pts = [(rng.randint(-500, -50), rng.randint(-500, 500)) for _ in range(n // 2)]
    pts += [(rng.randint(50, 500), rng.randint(-500, 500)) for _ in range(n - n // 2 - 2)]
    y = rng.randint(-500, 500)
    pts += [(-1, y), (1, y)]          # the planted optimum, straddling the median
    rng.shuffle(pts)
    return pts


def grid(rng, n):
    side = max(2, int(math.isqrt(n)) + 1)
    pts = [(i, j) for i in range(side) for j in range(side)]
    rng.shuffle(pts)
    return pts[:n]


def tiny(rng, n):
    return [(rng.randint(-5, 5), rng.randint(-5, 5)) for _ in range(rng.choice((2, 3, 4)))]


FAMILIES = {
    "random_int": random_int,
    "random_float": random_float,
    "duplicates": duplicates,
    "collinear_x": collinear_x,
    "collinear_y": collinear_y,
    "clustered": clustered,
    "cross_pair": cross_pair,
    "grid": grid,
    "tiny": tiny,
}


# ---------------------------------------------------------------------------
# checking
# ---------------------------------------------------------------------------

def realised(points, pair) -> float:
    i, j = pair
    if i == j:
        raise AssertionError("returned a point paired with itself")
    dx = points[i][0] - points[j][0]
    dy = points[i][1] - points[j][1]
    return math.sqrt(dx * dx + dy * dy)


def check_instance(points, family, trial) -> list[str]:
    failures = []
    expected, _ = brute_force(points)

    for name, fn in UNDER_TEST.items():
        got, pair = fn(points)

        if got != expected:
            failures.append(
                f"{family}#{trial} {name}: distance {got!r} != oracle {expected!r} "
                f"(n={len(points)})"
            )
            continue

        back = realised(points, pair)
        if back != got:
            failures.append(
                f"{family}#{trial} {name}: pair {pair} realises {back!r}, "
                f"but {got!r} was reported (n={len(points)})"
            )

    return failures


def main() -> int:
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    rng = random.Random(20261231)

    total = 0
    all_failures: list[str] = []

    print(f"Running {trials} trials x {len(FAMILIES)} families "
          f"= {trials * len(FAMILIES)} instances\n")

    for family, gen in FAMILIES.items():
        family_failures = []
        for t in range(trials):
            n = rng.randint(2, 60)
            points = gen(rng, n)
            if len(points) < 2:
                continue
            total += 1
            family_failures += check_instance(points, family, t)
        status = "PASS" if not family_failures else f"FAIL ({len(family_failures)})"
        print(f"  {family:16s} {status}")
        all_failures += family_failures

    print()
    if all_failures:
        print(f"{len(all_failures)} failure(s); first 10:")
        for line in all_failures[:10]:
            print("   ", line)
        return 1

    print(f"All {total} instances passed "
          f"({total * len(UNDER_TEST)} algorithm runs, exact distance + pair match).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
