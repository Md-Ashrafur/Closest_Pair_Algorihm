"""
benchmark.py
================================================================================
Empirical study of the four closest-pair algorithms.  Three experiments, three
figures, two CSV files.

  EXPERIMENT A -- wall-clock runtime, uniformly random points
      All four algorithms.  Establishes the v1 -> v2 transition (quadratic to
      near-linear), which is enormous and plainly visible.
      ->  fig_runtime.png, results_time.csv

  EXPERIMENT B -- operation counts, worst-case points
      v2 vs v3 only.  Wall-clock CANNOT resolve these two (see the note below),
      so elementary operations are counted exactly instead.
      ->  fig_operations.png, results_ops.csv

  EXPERIMENT C -- normalised diagnostic
      Divides each count by its predicted growth function.  A flat line is a
      confirmed complexity class; this is the figure that actually demonstrates
      the claimed complexity drop.
      ->  fig_normalized.png

WHY EXPERIMENT B DOES NOT USE A CLOCK
-------------------------------------
v2's surplus cost is list.sort on the strip, run by Timsort in compiled C
(~10-50 ns/comparison).  v3's surplus cost is the linear partition of Py, run
as interpreted bytecode (~100-300 ns/element).  The asymptotic penalty v2 pays
is a factor of log n, which grows only from ~10 to ~20 over the whole range of
n a laptop can measure.  A constant factor of ~50 pointing the other way erases
it.  Timing these two against each other would yield a plot that appears to
refute correct theory; counting operations tests the recurrence itself and is
independent of machine, compiler and interpreter.

WORST-CASE INPUT FAMILY
-----------------------
Uniform points are a poor stress test: for them the strip holds O(sqrt(n))
points in expectation (measured: under 0.2% of the input), so v2's strip sort
is essentially free and the two algorithms coincide.  The bound Theta(n log^2 n)
is a WORST-case statement, so it must be measured on a worst-case family.

Take x ~ U(0, 4/n) and y ~ U(0, n).  For n uniform points in a W x H box the
closest-pair distance is delta ~ sqrt(WH)/n, here sqrt((4/n) * n)/n = 2/n, so
the strip width 2*delta = 4/n equals the full x-extent of the instance and the
strip contains essentially every point at every level of the recursion.
Measured occupancy on this family is 85-100%, against under 1% for uniform.
The points remain in general position (all x distinct), so this is a genuine
2-D instance and not a disguised 1-D one.

Usage:  python3 benchmark.py [--quick]
================================================================================
"""

from __future__ import annotations

import csv
import math
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from closest_pair import brute_force, dc_naive, dc_optimized, randomized_grid
from instrumented import dc_naive_counted, dc_optimized_counted

QUICK = "--quick" in sys.argv

TIME_SIZES = {
    "v1_brute_force":  [500, 1_000, 2_000, 4_000, 8_000],
    "v2_dc_naive":     [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000],
    "v3_dc_optimized": [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000],
    "v4_randomized":   [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000, 128_000],
}
OPS_SIZES = [1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 64_000]

if QUICK:
    TIME_SIZES = {k: v[: 4 if k == "v1_brute_force" else 5] for k, v in TIME_SIZES.items()}
    OPS_SIZES = OPS_SIZES[:5]

REPEATS = 1 if QUICK else 3

TIME_ALGOS = {
    "v1_brute_force":  brute_force,
    "v2_dc_naive":     dc_naive,
    "v3_dc_optimized": dc_optimized,
    "v4_randomized":   randomized_grid,
}

STYLE = {
    "v1_brute_force":  ("#C0392B", "o", r"v1 brute force  $O(n^2)$"),
    "v2_dc_naive":     ("#D68910", "s", r"v2 naive D&C  $O(n\log^2 n)$"),
    "v3_dc_optimized": ("#1F618D", "^", r"v3 optimised D&C  $O(n\log n)$"),
    "v4_randomized":   ("#196F3D", "D", r"v4 randomised grid  $O(n)$ exp."),
}


# ---------------------------------------------------------------------------
# input families
# ---------------------------------------------------------------------------

def uniform_points(n: int, rng: random.Random):
    """Constant-density uniform points: side length grows as sqrt(n)."""
    span = math.sqrt(n) * 100.0
    return [(rng.uniform(0, span), rng.uniform(0, span)) for _ in range(n)]


def worstcase_points(n: int, rng: random.Random):
    """Narrow vertical band; saturates the strip at every recursion level."""
    return [(rng.uniform(0, 4.0 / n), rng.uniform(0, float(n))) for _ in range(n)]


# ---------------------------------------------------------------------------
# experiment A -- wall clock
# ---------------------------------------------------------------------------

def experiment_a(rng):
    print("EXPERIMENT A -- wall-clock runtime, uniformly random points")
    print(f"{'algorithm':18s} {'n':>8s} {'time (s)':>12s}")
    print("-" * 42)
    results = {}
    for name, fn in TIME_ALGOS.items():
        row = []
        for n in TIME_SIZES[name]:
            best = float("inf")
            for _ in range(REPEATS):
                pts = uniform_points(n, rng)
                t0 = time.perf_counter()
                fn(pts)
                best = min(best, time.perf_counter() - t0)
            row.append((n, best))
            print(f"{name:18s} {n:8d} {best:12.4f}")
        results[name] = row
        print("-" * 42)

    with open("results_time.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["algorithm", "n", "seconds"])
        for name, row in results.items():
            for n, t in row:
                w.writerow([name, n, f"{t:.6f}"])

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for name, row in results.items():
        colour, marker, label = STYLE[name]
        ax.plot([n for n, _ in row], [t for _, t in row],
                marker=marker, color=colour, lw=1.8, ms=5.5, label=label)

    n0, t0 = results["v3_dc_optimized"][0]
    ref = [n0 * 2 ** k for k in range(8)]
    ax.plot(ref, [t0 * n / n0 for n in ref], ls=":", color="grey", lw=1.2)
    ax.annotate(r"$\propto n$", xy=(ref[-1], t0 * ref[-1] / n0),
                fontsize=9, color="grey", ha="right", va="top")
    ax.plot(ref, [t0 * (n / n0) ** 2 for n in ref], ls="--", color="grey", lw=1.2)
    ax.annotate(r"$\propto n^2$", xy=(ref[-1], t0 * (ref[-1] / n0) ** 2),
                fontsize=9, color="grey", ha="right", va="bottom")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of points $n$")
    ax.set_ylabel("running time (seconds)")
    ax.set_title("Experiment A: measured runtime, uniformly random points", fontsize=11)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("fig_runtime.png", dpi=200)
    plt.close(fig)
    print("wrote fig_runtime.png\n")
    return results


# ---------------------------------------------------------------------------
# experiment B -- operation counts on the worst-case family
# ---------------------------------------------------------------------------

def experiment_b(rng):
    print("EXPERIMENT B -- operation counts, worst-case band")
    print(f"{'n':>8s} {'v2 total':>12s} {'v3 total':>12s} {'v2/v3':>7s} "
          f"{'v2 sorts':>12s} {'v3 partn':>12s}")
    print("-" * 70)
    rows = []
    for n in OPS_SIZES:
        pts = worstcase_points(n, rng)
        _, _, c2 = dc_naive_counted(pts)
        _, _, c3 = dc_optimized_counted(pts)
        rows.append((n, c2, c3))
        print(f"{n:8d} {c2.total:12d} {c3.total:12d} {c2.total / c3.total:7.2f} "
              f"{c2.sort_comparisons:12d} {c3.partition_ops:12d}")
    print("-" * 70)

    with open("results_ops.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "v2_total", "v2_dist", "v2_sort_cmp",
                    "v3_total", "v3_dist", "v3_partition"])
        for n, c2, c3 in rows:
            w.writerow([n, c2.total, c2.dist_evals, c2.sort_comparisons,
                        c3.total, c3.dist_evals, c3.partition_ops])

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ns = [n for n, _, _ in rows]
    ax.plot(ns, [c.total for _, c, _ in rows], marker="s", color=STYLE["v2_dc_naive"][0],
            lw=1.8, ms=5.5, label=STYLE["v2_dc_naive"][2])
    ax.plot(ns, [c.total for _, _, c in rows], marker="^",
            color=STYLE["v3_dc_optimized"][0], lw=1.8, ms=5.5,
            label=STYLE["v3_dc_optimized"][2])

    n0 = ns[0]
    base2 = rows[0][1].total
    base3 = rows[0][2].total
    ax.plot(ns, [base2 * (n * math.log2(n) ** 2) / (n0 * math.log2(n0) ** 2) for n in ns],
            ls="--", color="grey", lw=1.1, label=r"reference $n\log^2 n$")
    ax.plot(ns, [base3 * (n * math.log2(n)) / (n0 * math.log2(n0)) for n in ns],
            ls=":", color="grey", lw=1.1, label=r"reference $n\log n$")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of points $n$")
    ax.set_ylabel("elementary operations")
    ax.set_title("Experiment B: operation counts on the worst-case family", fontsize=11)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig("fig_operations.png", dpi=200)
    plt.close(fig)
    print("wrote fig_operations.png\n")
    return rows


# ---------------------------------------------------------------------------
# experiment C -- normalised diagnostic
# ---------------------------------------------------------------------------

def experiment_c(rows):
    print("EXPERIMENT C -- normalised diagnostic")
    print(f"{'n':>8s} {'v2 / n log^2 n':>16s} {'v3 / n log n':>14s} {'v2/v3':>8s} "
          f"{'log2 n':>8s}")
    print("-" * 60)
    ns, norm2, norm3, ratio, logs = [], [], [], [], []
    for n, c2, c3 in rows:
        L = math.log2(n)
        ns.append(n)
        norm2.append(c2.total / (n * L * L))
        norm3.append(c3.total / (n * L))
        ratio.append(c2.total / c3.total)
        logs.append(L)
        print(f"{n:8d} {norm2[-1]:16.4f} {norm3[-1]:14.4f} "
              f"{ratio[-1]:8.2f} {L:8.2f}")
    print("-" * 60)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))

    ax1.plot(ns, norm2, marker="s", color=STYLE["v2_dc_naive"][0], lw=1.8, ms=5.5,
             label=r"v2 ops $/\,(n\log^2 n)$")
    ax1.plot(ns, norm3, marker="^", color=STYLE["v3_dc_optimized"][0], lw=1.8, ms=5.5,
             label=r"v3 ops $/\,(n\log n)$")
    ax1.set_xscale("log")
    ax1.set_ylim(bottom=0)
    ax1.set_xlabel("number of points $n$")
    ax1.set_ylabel("operations / predicted growth")
    ax1.set_title("Flat line = complexity class confirmed", fontsize=10)
    ax1.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax1.legend(fontsize=8)

    ax2.plot(ns, ratio, marker="o", color="#5B2C6F", lw=1.8, ms=5.5,
             label=r"measured  $T_{v2}/T_{v3}$")
    c = ratio[len(ratio) // 2] / logs[len(logs) // 2]
    ax2.plot(ns, [c * L for L in logs], ls="--", color="grey", lw=1.2,
             label=r"reference $\propto \log_2 n$")
    ax2.set_xscale("log")
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("number of points $n$")
    ax2.set_ylabel(r"operation-count ratio")
    ax2.set_title(r"The $\log n$ factor removed by pre-sorting", fontsize=10)
    ax2.grid(True, which="both", ls=":", lw=0.5, alpha=0.6)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig("fig_normalized.png", dpi=200)
    plt.close(fig)
    print("wrote fig_normalized.png\n")


# ---------------------------------------------------------------------------

def main() -> None:
    sys.setrecursionlimit(20_000)
    rng = random.Random(31122026)
    experiment_a(rng)
    rows = experiment_b(rng)
    experiment_c(rows)
    print("Done.  Figures: fig_runtime.png, fig_operations.png, fig_normalized.png")


if __name__ == "__main__":
    main()
