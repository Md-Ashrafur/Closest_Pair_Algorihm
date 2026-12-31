# Closest Pair of Points — Final Report Kit

Algorithm II (A(II)), 2026 Autumn · Wuhan Textile University
**Deadline: 2026/12/31 → xkwu@wtu.edu.cn, with your name and school ID.**

Everything here is built and verified. What is left is the writing.

---

## Files

| File | What it is |
|---|---|
| `main.tex` | The 8-page report. Compiles as-is to a **9-page-total PDF: 8 body + appendix**. |
| `closest_pair.py` | The four algorithms. Appendix-ready. |
| `stress_test.py` | Validates v2–v4 against the v1 oracle. 3,600 instances, 9 families. |
| `instrumented.py` | Operation-counting copies of v2 and v3. |
| `benchmark.py` | Runs the three experiments, writes the figures and CSVs. |
| `fig_runtime.png` | Experiment A — wall-clock, log-log. |
| `fig_operations.png` | Experiment B — operation counts, worst case. |
| `fig_normalized.png` | Experiment C — the complexity drop, confirmed. |
| `results_time.csv`, `results_ops.csv` | Raw measurements. |

## Reproduce

```bash
python3 stress_test.py          # expect: all 3600 instances passed
python3 benchmark.py            # ~4 min; regenerates all 3 figures + CSVs
pdflatex main.tex && pdflatex main.tex
```

`python3 benchmark.py --quick` runs a reduced sweep in about 30 seconds.

If the figures are regenerated on your own machine, **update Table 2 in
`main.tex` (`\label{tab:ops}`) with your numbers** — the table is currently
filled with the measured run and the surrounding text quotes those figures.

---

## Status: complete draft

Name and school ID are in the title block. **All 13 `\TODO{}` markers are
written** and `\showtodosfalse` is set, so nothing red prints. The body is
exactly 8 pages; the appendix begins on the page headed "A Implementation".

Before you submit, read these four sections and put them in your own words if
anything does not sound like you — they are the parts an examiner would ask
about, and 40% of the course grade is "understanding of the topic", assessed
separately from the report:

| Section | What it claims |
|---|---|
| §9 Conclusion | What the v2→v3 step taught, and the honest limitation |
| §8.2, §8.4 | The reading of Figures 3 and 5 |
| §1.1 | Why brute force fails at radar refresh rates |
| §7 closing | What Version 4 pays for leaving the model |

Editing any of them is safe as long as the body stays at 8 pages — recheck
after every edit.

**Figure sizes.** The three figures were scaled down to 0.50–0.74 textwidth to
hold the 8-page limit. They are 200 dpi, so they stay sharp on screen, but if
you free up space elsewhere you can enlarge them in `main.tex`.

## The three things that carry the grade

**1. The correctness proofs, not the complexity.** §4.2 (packing lemma) and
§4.3 (induction) are written out in full. Read them until you can reproduce
the argument at a whiteboard — this is the part the rubric weighs most and the
part you may be asked about.

**2. The honest measurement finding.** Wall-clock timing *cannot* separate
O(n log² n) from O(n log n) on CPython: v2's extra cost is Timsort in C
(~10–50 ns/comparison), v3's is an interpreted loop (~100–300 ns/element), and
a ~50× constant factor swamps a log n that only spans 10→20. Operation counting
recovers the prediction to within 2%. Most reports either fake this plot or
quietly omit it; diagnosing it is a real contribution and §8.3 says so plainly.

**3. The lower bound.** §7 reduces Element Distinctness to closest pair in
linear time and inherits Ben-Or's Ω(n log n). That answers "optimal? try to
prove it" with an actual proof, and the note on why v4 does not contradict it
(floor and hashing are outside the algebraic computation tree model) is the
part that shows you understand what a model-relative bound means.

---

## Verified

- All four algorithms agree on 3,600 instances × 3 algorithms = 10,800 runs,
  checking both the distance **and** that the returned index pair realises it.
- Families: random int, random float, duplicates (δ=0), collinear in x,
  collinear in y, clustered, planted cross-pair, dense grid, n ∈ {2,3,4}.
- v1 doubling factor measured 4.00, matching the ideal 4.00.
- v3 operations / (n log₂ n) ∈ [0.9945, 1.0152] — a 2% spread across a 64× range of n.
- `main.tex` compiles clean under pdflatex, body exactly 8 pages.
# Closest_Pair_Algorihm
