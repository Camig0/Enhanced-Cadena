#!/usr/bin/env python3
"""
banding_check.py - diagnose IQAE schedule-banding in a MIRAGE Experiment-1 sweep.

Banding is the failure mode where, under gate noise, the fidelity estimate F-hat
stops being a function of the data (lambda) and becomes a function of the IQAE
round schedule (recorded as `oracle_queries`). Runs collapse onto a handful of
discrete attractor values, one per schedule, and the reported confidence interval
- a Chernoff bound on shot frequency - has no term for the resulting bias, so it
stays narrow and confident while the point estimate is far off.

USAGE
    python banding_check.py results.json
    python banding_check.py results.json --csv results.csv
    python banding_check.py test2.json --baseline Row2noise2.json
    python banding_check.py results.json --json report.json --quiet

INPUTS
    results.json   required.  {cell_index: {rep_index: {f_hat, f_ci,
                              f_ci_halfwidth, oracle_queries,
                              flagged_nonconforming, ci_straddles_tau, ...}}}
    --csv          optional.  the matching summary CSV; used only to read the
                              lambda and noise labels. Without it, lambdas are
                              taken from --lambdas (default: the project grid).
    --baseline     optional.  another results.json at the same p2q. Compares
                              attractor LOCATIONS between the two runs - the
                              decisive test for "did changing p1q / p_ro move
                              the attractors?" (in the MIRAGE data: it did not).

HEADLINE METRIC
    gap ratio = (spread of cluster means across schedules) / (mean CI half-width)

    Calibrated on the MIRAGE sweep:
        p2q = 0        (noiseless)   0.1 - 1.5   -> clean
        p2q = 1.0e-4                 0.2 - 1.6   -> clean
        p2q = 1.84e-3                3.8 - 15.1  -> banded
        p2q = 4.64e-3                banded, all cells

EXIT CODE
    0 clean, 1 marginal, 2 banded, 3 inconclusive (not enough contrast to tell)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as st
import sys
from collections import defaultdict

# ----------------------------------------------------------------------------
# defaults from the project design (parameter-mapping.md v1.0)
# ----------------------------------------------------------------------------

DEFAULT_LAMBDAS = [0.05, 0.125, 0.19, 0.25, 0.60, 0.90]
DEFAULT_TAU = 0.848663

# gap-ratio thresholds, calibrated on the noiseless control
CLEAN_MAX = 2.0      # at or below this, indistinguishable from noiseless
BANDED_MIN = 4.0     # at or above this, the schedule dominates the estimate

# a schedule must appear this many times before its cluster mean is trusted
MIN_RUNS_PER_SCHEDULE = 2
# a cell needs this many runs before its verdict counts toward the overall one
MIN_RUNS_PER_CELL = 4
# cross-lambda slope below this means the estimate has stopped tracking the data
FLAT_SLOPE = 0.30
# |cell mean - exact F| above this many CI half-widths is a systematic-bias flag.
# Catches cells where every run took the same schedule, so there is no contrast
# to measure but the estimate is still badly off.
# Calibrated: noiseless max 0.1, p2q=1e-4 max 0.9, p2q=1.84e-3 min 7.5.
BIAS_MAX_CI = 3.0


# ----------------------------------------------------------------------------
# closed-form reference fidelity
# ----------------------------------------------------------------------------

def benford_bhattacharyya() -> float:
    """s = sum_d sqrt(P_B(d) P_A(d)), Benford against reversed Benford."""
    pb = [math.log10(1 + 1 / d) for d in range(1, 10)]
    pa = list(reversed(pb))
    return sum(math.sqrt(x * y) for x, y in zip(pb, pa))


S_BHAT = benford_bhattacharyya()


def exact_F(lam: float, s: float = S_BHAT) -> float:
    """Exact noiseless fidelity of the sqrt-mixed state against ideal Benford.

    F(lam) = (sqrt(lam) + sqrt(1-lam) s)^2 / (1 + 2 sqrt(lam(1-lam)) s)
    Agrees with the parameter-mapping table to ~1e-4.
    """
    a, b = math.sqrt(lam), math.sqrt(1 - lam)
    return (a + b * s) ** 2 / (1 + 2 * a * b * s)


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------

REQUIRED_FIELDS = ("f_hat", "f_ci_halfwidth", "oracle_queries")


def load_runs(path: str) -> dict[int, list[dict]]:
    with open(path) as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise SystemExit(f"{path}: expected a dict of cells, got {type(raw).__name__}")
    cells: dict[int, list[dict]] = {}
    for cell_key in sorted(raw, key=lambda k: int(k)):
        reps = raw[cell_key]
        runs = [reps[r] for r in sorted(reps, key=lambda k: int(k))]
        missing = [f for f in REQUIRED_FIELDS if f not in runs[0]]
        if missing:
            raise SystemExit(f"{path}: cell {cell_key} is missing field(s): {missing}")
        cells[int(cell_key)] = runs
    return cells


def load_labels(path: str) -> tuple[list[float], str]:
    """Read lambda and noise labels from the summary CSV. Tolerates both the
    scalar `noise` column and the newer noise.0/noise.1/noise.2 triple."""
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    lams = [float(r["lambda"]) for r in rows]
    r0 = rows[0]
    if "noise" in r0:
        noise = f"p2q={float(r0['noise']):g}"
    elif "noise.1" in r0:
        noise = ("p1q={:g}, p2q={:g}, p_ro={:g}"
                 .format(float(r0["noise.0"]), float(r0["noise.1"]), float(r0["noise.2"])))
    else:
        noise = "unspecified"
    return lams, noise


# ----------------------------------------------------------------------------
# per-cell analysis
# ----------------------------------------------------------------------------

def analyse_cell(runs: list[dict], lam: float | None, tau: float) -> dict:
    f = [r["f_hat"] for r in runs]
    hw = st.mean(r["f_ci_halfwidth"] for r in runs)

    by_q: dict[int, list[dict]] = defaultdict(list)
    for r in runs:
        by_q[r["oracle_queries"]].append(r)

    clusters = []
    for q, v in sorted(by_q.items()):
        vals = [r["f_hat"] for r in v]
        clusters.append({
            "queries": q,
            "n": len(v),
            "mean": st.mean(vals),
            "sd": st.stdev(vals) if len(vals) > 1 else None,
            "ci_halfwidth": st.mean(r["f_ci_halfwidth"] for r in v),
            "flagged": sum(1 for r in v if r.get("flagged_nonconforming")),
        })

    # headline: spread of cluster means, in CI half-widths.
    # only clusters seen at least MIN_RUNS_PER_SCHEDULE times are trusted.
    solid = [c for c in clusters if c["n"] >= MIN_RUNS_PER_SCHEDULE]
    if len(solid) >= 2:
        means = [c["mean"] for c in solid]
        gap = max(means) - min(means)
        gap_ratio = gap / hw
        basis = "solid"
    elif len(clusters) >= 2:
        means = [c["mean"] for c in clusters]
        gap = max(means) - min(means)
        gap_ratio = gap / hw
        basis = "thin"          # some clusters rest on a single run
    else:
        gap = gap_ratio = None
        basis = "none"          # every run took the same schedule: no contrast

    # variance decomposition (unstable at small n; reported for context only)
    grand = st.mean(f)
    total = sum((x - grand) ** 2 for x in f)
    between = sum(c["n"] * (c["mean"] - grand) ** 2 for c in clusters)
    eta2 = between / total if total > 0 else None

    # is the flag/no-flag decision determined by the schedule alone?
    mixed = [c["queries"] for c in clusters if 0 < c["flagged"] < c["n"]]
    decisive = [c for c in clusters if c["flagged"] in (0, c["n"])]
    schedule_determines = (len(clusters) > 1 and not mixed)

    # within-cluster scatter vs the CI: ~0.3-0.5 means the CI is valid
    # *conditionally on the schedule*, which is the banding signature
    ratios = [c["sd"] / c["ci_halfwidth"] for c in clusters if c["sd"] is not None]

    out = {
        "lambda": lam,
        "n": len(runs),
        "mean_f": grand,
        "sd_f": st.stdev(f) if len(f) > 1 else None,
        "ci_halfwidth": hw,
        "clusters": clusters,
        "n_schedules": len(clusters),
        "gap": gap,
        "gap_ratio": gap_ratio,
        "gap_basis": basis,
        "eta2_schedule": eta2,
        "schedule_determines_decision": schedule_determines,
        "mixed_schedules": mixed,
        "within_over_ci": st.mean(ratios) if ratios else None,
        "n_straddle": sum(1 for r in runs if r.get("ci_straddles_tau")),
        "n_flagged": sum(1 for r in runs if r.get("flagged_nonconforming")),
    }

    if lam is not None:
        F = exact_F(lam)
        out["exact_F"] = F
        out["bias"] = grand - F
        out["bias_over_ci"] = (grand - F) / hw
        cov = sum(1 for r in runs
                  if "f_ci" in r and r["f_ci"][0] <= F <= r["f_ci"][1])
        out["ci_covers_exact_F"] = cov / len(runs)
    return out


def cell_verdict(cell: dict) -> str:
    gr = cell["gap_ratio"]
    if gr is None:
        return "no-contrast"
    if cell["n"] < MIN_RUNS_PER_CELL:
        return "thin"
    if gr >= BANDED_MIN:
        return "banded"
    if gr > CLEAN_MAX:
        return "marginal"
    return "clean"


# ----------------------------------------------------------------------------
# cross-lambda signature: does a fixed schedule return the same answer
# regardless of the data?
# ----------------------------------------------------------------------------

def cross_lambda(cells: dict[int, dict]) -> list[dict]:
    by_q: dict[int, list[tuple[float, float, int]]] = defaultdict(list)
    for c in cells.values():
        if c["lambda"] is None:
            continue
        for cl in c["clusters"]:
            by_q[cl["queries"]].append((exact_F(c["lambda"]), cl["mean"], cl["n"]))

    out = []
    for q, pts in sorted(by_q.items()):
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        mx, my = st.mean(xs), st.mean(ys)
        den = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else None
        # mean distance of this schedule's cluster means from the exact F,
        # in CI half-widths - a two-sided check the slope cannot provide
        dev = st.mean(abs(y - x) for x, y in zip(xs, ys))
        out.append({
            "queries": q,
            "n_cells": len(pts),
            "runs": [p[2] for p in pts],
            "slope": slope,            # ~0 = flat = banded. ~1 does NOT prove clean.
            "mean_abs_dev": dev,       # distance from truth, absolute
            "f_hat_spread": max(ys) - min(ys),
            "true_F_spread": max(xs) - min(xs),
        })
    return out


# ----------------------------------------------------------------------------
# baseline comparison: did the attractors move?
# ----------------------------------------------------------------------------

def compare_baseline(cells: dict[int, dict], base: dict[int, dict]) -> list[dict]:
    out = []
    for idx, c in cells.items():
        b = base.get(idx)
        if not b:
            continue
        bmap = {cl["queries"]: cl for cl in b["clusters"]}
        for cl in c["clusters"]:
            bc = bmap.get(cl["queries"])
            if not bc:
                continue
            out.append({
                "lambda": c["lambda"], "queries": cl["queries"],
                "baseline_mean": bc["mean"], "baseline_n": bc["n"],
                "run_mean": cl["mean"], "run_n": cl["n"],
                "shift": cl["mean"] - bc["mean"],
            })
    return out


# ----------------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------------

def fmt(x, spec=".4f", dash="—"):
    return dash if x is None else format(x, spec)


def render(rep: dict) -> str:
    L = []
    add = L.append
    add("=" * 78)
    add(f"BANDING CHECK  ·  {rep['source']}")
    add(f"noise: {rep['noise']}    cells: {len(rep['cells'])}    runs: {rep['total_runs']}"
        f"    tau: {rep['tau']:g}")
    add("=" * 78)

    add("")
    add("PER-CELL  (gap ratio = spread of cluster means / mean CI half-width)")
    add(f"  {'lambda':>7} {'n':>4} {'sched':>6} {'mean F':>9} {'bias':>9} "
        f"{'bias/CI':>8} {'gap':>8} {'ratio':>7} {'verdict':>11}")
    add("  " + "-" * 79)
    for idx in sorted(rep["cells"]):
        c = rep["cells"][idx]
        add(f"  {fmt(c['lambda'], 'g'):>7} {c['n']:>4} {c['n_schedules']:>6} "
            f"{c['mean_f']:>9.4f} {fmt(c.get('bias'), '+.4f'):>9} "
            f"{fmt(c.get('bias_over_ci'), '+.1f'):>8} "
            f"{fmt(c['gap']):>8} {fmt(c['gap_ratio'], '.1f'):>7} "
            f"{c['verdict']:>11}")

    add("")
    add("CLUSTERS  (mean F-hat by oracle_queries)")
    for idx in sorted(rep["cells"]):
        c = rep["cells"][idx]
        cl = "  ".join(
            f"q{x['queries']}={x['mean']:.4f}(n={x['n']})" for x in c["clusters"])
        star = "" if c["n_schedules"] > 1 else "   [single schedule - no contrast]"
        add(f"  lambda={fmt(c['lambda'], 'g'):<6} {cl}{star}")

    if rep["cross_lambda"]:
        add("")
        add("CROSS-LAMBDA  (hold the schedule fixed, vary the data)")
        add("  slope ~0 proves the schedule has stopped tracking lambda. slope ~1 does")
        add("  NOT prove it is clean - attractors can step between levels that happen to")
        add("  correlate with lambda. |dev| is the honest two-sided number.")
        for r in rep["cross_lambda"]:
            add(f"  q={r['queries']:<5} slope={fmt(r['slope'], '+.2f'):>6}   "
                f"|dev| from exact F={r['mean_abs_dev']:.4f}   "
                f"cells={r['n_cells']} runs={r['runs']}")

    if rep["baseline"]:
        add("")
        add(f"ATTRACTOR SHIFT vs {rep['baseline_source']}")
        add(f"  {'lambda':>7} {'q':>6} {'baseline':>10} {'this run':>10} {'shift':>9}")
        add("  " + "-" * 46)
        for r in rep["baseline"]:
            add(f"  {fmt(r['lambda'], 'g'):>7} {r['queries']:>6} "
                f"{r['baseline_mean']:>10.4f} {r['run_mean']:>10.4f} "
                f"{r['shift']:>+9.4f}")
        sh = [abs(r["shift"]) for r in rep["baseline"]]
        add(f"  mean |shift| = {st.mean(sh):.4f}   max = {max(sh):.4f}")
        add("  (a shift smaller than the within-cluster scatter means the "
            "attractors did NOT move)")

    add("")
    add("CONFIDENCE-INTERVAL HEALTH")
    for idx in sorted(rep["cells"]):
        c = rep["cells"][idx]
        add(f"  lambda={fmt(c['lambda'], 'g'):<6} within-cluster sd/CI="
            f"{fmt(c['within_over_ci'], '.2f'):>5}   "
            f"covers exact F: {fmt(c.get('ci_covers_exact_F'), '.0%'):>5}   "
            f"straddles tau: {c['n_straddle']}/{c['n']}")
    add("  within-cluster sd/CI near 0.3-0.5 with poor coverage = the CI is valid")
    add("  only *conditional on the schedule*. That is the banding signature.")

    if rep["notes"]:
        add("")
        add("CAVEATS")
        for n in rep["notes"]:
            add(f"  - {n}")

    add("")
    add("=" * 78)
    add(f"VERDICT: {rep['verdict']}")
    for line in rep["reasons"]:
        add(f"  {line}")
    add("=" * 78)
    return "\n".join(L)


# ----------------------------------------------------------------------------

def build_report(args) -> dict:
    runs = load_runs(args.results)

    if args.csv:
        lams, noise = load_labels(args.csv)
    else:
        lams, noise = None, "unspecified (no --csv)"
    if args.lambdas:
        lams = [float(x) for x in args.lambdas.split(",")]
    if lams is None:
        lams = DEFAULT_LAMBDAS
        noise += "  [lambdas assumed from the default grid]"

    cells = {}
    for idx, cell_runs in runs.items():
        lam = lams[idx] if idx < len(lams) else None
        c = analyse_cell(cell_runs, lam, args.tau)
        c["verdict"] = cell_verdict(c)
        cells[idx] = c

    xl = cross_lambda(cells)

    base = base_cells = None
    if args.baseline:
        braw = load_runs(args.baseline)
        base_cells = {i: analyse_cell(v, lams[i] if i < len(lams) else None, args.tau)
                      for i, v in braw.items()}
        base = compare_baseline(cells, base_cells)

    # ---- overall verdict -----------------------------------------------
    scored = [c for c in cells.values() if c["verdict"] in ("clean", "marginal", "banded")]
    reasons, notes = [], []

    thin = [c for c in cells.values() if c["verdict"] == "thin"]
    nocon = [c for c in cells.values() if c["verdict"] == "no-contrast"]
    if thin:
        notes.append(f"{len(thin)} cell(s) have fewer than {MIN_RUNS_PER_CELL} runs; "
                     "their gap ratio is shown but excluded from the verdict.")
    if nocon:
        notes.append(f"{len(nocon)} cell(s) put every run on one schedule, so they "
                     "cannot test banding at all.")
    if any(c["gap_basis"] == "thin" for c in cells.values()):
        notes.append("Some cluster means rest on a single run; treat those gap "
                     "ratios as provisional.")

    flat = [r for r in xl if r["slope"] is not None and r["slope"] < FLAT_SLOPE]
    biased = [c for c in cells.values()
              if c.get("bias_over_ci") is not None
              and abs(c["bias_over_ci"]) > BIAS_MAX_CI]

    if not scored and not flat and not biased:
        verdict = "INCONCLUSIVE - not enough contrast to tell"
        reasons.append("No cell has both >=2 schedules and enough runs, and no "
                       "lambda labels were available for a bias check. Re-run with "
                       "~25-30 reps per cell, and pass --csv or --lambdas.")
        code = 3
    else:
        worst = max((c["gap_ratio"] for c in scored if c["gap_ratio"] is not None),
                    default=0.0)
        banded = [c for c in scored if c["verdict"] == "banded"]
        marginal = [c for c in scored if c["verdict"] == "marginal"]
        if banded or flat or biased:
            verdict = "BANDED"
            code = 2
            if biased:
                worst_b = max(abs(c["bias_over_ci"]) for c in biased)
                reasons.append(
                    f"{len(biased)} cell(s) sit more than {BIAS_MAX_CI:g}x the CI "
                    f"half-width away from the exact F(lambda); worst is "
                    f"{worst_b:.1f}x. That is systematic bias, not scatter - the "
                    "CI has no term for it.")
            if banded:
                reasons.append(
                    f"{len(banded)}/{len(scored)} scored cell(s) exceed a gap ratio "
                    f"of {BANDED_MIN:g}; worst is {worst:.1f}x the CI half-width.")
            elif not scored:
                reasons.append(
                    "No cell had two schedules to compare, so the gap ratio could "
                    "not be computed - the verdict rests on the bias check alone.")
            if flat:
                reasons.append(
                    "Schedule(s) " + ", ".join(f"q={r['queries']}" for r in flat) +
                    " return nearly the same F-hat across different lambda "
                    "(slope < %.2f): the estimate is not tracking the data." % FLAT_SLOPE)
        elif marginal:
            verdict = "MARGINAL"
            code = 1
            reasons.append(
                f"Worst gap ratio {worst:.1f}x sits between the clean ceiling "
                f"({CLEAN_MAX:g}) and the banded floor ({BANDED_MIN:g}). A residual "
                "depth-dependent bias is present but does not dominate.")
        else:
            verdict = "CLEAN"
            code = 0
            reasons.append(
                f"Worst gap ratio {worst:.1f}x, at or below the noiseless baseline "
                f"({CLEAN_MAX:g}). Different schedules agree within the CI.")

        det = [c for c in cells.values()
               if c["schedule_determines_decision"] and c["n_schedules"] > 1]
        if det and code == 2:
            reasons.append(
                f"In {len(det)} cell(s) no schedule produced both outcomes - the "
                "flag/no-flag decision is determined by the schedule, not the data.")

    if any(c["n_straddle"] for c in cells.values()):
        reasons.append("ci_straddles_tau fired in at least one cell: runs are "
                       "landing near tau, which is what a working estimator does.")
    elif code == 2:
        reasons.append("ci_straddles_tau is zero everywhere. Under banding this is "
                       "NOT reassurance - runs cluster away from tau, so the "
                       "indeterminate safeguard cannot fire.")

    return {
        "source": args.results,
        "baseline_source": args.baseline,
        "noise": noise,
        "tau": args.tau,
        "total_runs": sum(len(v) for v in runs.values()),
        "cells": cells,
        "cross_lambda": xl,
        "baseline": base,
        "notes": notes,
        "verdict": verdict,
        "reasons": reasons,
        "exit_code": code,
    }


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Detect IQAE schedule-banding in a MIRAGE sweep row.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="exit codes: 0 clean, 1 marginal, 2 banded, 3 inconclusive")
    p.add_argument("results", help="per-rep results JSON")
    p.add_argument("--csv", help="matching summary CSV (for lambda/noise labels)")
    p.add_argument("--baseline", help="another results JSON to compare attractor "
                                      "locations against")
    p.add_argument("--lambdas", help="comma-separated lambda values, overrides --csv")
    p.add_argument("--tau", type=float, default=DEFAULT_TAU,
                   help=f"decision threshold (default {DEFAULT_TAU})")
    p.add_argument("--json", dest="json_out", help="also write the full report as JSON")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress the text report")
    args = p.parse_args(argv)

    rep = build_report(args)
    if not args.quiet:
        print(render(rep))
    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump(rep, fh, indent=2, default=str)
        if not args.quiet:
            print(f"\nwrote {args.json_out}")
    return rep["exit_code"]


if __name__ == "__main__":
    sys.exit(main())