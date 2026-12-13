#!/usr/bin/env python3
"""Compare run_deconvolution.py runs that differ only in threads, MPI ranks or blocks.

    python pegasus/compare_thread_runs.py $COSI_BASE/results/ns16_*_t*_j*

For each run directory, reads summary.json, iterations.json and the last
model_iteration*.h5.  Prints the seconds spent in each phase and the speedup
against the 1-thread run (or the fewest-thread run if there is no 1-thread
one), a breakdown of the response and exposure builds where the runs
recorded one (IRF interpolation, effective-area calls, visibility /
occultation, everything else), and the peak memory.  Runs are ordered by
total cores (MPI ranks x threads).  Then it checks that the runs computed
the same thing:

  - same run key, nside and event count;
  - log-likelihood sequences equal to rtol 1e-10;
  - largest difference between the final maps, relative to the map's peak
    (reported, and checked against the same rtol).

Exits 1 if any check fails.  Reads only small files, so it is fine to run on
the login node.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np

RTOL = 1e-10

PHASES = [
    ("irf_load_seconds", "IRF load"),
    ("interface_seconds", "interface"),
    ("response_matrix_seconds", "resp matrix"),
    ("exposure_seconds", "exposure"),
    ("deconvolution_seconds", "deconv"),
    ("total_seconds", "total"),
]

BREAKDOWN = [
    ("response_interp_seconds", "R interp"),
    ("response_aeff_seconds", "R aeff"),
    ("response_occultation_seconds", "R occult"),
    ("response_other_seconds", "R other"),
    ("exposure_interp_seconds", "E interp"),
    ("exposure_aeff_seconds", "E aeff"),
    ("exposure_visibility_seconds", "E visib"),
    ("exposure_other_seconds", "E other"),
]


def cores(summary):
    """Cores the run used: MPI ranks x the larger of threads and worker processes."""
    if summary.get("total_cores"):
        return summary["total_cores"]
    return (summary.get("mpi_ranks") or 1) * (summary.get("nthreads") or 1)


def procs(summary):
    return summary.get("nprocs") or 1


def last_model(run_dir):
    """Contents of the highest-numbered model_iteration*.h5, as an array."""

    from histpy import Histogram

    models = []
    for path in run_dir.glob("model_iteration*.h5"):
        match = re.fullmatch(r"model_iteration(\d+)\.h5", path.name)
        if match:
            models.append((int(match.group(1)), path))
    if not models:
        raise SystemExit(f"{run_dir}: no model_iteration*.h5")

    iteration, path = max(models)
    hist = Histogram.open(str(path))
    contents = hist.contents
    return iteration, np.asarray(getattr(contents, "value", contents), dtype=float)


def exposure(run_dir):
    """Contents of exposure_map.h5 as a 1-d array, or None if it is absent."""

    from histpy import Histogram

    path = run_dir / "exposure_map.h5"
    if not path.exists():
        return None
    contents = Histogram.open(str(path)).contents
    return np.asarray(getattr(contents, "value", contents), dtype=float).ravel()


def load(run_dir):
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text())
    iterations = json.loads((run_dir / "iterations.json").read_text())

    tag = summary.get("run_tag")
    key = run_dir.name
    if tag and key.endswith("_" + tag):
        key = key[: -len(tag) - 1]

    iteration, model = last_model(run_dir)
    return {
        "dir": run_dir,
        "key": key,
        "summary": summary,
        "loglike": np.array([r["log_likelihood"] for r in iterations], dtype=float),
        "last_iteration": iteration,
        "model": model,
        "exposure": exposure(run_dir),
    }


def fmt_seconds(value):
    return "-" if value is None else f"{value:,.1f}"


def main(argv):
    if not argv:
        print(__doc__)
        return 2

    runs = sorted((load(d) for d in argv),
                  key=lambda r: (cores(r["summary"]), r["summary"].get("mpi_ranks") or 1,
                                 procs(r["summary"])))
    base = runs[0]
    ok = True

    # --- Timings ---
    header = f"{'ranks':>5} {'procs':>5} {'threads':>7} {'host':<10} {'job':>9}"
    for _, label in PHASES:
        header += f" {label:>12} {'x':>6}"
    print(header)
    print("-" * len(header))

    for run in runs:
        s = run["summary"]
        line = (f"{s.get('mpi_ranks') or 1:>5} {procs(s):>5} {s.get('nthreads', '?'):>7} "
                f"{str(s.get('hostname', '?')).split('.')[0]:<10} "
                f"{str(s.get('slurm_job_id') or '-'):>9}")
        for field, _ in PHASES:
            value, ref = s.get(field), base["summary"].get(field)
            speedup = f"{ref / value:.2f}" if value and ref else "-"
            line += f" {fmt_seconds(value):>12} {speedup:>6}"
        print(line)

    print(f"\nspeedups are against the {cores(base['summary'])}-core run "
          f"({base['dir'].name})")

    # --- Breakdown and memory, where recorded ---
    if any(r["summary"].get(k) is not None for r in runs for k, _ in BREAKDOWN):
        print("\nseconds inside each phase (aeff includes interp; other = the rest of the phase;\n"
              "with procs > 1, the clocks are the mean per worker process)")
        header = f"{'ranks':>5} {'procs':>5} {'threads':>7}"
        for _, label in BREAKDOWN:
            header += f" {label:>9}"
        header += f" {'peak GB':>8} {'eff %':>6}"
        print(header)
        print("-" * len(header))
        base_total = base["summary"].get("total_seconds")
        for run in runs:
            s = run["summary"]
            line = f"{s.get('mpi_ranks') or 1:>5} {procs(s):>5} {s.get('nthreads', '?'):>7}"
            for field, _ in BREAKDOWN:
                value = s.get(field)
                line += f" {'-' if value is None else f'{value:,.1f}':>9}"
            peak = s.get("peak_rss_gb_total")
            line += f" {'-' if peak is None else f'{peak:,.1f}':>8}"
            # Parallel efficiency of the whole run against the base run.
            total = s.get("total_seconds")
            eff = (100.0 * base_total * cores(base["summary"]) / (total * cores(s))
                   if total and base_total else None)
            line += f" {'-' if eff is None else f'{eff:,.0f}':>6}"
            print(line)

    cached = [r["dir"].name for r in runs if r["summary"].get("response_matrix_cached")]
    if cached:
        print(f"WARNING: response matrix loaded from cache (not timed) in: {', '.join(cached)}")

    # --- Same problem? ---
    print()
    for field in ("nside", "n_events"):
        values = {r["summary"].get(field) for r in runs}
        if len(values) != 1:
            print(f"FAIL  {field} differs between runs: {sorted(values, key=str)}")
            ok = False
    keys = {r["key"] for r in runs}
    if len(keys) != 1:
        print(f"FAIL  run keys differ: {sorted(keys)}")
        ok = False

    # --- Same answer? ---
    for run in runs[1:]:
        name = run["dir"].name
        a, b = base["loglike"], run["loglike"]
        if a.shape != b.shape:
            print(f"FAIL  {name}: {b.size} iterations vs {a.size}")
            ok = False
        else:
            same = np.allclose(b, a, rtol=RTOL, atol=0.0)
            worst = float(np.max(np.abs(b - a) / np.maximum(np.abs(a), 1e-300))) if a.size else 0.0
            print(f"{'PASS' if same else 'FAIL'}  {name}: log-likelihoods, max rel diff {worst:.3g}")
            ok &= same

        if run["model"].shape != base["model"].shape or run["last_iteration"] != base["last_iteration"]:
            print(f"FAIL  {name}: final model iteration/shape differs "
                  f"({run['last_iteration']}, {run['model'].shape} vs "
                  f"{base['last_iteration']}, {base['model'].shape})")
            ok = False
        else:
            # Relative to the map's peak, not per pixel: near-empty pixels
            # would turn round-off into huge per-pixel ratios.
            diff = np.abs(run["model"] - base["model"])
            peak = max(float(np.max(np.abs(base["model"]))), np.finfo(float).tiny)
            worst = float(np.max(diff)) / peak if diff.size else 0.0
            same = worst <= RTOL
            print(f"{'PASS' if same else 'FAIL'}  {name}: final map (iteration "
                  f"{run['last_iteration']}), max |diff| / peak {worst:.3g}")
            ok &= same

        a, b = base["exposure"], run["exposure"]
        if a is None or b is None:
            print(f"SKIP  {name}: exposure map missing")
        elif a.shape != b.shape:
            print(f"FAIL  {name}: exposure map shape {b.shape} vs {a.shape}")
            ok = False
        else:
            worst = float(np.max(np.abs(b - a)) / max(np.max(np.abs(a)), np.finfo(float).tiny))
            same = worst <= RTOL
            src = "blocks" if run["summary"].get("exposure_from_blocks") else "built"
            print(f"{'PASS' if same else 'FAIL'}  {name}: exposure map ({src}), "
                  f"max |diff| / peak {worst:.3g}")
            ok &= same

    print("\nall checks passed" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
