#!/usr/bin/env python3
"""Joint deconvolution vs. separate deconvolutions added afterwards.

Two source files deconvolved *together* (one ``run_deconvolution.py`` run
with both in ``FITS_PATHS``) give the reference image f_ref.  Deconvolving
each file on its own gives f1 and f2.  The question is whether the weighted
sum ``a*f1 + b*f2`` explains the *combined* data as well as f_ref does, and
for which weights.

Everything is scored with the same unbinned extended log-likelihood the
deconvolution maximizes, on the combined event list:

    LL(f) = sum_i ln lambda_i(f) - N_tot(f)

with ``lambda = pixarea * R^T f`` (floored at NUMERICAL_ZERO) and
``N_tot = exposure . f`` -- ``UnbinnedImageDataInterface.calc_source_expectation``
and ``calc_log_likelihood``.  Both are linear in f, so the per-event densities
of f1 and f2 are projected through the combined response matrix once, and
every (a, b) after that costs a sum of logs over the event list.

No deconvolution is run.  The three results directories must already exist,
share every setting but the event files, and hold a model for the chosen
iteration; the combined run's response matrix must be in the cache that
``run_deconvolution.py`` writes to.

Writes, into ``results/compare_<combined>_it<NNN>/``:

    ll_contour.png   left: Delta LL = LL(a, b) - LL_ref over the weight plane,
                     with the contour where the sum is within --fraction of
                     |LL_ref|; right: a zoom on the best-fit weights with the
                     --levels contours (default 1/2/3 sigma for 2 parameters)
    ll_grid.npz      both grids and the numbers they were drawn from
    summary.json     LL_ref, LL(1, 1), the best-fit weights, and the checks

Example::

    python compare_deconvolution.py results/ns64_e509-513_n43898 \\
        results/ns64_e509-513_n2382 results/ns64_e509-513_n41516 -i 50

A note on --fraction: the LL carries an additive constant set by the units
of the per-event density, so a *relative* tolerance on it is not
scale-free.  At iteration 50 of the run above |LL_ref| ~ 5.1e5, so 10% is
~51,000 LL units -- doubling both weights costs only ~13,500.  The --levels
contours are the statistically meaningful ones.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

# cosipy may be pip-installed editable against a different checkout, which a
# bare ``import cosipy`` would silently pick up.  Put the checkout to run
# against first, the same way run_deconvolution.py does.
COSIPY_ROOT = os.environ.get("COSIPY_ROOT", os.path.expanduser("~/software/NicoFork"))
if not os.path.isdir(os.path.join(COSIPY_ROOT, "cosipy")):
    raise RuntimeError(f"COSIPY_ROOT={COSIPY_ROOT} is not a cosipy checkout: "
                       "it has no cosipy/ package inside.")
if COSIPY_ROOT not in sys.path:
    sys.path.insert(0, COSIPY_ROOT)

from analyze_deconvolution import (  # noqa: E402
    RESULTS_ROOT,
    find_models,
    load_model,
    model_values,
    open_in_viewer,
    resolve_iteration,
)

# Where run_deconvolution.py caches response matrices (its CACHE_DIR), as
# response_<run key>.npy -- and the run key is also the results directory's
# name, which is how the combined run's matrix is found.
CACHE_DIR = os.path.expanduser("~/software/jar of pickles")

# Rows of the response matrix materialized per read.  The matrix is
# memmapped, so this -- not its 17 GB -- is what the projection holds.
CHUNK_BYTES = 512 * 1024**2

# Delta LL for 1, 2 and 3 sigma with two free parameters: half the
# chi-square quantiles 2.30, 6.18 and 11.83.
SIGMA_LEVELS = {1.15: "1σ", 3.09: "2σ", 5.91: "3σ"}

# The auto-fitted full-plane grid: start here, and double an upper edge
# while the tolerance contour still touches it -- up to this cap.
AUTOFIT_START = 2.0
AUTOFIT_CAP = 100.0
AUTOFIT_POINTS = 61

FIG_DPI = 130
CMAP = "plasma"


# ===========================================================================
# Inputs
# ===========================================================================

def read_summary(results_dir):
    path = Path(results_dir) / "summary.json"
    if not path.is_file():
        raise SystemExit(f"No summary.json in {results_dir}")
    with open(path) as f:
        return json.load(f)


def read_exposure(results_dir):
    """Per-pixel exposure (cm^2 s sr) as a flat array."""

    from histpy import Histogram

    path = Path(results_dir) / "exposure_map.h5"
    if not path.is_file():
        raise SystemExit(f"No exposure_map.h5 in {results_dir}")

    contents = Histogram.open(str(path)).contents
    if hasattr(contents, "value"):
        contents = contents.value
    return np.asarray(contents, dtype=float)[:, 0]


def source_name(summary, results_dir):
    """A short label for a single-source run: its event file, trimmed."""

    files = summary.get("events_file") or []
    if len(files) == 1:
        return os.path.basename(files[0]).split("_3months")[0]
    return os.path.basename(os.path.normpath(results_dir))


def check_inputs(combined_dir, part_dirs):
    """Refuse to compare runs that are not the same analysis.

    The comparison is only meaningful when the parts partition the combined
    event list and everything else -- binning, band, response, pointing --
    is identical.  Each check here is one of those, and each failure says
    which.
    """

    combined = read_summary(combined_dir)
    parts = [read_summary(d) for d in part_dirs]
    names = [os.path.basename(os.path.normpath(d)) for d in [combined_dir, *part_dirs]]

    problems = []

    for key in ("nside", "energy_band_keV", "orientation_file", "irf"):
        values = [combined.get(key)] + [p.get(key) for p in parts]
        if any(v != values[0] for v in values[1:]):
            problems.append(f"{key} differs: " + ", ".join(
                f"{n}={v!r}" for n, v in zip(names, values)))

    for name, s in zip(names, [combined, *parts]):
        if s.get("background_models"):
            problems.append(f"{name} has a background model "
                            f"({s['background_models']}); only source-only "
                            "runs are supported")
        if s.get("sampling_fraction", 1.0) != 1.0:
            problems.append(f"{name} was subsampled (sampling_fraction "
                            f"{s['sampling_fraction']})")

    n_parts = sum(int(p["n_events"]) for p in parts)
    if int(combined["n_events"]) != n_parts:
        problems.append(f"the combined run has {combined['n_events']} events, "
                        f"the parts {n_parts} between them")

    files_combined = set(combined.get("events_file") or [])
    files_parts = [set(p.get("events_file") or []) for p in parts]
    if files_parts[0] & files_parts[1]:
        problems.append("the two parts share event file(s): "
                        f"{sorted(files_parts[0] & files_parts[1])}")
    if files_combined != files_parts[0] | files_parts[1]:
        problems.append("the combined run's event files are not the union of "
                        "the parts'")

    if problems:
        raise SystemExit("These runs cannot be compared:\n  - "
                         + "\n  - ".join(problems))

    # The model is scored against the combined run's exposure map, so the
    # parts must have been deconvolved against the same one.
    exposures = [read_exposure(d) for d in [combined_dir, *part_dirs]]
    for name, exposure in zip(names[1:], exposures[1:]):
        if not np.allclose(exposure, exposures[0], rtol=1e-10, atol=0.0):
            raise SystemExit(f"{name}'s exposure map differs from "
                             f"{names[0]}'s -- different sc history or IRF?")

    return combined, parts, exposures[0]


def reference_log_likelihood(results_dir, iteration):
    """The LL the combined run recorded for ``iteration``."""

    path = Path(results_dir) / "iterations.json"
    if not path.is_file():
        raise SystemExit(f"No iterations.json in {results_dir}")
    with open(path) as f:
        rows = json.load(f)

    for row in rows:
        if int(row["iteration"]) == iteration:
            return float(row["log_likelihood"])

    raise SystemExit(f"{path} has no row for iteration {iteration}")


def load_maps(dirs, requested):
    """The sky map of each run at one iteration, which all must have."""

    available = [sorted(dict(find_models(d))) for d in dirs]
    iteration = resolve_iteration(requested, available[0])

    maps, units = [], []
    for d, have in zip(dirs, available):
        if iteration not in have:
            raise SystemExit(f"No saved model for iteration {iteration} in "
                             f"{d}; have {have[0]}-{have[-1]}")
        model = load_model(dict(find_models(d))[iteration])
        maps.append(model_values(model, 0))
        units.append(str(model.unit))

    if len(set(units)) != 1:
        raise SystemExit(f"The models are in different units: {units}")

    return iteration, maps, units[0]


# ===========================================================================
# Likelihood
# ===========================================================================

def project(response_path, fluxes, n_events, pixarea):
    """Per-event densities ``pixarea * R^T f`` for each column of ``fluxes``.

    The matrix is memmapped and read one block of pixel rows at a time, so it
    is streamed from disk exactly once whatever its size, and every map is
    projected in the same pass.
    """

    if not os.path.isfile(response_path):
        raise SystemExit(
            f"No cached response matrix at {response_path}.  It is written by "
            "run_deconvolution.py with CACHE = True; pass --response if it "
            "lives elsewhere.")

    matrix = np.load(response_path, mmap_mode="r")
    npix = fluxes.shape[0]
    if matrix.shape != (npix, n_events):
        raise SystemExit(
            f"{response_path} has shape {matrix.shape}, but the combined run "
            f"needs ({npix}, {n_events}) -- it belongs to a different run.")

    rows = max(1, CHUNK_BYTES // (n_events * matrix.itemsize))
    density = np.zeros((n_events, fluxes.shape[1]))

    print(f"Projecting {fluxes.shape[1]} maps through {response_path} "
          f"({matrix.nbytes / 1024**3:.1f} GB, {rows} pixel rows per read) ...")
    t0 = time.time()
    next_report = 0.1

    for start in range(0, npix, rows):
        block = np.asarray(matrix[start:start + rows], dtype=float)
        density += block.T @ fluxes[start:start + rows]

        done = min(start + rows, npix) / npix
        if done >= next_report:
            print(f"... {100 * done:5.1f}%  ({time.time() - t0:.0f} s)")
            next_report += 0.1

    return density * pixarea


def log_likelihood(density, total, floor):
    """``calc_log_likelihood``: sum of log densities minus the total."""

    return float(np.sum(np.log(np.maximum(density, floor))) - total)


class WeightedSum:
    """LL of ``a*f1 + b*f2`` on the combined events, as a function of (a, b)."""

    def __init__(self, d1, d2, n1, n2, floor):
        self.d = np.vstack([d1, d2])            # (2, n_events)
        self.n = np.array([n1, n2], dtype=float)
        self.floor = floor

    def __call__(self, a, b):
        return log_likelihood(a * self.d[0] + b * self.d[1],
                              a * self.n[0] + b * self.n[1], self.floor)

    def grid(self, a, b):
        """LL on the grid, indexed ``[i_b, i_a]`` as contourf(a, b, .) wants.

        One row of b at a time: the whole grid at once would be
        len(a) * len(b) * n_events doubles, ~14 GB at 201 x 201.
        """

        out = np.empty((b.size, a.size))
        for j, bj in enumerate(b):
            lam = np.multiply.outer(a, self.d[0])
            lam += bj * self.d[1]
            np.maximum(lam, self.floor, out=lam)
            np.log(lam, out=lam)
            out[j] = lam.sum(axis=1) - (a * self.n[0] + bj * self.n[1])
        return out

    def gradient_hessian(self, x):
        lam = np.maximum(x @ self.d, self.floor)
        g = self.d @ (1.0 / lam) - self.n
        h = -(self.d / lam**2) @ self.d.T
        return g, h

    def maximize(self, start=(1.0, 1.0), max_steps=200, gtol=1e-8):
        """The best weights with a, b >= 0, by projected Newton.

        LL is concave in (a, b) -- a sum of logs of linear functions minus a
        linear function -- so the Newton step is always an ascent direction
        and backtracking only has to guard the step length.  A weight pinned
        at zero whose gradient still points below zero is held there, and
        the step is taken in the other.
        """

        x = np.asarray(start, dtype=float)
        ll = self(*x)

        for _ in range(max_steps):
            g, h = self.gradient_hessian(x)
            free = ~((x <= 0.0) & (g < 0.0))
            if not free.any() or np.max(np.abs(g[free])) < gtol * max(1.0, self.n.sum()):
                return x, ll, True

            step = np.zeros(2)
            step[free] = -np.linalg.solve(h[np.ix_(free, free)], g[free])

            t = 1.0
            while t > 1e-12:
                trial = np.maximum(x + t * step, 0.0)
                ll_trial = self(*trial)
                if ll_trial >= ll:
                    break
                t *= 0.5
            else:
                return x, ll, False             # no ascent left at float precision

            x, ll = trial, ll_trial

        return x, ll, False


# ===========================================================================
# Grids
# ===========================================================================

def parse_range(text, flag):
    if text is None:
        return None
    try:
        lo, hi = (float(v) for v in text.split(","))
    except ValueError:
        raise SystemExit(f"{flag} wants LO,HI -- got {text!r}")
    if not 0.0 <= lo < hi:
        raise SystemExit(f"{flag} needs 0 <= LO < HI -- got {text!r}")
    return lo, hi


def autofit_range(model, level, a_range, b_range):
    """Upper edges that enclose the region ``LL >= level``.

    Weights are non-negative, so the lower edges stay at zero; an upper edge
    doubles for as long as the region still reaches it.  LL falls linearly in
    both weights at large values, so the region is bounded -- the cap only
    guards against a tolerance so loose that it is not in practice.
    """

    a_fixed, b_fixed = a_range is not None, b_range is not None
    a_lo, a_hi = a_range or (0.0, AUTOFIT_START)
    b_lo, b_hi = b_range or (0.0, AUTOFIT_START)

    while True:
        a = np.linspace(a_lo, a_hi, AUTOFIT_POINTS)
        b = np.linspace(b_lo, b_hi, AUTOFIT_POINTS)
        inside = model.grid(a, b) >= level

        grow_a = not a_fixed and inside[:, -1].any()
        grow_b = not b_fixed and inside[-1, :].any()
        if not (grow_a or grow_b):
            break

        if (grow_a and a_hi * 2 > AUTOFIT_CAP) or (grow_b and b_hi * 2 > AUTOFIT_CAP):
            print(f"WARNING: the tolerance region reaches past weight "
                  f"{AUTOFIT_CAP:g}; stopping the grid there.")
            a_hi = min(a_hi * 2, AUTOFIT_CAP) if grow_a else a_hi
            b_hi = min(b_hi * 2, AUTOFIT_CAP) if grow_b else b_hi
            break

        a_hi = a_hi * 2 if grow_a else a_hi
        b_hi = b_hi * 2 if grow_b else b_hi

    return (a_lo, a_hi), (b_lo, b_hi)


def zoom_window(best, hessian, delta_max, levels):
    """A window around the best fit that holds every --levels contour.

    Near the maximum LL is quadratic, so ``LL = LL_max - delta`` is an ellipse
    whose extent along weight k is ``sqrt(2 delta cov_kk)``, with cov the
    inverse of -H.  The level ``LL_ref - L`` sits ``delta_max + L`` below the
    maximum; when that is negative for every level the contours do not exist
    and the window falls back to a few sigma.
    """

    try:
        cov = np.linalg.inv(-hessian)
    except np.linalg.LinAlgError:
        cov = np.eye(2) * 1e-4
    variance = np.clip(np.diag(cov), 1e-300, None)
    sigma = np.sqrt(variance)

    depth = delta_max + max(levels)
    half = 1.5 * np.sqrt(2.0 * depth * variance) if depth > 0 else 4.0 * sigma
    half = np.maximum(half, 3.0 * sigma)

    lo = np.maximum(best - half, 0.0)
    hi = best + half
    return (lo[0], hi[0]), (lo[1], hi[1]), sigma


# ===========================================================================
# Plot
# ===========================================================================

def level_label(level):
    for value, label in SIGMA_LEVELS.items():
        if abs(level - value) < 5e-3:
            return label
    return f"−{level:g}"


def draw(out_path, full, zoom, ll_ref, tol, levels, best, labels, iteration,
         delta_max):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Every contour here is at a negative Delta LL, which matplotlib dashes
    # by default -- and the legend would then show a line the plot does not.
    plt.rcParams["contour.negative_linestyle"] = "solid"

    cmap = plt.get_cmap(CMAP)
    line_colour = "white"
    best_style = dict(marker="*", s=180, color=cmap(0.9), edgecolors="black",
                      linewidths=0.8, zorder=5)
    unit_style = dict(marker="X", s=90, color="white", edgecolors="black",
                      linewidths=0.8, zorder=5)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # --- Full plane ---
    a, b, ll = full
    dll = ll - ll_ref
    top = float(dll.max())
    bottom = -2.0 * tol
    if top <= bottom:
        bottom = top - 1.0
    fill = ax1.contourf(a, b, np.clip(dll, bottom, None),
                        levels=np.linspace(bottom, top, 41), cmap=CMAP,
                        extend="min")
    fig.colorbar(fill, ax=ax1, label=r"$\Delta$LL = LL(a, b) − LL$_\mathrm{ref}$")

    tol_levels = [v for v in (-tol, tol) if dll.min() < v < dll.max()]
    if tol_levels:
        ax1.contour(a, b, dll, levels=tol_levels, colors=line_colour,
                    linewidths=1.8)

    ax1.scatter([1.0], [1.0], **unit_style)
    ax1.scatter([best[0]], [best[1]], **best_style)
    ax1.set_xlim(a[0], a[-1])
    ax1.set_ylim(b[0], b[-1])
    ax1.set_xlabel(f"a  (weight on {labels[0]})")
    ax1.set_ylabel(f"b  (weight on {labels[1]})")
    ax1.set_title(f"|ΔLL| ≤ {tol:,.0f}  ({tol / abs(ll_ref):.0%} of |LL_ref|)")

    handles = [
        Line2D([], [], color=line_colour, lw=1.8,
               label=f"{tol / abs(ll_ref):.0%} of |LL_ref|"
                     + ("" if tol_levels else " (not in frame)")),
        Line2D([], [], ls="", marker="X", color="white", mec="black",
               label="a = b = 1"),
        Line2D([], [], ls="", marker="*", color=cmap(0.9), mec="black",
               markersize=12, label=f"best fit ({best[0]:.3f}, {best[1]:.3f})"),
    ]
    legend = ax1.legend(handles=handles, loc="upper right", fontsize=8,
                        facecolor="0.3", labelcolor="white", framealpha=0.8)
    legend.get_frame().set_edgecolor("none")

    # --- Zoom on the best fit ---
    a, b, ll = zoom
    dll = ll - ll_ref
    fill = ax2.contourf(a, b, dll, levels=41, cmap=CMAP)
    fig.colorbar(fill, ax=ax2, label=r"$\Delta$LL = LL(a, b) − LL$_\mathrm{ref}$")

    shown = sorted((-L for L in levels if dll.min() < -L < dll.max()))
    if shown:
        lines = ax2.contour(a, b, dll, levels=shown, colors=line_colour,
                            linewidths=1.2)
        ax2.clabel(lines, fmt={v: level_label(-v) for v in shown}, fontsize=9)
    else:
        ax2.text(0.5, 0.5,
                 f"No weights come within {min(levels):g} of LL_ref:\n"
                 f"the best sum is ΔLL = {delta_max:,.2f}",
                 transform=ax2.transAxes, ha="center", va="center",
                 color="white", fontsize=10,
                 bbox=dict(facecolor="0.2", alpha=0.8, edgecolor="none"))

    ax2.scatter([1.0], [1.0], **unit_style)
    ax2.scatter([best[0]], [best[1]], **best_style)
    ax2.set_xlim(a[0], a[-1])
    ax2.set_ylim(b[0], b[-1])
    ax2.set_xlabel(f"a  (weight on {labels[0]})")
    ax2.set_ylabel(f"b  (weight on {labels[1]})")
    ax2.set_title("around the best fit: ΔLL = " + ", ".join(
        f"−{L:g}" for L in levels) + (" (1/2/3σ, 2 params)"
                                     if all(any(abs(L - v) < 5e-3 for v in SIGMA_LEVELS)
                                            for L in levels) else ""))

    fig.suptitle(f"iteration {iteration}:  a·f({labels[0]}) + b·f({labels[1]})  "
                 f"vs. the joint reconstruction,  LL_ref = {ll_ref:,.2f}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=FIG_DPI)
    plt.close(fig)


# ===========================================================================
# Main
# ===========================================================================

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1])
    parser.add_argument("combined_dir",
                        help="results directory of the joint deconvolution")
    parser.add_argument("part_dirs", nargs=2, metavar="part_dir",
                        help="results directories of the two single-source "
                             "deconvolutions; the first gets weight a, the "
                             "second b")
    parser.add_argument("-i", "--iteration", type=int, default=50,
                        help="iteration to compare, the same in all three "
                             "runs; negative counts back from the last "
                             "(default: 50)")
    parser.add_argument("--fraction", type=float, default=0.10,
                        help="tolerance contour at this fraction of |LL_ref| "
                             "(default: 0.10)")
    parser.add_argument("--levels", default="1.15,3.09,5.91",
                        help="Delta LL below LL_ref drawn in the zoom panel "
                             "(default: 1.15,3.09,5.91 -- 1/2/3 sigma for "
                             "two parameters)")
    parser.add_argument("--grid", type=int, default=201,
                        help="points per axis of each grid (default: 201)")
    parser.add_argument("--a-range", default=None,
                        help="LO,HI for weight a on the full plane "
                             "(default: auto-fit to the tolerance contour)")
    parser.add_argument("--b-range", default=None,
                        help="LO,HI for weight b on the full plane "
                             "(default: auto-fit to the tolerance contour)")
    parser.add_argument("--response", default=None,
                        help="the combined run's response matrix (default: "
                             "<CACHE_DIR>/response_<combined dir name>.npy)")
    parser.add_argument("-o", "--out", default=None,
                        help="output directory (default: "
                             "results/compare_<combined>_it<NNN>)")
    parser.add_argument("--no-show", dest="show", action="store_false",
                        help="just write the files, do not open the plot")
    args = parser.parse_args(argv)

    import healpy as hp
    from cosipy.image_deconvolution.constants import NUMERICAL_ZERO

    try:
        levels = sorted(abs(float(v)) for v in args.levels.split(",") if v.strip())
    except ValueError:
        raise SystemExit(f"--levels wants comma-separated numbers -- got "
                         f"{args.levels!r}")
    if not levels:
        raise SystemExit("--levels is empty")
    if args.grid < 3:
        raise SystemExit("--grid needs at least 3 points")
    a_range = parse_range(args.a_range, "--a-range")
    b_range = parse_range(args.b_range, "--b-range")

    combined_dir = os.path.normpath(args.combined_dir)
    part_dirs = [os.path.normpath(d) for d in args.part_dirs]
    combined_name = os.path.basename(combined_dir)

    # --- Inputs -----------------------------------------------------------
    combined, parts, exposure = check_inputs(combined_dir, part_dirs)
    labels = [source_name(p, d) for p, d in zip(parts, part_dirs)]
    n_events = int(combined["n_events"])
    nside = int(combined["nside"])

    print(f"Loading the models ...")
    iteration, (f_ref, f1, f2), unit = load_maps([combined_dir, *part_dirs],
                                                 args.iteration)
    ll_file = reference_log_likelihood(combined_dir, iteration)

    # --- One pass over the response ---------------------------------------
    response_path = args.response or os.path.join(
        CACHE_DIR, f"response_{combined_name}.npy")
    density = project(response_path, np.column_stack([f_ref, f1, f2]),
                      n_events, hp.nside2pixarea(nside))
    totals = exposure @ np.column_stack([f_ref, f1, f2])

    # --- The reference, recomputed ----------------------------------------
    # The same formula on the same model must give what the run recorded;
    # anything else means the matrix is not the one this run used.
    ll_ref = log_likelihood(density[:, 0], totals[0], NUMERICAL_ZERO)
    rel = abs(ll_ref - ll_file) / abs(ll_file)
    print(f"LL_ref recomputed {ll_ref:,.6f} vs. iterations.json "
          f"{ll_file:,.6f} (relative {rel:.2g})")
    if rel > 1e-9:
        raise SystemExit("The recomputed reference LL does not match the run's "
                         "own -- wrong or stale response matrix?")

    # --- Best weights -------------------------------------------------------
    model = WeightedSum(density[:, 1], density[:, 2], totals[1], totals[2],
                        NUMERICAL_ZERO)
    best, ll_max, converged = model.maximize()
    if not converged:
        print("WARNING: the best-fit search did not converge; the reported "
              "maximum is the last point reached.")
    g, hessian = model.gradient_hessian(best)
    ll_unit = model(1.0, 1.0)
    delta_max = ll_max - ll_ref
    tol = args.fraction * abs(ll_ref)

    # --- Grids ------------------------------------------------------------
    print("Fitting the full-plane grid to the tolerance contour ...")
    (a_lo, a_hi), (b_lo, b_hi) = autofit_range(model, ll_ref - tol,
                                               a_range, b_range)
    print(f"Evaluating {args.grid}x{args.grid} over a in [{a_lo:g}, {a_hi:g}], "
          f"b in [{b_lo:g}, {b_hi:g}] ...")
    a_full = np.linspace(a_lo, a_hi, args.grid)
    b_full = np.linspace(b_lo, b_hi, args.grid)
    ll_full = model.grid(a_full, b_full)

    (za_lo, za_hi), (zb_lo, zb_hi), sigma = zoom_window(best, hessian,
                                                        delta_max, levels)
    a_zoom = np.linspace(za_lo, za_hi, args.grid)
    b_zoom = np.linspace(zb_lo, zb_hi, args.grid)
    ll_zoom = model.grid(a_zoom, b_zoom)

    # --- Output -----------------------------------------------------------
    out_dir = Path(args.out) if args.out else \
        Path(RESULTS_ROOT) / f"compare_{combined_name}_it{iteration:03d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # At an interior maximum of the extended likelihood the gradient is zero,
    # and sum_k x_k dLL/dx_k = 0 says the expected counts equal the observed.
    expected_best = float(best @ model.n)
    interior = bool(np.all(best > 0))

    summary = {
        "iteration": iteration,
        "combined_dir": os.path.abspath(combined_dir),
        "part_dirs": [os.path.abspath(d) for d in part_dirs],
        "part_labels": labels,
        "response_matrix": response_path,
        "unit": unit,
        "n_events": n_events,
        "ll_ref": ll_ref,
        "ll_ref_recorded": ll_file,
        "ll_at_unit_weights": ll_unit,
        "delta_ll_at_unit_weights": ll_unit - ll_ref,
        "best_weights": best.tolist(),
        "best_weights_sigma": sigma.tolist(),
        "best_fit_converged": converged,
        "best_fit_interior": interior,
        "ll_max": ll_max,
        "delta_ll_max": delta_max,
        "expected_counts_ref": float(totals[0]),
        "expected_counts_parts": [float(totals[1]), float(totals[2])],
        "expected_counts_at_best": expected_best,
        "tolerance_fraction": args.fraction,
        "tolerance_ll": tol,
        "delta_ll_levels": levels,
        "full_grid": {"a": [a_lo, a_hi], "b": [b_lo, b_hi], "points": args.grid},
        "zoom_grid": {"a": [za_lo, za_hi], "b": [zb_lo, zb_hi], "points": args.grid},
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    np.savez(out_dir / "ll_grid.npz",
             a_full=a_full, b_full=b_full, ll_full=ll_full,
             a_zoom=a_zoom, b_zoom=b_zoom, ll_zoom=ll_zoom,
             ll_ref=ll_ref, iteration=iteration, best=best,
             dirs=np.array([combined_dir, *part_dirs]))

    plot_path = out_dir / "ll_contour.png"
    draw(plot_path, (a_full, b_full, ll_full), (a_zoom, b_zoom, ll_zoom),
         ll_ref, tol, levels, best, labels, iteration, delta_max)

    # --- Report -----------------------------------------------------------
    print()
    print(f"iteration {iteration}, {n_events:,} events")
    print(f"  a -> {labels[0]}   (N = {totals[1]:,.1f})")
    print(f"  b -> {labels[1]}   (N = {totals[2]:,.1f})")
    print()
    print(f"  {'':24} {'a':>9} {'b':>9} {'LL':>16} {'ΔLL':>12}")
    print(f"  {'joint (reference)':24} {'':>9} {'':>9} {ll_ref:16,.2f} {0.0:12.2f}")
    print(f"  {'sum, a = b = 1':24} {1.0:9.4f} {1.0:9.4f} {ll_unit:16,.2f} "
          f"{ll_unit - ll_ref:12,.2f}")
    print(f"  {'sum, best fit':24} {best[0]:9.4f} {best[1]:9.4f} {ll_max:16,.2f} "
          f"{delta_max:12,.2f}")
    print(f"  {'':24} {'±' + format(sigma[0], '.4f'):>9} "
          f"{'±' + format(sigma[1], '.4f'):>9}")
    print()
    print(f"  tolerance {args.fraction:.0%} of |LL_ref| = {tol:,.1f} LL units")
    if interior:
        print(f"  expected counts at the best fit {expected_best:,.2f} vs. "
              f"{n_events:,} observed (should match for an interior maximum)")
    else:
        print("  the best fit sits on a zero-weight edge")
    print()
    print(f"Wrote {plot_path}, ll_grid.npz and summary.json to {out_dir}")

    if args.show:
        open_in_viewer(plot_path)


if __name__ == "__main__":
    main()
