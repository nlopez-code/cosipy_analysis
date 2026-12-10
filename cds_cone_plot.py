#!/usr/bin/env python3
"""The Compton Data Space (CDS) of one 511 keV point source, as a 3D figure.

A toy model: no cosipy, no response file, no real events.

A Compton event is measured as a scatter angle phi (from the deposited
energies) and the direction of the scattered photon, psichi = (chi, psi).
With cosipy's convention (``RelativeCDSCoordinates``: psichi =
source*cos(phi) + sin(phi)*(azimuthal unit vector)) the scattered direction
sits at angular distance phi from the source.  In the 3D space (chi, psi, phi)
every event of one source therefore lies on a cone:

    * apex at the source position (chi0, psi0), phi = 0;
    * half-opening angle 45 deg, because the distance from the axis equals the
      height phi;
    * spread along the cone by the Klein-Nishina distribution of phi;
    * blurred off the surface by the angular resolution (ARM), here a
      Gaussian in the geometric angle: d(psichi, source) = phi + ARM.

The horizontal axes are azimuthal-equidistant offsets (dchi, dpsi) from the
source, so an angular distance d is a radius d on the plot and the cone is
exactly 45 deg, not a flat-sky approximation.

The figure adds:
    * the shadow of every event on the chi-psi plane (phi = 0), a filled disk;
    * one phi slice of the cone in orange: at fixed phi the events form a ring
      of radius phi around the source, and its shadow is the same ring on the
      sky;
    * one event from that slice and its own event circle on the sky: radius
      phi_e, centred on the event's psichi, passing through the source
      (within the ARM).  This is the circle a single event constrains, which
      the back-projection / imaging step adds up;
    * a panel with the phi histogram against the Klein-Nishina curve, its
      phi axis lined up with the cone's height.

It writes a static PNG and PDF and a GIF that rotates the 3D view.

    python cds_cone_plot.py                          # 511 keV, PNG + PDF + GIF
    python cds_cone_plot.py --no-gif                 # still images only
    python cds_cone_plot.py --energy 1809 --no-gif   # 26Al line: more forward-peaked phi
    python cds_cone_plot.py --n-events 4000 --arm 3 --phi-slice 25 --seed 3
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

# ===========================================================================
# Configuration (command-line flags override these)
# ===========================================================================
ENERGY_KEV = 511.0            # source line energy
N_EVENTS = 2000               # source events drawn
ARM_SIGMA = 2.0               # Gaussian ARM, deg
PHI_MAX = 60.0                # largest Compton scatter angle kept, deg
PHI_SLICE = 30.0              # centre of the highlighted phi slice, deg
SLICE_WIDTH = 2.0             # full width of the highlighted slice, deg
SEED = 11
N_FRAMES = 72                 # GIF: frames per full turn
FRAME_MS = 60                 # GIF: duration of each frame
OUT_DIR = Path(__file__).resolve().parent / "results" / "cds_cone"

FIG_SIZE = (13.0, 6.5)        # inches
DPI_STILL = 200
DPI_GIF = 100

ELEV_ISO = np.degrees(np.arctan(1.0 / np.sqrt(2.0)))   # 35.26 deg: true isometric
AZIM_ISO = -45.0

M_E_KEV = 510.99895069        # electron rest energy

# ===========================================================================
# Palette (light surface; dataviz reference palette)
# ===========================================================================
SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_1 = "#257de0"          # categorical slot 1 (blue): source events
SERIES_2 = "#f47230"          # categorical slot 2 (orange): the highlighted phi slice
SHADOW = "#b4b3ab"            # neutral grey: projection onto the chi-psi plane

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
})


# ===========================================================================
# Physics: Klein-Nishina distribution of the Compton scatter angle
# ===========================================================================
def klein_nishina_pdf(phi_deg, energy_kev):
    """dsigma/dphi (unnormalised) for a photon of energy_kev, phi in deg.

    The same expression as cosipy's KleinNishinaPolarScatteringAngleDist._pdf:
    sin(phi) * P^2 * (P + 1/P - sin^2(phi)),  P = E'/E = 1 / (1 + eps (1 - cos phi)).
    """
    phi = np.radians(phi_deg)
    eps = energy_kev / M_E_KEV
    P = 1.0 / (1.0 + eps * (1.0 - np.cos(phi)))
    return np.sin(phi) * P ** 2 * (P + 1.0 / P - np.sin(phi) ** 2)


def kn_grid(energy_kev, phi_max, n=4001):
    """phi grid (deg) and the Klein-Nishina pdf on it, normalised to 1/deg on [0, phi_max]."""
    phi = np.linspace(0.0, phi_max, n)
    pdf = klein_nishina_pdf(phi, energy_kev)
    pdf /= np.trapezoid(pdf, phi)
    return phi, pdf


def sample_phi(rng, energy_kev, phi_max, size):
    """Inverse-CDF draw of phi (deg) from Klein-Nishina, truncated to [0, phi_max]."""
    phi, pdf = kn_grid(energy_kev, phi_max)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(phi))])
    cdf /= cdf[-1]
    return np.interp(rng.uniform(size=size), cdf, phi)


# ===========================================================================
# Sphere geometry, with the source at the north pole
# ===========================================================================
def tangent_basis(c):
    """Two unit vectors perpendicular to c and to each other."""
    ref = np.array([0.0, 0.0, 1.0]) if abs(c[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(c, ref)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(c, e1)


def ring_points(center, radius_deg, azimuths):
    """Points at angular distance radius_deg from center, one per azimuth (rad)."""
    e1, e2 = tangent_basis(center)
    r = np.radians(radius_deg)
    az = np.atleast_1d(azimuths)
    return center * np.cos(r) + np.sin(r) * (np.outer(np.cos(az), e1) + np.outer(np.sin(az), e2))


def polar_vec(dist_deg, azimuth_rad):
    """Unit vector at angular distance dist_deg from the pole (the source), at an azimuth."""
    d = np.radians(dist_deg)
    return np.array([np.sin(d) * np.cos(azimuth_rad), np.sin(d) * np.sin(azimuth_rad), np.cos(d)])


def to_offsets(vecs):
    """Azimuthal-equidistant (dchi, dpsi) in deg around the source at the pole."""
    vecs = np.atleast_2d(vecs)
    d = np.degrees(np.arccos(np.clip(vecs[:, 2], -1.0, 1.0)))
    az = np.arctan2(vecs[:, 1], vecs[:, 0])
    return d * np.cos(az), d * np.sin(az)


# ===========================================================================
# Toy events
# ===========================================================================
def simulate_events(rng, energy_kev, n_events, arm_sigma, phi_max):
    """Events of one point source in CDS coordinates (dchi, dpsi, phi), all in deg."""
    phi = sample_phi(rng, energy_kev, phi_max, n_events)
    eta = rng.uniform(0.0, 2.0 * np.pi, n_events)        # azimuth of psichi around the source
    arm = rng.normal(0.0, arm_sigma, n_events)
    dist = phi + arm                                       # geometric angle psichi <-> source
    return dict(x=dist * np.cos(eta), y=dist * np.sin(eta), phi=phi, eta=eta, arm=arm, dist=dist)


def pick_example_event(ev, in_slice, view_azim_deg):
    """One slice event facing the viewer, with a small ARM, so its circle is easy to read."""
    idx = np.flatnonzero(in_slice)
    if idx.size == 0:
        raise SystemExit("no events in the highlighted phi slice: raise --n-events or --slice-width")
    # Turned 35 deg off the line of sight, so the drop line does not hide behind the cone axis.
    want = np.radians(view_azim_deg - 35.0)
    off_axis = np.abs(np.angle(np.exp(1j * (ev["eta"][idx] - want))))
    facing = idx[off_axis < np.radians(30.0)]
    pool = facing if facing.size else idx
    return pool[np.argmin(np.abs(ev["arm"][pool]))]


# ===========================================================================
# Figure
# ===========================================================================
def style_3d_axes(ax, half_width, phi_max):
    ax.set_proj_type("ortho")
    ax.computed_zorder = False        # draw order set by hand below; avoids per-collection depth flips
    ax.set_xlim(-half_width, half_width)
    ax.set_ylim(-half_width, half_width)
    ax.set_zlim(0.0, phi_max)
    # Equal degrees on all three axes, so the cone really is 45 deg.
    ax.set_box_aspect((2 * half_width, 2 * half_width, phi_max), zoom=1.15)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor(AXIS)
        axis.line.set_color(AXIS)
        axis.set_tick_params(colors=MUTED, labelsize=8, pad=0)
    ticks = np.arange(-np.floor(half_width / 30) * 30, half_width + 1, 30)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_zticks(np.arange(0, phi_max + 1, 15))
    ax.set_xlabel(r"$\Delta\chi$ (deg)", labelpad=2, fontsize=10)
    ax.set_ylabel(r"$\Delta\psi$ (deg)", labelpad=2, fontsize=10)
    ax.set_zlabel(r"Compton scatter angle $\varphi$ (deg)", labelpad=0, fontsize=10)


def draw_cone(ax, phi_max):
    eta = np.linspace(0.0, 2.0 * np.pi, 181)
    # Very faint surface for body; the wireframe carries the shape.
    h = np.linspace(0.0, phi_max, 2)
    H, E = np.meshgrid(h, eta)
    ax.plot_surface(H * np.cos(E), H * np.sin(E), H, color=SERIES_1, alpha=0.05,
                    linewidth=0, shade=False, zorder=2)
    for p in np.arange(15.0, phi_max + 0.1, 15.0):
        ax.plot(p * np.cos(eta), p * np.sin(eta), np.full_like(eta, p),
                color=MUTED, lw=0.6, alpha=0.7, zorder=3)
    for a in np.radians(np.arange(0.0, 360.0, 30.0)):
        ax.plot([0.0, phi_max * np.cos(a)], [0.0, phi_max * np.sin(a)], [0.0, phi_max],
                color=MUTED, lw=0.6, alpha=0.7, zorder=3)
    ax.plot([0, 0], [0, 0], [0, phi_max], color=INK_2, lw=0.9, ls=(0, (4, 3)), zorder=3)


def draw_figure(ev, args, phi_grid, kn_pdf):
    in_slice = np.abs(ev["phi"] - args.phi_slice) < args.slice_width / 2.0
    k = pick_example_event(ev, in_slice, AZIM_ISO)
    rest = ~in_slice

    # The example event's circle on the sky: radius phi_e around its psichi, drawn on the sphere.
    psichi_vec = polar_vec(ev["dist"][k], ev["eta"][k])
    circle_x, circle_y = to_offsets(ring_points(psichi_vec, ev["phi"][k], np.linspace(0, 2 * np.pi, 361)))

    half_width = max(args.phi_max, float(np.max(np.hypot(circle_x, circle_y)))) + 4.0
    eta = np.linspace(0.0, 2.0 * np.pi, 361)
    ring_x, ring_y = args.phi_slice * np.cos(eta), args.phi_slice * np.sin(eta)

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI_STILL)
    ax = fig.add_axes([0.0, 0.03, 0.68, 0.85], projection="3d")
    hx = fig.add_axes([0.745, 0.13, 0.225, 0.70])
    style_3d_axes(ax, half_width, args.phi_max)

    # z-order (hand-set): floor -> cone -> events -> highlights -> labels
    # Floor: shadows of all events, then the slice ring and the example event's circle on the sky.
    ax.scatter(ev["x"], ev["y"], 0.0, s=2.0, c=SHADOW, alpha=0.35, linewidths=0,
               depthshade=False, zorder=1)
    ax.scatter(ev["x"][in_slice], ev["y"][in_slice], 0.0, s=3.0, c=SERIES_2, alpha=0.45,
               linewidths=0, depthshade=False, zorder=1)
    ax.plot(ring_x, ring_y, 0.0, color=SERIES_2, lw=1.4, ls=(0, (5, 3)), zorder=1)
    ax.plot(circle_x, circle_y, 0.0, color=INK, lw=1.4, zorder=1)

    draw_cone(ax, args.phi_max)

    # Events on the cone.
    ax.scatter(ev["x"][rest], ev["y"][rest], ev["phi"][rest], s=4.0, c=SERIES_1, alpha=0.55,
               linewidths=0, depthshade=True, zorder=4)
    ax.scatter(ev["x"][in_slice], ev["y"][in_slice], ev["phi"][in_slice], s=9.0, c=SERIES_2,
               alpha=0.95, linewidths=0, depthshade=False, zorder=5)
    ax.plot(ring_x, ring_y, np.full_like(eta, args.phi_slice), color=SERIES_2, lw=1.2, zorder=5)
    # Drop lines from the slice ring to its shadow.
    for a in np.radians(np.arange(0.0, 360.0, 90.0) + 22.5):
        px, py = args.phi_slice * np.cos(a), args.phi_slice * np.sin(a)
        ax.plot([px, px], [py, py], [0.0, args.phi_slice], color=SERIES_2, lw=0.8,
                ls=(0, (1, 2)), zorder=5)

    # The example event: point in CDS, drop line, its psichi on the sky.
    ex, ey, ez = ev["x"][k], ev["y"][k], ev["phi"][k]
    ax.plot([ex, ex], [ey, ey], [0.0, ez], color=INK, lw=1.0, ls=(0, (2, 2)), zorder=6)
    ax.scatter([ex], [ey], [ez], s=46, c=SERIES_2, edgecolors=INK, linewidths=1.2,
               depthshade=False, zorder=7)
    ax.scatter([ex], [ey], [0.0], s=22, c=INK, linewidths=0, depthshade=False, zorder=7)

    # Source at the apex.
    ax.scatter([0], [0], [0], s=150, marker="*", c=INK, edgecolors=SURFACE, linewidths=1.0,
               depthshade=False, zorder=8)

    # Direct labels (text in ink, never the series colour).
    halo = dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.8)
    right = np.radians(AZIM_ISO + 90.0)            # screen-right direction on the floor
    ax.text(5 * np.cos(right), 5 * np.sin(right), -1.0, r"source $(\chi_0, \psi_0)$", color=INK,
            fontsize=9, ha="left", va="top", bbox=halo, zorder=9)
    gx = args.phi_max * np.cos(np.radians(AZIM_ISO + 90))
    gy = args.phi_max * np.sin(np.radians(AZIM_ISO + 90))
    ax.text(gx, gy, args.phi_max * 1.02, "45° cone", color=INK_2, fontsize=9, ha="center",
            va="bottom", bbox=halo, zorder=9)
    ax.text(ex, ey, ez + 2.5, "one event", color=INK, fontsize=9, ha="right", va="bottom",
            bbox=halo, zorder=9)

    handles = [
        Line2D([], [], ls="", marker="o", ms=5, mfc=SERIES_1, mec="none",
               label=f"source events (toy MC, N = {len(ev['phi'])})"),
        Line2D([], [], ls="", marker="o", ms=5, mfc=SERIES_2, mec="none",
               label=rf"slice $\varphi$ = {args.phi_slice:g} ± {args.slice_width / 2:g}°: a ring around the source"),
        Line2D([], [], color=SERIES_2, lw=1.4, ls=(0, (5, 3)),
               label=rf"that ring on the sky: radius {args.phi_slice:g}°"),
        Line2D([], [], ls="", marker="o", ms=4, mfc=SHADOW, mec="none",
               label=r"projection onto the $\chi\psi$ plane"),
        Line2D([], [], color=INK, lw=1.4,
               label=r"one event's circle: radius $\varphi_e$ around its $\chi\psi$"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.02, 0.885), frameon=False,
               fontsize=8.5, labelcolor=INK_2, handlelength=1.8, borderaxespad=0.0)

    # phi panel: histogram on a vertical phi axis, aligned in meaning with the cone's height.
    # Bins of the slice width, aligned so that one bin is exactly the highlighted slice.
    w = args.slice_width
    lo = args.phi_slice - w / 2
    edges = lo + w * np.arange(-np.floor(lo / w), np.floor((args.phi_max - lo) / w) + 1)
    bins = np.unique(np.concatenate([[0.0], edges[(edges > 0) & (edges < args.phi_max)], [args.phi_max]]))
    _, _, patches = hx.hist(ev["phi"], bins=bins, orientation="horizontal", density=True,
                            color=SERIES_1, alpha=0.85, edgecolor=SURFACE, linewidth=1.0, zorder=1,
                            label="toy events")
    for left, patch in zip(bins[:-1], patches):
        if np.isclose(left, lo):
            patch.set_facecolor(SERIES_2)
            patch.set_label(rf"slice $\varphi$ = {args.phi_slice:g} ± {w / 2:g}°")
    hx.plot(kn_pdf, phi_grid, color=INK, lw=1.6, zorder=2,
            label=f"Klein-Nishina, {args.energy:g} keV")
    hx.set_ylim(0.0, args.phi_max)
    hx.set_xlim(0.0, None)
    hx.set_yticks(np.arange(0, args.phi_max + 1, 15))
    hx.set_ylabel(r"Compton scatter angle $\varphi$ (deg)")
    hx.set_xlabel(r"probability density (deg$^{-1}$)")
    hx.set_title(rf"$\varphi$ distribution", loc="left", fontsize=11, color=INK)
    hx.grid(axis="x", zorder=-1)
    hx.set_axisbelow(True)
    for side in ("top", "right"):
        hx.spines[side].set_visible(False)
    hx.tick_params(labelsize=8.5, length=3)
    hx.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=INK_2)

    fig.text(0.02, 0.955, f"Compton Data Space of a {args.energy:g} keV point source",
             fontsize=14, color=INK, weight="bold")
    fig.text(0.02, 0.915,
             rf"Simulated toy events: $\varphi$ from Klein-Nishina ($\varphi \leq${args.phi_max:g}°), "
             rf"azimuth uniform, ARM Gaussian $\sigma$ = {args.arm:g}°.  "
             r"Axes are angular offsets from the source, so the cone is exactly 45°.",
             fontsize=9, color=INK_2)
    return fig, ax


# ===========================================================================
# Output
# ===========================================================================
def save_gif(frames, durations, path):
    # One shared palette, so static parts of the figure do not shimmer between frames.
    w, h = frames[0].size
    picks = [frames[0], frames[len(frames) // 3], frames[2 * len(frames) // 3], frames[-1]]
    mosaic = Image.new("RGB", (w, h * len(picks)))
    for i, f in enumerate(picks):
        mosaic.paste(f, (0, i * h))
    palette = mosaic.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(path, save_all=True, append_images=quantized[1:], duration=durations,
                      loop=0, optimize=False, disposal=1)


def render_rotation(fig, ax, n_frames):
    fig.set_dpi(DPI_GIF)
    frames = []
    for azim in AZIM_ISO + np.arange(n_frames) * 360.0 / n_frames:
        ax.view_init(elev=ELEV_ISO, azim=azim)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
    ax.view_init(elev=ELEV_ISO, azim=AZIM_ISO)
    return frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--energy", type=float, default=ENERGY_KEV, help="line energy, keV (default 511)")
    p.add_argument("--n-events", type=int, default=N_EVENTS)
    p.add_argument("--arm", type=float, default=ARM_SIGMA, help="Gaussian ARM sigma, deg")
    p.add_argument("--phi-max", type=float, default=PHI_MAX, help="largest phi kept, deg")
    p.add_argument("--phi-slice", type=float, default=PHI_SLICE, help="centre of the highlighted slice, deg")
    p.add_argument("--slice-width", type=float, default=SLICE_WIDTH, help="full width of the slice, deg")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--frames", type=int, default=N_FRAMES, help="GIF frames per full turn")
    p.add_argument("--no-gif", action="store_true", help="write the still images only")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    if not 0.0 < args.phi_slice < args.phi_max:
        p.error("--phi-slice must lie inside (0, --phi-max)")

    rng = np.random.default_rng(args.seed)
    ev = simulate_events(rng, args.energy, args.n_events, args.arm, args.phi_max)
    phi_grid, kn_pdf = kn_grid(args.energy, args.phi_max)
    n_slice = int(np.sum(np.abs(ev["phi"] - args.phi_slice) < args.slice_width / 2.0))
    print(f"{args.n_events} events at {args.energy:g} keV; mean phi = {ev['phi'].mean():.1f} deg "
          f"(Klein-Nishina: {np.trapezoid(phi_grid * kn_pdf, phi_grid):.1f} deg); "
          f"{n_slice} in the phi = {args.phi_slice:g} deg slice")

    fig, ax = draw_figure(ev, args, phi_grid, kn_pdf)
    ax.view_init(elev=ELEV_ISO, azim=AZIM_ISO)
    stem = "cds_cone" if args.energy == ENERGY_KEV else f"cds_cone_{args.energy:g}keV"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = args.out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=DPI_STILL)
        print(f"wrote {path}")

    if not args.no_gif:
        frames = render_rotation(fig, ax, args.frames)
        path = args.out_dir / f"{stem}_rotate.gif"
        save_gif(frames, [FRAME_MS] * len(frames), path)
        print(f"wrote {path}  ({len(frames)} frames, {len(frames) * FRAME_MS / 1000:.1f} s, "
              f"{path.stat().st_size / 1e6:.1f} MB)")
    plt.close(fig)


if __name__ == "__main__":
    main()
