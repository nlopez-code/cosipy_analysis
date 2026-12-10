#!/usr/bin/env python3
"""Animated GIF: Compton event circles accumulating on the sky, then MLEM.

A toy model -- no cosipy, no response file, no real events.  It shows what
an imaging deconvolution is doing, in two acts:

Act 1 -- event circles.
    Each Compton event is measured as a scatter angle phi and a scattered
    direction psichi.  With cosipy's convention (``RelativeCDSCoordinates``:
    psichi = source*cos(phi) + sin(phi)*(azimuthal unit vector)) the source
    sits at angular distance phi from psichi, so the event says only "the
    photon came from somewhere on the circle of radius phi centred on
    psichi".  The circles are drawn one at a time; the right panel adds each
    event's ring (a Gaussian in angular distance, width = ARM) to a summed
    back-projection.

Act 2 -- maximum likelihood.
    List-mode MLEM / Richardson-Lucy on those same rings, starting from a
    flat sky.  Iteration 1 from a flat sky *is* the back-projection that
    ends act 1; later iterations move flux to where all circles agree, and
    the log-likelihood climbs.  The true source is revealed at the end.

The toy instrument has uniform exposure and an isotropic response, so each
event's likelihood as a function of sky pixel j is the ring

    R_ij  proportional to  exp(-(d(psichi_i, j) - phi_i)^2 / (2 sigma_ARM^2)),

normalised so that sum_j R_ij * pixel_area = 1, and the update is

    lambda_j  <-  lambda_j * sum_i R_ij / (sum_m R_im lambda_m).

    python compton_circles_gif.py                    # 10 events, both acts in one GIF
    python compton_circles_gif.py --act 1            # act 1 only  -> compton_circles_act1.gif
    python compton_circles_gif.py --act 2            # act 2 only  -> compton_circles_act2.gif
    python compton_circles_gif.py --act 1 2          # two separate GIFs from the same events
    python compton_circles_gif.py --n-events 25 --n-background 5 --seed 3
    python compton_circles_gif.py --preview          # also write PNGs of key frames

The same --seed gives the same events in every GIF, so act 1 and act 2
made in separate runs still show the same circles.
"""

import argparse
from pathlib import Path

import numpy as np
import healpy as hp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from PIL import Image

# ===========================================================================
# Configuration (command-line flags override the first few)
# ===========================================================================
N_EVENTS = 10                 # source events
N_BACKGROUND = 0              # extra events with random psichi/phi (not from the source)
SEED = 7
SOURCE_LB = (40.0, 15.0)      # true source, Galactic (l, b) in degrees
PHI_RANGE = (15.0, 70.0)      # true Compton scatter angles drawn uniformly in this range, deg
ARM_SIGMA = 2.5               # angular resolution: Gaussian blur on the measured phi, deg
NSIDE = 128                   # HEALPix resolution of the sky model (0.46 deg pixels)
MLEM_FRAMES = [1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 32, 40, 50, 65, 80, 100]
OUT = Path(__file__).resolve().parent / "results" / "compton_circles" / "compton_circles.gif"

FIG_SIZE = (12.0, 6.6)        # inches; at DPI 100 -> 1200 x 660 px
DPI = 100
MAP_RASTER_WIDTH = 900        # pixels across the Mollweide image before matplotlib scales it

# Frame durations, ms
T_TITLE = 1800
T_PSICHI = 450
T_SWEEP = 90
T_EVENT_HOLD = 650
T_ACT_BREAK = 2200
T_ITER = 260
T_FINAL = 4000

# ===========================================================================
# Palette (light surface; dataviz reference palette)
# ===========================================================================
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEWEST = "#eb6834"            # categorical slot 2 (orange): the circle being added
SERIES_1 = "#2a78d6"          # categorical slot 1 (blue): the log L curve
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seq_blue", [SURFACE] + BLUE_RAMP)
CMAP.set_bad((0, 0, 0, 0))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK_2,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})

SQRT2 = np.sqrt(2.0)


# ===========================================================================
# Sphere geometry
# ===========================================================================
def lb_to_vec(l, b):
    """Galactic (l, b) in degrees -> unit vectors, shape (..., 3)."""
    l, b = np.radians(l), np.radians(b)
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], axis=-1)


def vec_to_lb(v):
    v = np.asarray(v)
    l = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    b = np.degrees(np.arcsin(np.clip(v[..., 2], -1.0, 1.0)))
    return l, b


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


def radial_arc(center, radius_deg, azimuth, n=60):
    """Great-circle arc from center out to the ring at one azimuth."""
    e1, e2 = tangent_basis(center)
    s = np.radians(np.linspace(0.0, radius_deg, n))[:, None]
    u = np.cos(azimuth) * e1 + np.sin(azimuth) * e2
    return center * np.cos(s) + u * np.sin(s)


# ===========================================================================
# Mollweide projection, astronomy orientation (l increases to the left, l=0 centred)
# ===========================================================================
def mollweide_xy(l, b):
    lam = -np.radians((np.asarray(l, float) + 180.0) % 360.0 - 180.0)
    phi = np.radians(np.asarray(b, float))
    target = np.pi * np.sin(phi)
    t = 2.0 * phi                              # t = 2*theta; solve t + sin t = pi sin(phi)
    for _ in range(40):
        denom = 1.0 + np.cos(t)
        step = np.where(denom > 1e-12, (t + np.sin(t) - target) / np.maximum(denom, 1e-12), 0.0)
        t = np.clip(t - step, -np.pi, np.pi)
    theta = t / 2.0
    return 2.0 * SQRT2 / np.pi * lam * np.cos(theta), SQRT2 * np.sin(theta)


def break_at_wrap(x, y, jump=1.0):
    """Insert NaNs where a curve jumps across the l = 180 deg seam."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cut = np.where(np.abs(np.diff(x)) > jump)[0] + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def projected(vecs):
    l, b = vec_to_lb(vecs)
    return break_at_wrap(*mollweide_xy(l, b))


def raster_lookup(nside, width):
    """HEALPix pixel index for every pixel of a Mollweide image (-1 outside)."""
    height = width // 2
    x = np.linspace(-2 * SQRT2, 2 * SQRT2, width)
    y = np.linspace(-SQRT2, SQRT2, height)
    X, Y = np.meshgrid(x, y)
    theta = np.arcsin(np.clip(Y / SQRT2, -1.0, 1.0))
    b = np.degrees(np.arcsin(np.clip((2 * theta + np.sin(2 * theta)) / np.pi, -1.0, 1.0)))
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.pi * X / (2 * SQRT2 * np.cos(theta))
    inside = np.abs(lam) <= np.pi
    pix = np.full(X.shape, -1, dtype=np.int64)
    pix[inside] = hp.ang2pix(nside, -np.degrees(lam[inside]), b[inside], lonlat=True)
    return pix


# ===========================================================================
# Toy events and the likelihood
# ===========================================================================
def simulate_events(rng, n_src, n_bkg):
    src = lb_to_vec(*SOURCE_LB)
    events = []
    for _ in range(n_src):
        phi_true = rng.uniform(*PHI_RANGE)
        psichi = ring_points(src, phi_true, rng.uniform(0, 2 * np.pi))[0]
        events.append(dict(psichi=psichi, phi=phi_true + rng.normal(0.0, ARM_SIGMA), bkg=False))
    for _ in range(n_bkg):
        z, a = rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)
        psichi = np.array([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z])
        events.append(dict(psichi=psichi, phi=rng.uniform(*PHI_RANGE), bkg=True))
    order = rng.permutation(len(events))       # interleave background with source events
    events = [events[i] for i in order]
    for ev in events:
        ev["az0"] = rng.uniform(0, 2 * np.pi)  # where the drawing of the circle starts
    return events


def ring_likelihood(events, nside):
    """R[i, j]: probability density (per sr) that event i came from pixel j."""
    pix_vec = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T
    psichi = np.array([ev["psichi"] for ev in events])
    phi = np.array([ev["phi"] for ev in events])
    d = np.degrees(np.arccos(np.clip(psichi @ pix_vec.T, -1.0, 1.0)))
    R = np.exp(-0.5 * ((d - phi[:, None]) / ARM_SIGMA) ** 2)
    R /= R.sum(axis=1, keepdims=True) * hp.nside2pixarea(nside)
    return R


def run_mlem(R, n_iter):
    """List-mode MLEM from a flat sky. Returns {iteration: image} and log L per iteration."""
    n_ev, npix = R.shape
    lam = np.full(npix, n_ev / npix)            # expected counts per pixel
    log_l = [np.sum(np.log(R @ lam)) - lam.sum()]
    images = {}
    for k in range(1, n_iter + 1):
        lam = lam * (R.T @ (1.0 / (R @ lam)))
        log_l.append(np.sum(np.log(R @ lam)) - lam.sum())
        images[k] = lam.copy()
    return images, np.array(log_l)


# ===========================================================================
# Drawing
# ===========================================================================
class Scene:
    def __init__(self, events, R, mlem_images, log_l, nside):
        self.events = events
        self.R = R
        self.mlem = mlem_images
        self.log_l = log_l - log_l[0]           # relative to the flat sky
        self.pix = raster_lookup(nside, MAP_RASTER_WIDTH)
        self.src = lb_to_vec(*SOURCE_LB)
        self.fig = plt.figure(figsize=FIG_SIZE, dpi=DPI, facecolor=SURFACE)
        self._graticule = self._make_graticule()

    # -- static pieces ------------------------------------------------------
    @staticmethod
    def _make_graticule():
        lines = []
        b = np.linspace(-90, 90, 181)
        for l in range(-150, 180, 30):
            lines.append(mollweide_xy(np.full_like(b, l % 360), b))
        l = np.linspace(-179.999, 179.999, 361)
        for bb in (-60, -30, 0, 30, 60):
            lines.append(mollweide_xy(l % 360, np.full_like(l, bb)))
        return lines

    def _map_axes(self, rect, title):
        ax = self.fig.add_axes(rect)
        ax.set_xlim(-2 * SQRT2 - 0.02, 2 * SQRT2 + 0.02)
        ax.set_ylim(-SQRT2 - 0.02, SQRT2 + 0.02)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, loc="left", fontsize=12, color=INK, pad=6)
        return ax

    def _draw_frame(self, ax, image=None):
        if image is not None:
            ax.imshow(image, extent=[-2 * SQRT2, 2 * SQRT2, -SQRT2, SQRT2], origin="lower",
                      cmap=CMAP, vmin=0.0, vmax=1.0, interpolation="antialiased", zorder=0)
        for gx, gy in self._graticule:
            ax.plot(gx, gy, color=GRID, lw=0.6, zorder=1)
        t = np.linspace(0, 2 * np.pi, 400)
        ax.plot(2 * SQRT2 * np.cos(t), SQRT2 * np.sin(t), color=AXIS, lw=1.0, zorder=5)
        for l in (120, 60, 0, 300, 240):
            x, y = mollweide_xy(l, 0)
            ax.text(x, y - 0.07, f"{l}°", fontsize=7.5, color=MUTED, ha="center", va="top", zorder=6)
        for bb in (-60, -30, 30, 60):
            x, y = mollweide_xy(180.0001, bb)
            ax.text(x - 0.05, y, f"{bb:+d}°".replace("-", "−"), fontsize=7.5, color=MUTED,
                    ha="right", va="center", zorder=6)

    def _sky_image(self, values):
        img = np.full(self.pix.shape, np.nan)
        inside = self.pix >= 0
        vmax = values.max()
        img[inside] = values[self.pix[inside]] / (vmax if vmax > 0 else 1.0)
        return img

    def _draw_circle(self, ax, ev, frac=1.0, style="old"):
        az = ev["az0"] + np.linspace(0.0, 2 * np.pi * frac, max(int(720 * frac), 2))
        x, y = projected(ring_points(ev["psichi"], ev["phi"], az))
        cx, cy = mollweide_xy(*vec_to_lb(ev["psichi"]))
        if style == "new":
            ax.plot(x, y, color=SURFACE, lw=4.4, zorder=7, solid_capstyle="round")
            ax.plot(x, y, color=NEWEST, lw=2.4, zorder=8, solid_capstyle="round")
            ax.plot(cx, cy, marker="x", ms=8, mew=2.2, color=NEWEST, zorder=9)
        elif style == "old":
            ax.plot(x, y, color=INK_2, lw=1.1, alpha=0.55, zorder=4)
            ax.plot(cx, cy, marker="x", ms=5, mew=1.2, color=INK_2, alpha=0.55, zorder=4)
        elif style == "faint":                  # overlay on the heat map
            ax.plot(x, y, color=INK, lw=0.6, alpha=0.25, zorder=4)

    def _draw_radius(self, ax, ev):
        arc = radial_arc(ev["psichi"], ev["phi"], ev["az0"])
        x, y = projected(arc)
        ax.plot(x, y, color=NEWEST, lw=1.4, ls=(0, (3, 2)), zorder=8)
        mx, my = mollweide_xy(*vec_to_lb(arc[len(arc) // 2]))
        ax.annotate("φ", (mx, my), xytext=(6, 6), textcoords="offset points", fontsize=13,
                    color=INK, fontstyle="italic", zorder=10)
        cx, cy = mollweide_xy(*vec_to_lb(ev["psichi"]))
        ax.annotate("ψχ", (cx, cy), xytext=(-8, -12), textcoords="offset points", fontsize=11,
                    color=INK, fontstyle="italic", ha="right", zorder=10)

    def _draw_source(self, ax):
        x, y = mollweide_xy(*SOURCE_LB)
        ax.plot(x, y, marker="*", ms=17, mfc="none", mec=SURFACE, mew=3.2, zorder=11)
        ax.plot(x, y, marker="*", ms=17, mfc="none", mec=INK, mew=1.4, zorder=12)
        ax.annotate("true source", (x, y), xytext=(10, 8), textcoords="offset points",
                    fontsize=10, color=INK, zorder=12,
                    bbox=dict(boxstyle="round,pad=0.2", fc=SURFACE, ec="none", alpha=0.85))

    def _headline(self, subtitle):
        self.fig.text(0.02, 0.955, "Compton imaging: from event circles to a sky image",
                      fontsize=16, color=INK, weight="bold", va="top")
        self.fig.text(0.02, 0.905, subtitle, fontsize=11, color=INK_2, va="top")

    def _legend(self, show_source):
        handles = [
            Line2D([], [], color=NEWEST, lw=2.4, label="newest event circle"),
            Line2D([], [], color=INK_2, lw=1.1, alpha=0.55, label="earlier event circles"),
            Line2D([], [], color=INK_2, marker="x", ls="none", ms=6, mew=1.4, label="ψχ (circle center)"),
        ]
        if show_source:
            handles.append(Line2D([], [], color=INK, marker="*", ls="none", ms=11, mfc="none",
                                  mew=1.2, label="true source"))
        self.fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.025), ncol=2,
                        frameon=False, fontsize=9.5, labelcolor=INK_2, handlelength=2.0,
                        columnspacing=1.6)

    def _caption(self, x, text):
        self.fig.text(x, 0.215, text, fontsize=10.5, color=INK_2, va="top")

    def _log_l_strip(self, upto):
        ax = self.fig.add_axes([0.585, 0.045, 0.385, 0.105], facecolor=SURFACE)
        iters = np.arange(1, len(self.log_l))
        ax.set_xscale("log")
        ax.set_xlim(0.9, iters[-1] * 1.1)
        lo, hi = self.log_l[1:].min(), self.log_l[1:].max()
        pad = 0.08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.plot(iters, self.log_l[1:], color=GRID, lw=2.0, zorder=1)        # where it is heading
        ax.plot(iters[:upto], self.log_l[1:upto + 1], color=SERIES_1, lw=2.0, zorder=2)
        ax.plot(upto, self.log_l[upto], marker="o", ms=8, color=SERIES_1, mec=SURFACE, mew=2, zorder=3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=8, length=2)
        ax.set_xlabel("iteration", fontsize=8.5, labelpad=1)
        ax.set_ylabel("Δ log L", fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    # -- frames -------------------------------------------------------------
    LEFT = [0.015, 0.235, 0.475, 0.62]
    RIGHT = [0.51, 0.235, 0.475, 0.62]

    def frame_act1(self, n_done, new=None, frac=1.0, show_radius=False, title_card=False):
        """n_done circles finished (all 'old' except possibly the last), plus an optional
        circle being drawn now (index `new`, fraction `frac`)."""
        self.fig.clf()
        self.fig.set_facecolor(SURFACE)
        self._headline("Each event measures a scatter angle φ and a direction ψχ: the photon came "
                       "from somewhere on a circle of radius φ around ψχ.")

        axl = self._map_axes(self.LEFT, "Event circles on the sky (Galactic)")
        axr = self._map_axes(self.RIGHT, "Sum of event rings (back-projection)")
        n_ring = n_done if new is None or frac < 1.0 else n_done + 1
        if n_ring > 0:
            axr_img = self._sky_image(self.R[:n_ring].sum(axis=0))
        else:
            axr_img = self._sky_image(np.zeros(self.R.shape[1]))
        self._draw_frame(axl)
        self._draw_frame(axr, axr_img)

        for ev in self.events[:n_done]:
            self._draw_circle(axl, ev, style="old")
        if new is not None:
            ev = self.events[new]
            if frac > 0:
                self._draw_circle(axl, ev, frac=frac, style="new")
            else:
                cx, cy = mollweide_xy(*vec_to_lb(ev["psichi"]))
                axl.plot(cx, cy, marker="x", ms=8, mew=2.2, color=NEWEST, zorder=9)
            if show_radius:
                self._draw_radius(axl, ev)
            l, b = vec_to_lb(ev["psichi"])
            tag = "  (background)" if ev["bkg"] else ""
            self._caption(0.02, f"Event {new + 1} of {len(self.events)}:   φ = {ev['phi']:.1f}°,   "
                                f"ψχ = (l, b) = ({l:.1f}°, {b:.1f}°)".replace("-", "−") + tag)
        elif title_card:
            self._caption(0.02, f"{len(self.events)} simulated events, ARM σ = {ARM_SIGMA:g}°")
        self._caption(0.515, "Darker = more circles overlap (linear, scaled to the brightest pixel)")
        self._legend(show_source=False)
        return self._grab()

    def frame_act2(self, k, reveal=False):
        self.fig.clf()
        self.fig.set_facecolor(SURFACE)
        self._headline("Deconvolution asks which sky makes every circle most likely at once: "
                       "MLEM moves flux to where the circles agree.")
        axl = self._map_axes(self.LEFT, "Event circles on the sky (Galactic)")
        axr = self._map_axes(self.RIGHT, f"Maximum-likelihood image, MLEM iteration {k}")
        self._draw_frame(axl)
        self._draw_frame(axr, self._sky_image(self.mlem[k]))
        for ev in self.events:
            self._draw_circle(axl, ev, style="old")
            self._draw_circle(axr, ev, style="faint")
        if reveal:
            self._draw_source(axl)
            self._draw_source(axr)
        peak_l, peak_b = hp.pix2ang(hp.npix2nside(self.R.shape[1]), int(np.argmax(self.mlem[k])),
                                    lonlat=True)
        offset = np.degrees(np.arccos(np.clip(lb_to_vec(peak_l, peak_b) @ self.src, -1, 1)))
        self._caption(0.02, f"All {len(self.events)} circles.  Iteration 1 from a flat sky "
                            "is exactly the back-projection.")
        cap = f"Brightest pixel (l, b) = ({peak_l:.1f}°, {peak_b:.1f}°)".replace("-", "−")
        if reveal:
            cap += f",  {offset:.1f}° from the true source"
        self.fig.text(0.515, 0.215, cap, fontsize=10.5, color=INK_2, va="top")
        self._log_l_strip(k)
        self._legend(show_source=reveal)
        return self._grab()

    def _grab(self):
        self.fig.canvas.draw()
        return Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())


# ===========================================================================
# Main
# ===========================================================================
def build_act1(scene, last):
    """Act 1 frames as (image, duration_ms, preview name or None).

    ``last``: this GIF ends on act 1, so its closing frame gets the long final hold.
    """
    n = len(scene.events)
    out = [(scene.frame_act1(0, title_card=True), T_TITLE, "title")]
    for i in range(n):
        out.append((scene.frame_act1(i, new=i, frac=0.0), T_PSICHI, None))
        for frac in (0.25, 0.5, 0.75):
            out.append((scene.frame_act1(i, new=i, frac=frac, show_radius=True), T_SWEEP,
                        "event1_sweep" if i == 0 and frac == 0.5 else None))
        out.append((scene.frame_act1(i, new=i, frac=1.0, show_radius=True), T_EVENT_HOLD,
                    "event1_done" if i == 0 else None))
    out.append((scene.frame_act1(n), T_FINAL if last else T_ACT_BREAK, "all_circles"))
    return out


def build_act2(scene):
    """Act 2 frames as (image, duration_ms, preview name or None)."""
    first = MLEM_FRAMES[0]
    out = [(scene.frame_act2(k), T_ACT_BREAK if k == first else T_ITER,
            f"mlem_iter{k}" if k == first else None) for k in MLEM_FRAMES]
    out.append((scene.frame_act2(MLEM_FRAMES[-1], reveal=True), T_FINAL, "final"))
    return out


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-events", type=int, default=N_EVENTS)
    p.add_argument("--n-background", type=int, default=N_BACKGROUND)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--act", nargs="+", choices=["1", "2", "both"], default=["both"],
                   help="which act(s) to render; each value is written as its own GIF, so "
                        "'--act 1 2' gives two separate GIFs and 'both' gives the stitched one "
                        "(default: both)")
    p.add_argument("--out", type=Path, default=OUT,
                   help="path of the stitched GIF; single-act GIFs get _act1/_act2 added to the stem")
    p.add_argument("--preview", action="store_true", help="also save key frames as PNG")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    events = simulate_events(rng, args.n_events, args.n_background)
    R = ring_likelihood(events, NSIDE)
    mlem_images, log_l = run_mlem(R, max(MLEM_FRAMES))
    print(f"{len(events)} events; log L gain over flat sky: iteration 1 = {log_l[1] - log_l[0]:.2f}, "
          f"iteration {max(MLEM_FRAMES)} = {log_l[-1] - log_l[0]:.2f}")

    scene = Scene(events, R, mlem_images, log_l, NSIDE)
    for act in dict.fromkeys(args.act):         # de-duplicate, keep the order given
        if act == "1":
            frames = build_act1(scene, last=True)
        elif act == "2":
            frames = build_act2(scene)
        else:
            frames = build_act1(scene, last=False) + build_act2(scene)
        path = args.out if act == "both" else \
            args.out.with_name(f"{args.out.stem}_act{act}{args.out.suffix}")
        images, durations, names = zip(*frames)
        save_gif(list(images), list(durations), path)
        print(f"wrote {path}  ({len(images)} frames, {sum(durations) / 1000:.1f} s, "
              f"{path.stat().st_size / 1e6:.1f} MB)")

        if args.preview:
            for img, name in zip(images, names):
                if name is not None:
                    img.save(path.with_name(f"{path.stem}_{name}.png"))
            print(f"  previews: {path.stem}_*.png")


if __name__ == "__main__":
    main()
