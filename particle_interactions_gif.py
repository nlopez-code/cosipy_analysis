#!/usr/bin/env python3
"""Pedagogical GIFs of particle interactions, drawn as simple schematics.

Each scene is written as its own GIF, in a light and/or dark theme.

compton
    A gamma ray hits an electron at rest.  The photon leaves at angle phi
    with less energy, the electron recoils to the other side, and the two
    share the incoming energy: E' + K_e = E0.  The scattered photon's drawn
    wavelength is the incoming one times E0/E', so it visibly stretches at
    large angles, and the electron moves at its real speed relative to the
    photons (beta * c), so slow recoils lag.  The scattering repeats for
    several angles and ends on a fan of all the scattered photons.

    Kinematics: E' = E0 / (1 + (E0 / m_e c^2)(1 - cos phi)),
                cot(theta_e) = (1 + E0 / m_e c^2) tan(phi / 2),
    with momentum conservation asserted for every angle drawn.

annihilation
    A positron meets an electron and they annihilate directly:
    e+ + e- -> 2 gamma, each photon m_e c^2 = 511 keV, back-to-back.

para-ps
    The positron captures the electron with spins antiparallel (S = 0),
    the pair orbits as para-positronium, then decays to 2 gamma of 511 keV,
    back-to-back.  (1 in 4 positronium formations; lifetime ~0.125 ns.)

ortho-ps
    The same, with spins parallel (S = 1): ortho-positronium, which decays
    to 3 coplanar gammas sharing 1022 keV, each below 511 keV.  The split
    changes from decay to decay; directions close the momentum triangle and
    momentum conservation is asserted.  (3 in 4 formations; lifetime ~142 ns,
    hinted at by more orbits before the decay.)

The positronium scenes repeat --repeats times with orientations (and o-Ps
energy splits) drawn from --seed, so light and dark GIFs match.

    python particle_interactions_gif.py                           # every scene, light theme
    python particle_interactions_gif.py --scene para-ps ortho-ps  # just these two
    python particle_interactions_gif.py --theme both              # light and dark GIFs
    python particle_interactions_gif.py --scene compton --angles 30 90 180 --energy 1000
    python particle_interactions_gif.py --scene ortho-ps --repeats 5 --seed 3
    python particle_interactions_gif.py --preview                 # also write PNGs of key frames
"""

from functools import partial

import argparse
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Polygon
from PIL import Image

# ===========================================================================
# Configuration (command-line flags override the first few)
# ===========================================================================
E0_KEV = 511.0                 # incoming photon energy
ANGLES_DEG = [20, 60, 100, 150]
OUT_DIR = Path(__file__).resolve().parent / "results" / "particle_interactions"

FIG_SIZE = (9.6, 5.4)          # inches; at DPI 100 -> 960 x 540 px (16:9)
DPI = 100
AX_RECT = [0.0, 0.11, 1.0, 0.71]   # schematic area, figure fractions
Y_HALF = 2.8                   # schematic spans y in [-Y_HALF, Y_HALF] (data units)
X_LEFT = -6.7                  # left edge of the schematic; the right edge follows from the aspect

VERTEX = np.array([0.0, -0.7])  # where the photon meets the electron
IN_LENGTH = 6.0                # incoming photon path
OUT_LENGTH = 2.8               # scattered photon path
PHOTON_SPEED = 0.25            # data units per frame; the electron moves at beta * this
WAVELENGTH_0 = 0.28            # drawn wavelength of the incoming photon
AMPLITUDE = 0.11               # drawn wave amplitude

# Frame durations, ms
T_TITLE = 1500
T_STEP = 40
T_FLASH = 80
T_HOLD = 1800
T_SUMMARY = 3800

ME_KEV = 510.999               # electron rest energy

# Positronium scenes
REPEATS = 3                    # annihilations / decays per positronium GIF
SEED = 7                       # photon orientations and o-Ps energy splits
PS_CENTER = np.array([0.3, 0.0])   # where the pair meets
PS_START = 4.0                 # each particle starts this far from the centre
PS_ORBIT_RADIUS = 0.6
PS_CONTACT = 0.14              # direct annihilation: the dots stop when they touch
PS_PHOTON_LENGTH = 2.0         # short enough that a vertical photon's label still fits
N_APPROACH = 22                # frames for the pair to come together
FRAMES_PER_TURN = 26
ORBIT_TURNS = {"para": 1.0, "ortho": 2.5}   # o-Ps lives ~1100x longer; more turns hints at it
MIN_3G_KEV = 150.0             # lowest o-Ps photon energy drawn, so every wave stays readable

# ===========================================================================
# Themes (dataviz reference palette).  Identity follows the categorical order:
# e- = slot 1 (blue), gamma = slot 2 (orange), e+ = slot 3 (aqua, for the
# positronium scenes).  Every particle also carries a text label.
# ===========================================================================
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", electron="#2a78d6", photon="#eb6834", positron="#1baf7a"),
    "dark": dict(surface="#1a1a19", ink="#f0efec", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", electron="#3987e5", photon="#d95926", positron="#199e70"),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})


# ===========================================================================
# Physics
# ===========================================================================
def compton_energy(e0, phi):
    """Scattered photon energy (same units as e0) at scatter angle phi (rad)."""
    return e0 / (1.0 + e0 / ME_KEV * (1.0 - np.cos(phi)))


def electron_angle(e0, phi):
    """Electron recoil angle below the incoming direction: cot(theta_e) = (1 + E0/mc^2) tan(phi/2)."""
    return np.arctan2(1.0, (1.0 + e0 / ME_KEV) * np.tan(phi / 2.0))


def electron_beta(k):
    gamma = 1.0 + k / ME_KEV
    return np.sqrt(1.0 - 1.0 / gamma ** 2)


def compton_kinematics(e0, phi_deg):
    phi = np.radians(phi_deg)
    e1 = compton_energy(e0, phi)
    k = e0 - e1
    theta_e = electron_angle(e0, phi)
    # Momentum (keV/c): photon in along +x, photon out at +phi, electron out at -theta_e.
    p_e = np.sqrt(k * k + 2.0 * k * ME_KEV)
    miss = (np.array([e0, 0.0]) - e1 * np.array([np.cos(phi), np.sin(phi)])
            - p_e * np.array([np.cos(theta_e), -np.sin(theta_e)]))
    assert np.linalg.norm(miss) < 1e-9 * e0, f"momentum not conserved at phi = {phi_deg} deg: {miss}"
    return dict(phi_deg=phi_deg, phi=phi, e1=e1, k=k, theta_e=theta_e, beta=electron_beta(k))


def ortho_ps_energies(rng):
    """Three photon energies from o-Ps at rest: they sum to 2 m_e c^2, each <= m_e c^2.

    Drawn uniformly over the allowed region (flat three-body phase space), not
    from the Ore-Powell spectrum -- enough to show that the split varies.
    Energies within 3% of m_e c^2 are skipped (two photons nearly collinear),
    as are any below MIN_3G_KEV.
    """
    while True:
        e1, e2 = rng.uniform(MIN_3G_KEV, 0.97 * ME_KEV, size=2)
        e3 = 2.0 * ME_KEV - e1 - e2
        if MIN_3G_KEV <= e3 <= 0.97 * ME_KEV:
            return np.array([e1, e2, e3])


def three_photon_directions(energies, rotation):
    """Directions (rad) of three photons whose momenta (|p| = E) sum to zero."""
    e1, e2, e3 = energies
    cos12 = (e3 ** 2 - e1 ** 2 - e2 ** 2) / (2.0 * e1 * e2)    # |p1 + p2| = |p3| = e3
    a1 = rotation
    a2 = rotation + np.arccos(np.clip(cos12, -1.0, 1.0))
    p12 = e1 * unit(a1) + e2 * unit(a2)
    a3 = np.arctan2(-p12[1], -p12[0])
    miss = p12 + e3 * unit(a3)
    assert np.linalg.norm(miss) < 1e-9 * energies.sum(), f"3-gamma momentum not conserved: {miss}"
    return np.array([a1, a2, a3])


def positronium_draws(args, kind):
    """Per-repeat photon energies and directions, from the seed alone, so both
    themes and the printed table show the same decays."""
    rng = np.random.default_rng(args.seed)
    draws = []
    for _ in range(args.repeats):
        rotation = rng.uniform(0.0, 2.0 * np.pi)
        if kind == "ortho":
            energies = ortho_ps_energies(rng)
            angles = three_photon_directions(energies, rotation)
        else:
            energies = np.array([ME_KEV, ME_KEV])
            angles = np.array([rotation, rotation + np.pi])
        draws.append(dict(energies=energies, angles=angles))
    return draws


# ===========================================================================
# Drawing primitives (one equal-aspect, axis-off Axes in data units)
# ===========================================================================
def unit(angle):
    return np.array([np.cos(angle), np.sin(angle)])


def draw_photon(ax, start, angle, length, wavelength, color, lw=2.2, arrow=True, zorder=4):
    """Wavy line from start along angle, tapered at both ends, arrowhead at the tip."""
    if length <= 1e-6:
        return
    u = unit(angle)
    n = np.array([-u[1], u[0]])
    head = 0.24 if arrow and length > 0.3 else 0.0
    body = length - head
    s = np.linspace(0.0, body, max(int(body / wavelength * 48), 24))
    taper = 0.18
    env = np.clip(s / taper, 0, 1) * np.clip((body - s) / taper, 0, 1)
    off = AMPLITUDE * env * np.sin(2 * np.pi * s / wavelength)
    pts = start + s[:, None] * u + off[:, None] * n
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, solid_capstyle="round",
            solid_joinstyle="round", zorder=zorder)
    if head:
        tip = start + length * u
        base = tip - head * u
        ax.add_patch(Polygon([tip, base + 0.11 * n, base - 0.11 * n], closed=True,
                             fc=color, ec=color, lw=0.8, zorder=zorder))


def draw_particle(ax, pos, color, theme, spin=0, radius=0.14, zorder=6):
    """Filled dot; spin = +1 / -1 adds an up / down arrow through it."""
    ax.add_patch(Circle(pos, radius, fc=color, ec=theme["surface"], lw=2.0, zorder=zorder))
    if spin:
        half = np.array([0.0, 0.34 * spin])
        ax.annotate("", xy=pos + half, xytext=pos - half, zorder=zorder + 1,
                    arrowprops=dict(arrowstyle="-|>", color=theme["ink"], lw=1.6,
                                    mutation_scale=11, shrinkA=0, shrinkB=0))


def draw_electron(ax, pos, theme):
    draw_particle(ax, pos, theme["electron"], theme)


def label_at(ax, anchor, direction, text, color, size=12.5, gap=0.32, zorder=8):
    """Text just beyond anchor along direction, aligned so it grows away from anchor."""
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    x, y = anchor + gap * u
    ha = "left" if u[0] > 0.3 else "right" if u[0] < -0.3 else "center"
    va = "bottom" if u[1] > 0.3 else "top" if u[1] < -0.3 else "center"
    ax.text(x, y, text, color=color, fontsize=size, ha=ha, va=va, zorder=zorder)


def draw_angle_arc(ax, vertex, angle_deg, theme, text):
    """Arc from the forward direction (+x) up to angle_deg, labelled at its middle."""
    radius = 1.1 if angle_deg >= 40 else 1.7
    ax.add_patch(Arc(vertex, 2 * radius, 2 * radius, theta1=0.0, theta2=angle_deg,
                     color=theme["ink"], lw=1.3, zorder=3))
    mid = np.radians(angle_deg / 2.0)
    label_at(ax, vertex + radius * unit(mid), unit(mid), text, theme["ink"], size=13, gap=0.18)


def draw_flash(ax, pos, scale, theme):
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) + np.pi / 8:
        r0, r1 = 0.24, 0.24 + 0.32 * scale
        ax.plot([pos[0] + r0 * np.cos(a), pos[0] + r1 * np.cos(a)],
                [pos[1] + r0 * np.sin(a), pos[1] + r1 * np.sin(a)],
                color=theme["ink2"], lw=1.6, solid_capstyle="round", zorder=7)


# ===========================================================================
# Frame plumbing
# ===========================================================================
class Canvas:
    """One reusable figure; new_frame() clears it and returns a fresh schematic Axes."""

    def __init__(self, theme_name):
        self.theme = THEMES[theme_name]
        self.fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
        ax_w = AX_RECT[2] * FIG_SIZE[0]
        ax_h = AX_RECT[3] * FIG_SIZE[1]
        self.xlim = (X_LEFT, X_LEFT + 2 * Y_HALF * ax_w / ax_h)

    def new_frame(self, title, subtitle):
        t = self.theme
        self.fig.clf()
        self.fig.set_facecolor(t["surface"])
        self.fig.text(0.03, 0.955, title, fontsize=18, weight="bold", color=t["ink"], va="top")
        self.fig.text(0.03, 0.885, subtitle, fontsize=14, color=t["ink2"], va="top")
        ax = self.fig.add_axes(AX_RECT)
        ax.set_xlim(*self.xlim)
        ax.set_ylim(-Y_HALF, Y_HALF)
        ax.set_aspect("equal")
        ax.axis("off")
        return ax

    def caption(self, text, counter=None):
        t = self.theme
        self.fig.text(0.03, 0.055, text, fontsize=12.5, color=t["ink2"], va="center")
        if counter:
            self.fig.text(0.97, 0.055, counter, fontsize=11, color=t["muted"], ha="right",
                          va="center")

    def grab(self):
        self.fig.canvas.draw()
        return Image.fromarray(np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy())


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


# ===========================================================================
# Scene: Compton scattering
# ===========================================================================
COMPTON_TITLE = "Compton scattering"
COMPTON_FORMULA = r"$E' = E_0\ /\ [\,1 + (E_0 / m_e c^2)\,(1 - \cos\varphi)\,]$"


def build_compton(canvas, args):
    """Frames as (image, duration_ms, preview name or None)."""
    t = canvas.theme
    e0 = args.energy
    kins = [compton_kinematics(e0, a) for a in args.angles]
    n = len(kins)
    in_start = VERTEX - np.array([IN_LENGTH, 0.0])
    n_in = int(np.ceil(IN_LENGTH / PHOTON_SPEED))
    n_out = int(np.ceil(OUT_LENGTH / PHOTON_SPEED))
    e0_txt = f"{e0:.0f} keV"
    frames = []

    def incoming(ax, length, dimmed):
        color = t["muted"] if dimmed else t["photon"]
        draw_photon(ax, in_start, 0.0, length, WAVELENGTH_0, color,
                    lw=1.6 if dimmed else 2.2, zorder=2 if dimmed else 4)
        if length > 1.2:
            ax.text(in_start[0] + 0.6, VERTEX[1] + 0.32, rf"$\gamma$   $E_0$ = {e0_txt}",
                    color=t["ink2"] if dimmed else t["ink"], fontsize=12.5, va="bottom", zorder=8)

    def scattered(ax, kin, length):
        wavelength = WAVELENGTH_0 * e0 / kin["e1"]
        draw_photon(ax, VERTEX, kin["phi"], length, wavelength, t["photon"])

    def recoil(ax, kin, length):
        """Electron trail + dot after it has travelled `length`."""
        pos = VERTEX + length * unit(-kin["theta_e"])
        if length > 1e-6:
            ax.plot([VERTEX[0], pos[0]], [VERTEX[1], pos[1]], color=t["electron"], lw=2.0,
                    solid_capstyle="round", zorder=4)
        draw_electron(ax, pos, t)
        return pos

    # Title card: the electron waits.
    ax = canvas.new_frame(COMPTON_TITLE, COMPTON_FORMULA)
    draw_electron(ax, VERTEX, t)
    label_at(ax, VERTEX, (0, -1), r"$e^-$ at rest", t["ink"])
    canvas.caption(rf"A {e0_txt} $\gamma$-ray heads for an electron at rest.")
    frames.append((canvas.grab(), T_TITLE, "title"))

    for i, kin in enumerate(kins):
        counter = f"scattering {i + 1} of {n}"
        tag = f"phi{kin['phi_deg']:g}"
        lead = rf"A {e0_txt} $\gamma$-ray hits an electron at rest."

        # 1. Approach
        for f in range(1, n_in + 1):
            ax = canvas.new_frame(COMPTON_TITLE, COMPTON_FORMULA)
            incoming(ax, min(f * PHOTON_SPEED, IN_LENGTH), dimmed=False)
            draw_electron(ax, VERTEX, t)
            label_at(ax, VERTEX, (0, -1), r"$e^-$", t["ink"])
            canvas.caption(lead, counter)
            frames.append((canvas.grab(), T_STEP, None))

        # 2. Interaction
        for scale in (0.55, 1.0):
            ax = canvas.new_frame(COMPTON_TITLE, COMPTON_FORMULA)
            incoming(ax, IN_LENGTH, dimmed=False)
            draw_electron(ax, VERTEX, t)
            draw_flash(ax, VERTEX, scale, t)
            canvas.caption(lead, counter)
            frames.append((canvas.grab(), T_FLASH, None))

        # 3. Departure: photon at c, electron at beta * c
        for f in range(1, n_out + 1):
            travelled = min(f * PHOTON_SPEED, OUT_LENGTH)
            ax = canvas.new_frame(COMPTON_TITLE, COMPTON_FORMULA)
            incoming(ax, IN_LENGTH, dimmed=True)
            scattered(ax, kin, travelled)
            pos = recoil(ax, kin, kin["beta"] * travelled)
            label_at(ax, pos, unit(-kin["theta_e"]), r"$e^-$", t["ink"])
            canvas.caption(lead, counter)
            name = f"{tag}_departure" if f == n_out // 2 else None
            frames.append((canvas.grab(), T_STEP, name))

        # 4. Hold with the angle and the energy bookkeeping
        e1_txt = f"{kin['e1']:.0f}"
        k_txt = f"{round(e0) - round(kin['e1']):d}"   # so the caption's sum is exact as printed
        ax = canvas.new_frame(COMPTON_TITLE, COMPTON_FORMULA)
        incoming(ax, IN_LENGTH, dimmed=True)
        ax.plot([VERTEX[0], VERTEX[0] + 2.4], [VERTEX[1], VERTEX[1]], color=t["muted"], lw=1.2,
                ls=(0, (4, 3)), zorder=1)
        draw_angle_arc(ax, VERTEX, kin["phi_deg"], t, rf"$\varphi$ = {kin['phi_deg']:g}°")
        scattered(ax, kin, OUT_LENGTH)
        label_at(ax, VERTEX + OUT_LENGTH * unit(kin["phi"]), unit(kin["phi"]),
                 rf"$\gamma$   $E'$ = {e1_txt} keV", t["ink"])
        pos = recoil(ax, kin, kin["beta"] * OUT_LENGTH)
        label_at(ax, pos, unit(-kin["theta_e"]), rf"$e^-$   $K_e$ = {k_txt} keV", t["ink"])
        canvas.caption(rf"$\varphi$ = {kin['phi_deg']:g}°:   the energy is shared,   "
                       rf"$E'$ + $K_e$ = {e1_txt} + {k_txt} = {round(e0):d} keV", counter)
        frames.append((canvas.grab(), T_HOLD, f"{tag}_hold"))

    # Summary: every scattered photon at once.
    ax = canvas.new_frame(COMPTON_TITLE, COMPTON_FORMULA)
    incoming(ax, IN_LENGTH, dimmed=True)
    ax.plot([VERTEX[0], VERTEX[0] + 2.4], [VERTEX[1], VERTEX[1]], color=t["muted"], lw=1.2,
            ls=(0, (4, 3)), zorder=1)
    for kin in kins:
        scattered(ax, kin, OUT_LENGTH)
        label_at(ax, VERTEX + OUT_LENGTH * unit(kin["phi"]), unit(kin["phi"]),
                 f"{kin['phi_deg']:g}°:  {kin['e1']:.0f} keV", t["ink"], size=12)
    canvas.caption(r"Larger $\varphi$  $\rightarrow$  less energy left in the photon  "
                   r"$\rightarrow$  longer wavelength")
    frames.append((canvas.grab(), T_SUMMARY, "summary"))
    return frames


def describe_compton(args):
    print(f"Compton, E0 = {args.energy:g} keV")
    print("   phi    E' (keV)   K_e (keV)   theta_e (deg)   beta")
    for a in args.angles:
        k = compton_kinematics(args.energy, a)
        print(f"  {a:5g}   {k['e1']:8.1f}   {k['k']:9.1f}   {np.degrees(k['theta_e']):13.1f}"
              f"   {k['beta']:.3f}")


# ===========================================================================
# Scenes: direct annihilation, para-Ps, ortho-Ps
# ===========================================================================
PS_TEXT = {
    "direct": dict(
        title="Electron–positron annihilation",
        subtitle=r"$e^+ + e^- \rightarrow \gamma + \gamma$,   each photon carries $m_e c^2$ = 511 keV",
        intro="A positron meets an electron.",
        decay="They annihilate: their rest energy becomes two photons.",
        hold=r"$e^+ + e^- \rightarrow 2\gamma$:   {sum},   back-to-back so the momenta cancel",
        counter="annihilation"),
    "para": dict(
        title="Para-positronium",
        subtitle=r"$e^+e^-$ bound with spins antiparallel ($S = 0$),   "
                 r"$\tau \approx$ 0.125 ns,   decays to $2\gamma$",
        intro="A slow positron meets an electron.",
        bind="They bind into positronium with spins antiparallel: para-Ps (1 in 4 formations).",
        decay=r"After $\approx$ 0.125 ns it decays.",
        ps_label=r"para-Ps  ($S = 0$)",
        hold=r"p-Ps $\rightarrow 2\gamma$:   {sum},   back-to-back",
        counter="decay"),
    "ortho": dict(
        title="Ortho-positronium",
        subtitle=r"$e^+e^-$ bound with spins parallel ($S = 1$),   "
                 r"$\tau \approx$ 142 ns,   decays to $3\gamma$",
        intro="A slow positron meets an electron.",
        bind="They bind into positronium with spins parallel: ortho-Ps (3 in 4 formations).",
        decay=r"It lives $\approx$ 1100$\times$ longer than para-Ps ($\approx$ 142 ns), then decays.",
        ps_label=r"ortho-Ps  ($S = 1$)",
        hold=r"o-Ps $\rightarrow 3\gamma$:   {sum},   each below 511 keV,   all in one plane",
        counter="decay"),
}
PS_SPINS = {"direct": (0, 0), "para": (1, -1), "ortho": (1, 1)}   # (e+, e-)


def display_energies(energies):
    """Whole-keV labels that add up, as printed, to the rounded total."""
    shown = [round(e) for e in energies[:-1]]
    return shown + [round(energies.sum()) - sum(shown)]


def build_positronium(canvas, args, kind):
    """Frames as (image, duration_ms, preview name or None)."""
    t = canvas.theme
    text = PS_TEXT[kind]
    spins = PS_SPINS[kind]
    draws = positronium_draws(args, kind)
    n = len(draws)
    c = PS_CENTER
    bound = kind != "direct"
    stop = PS_ORBIT_RADIUS if bound else PS_CONTACT
    n_orbit = int(round(ORBIT_TURNS.get(kind, 0.0) * FRAMES_PER_TURN))
    n_out = int(np.ceil(PS_PHOTON_LENGTH / PHOTON_SPEED))
    frames = []

    def new_frame():
        return canvas.new_frame(text["title"], text["subtitle"])

    def pair(ax, angle, sep):
        """e+ at angle (rad) from the centre, e- opposite, labels pointing outward."""
        u = unit(angle)
        for pos, color, spin, label, out in ((c + sep * u, t["positron"], spins[0], r"$e^+$", u),
                                             (c - sep * u, t["electron"], spins[1], r"$e^-$", -u)):
            draw_particle(ax, pos, color, t, spin=spin)
            label_at(ax, pos, out, label, t["ink"], gap=0.44 if spin else 0.3)

    def orbit_ring(ax):
        ax.add_patch(Circle(c, PS_ORBIT_RADIUS, fill=False, ec=t["muted"], lw=1.0,
                            ls=(0, (2, 3)), zorder=2))
        ax.text(c[0] - 1.15, c[1] + 1.15, text["ps_label"], color=t["ink"], fontsize=13,
                ha="right", va="bottom", zorder=8)

    def photons(ax, draw, length):
        for e, a in zip(draw["energies"], draw["angles"]):
            draw_photon(ax, c, a, length, WAVELENGTH_0 * ME_KEV / e, t["photon"])

    # Title card: the pair, apart.
    ax = new_frame()
    pair(ax, np.pi, PS_START)
    canvas.caption(text["intro"])
    frames.append((canvas.grab(), T_TITLE, "title"))

    for i, draw in enumerate(draws):
        counter = f"{text['counter']} {i + 1} of {n}"

        # 1. Approach, easing into contact or into the orbit
        for f in range(1, N_APPROACH + 1):
            ease = 1.0 - (1.0 - f / N_APPROACH) ** 2
            ax = new_frame()
            pair(ax, np.pi, PS_START - (PS_START - stop) * ease)
            canvas.caption(text["intro"], counter)
            frames.append((canvas.grab(), T_STEP, None))

        # 2. Positronium: the bound pair orbits, spins kept
        for f in range(1, n_orbit + 1):
            ax = new_frame()
            orbit_ring(ax)
            pair(ax, np.pi + 2.0 * np.pi * f / FRAMES_PER_TURN, PS_ORBIT_RADIUS)
            canvas.caption(text["bind"] if f < 0.6 * n_orbit else text["decay"], counter)
            name = f"rep{i + 1}_orbit" if i == 0 and f == n_orbit // 3 else None
            frames.append((canvas.grab(), T_STEP, name))

        # 3. Annihilation flash
        for scale in (0.55, 1.0):
            ax = new_frame()
            draw_flash(ax, c, scale, t)
            canvas.caption(text["decay"], counter)
            frames.append((canvas.grab(), T_FLASH, None))

        # 4. Photons fly out
        for f in range(1, n_out + 1):
            ax = new_frame()
            photons(ax, draw, min(f * PHOTON_SPEED, PS_PHOTON_LENGTH))
            canvas.caption(text["decay"], counter)
            frames.append((canvas.grab(), T_STEP, None))

        # 5. Hold with the energy bookkeeping
        shown = display_energies(draw["energies"])
        ax = new_frame()
        photons(ax, draw, PS_PHOTON_LENGTH)
        for e_txt, a in zip(shown, draw["angles"]):
            label_at(ax, c + PS_PHOTON_LENGTH * unit(a), unit(a), rf"$\gamma$   {e_txt} keV",
                     t["ink"])
        total = " + ".join(str(e) for e in shown) + f" = {sum(shown)} keV"
        canvas.caption(text["hold"].replace("{sum}", total), counter)
        frames.append((canvas.grab(), T_HOLD, f"rep{i + 1}_hold"))
    return frames


def describe_positronium(args, kind):
    print(f"{PS_TEXT[kind]['title']}  (seed {args.seed})")
    for i, d in enumerate(positronium_draws(args, kind)):
        es = ", ".join(f"{e:6.1f}" for e in d["energies"])
        dirs = ", ".join(f"{np.degrees(a) % 360:5.1f}" for a in d["angles"])
        print(f"  {i + 1}:  E = [{es}] keV  (sum {d['energies'].sum():.1f}),  "
              f"directions = [{dirs}] deg")


SCENES = {
    "compton": (build_compton, describe_compton),
    "annihilation": (partial(build_positronium, kind="direct"),
                     partial(describe_positronium, kind="direct")),
    "para-ps": (partial(build_positronium, kind="para"), partial(describe_positronium, kind="para")),
    "ortho-ps": (partial(build_positronium, kind="ortho"),
                 partial(describe_positronium, kind="ortho")),
}


# ===========================================================================
# Main
# ===========================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", nargs="+", choices=list(SCENES), default=list(SCENES),
                   help="scene(s) to render, each written as its own GIF (default: all)")
    p.add_argument("--theme", choices=["light", "dark", "both"], default="light")
    p.add_argument("--angles", nargs="+", type=float, default=ANGLES_DEG,
                   help="compton: scattering angles to show, degrees (0-180)")
    p.add_argument("--energy", type=float, default=E0_KEV,
                   help="compton: incoming photon energy, keV")
    p.add_argument("--repeats", type=int, default=REPEATS,
                   help="positronium scenes: annihilations / decays per GIF")
    p.add_argument("--seed", type=int, default=SEED,
                   help="positronium scenes: photon orientations and o-Ps energy splits")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--preview", action="store_true", help="also save key frames as PNG")
    args = p.parse_args()
    if any(not 0 <= a <= 180 for a in args.angles):
        p.error("--angles must lie in [0, 180] degrees")
    if args.energy <= 0:
        p.error("--energy must be positive")
    if args.repeats < 1:
        p.error("--repeats must be at least 1")

    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    for scene in dict.fromkeys(args.scene):      # de-duplicate, keep the order given
        build, describe = SCENES[scene]
        describe(args)
        for theme in themes:
            canvas = Canvas(theme)
            images, durations, names = zip(*build(canvas, args))
            plt.close(canvas.fig)
            path = args.out_dir / f"{scene}_{theme}.gif"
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
