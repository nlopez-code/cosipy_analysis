"""Effective area at 511 keV: the continuum relative response vs the DC4 511 keV line response.

Compares like with like: the area for 511 keV photons whose measured energy falls in
509-513 keV, in the same spacecraft-frame directions (the line response's NSIDE 16
pixels).  The continuum side goes through IRFRelativeHistUnpolarized with an
EnergySelector, the same call the unbinned interface makes for its exposure.

The continuum response was built from a MEGAlib simulation that kept only events
whose first two hits are at least 1 cm apart (see develop's
docs/tutorials/spectral_fits/continuum_fit/grb/example_grb_fit_relative_hist_response.ipynb).
It has no distance axis, so that cut cannot be passed to the IRF: it is already
inside it.  The line response shows no sign of it.  So the script also measures, on
the tutorial's events, the share f_dist of 509-513 keV events that pass
DistanceSelector(1 cm), and compares the line response with the continuum response
divided by f_dist.

Run with the CosiPy env:  ~/miniforge3/envs/CosiPy/bin/python Aeff_Compare.py
Peak memory is about 6.5 GB.  The IRF version is whatever cosipy the env imports
(the NicoFork working tree, i.e. PR 31's relative_irf_hist.py); develop's version
gives ~4.7% more continuum area at 511 keV.
"""

import os

import h5py
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import astropy.units as u
from histpy import Axes, Axis, Histogram

from cosipy.data_io.EmCDSUnbinnedData import TimeTagEmCDSDistanceEventDataInSCFrameFromDC3Fits
from cosipy.event_selection import DistanceSelector, EnergySelector
from cosipy.response import FullDetectorResponse
from cosipy.response.photon_types import PhotonListWithDirectionAndEnergyInSCFrame
from cosipy.response.relative_irf_hist import IRFRelativeHistUnpolarized
from cosipy.util import fetch_wasabi_file

# --- Inputs -------------------------------------------------------------------
TUTORIAL_DIR = os.path.expanduser("~/software/NicoFork/docs/tutorials/image_deconvolution")

# The tutorial's (develop) copy, which has the AEFF table.  The older copy in
# ~/software/testData/response/ has no AEFF group but the same area at 511 keV.
CONT_PATH = os.path.join(TUTORIAL_DIR, "ResponseContinuum.area.relative.nonsparse.h5")

LINE_KEY = ("COSI-SMEX/DC4/Data/Responses/Response511.o4.e509_513.s20881894470591.m2555."
            "filtered.nonsparse.binnedimaging.imagingresponse.h5")
LINE_MD5 = "d15cbd03b2cd3d50f3411cd6b8ee362e"
LINE_PATH = os.path.join(os.path.expanduser("~/software/testData/response"),
                         os.path.basename(LINE_KEY))

# The 15 source simulations the unbinned tutorial images.
EVENT_SUFFIX = "_3months_unbinned_data_filtered_with_SAAcut.fits.gz"
SOURCES = [
    "Broad_Bulge_511", "Narrow_Bulge_511", "Positrons_Central_Source",
    "positrons_thin_disk_line", "Positrons_from_26Al_line", "Positrons_from_44Ti_line",
    "LMC_511", "M31_511", "Virgo_511", "Vela_SNR_511", "nova_co_511keV",
    "Globular_Cluster_NGC_6121", "Globular_Cluster_NGC_6397",
    "Globular_Cluster_Omega_Cen", "Globular_Cluster_Tuc_47",
]
EVENT_PATHS = [os.path.join(TUTORIAL_DIR, name + EVENT_SUFFIX) for name in SOURCES]

# --- Selection ----------------------------------------------------------------
E_LINE_KEV = 511.0
ENERGY_SEL = EnergySelector([509, 513] * u.keV)    # goes to the IRF and the events
MIN_DISTANCE = 1 * u.cm
DIST_SEL = DistanceSelector(min_distance=MIN_DISTANCE)   # events only: already in the IRF

# --- Output -------------------------------------------------------------------
MIN_AREA_FOR_RATIO = 0.5   # cm2; the ratio map is masked below this (the back of the instrument)
OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                       "aeff_compare_511.png")


def load_irf_around(path, energy_keV):
    """The continuum IRF, holding only the four true-energy bins around energy_keV.

    The full IRF/contents takes ~9.6 GB in memory.  Interpolating at energy_keV only
    needs the bins whose centres bracket it, so this keeps the peak near 6.5 GB and
    gives the same area as the full file.
    """

    with h5py.File(path, "r") as f:
        axes = Axes.open(f["IRF/axes"])
        edges_keV = axes["Ei"].edges.to_value(u.keV)
        k = np.searchsorted(edges_keV, energy_keV, side="right") - 1
        k0, k1 = max(k - 2, 0), min(k + 2, axes["Ei"].nbins)
        contents = np.asarray(f["IRF/contents"][:, k0:k1])

    ei = axes["Ei"]
    ei_slice = Axis(ei.edges[k0:k1 + 1], label="Ei", scale=ei.axis_scale)

    return Histogram(Axes([ei_slice if a.label == "Ei" else a for a in axes]),
                     contents=contents, unit=u.cm ** 2, copy_contents=False)


# --- Events: how many pass the distance cut the continuum response was built with
print(f"Reading {len(EVENT_PATHS)} event files ...")
events = TimeTagEmCDSDistanceEventDataInSCFrameFromDC3Fits(EVENT_PATHS, selection=ENERGY_SEL)
distance_cm = np.asarray(events.distance_cm, dtype=float)
passes = np.asarray(DIST_SEL.select(events, early_stop=False), dtype=bool)
f_dist = passes.mean()
print(f"{events.nevents:,} events in 509-513 keV, {passes.sum():,} ({100 * f_dist:.1f}%) "
      f"with the first two hits >= {MIN_DISTANCE} apart")

# --- Line response: selected area (509-513 keV), one value per NuLambda pixel
if not os.path.exists(LINE_PATH):
    os.makedirs(os.path.dirname(LINE_PATH), exist_ok=True)
    fetch_wasabi_file(LINE_KEY, output=LINE_PATH, checksum=LINE_MD5)

line = FullDetectorResponse.open(LINE_PATH)
nulambda = line.axes["NuLambda"]
npix = nulambda.nbins
line_area = np.array([line[p].get_effective_area().contents[0].to_value(u.cm ** 2)
                      for p in range(npix)])

# Its pixel centres are the directions both responses are compared at.
centres = nulambda.pix2skycoord(np.arange(npix))
lon_rad = np.asarray(centres.lon.rad)
lat_rad = np.asarray(centres.lat.rad)
theta_deg = 90.0 - np.degrees(lat_rad)     # off-axis angle

# --- Continuum response: the same quantity, through the class the interface uses.
# Only the energy cut is passed; the distance cut is already part of this response.
print("Building the continuum IRF around 511 keV ...")
irf = IRFRelativeHistUnpolarized(load_irf_around(CONT_PATH, E_LINE_KEV),
                                 aeff=Histogram.open(CONT_PATH, "AEFF"),
                                 copy=False, selections=ENERGY_SEL)
photons = PhotonListWithDirectionAndEnergyInSCFrame(lon_rad, lat_rad, np.full(npix, E_LINE_KEV))
cont_area = np.asarray(irf.effective_area_cm2(photons), dtype=float)
del irf

# The continuum area scaled back up to every distance, with the events' pass fraction.
cont_all_distances = cont_area / f_dist

# --- Table ----------------------------------------------------------------------
print(f"\nEffective area (cm2) at {E_LINE_KEV:g} keV, 509-513 keV, by off-axis angle")
print(f"{'off-axis':>11} {'continuum':>10} {'cont/f_dist':>11} {'line':>7} "
      f"{'line/cont':>9} {'line/(cont/f_dist)':>18}")
for lo in range(0, 180, 15):
    m = (theta_deg >= lo) & (theta_deg < lo + 15)
    print(f"{lo:3d}-{lo + 15:3d} deg {cont_area[m].mean():10.2f} {cont_all_distances[m].mean():11.2f} "
          f"{line_area[m].mean():7.2f} {line_area[m].sum() / cont_area[m].sum():9.3f} "
          f"{line_area[m].sum() / cont_all_distances[m].sum():18.3f}")
for label, m in [("within 60 deg", theta_deg < 60), ("whole sky", np.ones(npix, dtype=bool))]:
    print(f"{label:>13}: line/continuum {line_area[m].sum() / cont_area[m].sum():.3f}, "
          f"line/(continuum/f_dist) {line_area[m].sum() / cont_all_distances[m].sum():.3f}")

# --- Figure ---------------------------------------------------------------------
vmax = max(cont_area.max(), line_area.max())
ratio = np.full(npix, hp.UNSEEN)
ok = cont_area > MIN_AREA_FOR_RATIO
ratio[ok] = line_area[ok] / cont_all_distances[ok]

fig = plt.figure(figsize=(13, 9))
hp.mollview(cont_area, fig=fig.number, sub=(2, 2, 1), min=0, max=vmax, unit="cm$^2$",
            title=f"Continuum response, 509-513 keV\n(first two hits >= {MIN_DISTANCE} apart)")
hp.mollview(line_area, fig=fig.number, sub=(2, 2, 2), min=0, max=vmax, unit="cm$^2$",
            title="DC4 line response, 509-513 keV")
hp.mollview(ratio, fig=fig.number, sub=(2, 2, 3), min=0.8, max=1.5, unit="ratio",
            title=f"Line / (continuum / f_dist), f_dist = {f_dist:.3f}")

ax = fig.add_subplot(2, 2, 4)
ax.hist(distance_cm, bins=np.linspace(0, np.percentile(distance_cm, 99), 81), color="0.45")
ax.axvline(MIN_DISTANCE.to_value(u.cm), color="C3", ls="--",
           label=f">= {MIN_DISTANCE}: {100 * f_dist:.1f}% of the events")
ax.set_xlabel("Distance between the first two hits (cm), up to the 99th percentile")
ax.set_ylabel("Events in 509-513 keV")
ax.legend()

fig.suptitle("Effective area at 511 keV, spacecraft coordinates (instrument axis at the top)")
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
print(f"\nFigure saved to {OUT_PNG}")
plt.show()
