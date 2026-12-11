#!/usr/bin/env python3
"""Download the run_deconvolution.py inputs from COSI's Wasabi bucket.

Files land in $COSI_DATA_DIR/{sources,orientation,response,background}
(default $COSI_BASE/testData), which is where pegasus/env.sh points the
script.  Files already present are skipped, so this is safe to re-run.

    python pegasus/fetch_data.py                  # everything, IRF unzipped
    python pegasus/fetch_data.py --no-unzip       # keep the IRF zipped (login node)
    python pegasus/fetch_data.py --skip-background

The IRF is checked against the md5 of the unzipped file.  With --no-unzip
the zip is only downloaded; unzip it in a job (setup_check.sbatch does).
"""

import argparse
import os
import sys
from pathlib import Path

DC3 = "COSI-SMEX/DC3/Data/Sources"
DC4 = "COSI-SMEX/DC4/Data/Sources"
SUFFIX = "_3months_unbinned_data_filtered_with_SAAcut.fits.gz"

SOURCES = [
    (DC3, "Broad_Bulge_511"),
    (DC3, "Narrow_Bulge_511"),
    (DC3, "Positrons_from_26Al_line"),
    (DC3, "Positrons_from_44Ti_line"),
    (DC3, "Vela_SNR_511"),
    (DC3, "nova_co_511keV"),
    (DC3, "Globular_Cluster_NGC_6121"),
    (DC3, "Globular_Cluster_NGC_6397"),
    (DC3, "Globular_Cluster_Omega_Cen"),
    (DC3, "Globular_Cluster_Tuc_47"),
    (DC4, "Positrons_Central_Source"),
    (DC4, "positrons_thin_disk_line"),
    (DC4, "LMC_511"),
    (DC4, "M31_511"),
    (DC4, "Virgo_511"),
]

ORIENTATION = ("COSI-SMEX/DC4/Data/Orientation/"
               "DC4_final_530km_3_month_with_slew_1sbins_GalacticEarth_SAA.fits")
IRF_ZIP = ("COSI-SMEX/develop/Data/Responses/"
           "ResponseContinuum.area.relative.nonsparse.h5.zip")
IRF_MD5 = "2a5ab4f227608349f934d219ffebc2f4"   # of the unzipped .h5
NF_BACKGROUND = "COSI-SMEX/DC4/Data/Responses/nfbackground_v1-01.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-unzip", action="store_true",
                        help="download the IRF zip but do not unzip it")
    parser.add_argument("--skip-background", action="store_true",
                        help="skip the NF background model (not needed with BACKGROUND=None)")
    args = parser.parse_args()

    from cosipy.util import fetch_wasabi_file

    base = Path(os.environ.get("COSI_BASE", "/scratch/guiriecgrp/g24626294/cosi"))
    data = Path(os.environ.get("COSI_DATA_DIR", base / "testData"))
    for sub in ("sources", "orientation", "response", "background"):
        (data / sub).mkdir(parents=True, exist_ok=True)

    def fetch(key, out, **kwargs):
        if out.exists() and not kwargs.get("unzip"):
            print(f"present  {out}")
            return
        print(f"fetching {key} -> {out}", flush=True)
        fetch_wasabi_file(key, output=str(out), **kwargs)

    for prefix, name in SOURCES:
        fetch(f"{prefix}/{name}{SUFFIX}", data / "sources" / f"{name}{SUFFIX}")

    fetch(ORIENTATION, data / "orientation" / Path(ORIENTATION).name)

    irf_zip = data / "response" / Path(IRF_ZIP).name
    if args.no_unzip:
        fetch(IRF_ZIP, irf_zip)
    else:
        # Skips the download when the unzipped file already has this md5.
        fetch(IRF_ZIP, irf_zip, unzip=True, checksum=IRF_MD5)

    if not args.skip_background:
        fetch(NF_BACKGROUND, data / "background" / Path(NF_BACKGROUND).name)

    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
