#!/usr/bin/env python3
"""
extract_pmr.py

Extract the fields used by reproduce_fig2_surface.py from
the original FY-3G PMR Level-2 HDF file and save as a compact npz.

Usage:
    pip install h5py numpy
    python extract_pmr.py <path_to_HDF> [output.npz]

Example:
    python extract_pmr.py FY3G_PMR--_ORBA_L2_KuR_MLT_NUL_20251004_0703_5000M_V0.HDF assets/pmr_matmo.npz

The original HDF (~552 MB) can be downloaded from:
    https://satellite.nsmc.org.cn/  (FY-3G PMR L2, orbit 20251004_0703)
"""

import sys
import numpy as np
import h5py


def extract(hdf_path, out_path="assets/pmr_matmo.npz"):
    with h5py.File(hdf_path, "r") as f:
        lat = f["Geo_Fields/Latitude"][:]        # (ntrack, ncross, 2)
        lon = f["Geo_Fields/Longitude"][:]        # (ntrack, ncross, 2)
        precip = f["SLV/precipRateNearSurface"][:]  # (ntrack, ncross)

    np.savez_compressed(out_path,
                        latitude=lat,
                        longitude=lon,
                        precipRateNearSurface=precip)

    import os
    mb = os.path.getsize(out_path) / 1024 / 1024
    print(f"Saved {out_path}  ({mb:.1f} MB)")
    print(f"  latitude             : {lat.shape}  {lat.dtype}")
    print(f"  longitude            : {lon.shape}  {lon.dtype}")
    print(f"  precipRateNearSurface: {precip.shape}  {precip.dtype}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__.strip())
        sys.exit(1)
    hdf = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "assets/pmr_matmo.npz"
    extract(hdf, out)
