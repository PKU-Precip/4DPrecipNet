#!/usr/bin/env python3
"""
reproduce_fig2_surface.py

Reproduce the surface precipitation comparison (Fig. 2a in the paper):
  Left panel  – 3DPrecipNet estimate
  Right panel – FY-3G PMR Ku-band radar

Run:
    python reproduce_fig2_surface.py

No GPU or model weights needed.
3DPrecipNet outputs come from data/fig1_data.npz (full-disk, 2748×2748×72);
PMR reference is read from assets/pmr_matmo.npz (extracted from the
original FY-3G PMR L2 product; see README for the full HDF source).
"""

import os, math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.image as mpimg
import matplotlib.font_manager as font_manager
import cartopy.crs as ccrs
from matplotlib.colors import BoundaryNorm

# ── paths ──
BASE   = os.path.dirname(os.path.abspath(__file__))
DATA   = os.path.join(BASE, "data")
ASSETS = os.path.join(BASE, "assets")
OUT    = os.path.join(BASE, "output")
os.makedirs(OUT, exist_ok=True)

NPZ_PATH = os.path.join(DATA, "fig1_data.npz")
PMR_PATH = os.path.join(ASSETS, "pmr_matmo.npz")
BG_PATH  = os.path.join(DATA, "background.jpg")

# ── satellite geometry (FY-4B, sub-satellite 105°E) ──
N_MAX   = 2748
SUB_LON = 105.0

# ── target region (Typhoon Matmo case) ──
LON_MIN, LON_MAX = 110.0, 120.0
LAT_MIN, LAT_MAX = 13.4, 23.4

# ── alignment parameters (disk → lat/lon registration) ──
ALIGN_ANG, ALIGN_DX, ALIGN_DY = -10, -7, 9
PIVOT_LAT, PIVOT_LON = 18.5, 115.0

# ── PMR track slice for A–B line ──
TRACK_START, TRACK_END = 2423, 2462
CROSS_IDX = 21

# ── colour scale (mm/h) ──
LEVELS = [0.1, 0.5, 1, 3, 5, 10, 25, 40, 80]

# ── figure size (Nature single-column) ──
FIG_W = 0.9 * 90 / 25.4
FIG_H = 0.9 * 45 / 25.4


# ─────────────────── helpers ───────────────────

def _font():
    for p in [os.path.join(ASSETS, "Helvetica.ttf"),
              os.path.join(BASE, "Helvetica.ttf")]:
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            return font_manager.FontProperties(fname=p).get_name()
    return "DejaVu Sans"

plt.rcParams.update({
    "font.family": _font(), "axes.unicode_minus": False,
    "pdf.fonttype": 42, "font.size": 7, "axes.titlesize": 7,
    "axes.labelsize": 7, "axes.linewidth": 0.25,
    "xtick.major.width": 0.25, "ytick.major.width": 0.25,
    "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": True, "axes.spines.right": True,
    "figure.dpi": 300, "savefig.dpi": 600,
})


def _angles(lon, lat):
    """Geostationary viewing angles from (lon, lat)."""
    a, b = 6378.137e3, 6356.7523e3
    phi = np.deg2rad(lat); dl = np.deg2rad(lon) - np.deg2rad(SUB_LON)
    e2 = (a*a - b*b) / (a*a)
    N = a / np.sqrt(1 - e2 * np.sin(phi)**2)
    xec = N * np.cos(phi) * np.cos(dl)
    yec = -N * np.cos(phi) * np.sin(dl)
    zec = N * (1 - e2) * np.sin(phi)
    H = 42164e3
    rx, ry, rz = H - xec, -yec, -zec
    return np.arctan2(ry, rx), np.arctan2(rz, np.hypot(rx, ry))


def _remap_surface(surf_disk):
    """
    Remap a (2748, 2748) disk-coordinate surface to a regular lat/lon
    grid cropped to the target region, applying alignment correction.
    Returns (crop, lat_grid, lon_grid).
    """
    import cv2

    a_max = math.asin(6378.137e3 / 42164e3)
    lon0, lon1 = 23.81, 186.19
    lat0, lat1 = -80.89, 80.89
    nH = int((lat1 - lat0) / 0.05)
    nW = int((lon1 - lon0) / 0.05)
    xs = np.linspace(lon0, lon1, nW)
    ys = np.linspace(lat1, lat0, nH)
    Lon, Lat = np.meshgrid(xs, ys)

    xa, ya = _angles(Lon, Lat); ya = -ya
    mx = (xa / a_max) * (N_MAX / 2) + (N_MAX // 2)
    my = (N_MAX // 2) - (ya / a_max) * (N_MAX // 2)

    # alignment around pivot
    xp, yp = _angles(PIVOT_LON, PIVOT_LAT); yp = -yp
    px = (xp / a_max) * (N_MAX / 2) + (N_MAX // 2)
    py = (N_MAX // 2) - (yp / a_max) * (N_MAX // 2)
    rad = np.deg2rad(ALIGN_ANG)
    c, s = np.cos(rad), np.sin(rad)
    dy = my.ravel() - py; dx = mx.ravel() - px
    mx2 = (dx * c - dy * s + px + ALIGN_DX).reshape(nH, nW).astype(np.float32)
    my2 = (dx * s + dy * c + py + ALIGN_DY).reshape(nH, nW).astype(np.float32)

    remapped = cv2.remap(surf_disk, mx2, my2, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # crop
    c0 = int((LON_MIN - lon0) / (lon1 - lon0) * nW)
    c1 = int((LON_MAX - lon0) / (lon1 - lon0) * nW)
    r0 = int((lat1 - LAT_MAX) / (lat1 - lat0) * nH)
    r1 = int((lat1 - LAT_MIN) / (lat1 - lat0) * nH)
    return remapped[r0:r1, c0:c1], Lat[r0:r1, c0:c1], Lon[r0:r1, c0:c1]


def _load_pmr(path):
    """Read surface precip + track geometry from PMR npz."""
    d = np.load(path)
    lats = d["latitude"]
    lons = d["longitude"]
    surf = d["precipRateNearSurface"]
    if lats.ndim == 3: lats = lats[:, :, 0]
    if lons.ndim == 3: lons = lons[:, :, 0]

    cut_lat = lats[TRACK_START:TRACK_END, CROSS_IDX]
    cut_lon = lons[TRACK_START:TRACK_END, CROSS_IDX]

    # crop rows to region (keep swath width intact)
    margin = 5.0
    keep = np.any((lats >= LAT_MIN - margin) & (lats <= LAT_MAX + margin), axis=1)
    idx = np.where(keep)[0]
    r0, r1 = idx[0], idx[-1] + 1
    return (lats[r0:r1].astype(np.float32),
            lons[r0:r1].astype(np.float32),
            surf[r0:r1].astype(np.float32),
            cut_lat.astype(np.float32),
            cut_lon.astype(np.float32))


# ─────────────────── plotting ───────────────────

def plot_surface(goat, lat, lon, pmr_lat, pmr_lon, pmr_surf, c_lat, c_lon):
    cmap = plt.get_cmap("PiYG_r", len(LEVELS) - 1)
    norm = BoundaryNorm(LEVELS, ncolors=cmap.N, clip=False)
    ext  = [LON_MIN, LON_MAX, LAT_MIN, LAT_MAX]

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    gs  = fig.add_gridspec(1, 2)

    for i, title in enumerate(["Ours (3DPrecipNet)", "FY3G PMR"]):
        ax = fig.add_subplot(gs[0, i], projection=ccrs.PlateCarree())
        ax.set_extent(ext, crs=ccrs.PlateCarree())
        ax.set_title(title)

        if os.path.exists(BG_PATH):
            ax.imshow(mpimg.imread(BG_PATH), origin="upper", extent=ext,
                      transform=ccrs.PlateCarree(), zorder=0)

        if i == 0:
            ax.pcolormesh(lon, lat, np.ma.masked_less(goat, 0.1),
                          transform=ccrs.PlateCarree(),
                          cmap=cmap, norm=norm, shading="auto", zorder=1)
        else:
            ax.pcolormesh(pmr_lon, pmr_lat, np.ma.masked_less(pmr_surf, 0.1),
                          cmap=cmap, norm=norm, shading="auto",
                          transform=ccrs.PlateCarree(), zorder=1)

        gl = ax.gridlines(draw_labels=True, color="gray",
                          linewidth=0.2, alpha=0.5, linestyle="--", zorder=2)
        gl.xlocator = mticker.MultipleLocator(2)
        gl.ylocator = mticker.MultipleLocator(2)
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = {"size": 7}; gl.ylabel_style = {"size": 7}

        if pmr_lon.ndim == 2:
            for col in (0, -1):
                ax.plot(pmr_lon[:, col], pmr_lat[:, col], color="gray",
                        ls="--", lw=0.8, transform=ccrs.PlateCarree(), zorder=3)

        ax.plot([c_lon[0], c_lon[-1]], [c_lat[0], c_lat[-1]],
                "k-", lw=1.0, transform=ccrs.PlateCarree(), zorder=4)
        ax.text(c_lon[0], c_lat[0], "A", color="k", fontsize=7,
                weight="bold", ha="right", va="bottom",
                transform=ccrs.PlateCarree(), zorder=6)
        ax.text(c_lon[-1], c_lat[-1], "B", color="k", fontsize=7,
                weight="bold", ha="left", va="top",
                transform=ccrs.PlateCarree(), zorder=6)

    plt.tight_layout()
    for fmt in ("pdf", "png"):
        p = os.path.join(OUT, f"Fig2_Surface_Comparison.{fmt}")
        plt.savefig(p); print(f"Saved {p}")
    plt.close()


# ─────────────────── main ───────────────────

def main():
    for path, label in [(NPZ_PATH, "fig1_data.npz"), (PMR_PATH, "pmr_matmo.npz")]:
        if not os.path.exists(path):
            print(f"Missing {label}: {path}")
            return

    # 3DPrecipNet output (full disk, 2748×2748×72)
    print("Loading 3DPrecipNet volume...")
    d = np.load(NPZ_PATH)
    surf_disk = d["goat_crop"]            # (2748, 2748)
    print(f"  goat_crop : {surf_disk.shape}")
    print(f"  volume    : {d['volume'].shape}")

    # remap & crop to target region for plotting
    print("Remapping to lat/lon and cropping to target region...")
    goat_crop, lat_crop, lon_crop = _remap_surface(surf_disk)
    print(f"  crop: {goat_crop.shape}")

    # PMR (read from original L2 HDF)
    print("Reading PMR reference...")
    pmr_lat, pmr_lon, pmr_surf, c_lat, c_lon = _load_pmr(PMR_PATH)
    print(f"  PMR: {pmr_lat.shape}, cut: {c_lat.shape}")

    plot_surface(goat_crop, lat_crop, lon_crop,
                 pmr_lat, pmr_lon, pmr_surf, c_lat, c_lon)
    print("Done.")


if __name__ == "__main__":
    main()
