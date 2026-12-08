"""Terrain predictors for all 319,148 fires from the LANDFIRE LF 2020 topographic layers, computed locally.

Replaces code/experiments/gee_terrain_access.js, whose Earth Engine tasks stopped completing once the project hit its
noncommercial quota (only 1992-2003 finished). One source for every year, so terrain cannot differ between
training and test years because of the data source.

Inputs (LF 2020 = LF 2.2.0, released 2022-02-15; elevation from USGS 3DEP 1 arc-second, 30 m, CONUS):
  Elevation (Elev, m), Slope Degrees (SlpD), Aspect (Asp, degrees from true north, -1 = flat <= 2 degrees)
  Unzip anywhere under TOPO_DIR (default: the first of data/raw/landfire_topo, /data that holds them).
  The script finds the .tif files by name (*Elev*, *SlpD*, *Asp*).

Columns (same names and definitions as the Earth Engine version):
  ELEV            elevation at the fire (m)
  SLOPE           slope at the fire (degrees)
  NORTHNESS       cos(aspect); 0 on flat ground (LANDFIRE aspect -1)
  ELEV_MEAN_1KM   mean elevation within 1 km   (TPI_1KM = ELEV - ELEV_MEAN_1KM, computed in the notebook)
  RELIEF_1KM      standard deviation of elevation within 1 km (as in the Earth Engine script)
  SLOPE_MEAN_1KM  mean slope within 1 km
The 1 km neighborhood is every 30 m pixel whose center lies within 1,000 m of the fire.

Run from the repository root (my_work/Grad Project):  python code/pipeline/landfire_terrain.py [TOPO_DIR]
Writes data/features/landfire_terrain.csv.gz, then compares it with the Earth Engine values in data/experiments/gee_srtm_terrain/
(1992-2003, SRTM 30 m) as a check.
"""
import glob
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pyogrio
import rasterio
from pyproj import Transformer
from rasterio.windows import Window

RADIUS_M = 1000
BLOCK = 2000                       # pixels per block side (60 km); each block is read once

# ---- Find the three rasters ---------------------------------------------------------------------
cands = [sys.argv[1]] if len(sys.argv) > 1 else ["data/raw/landfire_topo", "/data"]


def find(tag):
    for d in cands:
        hits = [f for f in glob.glob(os.path.join(d, "**", "*.tif"), recursive=True)
                if tag.lower() in os.path.basename(f).lower()]
        if hits:
            return sorted(hits)[0]
    sys.exit(f"No *{tag}*.tif under {cands}; download LF 2020 {tag} for CONUS from landfire.gov")


paths = {"ELEV": find("Elev"), "SLOPE": find("SlpD"), "ASP": find("Asp")}
srcs = {k: rasterio.open(p) for k, p in paths.items()}
# Physically valid ranges. LF2020 SlpD declares no nodata and stores -9999 and 32767 off-land.
VALID = {srcs["ELEV"].name: (-100, 4500), srcs["SLOPE"].name: (0, 90), srcs["ASP"].name: (-1, 360)}
for k, s in srcs.items():
    print(f"{k:5s} {paths[k]}  {s.width}x{s.height}, {s.res[0]:.0f} m, nodata {s.nodata}, {s.dtypes[0]}")
ref = srcs["ELEV"]
assert all(s.transform == ref.transform and s.shape == ref.shape for s in srcs.values()), "grids differ"
res = ref.res[0]
R = int(RADIUS_M // res)
dy, dx = np.mgrid[-R:R + 1, -R:R + 1]
disk = (dx ** 2 + dy ** 2) * res ** 2 <= RADIUS_M ** 2            # circular 1 km neighborhood
print(f"1 km neighborhood: {disk.sum()} pixels")

# ---- Fires: NAD83 lat/lon -> raster row/column ---------------------------------------------------
fires = pyogrio.read_dataframe(os.path.join(os.environ["FIRE_DATA"], "natural_fire_fuel_ecoregion.gpkg"),
                               read_geometry=False,
                               columns=["FOD_ID", "LATITUDE", "LONGITUDE", "US_L3CODE", "FUEL_CLASS"])
non_burnable = [91, 92, 98, 99, 201, 202, 203, 204, -9999]   # same cleaning as the notebook
fires = fires[fires["US_L3CODE"].notna() & ~fires["FUEL_CLASS"].astype(int).isin(non_burnable)]
fires = fires.reset_index(drop=True)
print(len(fires), "fires")                                   # expect 319,148

x, y = Transformer.from_crs("EPSG:4269", ref.crs, always_xy=True).transform(
    fires["LONGITUDE"].to_numpy(), fires["LATITUDE"].to_numpy())
col_f, row_f = ~ref.transform * (x, y)
row, col = np.floor(row_f).astype(int), np.floor(col_f).astype(int)
inside = (row >= 0) & (row < ref.height) & (col >= 0) & (col < ref.width)
print(f"Fires outside the raster: {(~inside).sum()}")


def read_block(src, r0, c0, h, w):
    """Read rows r0..r0+h, cols c0..c0+w as float32 with NaN for nodata and for any part off the raster."""
    out = np.full((h, w), np.nan, dtype=np.float32)
    rr0, cc0 = max(r0, 0), max(c0, 0)
    rr1, cc1 = min(r0 + h, src.height), min(c0 + w, src.width)
    if rr1 > rr0 and cc1 > cc0:
        a = src.read(1, window=Window(cc0, rr0, cc1 - cc0, rr1 - rr0)).astype(np.float32)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
        lo, hi = VALID[src.name]                  # undeclared fill values (-9999, 32767) fall outside
        a[(a < lo) | (a > hi)] = np.nan
        out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = a
    return out


# ---- Block by block: read once, then a 1 km disk around each fire --------------------------------
cols = ["ELEV", "SLOPE", "NORTHNESS", "ELEV_MEAN_1KM", "RELIEF_1KM", "SLOPE_MEAN_1KM"]
vals = np.full((len(fires), len(cols)), np.nan)
idx = np.flatnonzero(inside)
blocks = pd.Series(idx).groupby([row[idx] // BLOCK, col[idx] // BLOCK])
print(f"{blocks.ngroups} blocks")
for n, ((br, bc), members) in enumerate(blocks):
    r0, c0 = br * BLOCK - R, bc * BLOCK - R
    h = w = BLOCK + 2 * R
    elev = read_block(srcs["ELEV"], r0, c0, h, w)
    slope = read_block(srcs["SLOPE"], r0, c0, h, w)
    asp = read_block(srcs["ASP"], r0, c0, h, w)
    for i in members.to_numpy():
        rr, cc = row[i] - r0, col[i] - c0                    # always >= R from the block edge
        e = elev[rr - R:rr + R + 1, cc - R:cc + R + 1][disk]
        s = slope[rr - R:rr + R + 1, cc - R:cc + R + 1][disk]
        a = asp[rr, cc]
        north = 0.0 if a == -1 else np.cos(np.deg2rad(a))    # flat -> 0; NaN aspect stays NaN
        with warnings.catch_warnings():               # all-NaN disk (no data) -> NaN, quietly
            warnings.simplefilter("ignore", RuntimeWarning)
            vals[i] = [elev[rr, cc], slope[rr, cc], north,
                       np.nanmean(e), np.nanstd(e), np.nanmean(s)]
    if n % 200 == 0:
        print(f"  block {n}/{blocks.ngroups}", flush=True)

out = pd.DataFrame(vals, columns=cols)
out.insert(0, "FOD_ID", fires["FOD_ID"].to_numpy())
out.to_csv("data/features/landfire_terrain.csv.gz", index=False)
print("Wrote data/features/landfire_terrain.csv.gz")
print("Missing share:\n" + out[cols].isna().mean().round(4).to_string())
print(out[cols].describe().T.round(2).to_string())

# ---- Check against the Earth Engine (SRTM) values for 1992-2003 ----------------------------------
files = sorted(glob.glob("data/experiments/gee_srtm_terrain/terrain_*.csv"))
if files:
    gee = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("FOD_ID")
    m = out.merge(gee, on="FOD_ID", suffixes=("", "_gee"))
    print(f"LANDFIRE vs Earth Engine SRTM on {len(m):,} fires:")
    print(f"  {'column':15s} {'r':>6s} {'mean diff':>10s} {'median |diff|':>14s}")
    for c in cols:
        d = m[c] - m[c + "_gee"]
        print(f"  {c:15s} {m[c].corr(m[c + '_gee']):6.3f} {d.mean():10.2f} {d.abs().median():14.2f}")
    print("  (NORTHNESS differs on flat ground: LANDFIRE flat = 0, Earth Engine gives an aspect anyway)")
