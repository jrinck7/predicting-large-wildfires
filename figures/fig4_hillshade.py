"""Gray hillshade basemap for the Figure 4 maps, from LANDFIRE 2020 elevation.

Esri's World Hillshade is near white on flat ground, so areas without an estimate (mostly the flat Midwest and
south Texas) rendered white. A standard hillshade (sun azimuth 315 deg, altitude 45 deg) is mid-gray on flat
ground and lighter or darker on slopes, so those areas read as a gray relief basemap.

Input:  data/raw/landfire_topo/LF2020_Elev_CONUS/Tif/LF2020_Elev_CONUS.tif (30 m, EPSG:5070; read from its
        16x overview, 480 m)
Output: data/maps/hillshade_gray_480m.tif (uint8, 0 = no data; flat ground about 199)
Run from the project root:  python figures/fig4_hillshade.py
"""
import os

import numpy as np
import rasterio
from rasterio.enums import Resampling

SRC = os.path.join("data", "raw", "landfire_topo", "LF2020_Elev_CONUS", "Tif", "LF2020_Elev_CONUS.tif")
OUT = os.path.join("data", "maps", "hillshade_gray_480m.tif")
FACTOR = 16                 # overview level: 30 m x 16 = 480 m
Z = 4.0                     # vertical exaggeration, so low relief (moraines, river valleys) shows at map scale
AZ, ALT = np.radians(315), np.radians(45)

with rasterio.open(SRC) as r:
    h, w = r.height // FACTOR, r.width // FACTOR
    elev = r.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).astype("f4")
    T = r.transform * r.transform.scale(r.width / w, r.height / h)
    crs = r.crs
res = T.a
z = elev.filled(np.nan) * Z
dzdy, dzdx = np.gradient(z, res)                          # rows run south, so dz/dy here is toward the south
slope = np.arctan(np.hypot(dzdx, dzdy))
aspect = np.arctan2(-dzdx, dzdy)                          # direction of steepest descent, clockwise from north
hs = np.sin(ALT) * np.cos(slope) + np.cos(ALT) * np.sin(slope) * np.cos(AZ - aspect)
gray = 255 * (0.25 + 0.75 * np.clip(hs, 0, 1))           # flat ground = 255 * (0.25 + 0.75 * 0.707) = 199
out = np.where(np.isfinite(gray), np.clip(gray, 1, 255), 0).astype("uint8")

with rasterio.open(OUT, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint8", crs=crs, transform=T,
                   nodata=0, compress="lzw", tiled=True) as dst:
    dst.write(out, 1)
v = out[out > 0]
print(f"{OUT}: {w} x {h} at {res:.0f} m; gray percentiles 5/50/95 = {np.percentile(v, [5, 50, 95])}")
