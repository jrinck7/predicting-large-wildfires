"""Recent burn history around each natural ignition (predictor BURN_FRAC_10Y), from MTBS perimeters.

MTBS burned-area perimeters, 1984-present (data/raw/mtbs/mtbs_perims_DD.shp, downloaded from
https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/MTBS_Fire/data/composite_data/burned_area_extent_shapefile/).
Only perimeters that ignited in EARLIER calendar years count, so a fire's own perimeter never does and every
value is known at discovery. Perimeters are rasterized at 500 m in EPSG:5070.

  BURN_FRAC_10Y    share of the 10.5 km x 10.5 km window around the ignition burned in the previous 10 years
                   (the model predictor)
  BURN_YRS_SINCE   years since the ignition cell last burned (fires in unburned cells: years since 1983);
                   tested but not used (code/experiments/burn_history_test.py)

Build step split out of code/experiments/burn_history_test.py, which also ran the cross-validation test.
Run from the repository root:  python code/pipeline/burn_history.py
Reads data/features/fires_for_gee.csv (code/pipeline/make_gee_points.py). Writes data/features/burn_history_features.csv.gz.
"""
import os

import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from rasterio.features import rasterize            # not in hackathons
from rasterio.transform import from_origin
from scipy.ndimage import uniform_filter           # not in hackathons

RES, X0, Y0, NX, NY = 500, -2_400_000, 3_200_000, 9_400, 6_000      # CONUS grid in EPSG:5070
T = from_origin(X0, Y0, RES, RES)
WIN = 21                                                            # 21 cells = 10.5 km window

per = pyogrio.read_dataframe(os.path.join("data", "raw", "mtbs", "mtbs_perims_DD.shp"), columns=["ig_date"]).to_crs(5070)
per["year"] = pd.to_datetime(per["ig_date"]).dt.year
per = per[per.geometry.notna()]

fires = pd.read_csv(os.path.join("data", "features", "fires_for_gee.csv"), usecols=["FOD_ID", "latitude", "longitude", "year"])
x, y = Transformer.from_crs(4269, 5070, always_xy=True).transform(fires["longitude"].values, fires["latitude"].values)
col = np.clip(((x - X0) / RES).astype(int), 0, NX - 1)
row = np.clip(((Y0 - y) / RES).astype(int), 0, NY - 1)

last_burn = np.zeros((NY, NX), dtype=np.int16)                      # 0 = not burned since 1984
yrs_since = np.full(len(fires), np.nan)
frac10 = np.full(len(fires), np.nan)
for year in range(1984, 2025):
    m = (fires["year"] == year).to_numpy()
    if m.any():                                                     # sample BEFORE adding this year's perimeters
        lb = last_burn[row[m], col[m]]
        yrs_since[m] = np.where(lb > 0, year - lb, year - 1983)
        recent = (last_burn >= year - 10) & (last_burn > 0)
        frac10[m] = uniform_filter(recent.astype(np.float32), size=WIN)[row[m], col[m]]
    g = per.loc[per["year"] == year, "geometry"]
    if len(g):
        burned = rasterize(((geom, 1) for geom in g), out_shape=(NY, NX), transform=T, dtype=np.uint8)
        last_burn[burned == 1] = year
    print(year, int(m.sum()), len(g), flush=True)

fires["BURN_YRS_SINCE"], fires["BURN_FRAC_10Y"] = yrs_since, frac10
fires[["FOD_ID", "BURN_YRS_SINCE", "BURN_FRAC_10Y"]].to_csv(
    os.path.join("data", "features", "burn_history_features.csv.gz"), index=False)
print("Wrote data/features/burn_history_features.csv.gz")
