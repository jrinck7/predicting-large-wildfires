"""Large-fire history near each natural ignition (predictors LFH_COUNT_25KM and LFH_RATE_25KM).

From all 2,661,383 FPA FOD 7th-edition records ($FIRE_DATA/fire_occurrence_7th_albers.gpkg, EPSG:5070).
Only fires from the 10 PREVIOUS calendar years count (window years Y-10 .. Y-1 for a fire in year Y), so:
  - the fire's own record is never counted (same year is excluded), and
  - every counted fire was contained before this one was discovered, so its final size is known.
FPA FOD starts in 1992, so 1992 fires have no history (left missing; 1993-2001 have shorter windows).

  LFH_COUNT_25KM  large fires (>= 1,000 acres, any cause) within 25 km in the previous 10 years
  LFH_RATE_25KM   share of natural ignitions within 25 km in the previous 10 years that became large,
                  smoothed toward the 1992-2014 rate with a 20-ignition prior so sparse areas are not 0 or 1

Build step split out of code/experiments/large_fire_history_test.py, which also ran the cross-validation test.
Run from the repository root:  python code/pipeline/large_fire_history.py
Reads data/features/fires_for_gee.csv (code/pipeline/make_gee_points.py). Writes data/features/large_fire_history_features.csv.gz.
"""
import os

import numpy as np
import pandas as pd
import pyogrio
from scipy.spatial import cKDTree                  # not in hackathons

R, WINDOW, PRIOR_N = 25_000, 10, 20
fod = pyogrio.read_dataframe(os.path.join(os.environ["FIRE_DATA"], "fire_occurrence_7th_albers.gpkg"),
                             columns=["FOD_ID", "FIRE_YEAR", "FIRE_SIZE", "NWCG_CAUSE_CLASSIFICATION"])
fod["x"], fod["y"] = fod.geometry.x, fod.geometry.y
fod = pd.DataFrame(fod.drop(columns="geometry"))
fod["large"] = fod["FIRE_SIZE"] >= 1000
fod["natural"] = fod["NWCG_CAUSE_CLASSIFICATION"].eq("Natural")

fires = pd.read_csv(os.path.join("data", "features", "fires_for_gee.csv"), usecols=["FOD_ID", "year"])   # the 319,148 fires
fires = fires.merge(fod[["FOD_ID", "x", "y"]], on="FOD_ID", how="left", validate="one_to_one")
assert fires["x"].notna().all()
p0 = fod.loc[fod["natural"] & (fod["FIRE_YEAR"] < 2015), "large"].mean()    # overall rate, training years

count = np.full(len(fires), np.nan)
rate = np.full(len(fires), np.nan)
for year in range(1993, 2025):
    m = (fires["year"] == year).to_numpy()
    past = fod[(fod["FIRE_YEAR"] >= year - WINDOW) & (fod["FIRE_YEAR"] <= year - 1)]   # strictly earlier years
    xy = fires.loc[m, ["x", "y"]].to_numpy()
    big = past[past["large"]]
    nat = past[past["natural"]]
    natbig = nat[nat["large"]]
    count[m] = cKDTree(big[["x", "y"]].to_numpy()).query_ball_point(xy, R, return_length=True)
    n_nat = cKDTree(nat[["x", "y"]].to_numpy()).query_ball_point(xy, R, return_length=True)
    n_natbig = cKDTree(natbig[["x", "y"]].to_numpy()).query_ball_point(xy, R, return_length=True)
    rate[m] = (n_natbig + PRIOR_N * p0) / (n_nat + PRIOR_N)
    print(year, int(m.sum()), len(past), flush=True)

fires["LFH_COUNT_25KM"], fires["LFH_RATE_25KM"] = count, rate
fires[["FOD_ID", "LFH_COUNT_25KM", "LFH_RATE_25KM"]].to_csv(
    os.path.join("data", "features", "large_fire_history_features.csv.gz"), index=False)
print("Wrote data/features/large_fire_history_features.csv.gz")
