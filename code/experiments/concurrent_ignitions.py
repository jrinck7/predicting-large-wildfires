"""Concurrent ignitions: how many other fires started near each natural ignition around the same time.
A proxy for lightning busts and for competition for suppression resources (Abatzoglou et al., 2020, IJWF,
simultaneous wildfire activity).

Run from the repository root (my_work/Grad Project):  python code/experiments/concurrent_ignitions.py
Input: $FIRE_DATA/fire_occurrence_7th_albers.gpkg (all 2,661,383 FPA FOD 7th-edition records, EPSG:5070)
Output: data/experiments/concurrent_features.csv.gz with FOD_ID and
  CONC_NAT_25KM   natural ignitions within 25 km, discovered 2 days before through the discovery day
  CONC_NAT_100KM  same, within 100 km
  CONC_ALL_100KM  fires of any cause within 100 km, same window
  CONC_NAT_CONUS  natural ignitions anywhere in the lower 48 states, same window (national demand)
The fire itself is not counted. The window ends on the discovery day, so a fire found later the same day
is counted; dispatch knows of those fires by the end of the first burning period.
"""
import os

import numpy as np
import pandas as pd
import pyogrio
from scipy.spatial import cKDTree       # not in hackathons; fast radius counts

WINDOW = 2                               # days before discovery included
data = os.environ["FIRE_DATA"]
fod = pyogrio.read_dataframe(os.path.join(data, "fire_occurrence_7th_albers.gpkg"),
                             columns=["FOD_ID", "DISCOVERY_DATE", "NWCG_CAUSE_CLASSIFICATION", "STATE"])
fod["x"], fod["y"] = fod.geometry.x, fod.geometry.y
fod = pd.DataFrame(fod.drop(columns="geometry"))
fod["day"] = pd.to_datetime(fod["DISCOVERY_DATE"]).dt.normalize()
fod["natural"] = fod["NWCG_CAUSE_CLASSIFICATION"].eq("Natural")
fod["conus"] = ~fod["STATE"].isin(["AK", "HI", "PR"])

targets = fod[fod["FOD_ID"].isin(pd.read_csv("data/features/fires_for_gee.csv", usecols=["FOD_ID"])["FOD_ID"])]
print(f"{len(fod):,} FPA FOD records; {len(targets):,} target ignitions", flush=True)

by_day = {d: g for d, g in fod.groupby("day")}
rows = []
for d, tg in targets.groupby("day"):
    pool = pd.concat([by_day[k] for k in pd.date_range(d - pd.Timedelta(days=WINDOW), d) if k in by_day])
    nat = pool[pool["natural"]]
    xy = tg[["x", "y"]].to_numpy()
    tree_all, tree_nat = cKDTree(pool[["x", "y"]].to_numpy()), cKDTree(nat[["x", "y"]].to_numpy())
    rows.append(pd.DataFrame({
        "FOD_ID": tg["FOD_ID"].to_numpy(),
        # subtract 1: each target is itself a natural fire in the pool
        "CONC_NAT_25KM": tree_nat.query_ball_point(xy, 25_000, return_length=True) - 1,
        "CONC_NAT_100KM": tree_nat.query_ball_point(xy, 100_000, return_length=True) - 1,
        "CONC_ALL_100KM": tree_all.query_ball_point(xy, 100_000, return_length=True) - 1,
        "CONC_NAT_CONUS": int((nat["conus"]).sum()) - 1}))

conc = pd.concat(rows, ignore_index=True)
assert len(conc) == len(targets) and (conc.drop(columns="FOD_ID") >= 0).all().all()
conc.to_csv(os.path.join("data", "experiments", "concurrent_features.csv.gz"), index=False)
print(conc.describe().T.round(1).to_string())
