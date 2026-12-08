"""Test candidate predictor groups against the current 23-predictor model.

Groups (each scored only if its input file exists; already-scored groups are skipped on rerun):
  Concurrent ignitions     data/experiments/concurrent_features.csv.gz        (code/experiments/concurrent_ignitions.py)
  Terrain + remoteness     data/experiments/gee_srtm_terrain/terrain_*.csv         (code/experiments/gee_terrain_access.js)
  FOD-Attributes groups    data/raw/fod_attributes/fod_attributes_selected.csv.gz (code/pipeline/get_fod_attributes.py)
  Post-ignition weather    data/experiments/gee_post_weather/post_weather_*.csv (code/unused/gee_post_ignition_weather.js)
      -> NOT known at discovery: a "perfect forecast" upper bound, never part of the main model.

Test: tuned LightGBM (Appendix Table A1 settings, no retuning), five-fold cross-validation on 1992-2014 with
folds grouped by Level III ecoregion, PR-AUC (average precision). A group is kept only if it raises the mean
and wins in at least 4 of 5 folds (same rule as the gridMET features). Test years are not touched.

Run from the repository root (my_work/Grad Project):  python code/experiments/test_new_features.py [--rescore]
Writes data/results/new_feature_cv_results.csv and data/experiments/new_features.csv.gz (FOD_ID + all candidate columns).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier            # not in hackathons; scikit-learn-style API
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.spatial import cKDTree

TEST_START = 2015
RESULTS = "data/results/new_feature_cv_results.csv"

# ---- Load the current feature table and join each candidate source ---------------------------
df = pd.read_csv("data/features/feature_table.csv.gz")
base_num = ["DISCOVERY_DOY", "DISCOVERY_HOUR", "LATITUDE", "LONGITUDE", "FIRE_YEAR", "IGN_DENSITY",
            "erc", "vpd", "vs", "rmin", "tmmx", "fm100", "fm1000",
            "pdsi", "spi30d", "spi90d", "eddi30d", "eddi90d", "ERC_PCTL"]
cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
assert all(c in df for c in base_num + cat_cols), "rerun the notebook's feature cell first"
df["NA_L2CODE"] = df["NA_L2CODE"].astype(str)
n = len(df)
groups = {}           # name -> list of columns
upper_bound = {}      # post-discovery groups, scored separately


def join(extra):
    global df
    extra = extra.drop_duplicates("FOD_ID")
    df = df.merge(extra, on="FOD_ID", how="left", validate="one_to_one")
    assert len(df) == n


def read_folder(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        return None
    t = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return t.drop(columns=[c for c in t if c.startswith(("system:", ".geo"))])


if os.path.exists("data/experiments/concurrent_features.csv.gz"):
    c = pd.read_csv("data/experiments/concurrent_features.csv.gz")
    join(c)
    groups["Concurrent ignitions"] = [k for k in c if k != "FOD_ID"]

t = read_folder("data/experiments/gee_srtm_terrain/terrain_*.csv")
if t is not None:
    t["TPI_1KM"] = t["ELEV"] - t["ELEV_MEAN_1KM"]                  # + ridge, - valley
    join(t.drop(columns="ELEV_MEAN_1KM"))
    groups["Terrain (slope, relief, TPI, northness, elevation)"] = ["ELEV", "SLOPE", "NORTHNESS", "RELIEF_1KM",
                                                                     "TPI_1KM", "SLOPE_MEAN_1KM"]
    groups["Human modification (GHM)"] = ["GHM"]
r = read_folder("data/raw/gee_roads/roads_*.csv")
if r is not None:
    join(r)
    groups["Remoteness (road density within 2 km)"] = ["ROAD_DENS_2KM"]

FA = "data/raw/fod_attributes/fod_attributes_selected.csv.gz"
if os.path.exists(FA):
    a = pd.read_csv(FA)
    a = a.rename(columns={k: "FA_" + k.replace(".", "_").replace("-", "_") for k in a if k != "FOD_ID"})
    # Terrain fill values (e.g., 32767) and negative distances/counts become missing
    for k in a:
        if k != "FOD_ID":
            a[k] = pd.to_numeric(a[k], errors="coerce")
            a.loc[a[k].abs() >= 32767, k] = np.nan
    # Station counts are stored only when >= 1: a matched fire with no value has zero stations nearby
    st = [k for k in a if k.startswith("FA_No_FireStation")]
    a[st] = a[st].fillna(0)
    # Fires without a FOD-Attributes record must not stay missing: in 1992-2020 the 333 unmatched fires
    # (records revised in the 7th edition) are 22% large vs 2% for matched fires, so a missing flag leaks
    # the outcome. Every column here is static or a long-term normal, so unmatched fires (and 2021-2024,
    # after the dataset ends) take the values of the nearest matched fire, at any distance (median 1 km; a 5 km
    # cap left 38 training fires missing, 29% of them large, so the missing flag still leaked).
    # Checked on 2015-2020 fires filled from 1992-2014: station counts r = 0.99-1.00, evacuation time
    # 78% exact, GHM r = 0.92, TRI r = 0.93, climate normals r = 0.68-0.84 (date-specific), SDI r = 0.55.
    import geopandas as gpd
    join(a)
    cols = [k for k in a if k != "FOD_ID"]
    xy = gpd.GeoSeries(gpd.points_from_xy(df["LONGITUDE"], df["LATITUDE"]), crs=4326).to_crs(5070)
    xy = xy.get_coordinates().to_numpy()
    has = df["FOD_ID"].isin(a["FOD_ID"]).to_numpy()
    d, i = cKDTree(xy[has]).query(xy[~has])
    fill = df.loc[has, cols].to_numpy()[i]
    df.loc[~has, cols] = fill
    fa = lambda *names: [f"FA_{x}" for x in names if f"FA_{x}" in df]
    groups["FOD-Attr: suppression access (stations, SDI, evacuation)"] = fa(
        "No_FireStation_5_0km", "No_FireStation_10_0km", "No_FireStation_20_0km", "SDI", "Evacuation")
    groups["FOD-Attr: stations + evacuation"] = fa(
        "No_FireStation_5_0km", "No_FireStation_10_0km", "No_FireStation_20_0km", "Evacuation")
    # Road distances are dropped: ~98% missing for all but one road type, units undocumented
    groups["FOD-Attr: climate normals and aridity"] = fa("pr_Normal", "tmmx_Normal", "rmin_Normal", "vpd_Normal",
                                                         "erc_Normal", "fm1000_Normal", "Aridity_index")
    groups["FOD-Attr: NDVI before discovery"] = fa("NDVI_1day", "NDVI_min", "NDVI_max", "NDVI_mean")
    groups["FOD-Attr: national preparedness level"] = fa("NPL")
    if "Terrain (slope, relief, TPI, northness, elevation)" not in groups:      # GEE terrain not back yet
        groups["FOD-Attr: terrain (LANDFIRE DEM)"] = fa("Elevation", "Slope", "TRI_1km", "TPI_1km")
        groups["FOD-Attr: human modification"] = fa("GHM")

p = read_folder("data/experiments/gee_post_weather/post_weather_*.csv")
if p is not None:
    join(p)
    upper_bound["UPPER BOUND: post-ignition weather (days 0-3)"] = [k for k in p if k != "FOD_ID"]

# ---- Coverage report: training vs test years --------------------------------------------------
cand = sorted({c for g in list(groups.values()) + list(upper_bound.values()) for c in g})
period = np.where(df["FIRE_YEAR"] < TEST_START, "1992-2014", np.where(df["FIRE_YEAR"] <= 2020,
                                                                         "2015-2020", "2021-2024"))
print("Missing share by period:")
print(df[cand].isna().groupby(period).mean().T.round(3).to_string(), flush=True)

# ---- Cross-validation -------------------------------------------------------------------------
train = df[df["FIRE_YEAR"] < TEST_START]
y = train["LARGE"].astype(int)
blocks = train["US_L3CODE"]


def cv_pr_auc(num_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
                          ("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)])
    model = Pipeline([("preprocessor", pre),
                      ("classifier", LGBMClassifier(n_estimators=1353, learning_rate=0.0066, num_leaves=102,
                                                    min_child_samples=369, subsample=0.9845, subsample_freq=1,
                                                    colsample_bytree=0.5514, reg_lambda=0.0014,
                                                    random_state=0, verbose=-1, n_jobs=1))])
    return cross_val_score(model, train[num_cols + cat_cols], y, groups=blocks,
                           cv=GroupKFold(n_splits=5), scoring="average_precision", n_jobs=-1)


res = pd.read_csv(RESULTS) if os.path.exists(RESULTS) and "--rescore" not in sys.argv else pd.DataFrame()
done = set(res["Feature set"]) if len(res) else set()


def score(name, cols):
    global res
    if name in done:
        return
    cols = list(dict.fromkeys(cols))          # overlapping groups share columns
    s = cv_pr_auc(cols)
    row = {"Feature set": name, "n_cols": len(cols), "CV PR-AUC": s.mean(), "sd": s.std(),
           **{f"fold{k + 1}": v for k, v in enumerate(s)}}
    res = pd.concat([res, pd.DataFrame([row])], ignore_index=True)
    res.to_csv(RESULTS, index=False)
    print(f"{name:60s} {s.mean():.4f} ± {s.std():.4f}", flush=True)


score("Base (23 predictors)", base_num)
for name, cols in {**groups, **upper_bound}.items():
    if cols:
        score("+ " + name, base_num + cols)

# Keep rule: mean gain and >= 4 of 5 fold wins over the base
folds = [f"fold{k}" for k in range(1, 6)]
b = res.loc[res["Feature set"] == "Base (23 predictors)", folds].to_numpy()[0]
res["gain"] = res["CV PR-AUC"] - res.loc[res["Feature set"] == "Base (23 predictors)", "CV PR-AUC"].iloc[0]
res["fold_wins"] = (res[folds].to_numpy() > b).sum(axis=1)
res["keep"] = (res["gain"] > 0) & (res["fold_wins"] >= 4) & ~res["Feature set"].str.contains("UPPER BOUND")

# Combined set of every kept group (main model candidate)
kept = [g for g in groups if f"+ {g}" in set(res.loc[res["keep"], "Feature set"])]
if len(kept) > 1:
    score("+ all kept: " + "; ".join(kept), base_num + sum((groups[g] for g in kept), []))
    res["gain"] = res["CV PR-AUC"] - res.loc[res["Feature set"] == "Base (23 predictors)", "CV PR-AUC"].iloc[0]
    res["fold_wins"] = (res[folds].to_numpy() > b).sum(axis=1)
res.to_csv(RESULTS, index=False)
print(res.drop(columns=folds).round(4).to_string(index=False))

df[["FOD_ID"] + cand].to_csv("data/experiments/new_features.csv.gz", index=False)
print(f"Wrote {RESULTS} and data/experiments/new_features.csv.gz")
