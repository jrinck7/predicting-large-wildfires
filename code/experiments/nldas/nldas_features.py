"""Hour-before-discovery weather features from hourly NLDAS-2 (code/experiments/nldas/gee_nldas_hourly.js) or ERA5-Land
(code/unused/gee_era5land_hourly.js). Both exports share one layout, so this script reads either.

Each fire's local discovery time (FPA FOD DISCOVERY_DATE + DISCOVERY_TIME) is converted to UTC with its
time zone (timezonefinder + zoneinfo, so daylight saving time is handled). The cutoff is the start of the
discovery hour: only hourly values stamped before it are used, so every feature is known at discovery.
Fires with no discovery time (12%) get local midnight as the cutoff, i.e. the previous day only.

Features (prefix NL_ for NLDAS-2, E5_ for ERA5-Land; ERA5-Land has no CAPE):
  NL_T_1H, NL_RH_1H, NL_VPD_1H, NL_WIND_1H     the last full hour before discovery
  NL_T_MAX_12H, NL_RH_MIN_12H, NL_VPD_MAX_12H,
  NL_WIND_MAX_12H, NL_CAPE_MAX_12H              the 12 hours before discovery
  NL_PR_24H                                     rain in the 24 hours before discovery (mm)

Run from the repository root (my_work/Grad Project):  python code/experiments/nldas/nldas_features.py [--source nldas|era5land] [--cv]
Reads data/experiments/gee_<source>/<source>_YYYY.csv (whatever years are downloaded) and data/features/feature_table.csv.gz.
Writes data/<source>_features.csv.gz. Also checks NLDAS against gridMET on the previous local day.
--cv: quick ecoregion-blocked CV on the training years present (base 27 numeric + 4 categorical predictors,
tuned LightGBM, no retuning), with and without the NLDAS features. Test years are never used.
Needs timezonefinder (pip install timezonefinder; not in environment.yml).
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyogrio
from timezonefinder import TimezoneFinder     # not in hackathons; local time -> UTC

NH = 51                                       # hours per stack, from D-1 04:00 UTC
VARS = {"T": 10, "RH": 10, "VPD": 100, "WIND": 10, "PR": 100, "CAPE": 1}   # scale factors from Earth Engine
SOURCE = sys.argv[sys.argv.index("--source") + 1] if "--source" in sys.argv else "nldas"
PRE = {"nldas": "NL", "era5land": "E5"}[SOURCE]
TEST_START = 2015

# ---- Discovery cutoff in UTC --------------------------------------------------------------------
fires = pyogrio.read_dataframe(os.path.join(os.environ["FIRE_DATA"], "natural_fire_fuel_ecoregion.gpkg"),
                               read_geometry=False,
                               columns=["FOD_ID", "LATITUDE", "LONGITUDE", "DISCOVERY_DATE", "DISCOVERY_TIME",
                                        "FIRE_YEAR", "US_L3CODE", "FUEL_CLASS"])
non_burnable = [91, 92, 98, 99, 201, 202, 203, 204, -9999]   # same cleaning as the notebook
fires = fires[fires["US_L3CODE"].notna() & ~fires["FUEL_CLASS"].astype(int).isin(non_burnable)].copy()
print(len(fires), "fires")                                  # expect 319,148

tf = TimezoneFinder()
fires["kx"], fires["ky"] = fires["LONGITUDE"].round(3), fires["LATITUDE"].round(3)
xy = fires[["kx", "ky"]].drop_duplicates()
xy["tz"] = [tf.timezone_at(lng=x, lat=y) for x, y in zip(xy["kx"], xy["ky"])]
fires = fires.merge(xy, on=["kx", "ky"], how="left")
print("Time zones:", fires["tz"].value_counts(dropna=False).to_dict())
assert fires["tz"].notna().all()

day = pd.to_datetime(fires["DISCOVERY_DATE"].dt.strftime("%Y-%m-%d"))      # local calendar date
hour = pd.to_numeric(fires["DISCOVERY_TIME"], errors="coerce") // 100
fires["HAS_TIME"] = hour.between(0, 23)
local = day + pd.to_timedelta(hour.where(fires["HAS_TIME"], 0), unit="h")   # no time -> local midnight
midnight = day.copy()

cut = pd.Series(pd.NaT, index=fires.index, dtype="datetime64[ns, UTC]")
cut_mid = cut.copy()
for tz, i in fires.groupby("tz").groups.items():
    no_dst = np.zeros(len(i), dtype=bool)                   # ambiguous fall-back hour -> standard time
    cut[i] = local[i].dt.tz_localize(tz, ambiguous=no_dst, nonexistent="shift_forward").dt.tz_convert("UTC")
    cut_mid[i] = midnight[i].dt.tz_localize(tz, ambiguous=no_dst,
                                            nonexistent="shift_forward").dt.tz_convert("UTC")
start = day.dt.tz_localize("UTC") - pd.Timedelta(hours=20)                 # stack start, D-1 04:00 UTC
fires["idx"] = ((cut - start) / pd.Timedelta(hours=1)).astype(int)         # first file NOT used (before SHIFT)
fires["idx_mid"] = ((cut_mid - start) / pd.Timedelta(hours=1)).astype(int)
bad = ~fires["idx"].between(24, NH) | ~fires["idx_mid"].between(24, NH)
print(f"Cutoff outside the stack: {bad.sum()} fires (dropped)")
fires = fires[~bad]

# ---- Hourly NLDAS values ------------------------------------------------------------------------
files = sorted(glob.glob(f"data/experiments/gee_{SOURCE}/{SOURCE}_*.csv"))
if not files:
    sys.exit(f"No data/gee_{SOURCE}/{SOURCE}_YYYY.csv yet; run the matching Earth Engine script first")
nl = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates("FOD_ID")
d = fires[["FOD_ID", "FIRE_YEAR", "HAS_TIME", "idx", "idx_mid"]].merge(nl, on="FOD_ID", how="inner")
# NLDAS files are labeled at the END of their hour (time_bnds: A...1800 covers 17-18 UTC), so the file labeled
# at the cutoff covers the hour just before it and is still known at discovery: include it (shift 1). The
# ERA5-Land labels from Earth Engine were not checked, so that source stops one file earlier (shift 0).
SHIFT = 1 if SOURCE == "nldas" else 0
NHD = sum(c.startswith("T_") for c in nl.columns)                         # hour columns in the files
if SOURCE == "nldas" and NHD < NH + 1:
    sys.exit("NLDAS files have 51 hours; re-download with code/experiments/nldas/nldas_direct.py (52 hours, labels checked)")
d["idx"] += SHIFT
d["idx_mid"] += SHIFT
assert d[["idx", "idx_mid"]].max().max() <= NHD
print(f"{len(files)} year file(s), {len(d):,} fires with NLDAS values")

rows = np.arange(len(d))[:, None]
A = {v: d[[f"{v}_{h:02d}" for h in range(NHD)]].to_numpy(float) / s for v, s in VARS.items() if f"{v}_00" in d}


def window(v, end, k):
    """Values of variable v in the k hours before column `end` (exclusive): shape (n, k)."""
    return A[v][rows, end.to_numpy()[:, None] - np.arange(1, k + 1)[None, :]]


out = pd.DataFrame({"FOD_ID": d["FOD_ID"]})
for v in ["T", "RH", "VPD", "WIND"]:
    out[f"{PRE}_{v}_1H"] = window(v, d["idx"], 1)[:, 0]
out[f"{PRE}_T_MAX_12H"] = window("T", d["idx"], 12).max(axis=1)
out[f"{PRE}_RH_MIN_12H"] = window("RH", d["idx"], 12).min(axis=1)
out[f"{PRE}_VPD_MAX_12H"] = window("VPD", d["idx"], 12).max(axis=1)
out[f"{PRE}_WIND_MAX_12H"] = window("WIND", d["idx"], 12).max(axis=1)
if "CAPE" in A:
    out[f"{PRE}_CAPE_MAX_12H"] = window("CAPE", d["idx"], 12).max(axis=1)
out[f"{PRE}_PR_24H"] = window("PR", d["idx"], 24).sum(axis=1)
out.to_csv(f"data/experiments/{SOURCE}_features.csv.gz", index=False)
print(f"Wrote data/{SOURCE}_features.csv.gz")
print(out.drop(columns="FOD_ID").describe().T.round(2).to_string())

# ---- Check alignment against gridMET on the previous local day ---------------------------------
# gridMET is built from NLDAS-2, so the previous local day's NLDAS extremes should track the
# day-before gridMET values already in the model. A low r means a time-zone or unit error.
ft = pd.read_csv("data/features/feature_table.csv.gz")
chk = pd.DataFrame({"FOD_ID": d["FOD_ID"],
                    "T_MAX_PREV": window("T", d["idx_mid"], 24).max(axis=1),
                    "RH_MIN_PREV": window("RH", d["idx_mid"], 24).min(axis=1),
                    "WIND_MEAN_PREV": window("WIND", d["idx_mid"], 24).mean(axis=1),
                    "VPD_MEAN_PREV": window("VPD", d["idx_mid"], 24).mean(axis=1)}).merge(ft, on="FOD_ID")
print(f"{SOURCE} previous local day vs gridMET day before (Pearson r):")
for a, b in [("T_MAX_PREV", "tmmx"), ("RH_MIN_PREV", "rmin"), ("WIND_MEAN_PREV", "vs"), ("VPD_MEAN_PREV", "vpd")]:
    print(f"  {a:15s} vs {b:5s} r = {chk[a].corr(chk[b]):.3f}")

# ---- Optional quick CV on the training years present -------------------------------------------
if "--cv" in sys.argv:
    from lightgbm import LGBMClassifier       # not in hackathons; scikit-learn-style API
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
    base_num = [c for c in ft.columns if c not in cat_cols + ["FOD_ID", "US_L3CODE", "LARGE"]]   # 27
    nl_cols = [c for c in out if c != "FOD_ID"]
    train = ft.merge(out, on="FOD_ID")
    train = train[train["FIRE_YEAR"] < TEST_START]
    train["NA_L2CODE"] = train["NA_L2CODE"].astype(str)
    y = train["LARGE"].astype(int)
    print(f"Quick CV on {len(train):,} training fires ({y.sum()} large), years "
          f"{sorted(train['FIRE_YEAR'].unique())}")

    def cv(num_cols):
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
        return cross_val_score(model, train[num_cols + cat_cols], y, groups=train["US_L3CODE"],
                               cv=GroupKFold(n_splits=5), scoring="average_precision", n_jobs=-1)

    s0, s1 = cv(base_num), cv(base_num + nl_cols)
    print(f"  Base ({len(base_num)} numeric): {s0.mean():.4f} ± {s0.std():.4f}  folds {np.round(s0, 3)}")
    print(f"  + {SOURCE} ({len(nl_cols)}):   {s1.mean():.4f} ± {s1.std():.4f}  folds {np.round(s1, 3)}")
    print(f"  Gain {s1.mean() - s0.mean():+.4f}, {(s1 > s0).sum()} of 5 folds up")
