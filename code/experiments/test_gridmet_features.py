"""Join the Earth Engine gridMET exports to the feature table and test whether they help.

Inputs (all in data/):
  feature_table.csv.gz                  snapshot written by the notebook's feature cell
  gee_gridmet/gridmet_YYYY.csv              33 yearly exports, day-before-discovery weather and drought
  gee_gridmet/erc_percentiles_1992_2014.csv local ERC percentiles from training years only

Test: the tuned LightGBM model (fixed settings from Appendix Table A1), five-fold cross-validation
on 1992-2014 with folds grouped by Level III ecoregion, scored by PR-AUC (average precision).
No retuning, so the gain is from the features alone. Test years (2015-2024) are not touched.

Run from the repository root (my_work/Grad Project):  python code/experiments/test_gridmet_features.py
Writes data/experiments/gridmet_features.csv.gz (FOD_ID + new columns) for the notebook to join.
"""
import glob
import os

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier            # not in hackathons; scikit-learn-style API
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEST_START = 2015

# ---- Load and join -------------------------------------------------------------------------
ft = pd.read_csv("data/features/feature_table.csv.gz")
# The notebook's snapshot may already hold the gridMET columns; drop them so the join below is clean
ft = ft.drop(columns=["erc", "vpd", "vs", "rmin", "tmmx", "fm100", "fm1000",
                      "pdsi", "spi30d", "spi90d", "eddi30d", "eddi90d"], errors="ignore")
files = sorted(glob.glob("data/raw/gee_gridmet/gridmet_*.csv"))
print(f"{len(files)} yearly gridMET files")
wx = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
wx = wx.drop(columns=[c for c in wx.columns if c.startswith(("system:", ".geo"))], errors="ignore")
p_cols = ["erc_p50", "erc_p80", "erc_p90", "erc_p95", "erc_p97"]
PCT_FILE = "data/raw/gee_gridmet/erc_percentiles_1992_2014.tif"
HAVE_PCT = os.path.exists(PCT_FILE)              # STEP 2 GeoTIFF; optional until it is downloaded
if HAVE_PCT:
    # Sample the 5-band percentile GeoTIFF (lon/lat grid) at each fire's location.
    import pyogrio
    import rasterio
    pts = pyogrio.read_dataframe(os.path.join(os.environ["FIRE_DATA"], "natural_fire_fuel_ecoregion.gpkg"),
                                 read_geometry=False, columns=["FOD_ID", "LONGITUDE", "LATITUDE"])
    pts = pts[pts["FOD_ID"].isin(ft["FOD_ID"])]
    with rasterio.open(PCT_FILE) as r:
        vals = np.array(list(r.sample(zip(pts["LONGITUDE"], pts["LATITUDE"]))), dtype=float)
        if r.nodata is not None:
            vals[vals == r.nodata] = np.nan
    pct = pd.DataFrame(vals, columns=p_cols)
    pct.insert(0, "FOD_ID", pts["FOD_ID"].to_numpy())
    pct.loc[pct[p_cols].le(0).all(axis=1), p_cols] = np.nan     # masked pixels exported as 0
else:
    print("No ERC percentile file yet: ERC_PCTL is skipped")
    pct = pd.DataFrame({"FOD_ID": ft["FOD_ID"], **{c: np.nan for c in p_cols}})

assert not wx["FOD_ID"].duplicated().any(), "a fire appears in more than one yearly file"
df = ft.merge(wx, on="FOD_ID", how="left").merge(pct, on="FOD_ID", how="left")
assert len(df) == len(ft)

wx_cols = ["erc", "vpd", "vs", "rmin", "tmmx", "fm100", "fm1000"]
drought_cols = ["pdsi", "spi30d", "spi90d", "eddi30d", "eddi90d"]
print("Missing share after join:")
print(df[wx_cols + drought_cols + p_cols].isna().mean().round(4).to_string())

# ---- Local ERC percentile ------------------------------------------------------------------
# Linear interpolation between the five training-year percentiles at each fire's pixel.
# Below the median it scales linearly from 0; above the 97th it is capped at 99.
q = np.array([50, 80, 90, 95, 97], dtype=float)
P = df[p_cols].to_numpy()
e = df["erc"].to_numpy()
pctl = np.full(len(df), np.nan)
ok = ~np.isnan(P).any(axis=1) & ~np.isnan(e)
for i in np.flatnonzero(ok):
    if e[i] < P[i, 0]:
        pctl[i] = 50 * e[i] / P[i, 0] if P[i, 0] > 0 else 0
    else:
        pctl[i] = min(np.interp(e[i], P[i], q, right=99), 99)
df["ERC_PCTL"] = pctl
print(f"ERC_PCTL: median {np.nanmedian(pctl):.1f}, share >= 90th {np.nanmean(pctl >= 90):.3f}")

# ---- Cross-validation on training years ----------------------------------------------------
base_num = ["DISCOVERY_DOY", "DISCOVERY_HOUR", "LATITUDE", "LONGITUDE", "FIRE_YEAR", "IGN_DENSITY"]
cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]

train = df[df["FIRE_YEAR"] < TEST_START]
y = train["LARGE"].astype(int)
groups = train["US_L3CODE"]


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
    s = cross_val_score(model, train[num_cols + cat_cols], y, groups=groups,
                        cv=GroupKFold(n_splits=5), scoring="average_precision", n_jobs=-1)
    return s


sets = {"Base (current notebook)": base_num,
        "+ weather": base_num + wx_cols,
        "+ drought": base_num + drought_cols,
        "+ weather + drought": base_num + wx_cols + drought_cols}
if HAVE_PCT:
    sets["+ weather + drought + ERC percentile"] = base_num + wx_cols + drought_cols + ["ERC_PCTL"]

import sys
if "--pct-only" in sys.argv:                     # other sets already scored; append only the new one
    sets = {k: v for k, v in sets.items() if "ERC percentile" in k}

rows = []
for name, cols in sets.items():
    s = cv_pr_auc(cols)
    rows.append({"Feature set": name, "CV PR-AUC": s.mean(), "sd": s.std(),
                 **{f"fold{k + 1}": v for k, v in enumerate(s)}})
    print(f"{name:40s} {s.mean():.4f} ± {s.std():.4f}", flush=True)

res = pd.DataFrame(rows)
if "--pct-only" in sys.argv and os.path.exists("data/results/gridmet_cv_results.csv"):
    res = pd.concat([pd.read_csv("data/results/gridmet_cv_results.csv"), res], ignore_index=True)
res.to_csv("data/results/gridmet_cv_results.csv", index=False)
print(res.round(4).to_string(index=False))

df[["FOD_ID"] + wx_cols + drought_cols + ["ERC_PCTL"]].to_csv("data/experiments/gridmet_features.csv.gz", index=False)
print("Wrote data/experiments/gridmet_features.csv.gz and data/results/gridmet_cv_results.csv")
