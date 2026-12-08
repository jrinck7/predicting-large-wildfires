"""Quick test: does recent burn history at the ignition point improve the 31-predictor model?

Burn history from MTBS burned-area perimeters (1984-present; data/raw/mtbs/mtbs_perims_DD.shp, downloaded from
https://edcintl.cr.usgs.gov/downloads/sciweb1/shared/MTBS_Fire/data/composite_data/burned_area_extent_shapefile/).
Only perimeters that ignited in EARLIER calendar years count, so a fire's own perimeter never does and every
value is known at discovery. Perimeters are rasterized at 500 m in EPSG:5070 (quick test, not final quality).

  BURN_YRS_SINCE   years since the ignition cell last burned (fires in unburned cells: years since 1983)
  BURN_FRAC_10Y    share of the 10.5 km x 10.5 km window around the ignition burned in the previous 10 years

Scored like Appendix Table A2: tuned LightGBM, five-fold ecoregion-blocked CV on 1992-2014, PR-AUC.
Run from the repository root (my_work/Grad Project):  python code/experiments/burn_history_test.py
"""
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Transformer
from rasterio.features import rasterize            # not in hackathons
from rasterio.transform import from_origin
from scipy.ndimage import uniform_filter           # not in hackathons
from lightgbm import LGBMClassifier                # not in hackathons
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RES, X0, Y0, NX, NY = 500, -2_400_000, 3_200_000, 9_400, 6_000      # CONUS grid in EPSG:5070
T = from_origin(X0, Y0, RES, RES)
WIN = 21                                                            # 21 cells = 10.5 km window

per = pyogrio.read_dataframe("data/raw/mtbs/mtbs_perims_DD.shp", columns=["ig_date"]).to_crs(5070)
per["year"] = pd.to_datetime(per["ig_date"]).dt.year
per = per[per.geometry.notna()]

ft = pd.read_csv("data/features/feature_table.csv.gz")
x, y = Transformer.from_crs(4269, 5070, always_xy=True).transform(ft["LONGITUDE"].values, ft["LATITUDE"].values)
col = np.clip(((x - X0) / RES).astype(int), 0, NX - 1)
row = np.clip(((Y0 - y) / RES).astype(int), 0, NY - 1)

last_burn = np.zeros((NY, NX), dtype=np.int16)                      # 0 = not burned since 1984
yrs_since = np.full(len(ft), np.nan)
frac10 = np.full(len(ft), np.nan)
for year in range(1984, 2025):
    m = (ft["FIRE_YEAR"] == year).to_numpy()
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

ft["BURN_YRS_SINCE"], ft["BURN_FRAC_10Y"] = yrs_since, frac10
ft[["FOD_ID", "BURN_YRS_SINCE", "BURN_FRAC_10Y"]].to_csv("data/features/burn_history_features.csv.gz", index=False)
train = ft[ft["FIRE_YEAR"] < 2015]
print("Training fires inside a perimeter from the previous 10 years:",
      f"{(train['BURN_YRS_SINCE'] <= 10).mean():.3f}")
for name, mask in [("burned in previous 10 years", train["BURN_YRS_SINCE"] <= 10),
                   ("not burned in previous 10 years", train["BURN_YRS_SINCE"] > 10)]:
    print(f"  large-fire rate, {name}: {train.loc[mask, 'LARGE'].mean():.4f} (n = {mask.sum():,})")
q = pd.qcut(train["BURN_FRAC_10Y"].rank(method="first"), 5, labels=False)
print("  large-fire % by quintile of BURN_FRAC_10Y:", (100 * train.groupby(q)["LARGE"].mean()).round(2).tolist())

cat = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
train = train.assign(NA_L2CODE=train["NA_L2CODE"].astype(str))
base_num = [c for c in ft.columns if c not in cat + ["FOD_ID", "US_L3CODE", "LARGE", "BURN_YRS_SINCE", "BURN_FRAC_10Y"]]


def cv(num):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
                          ("scaler", StandardScaler())]), num),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    model = Pipeline([("preprocessor", pre),
                      ("classifier", LGBMClassifier(n_estimators=1353, learning_rate=0.0066, num_leaves=102,
                                                    min_child_samples=369, subsample=0.9845, subsample_freq=1,
                                                    colsample_bytree=0.5514, reg_lambda=0.0014,
                                                    random_state=0, verbose=-1, n_jobs=1))])
    return cross_val_score(model, train[num + cat], train["LARGE"], groups=train["US_L3CODE"],
                           cv=GroupKFold(n_splits=5), scoring="average_precision", n_jobs=-1)


rows = []
b = cv(base_num)
for name, extra in [("Base (31 predictors)", []), ("+ years since burned", ["BURN_YRS_SINCE"]),
                    ("+ share burned in 10 years", ["BURN_FRAC_10Y"]),
                    ("+ both", ["BURN_YRS_SINCE", "BURN_FRAC_10Y"])]:
    s = b if not extra else cv(base_num + extra)
    rows.append({"set": name, "CV PR-AUC": s.mean(), "gain": s.mean() - b.mean(), "folds up": int((s > b).sum()),
                 **{f"f{i + 1}": v for i, v in enumerate(s)}})
    print(f"{name:30s} {s.mean():.4f}  gain {s.mean() - b.mean():+.4f}  folds up {(s > b).sum()}/5", flush=True)
pd.DataFrame(rows).to_csv("data/results/burn_history_cv_results.csv", index=False)
