"""Quick test: does the history of large fires near an ignition improve the 31-predictor model?

From all 2,661,383 FPA FOD 7th-edition records ($FIRE_DATA/fire_occurrence_7th_albers.gpkg, EPSG:5070).
Only fires from the 10 PREVIOUS calendar years count (window years Y-10 .. Y-1 for a fire in year Y), so:
  - the fire's own record is never counted (same year is excluded), and
  - every counted fire was contained before this one was discovered, so its final size is known.
FPA FOD starts in 1992, so 1992 fires have no history (left missing; 1993-2001 have shorter windows).

  LFH_COUNT_25KM  large fires (>= 1,000 acres, any cause) within 25 km in the previous 10 years
  LFH_RATE_25KM   share of natural ignitions within 25 km in the previous 10 years that became large,
                  smoothed toward the overall rate with a 20-ignition prior so sparse areas are not 0 or 1

Scored like Appendix Table A2 (tuned LightGBM, five-fold ecoregion-blocked CV on 1992-2014, PR-AUC), alone
and together with the burn-history predictor (data/features/burn_history_features.csv.gz, code/experiments/burn_history_test.py).
Run from the repository root (my_work/Grad Project):  python code/experiments/large_fire_history_test.py
"""
import os

import numpy as np
import pandas as pd
import pyogrio
from scipy.spatial import cKDTree                  # not in hackathons
from lightgbm import LGBMClassifier                # not in hackathons
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

R, WINDOW, PRIOR_N = 25_000, 10, 20
fod = pyogrio.read_dataframe(os.path.join(os.environ["FIRE_DATA"], "fire_occurrence_7th_albers.gpkg"),
                             columns=["FOD_ID", "FIRE_YEAR", "FIRE_SIZE", "NWCG_CAUSE_CLASSIFICATION"])
fod["x"], fod["y"] = fod.geometry.x, fod.geometry.y
fod = pd.DataFrame(fod.drop(columns="geometry"))
fod["large"] = fod["FIRE_SIZE"] >= 1000
fod["natural"] = fod["NWCG_CAUSE_CLASSIFICATION"].eq("Natural")

ft = pd.read_csv("data/features/feature_table.csv.gz")
ft = ft.merge(fod[["FOD_ID", "x", "y"]], on="FOD_ID", how="left", validate="one_to_one")
assert ft["x"].notna().all()
p0 = fod.loc[fod["natural"] & (fod["FIRE_YEAR"] < 2015), "large"].mean()    # overall rate, training years

count = np.full(len(ft), np.nan)
rate = np.full(len(ft), np.nan)
for year in range(1993, 2025):
    m = (ft["FIRE_YEAR"] == year).to_numpy()
    past = fod[(fod["FIRE_YEAR"] >= year - WINDOW) & (fod["FIRE_YEAR"] <= year - 1)]   # strictly earlier years
    xy = ft.loc[m, ["x", "y"]].to_numpy()
    big = past[past["large"]]
    nat = past[past["natural"]]
    natbig = nat[nat["large"]]
    count[m] = cKDTree(big[["x", "y"]].to_numpy()).query_ball_point(xy, R, return_length=True)
    n_nat = cKDTree(nat[["x", "y"]].to_numpy()).query_ball_point(xy, R, return_length=True)
    n_natbig = cKDTree(natbig[["x", "y"]].to_numpy()).query_ball_point(xy, R, return_length=True)
    rate[m] = (n_natbig + PRIOR_N * p0) / (n_nat + PRIOR_N)
    print(year, int(m.sum()), len(past), flush=True)
ft["LFH_COUNT_25KM"], ft["LFH_RATE_25KM"] = count, rate

burn = pd.read_csv("data/features/burn_history_features.csv.gz", usecols=["FOD_ID", "BURN_FRAC_10Y"])
ft = ft.merge(burn, on="FOD_ID", how="left", validate="one_to_one")
ft[["FOD_ID", "LFH_COUNT_25KM", "LFH_RATE_25KM"]].to_csv("data/features/large_fire_history_features.csv.gz", index=False)

train = ft[ft["FIRE_YEAR"] < 2015].copy()
train["NA_L2CODE"] = train["NA_L2CODE"].astype(str)
for c in ["LFH_COUNT_25KM", "LFH_RATE_25KM"]:
    q = pd.qcut(train[c].rank(method="first"), 5, labels=False).where(train[c].notna())
    print(f"large-fire % by quintile of {c} (low->high):",
          (100 * train.groupby(q)["LARGE"].mean()).round(2).tolist())
print("Correlation with BURN_FRAC_10Y:", train[["LFH_COUNT_25KM", "LFH_RATE_25KM", "BURN_FRAC_10Y"]]
      .corr(method="spearman").round(2).to_dict())

cat = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
extra_all = ["x", "y", "LFH_COUNT_25KM", "LFH_RATE_25KM", "BURN_FRAC_10Y"]
base_num = [c for c in ft.columns if c not in cat + ["FOD_ID", "US_L3CODE", "LARGE"] + extra_all]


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


print(f"{len(base_num)} numeric base predictors", flush=True)
b = cv(base_num)
burn_only = cv(base_num + ["BURN_FRAC_10Y"])
rows = []
for name, s, ref, refname in [
        ("Base (31 predictors)", b, b, "base"),
        ("+ large-fire history (count, rate)", cv(base_num + ["LFH_COUNT_25KM", "LFH_RATE_25KM"]), b, "base"),
        ("+ burn history (share burned, 10 yr)", burn_only, b, "base"),
        ("+ both", cv(base_num + ["LFH_COUNT_25KM", "LFH_RATE_25KM", "BURN_FRAC_10Y"]), b, "base")]:
    rows.append({"set": name, "CV PR-AUC": s.mean(), "gain": s.mean() - ref.mean(),
                 "folds up": int((s > ref).sum()), **{f"f{i + 1}": v for i, v in enumerate(s)}})
    print(f"{name:40s} {s.mean():.4f}  gain {s.mean() - ref.mean():+.4f}  folds up {(s > ref).sum()}/5", flush=True)
both = rows[-1]
print(f"Large-fire history on top of burn history: {both['CV PR-AUC'] - burn_only.mean():+.4f}, "
      f"folds up {(np.array([both[f'f{i}'] for i in range(1, 6)]) > burn_only).sum()}/5")
pd.DataFrame(rows).to_csv("data/results/large_fire_history_cv_results.csv", index=False)
