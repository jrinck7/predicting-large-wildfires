"""Test LANDFIRE LF 2020 terrain (code/pipeline/landfire_terrain.py) against the current 35-predictor model.

The current model takes terrain from FPA FOD-Attributes (Elevation, Slope, TRI_1km, TPI_1km). That dataset ends in
2020, so 2021-2024 fires (38% of the test set) carry the values of the nearest earlier fire. LANDFIRE gives exact
values for every fire. Cross-validation uses 1992-2014 only, where FOD-Attributes is mostly exact, so it can show
whether LANDFIRE is at least as good; the test-year benefit is measured separately as fill agreement.

Sets (tuned LightGBM, Table A1 settings, no retuning; five-fold CV grouped by Level III ecoregion; PR-AUC):
  A  base: 35 predictors (FOD-Attributes terrain)
  B  replace FOD-Attributes terrain with LANDFIRE: ELEV, SLOPE, NORTHNESS, RELIEF_1KM, TPI_1KM, SLOPE_MEAN_1KM
  C  replace with LANDFIRE 1 km features only: ELEV, RELIEF_1KM, TPI_1KM, SLOPE_MEAN_1KM
     (point slope and aspect are the most affected by the ~1 mile location error)
  D  add LANDFIRE on top of the base
Keep rule (same as every other group): mean gain over A and at least 4 of 5 folds up.

Run from the repository root (my_work/Grad Project):  python code/experiments/test_landfire_terrain.py
Writes data/results/landfire_terrain_cv_results.csv.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier            # not in hackathons; scikit-learn-style API
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEST_START = 2015
ft = pd.read_csv("data/features/feature_table.csv.gz")
lf = pd.read_csv("data/features/landfire_terrain.csv.gz")
lf["TPI_1KM"] = lf["ELEV"] - lf["ELEV_MEAN_1KM"]
lf_all = ["ELEV", "SLOPE", "NORTHNESS", "RELIEF_1KM", "TPI_1KM", "SLOPE_MEAN_1KM"]
lf_1km = ["ELEV", "RELIEF_1KM", "TPI_1KM", "SLOPE_MEAN_1KM"]
df = ft.merge(lf[["FOD_ID"] + lf_all], on="FOD_ID", how="left", validate="one_to_one")
assert len(df) == len(ft)
print("LANDFIRE missing share:", df[lf_all].isna().mean().round(4).to_dict())

cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
base_num = [c for c in ft.columns if c not in cat_cols + ["FOD_ID", "US_L3CODE", "LARGE"]]
fa_terrain = ["Elevation", "Slope", "TRI_1km", "TPI_1km"]
assert all(c in base_num for c in fa_terrain)
print(f"Base: {len(base_num)} numeric + {len(cat_cols)} categorical = {len(base_num) + len(cat_cols)} predictors")

# ---- How well does each source describe the test fires? ----------------------------------------
period = np.where(df["FIRE_YEAR"] < TEST_START, "1992-2014 (train)",
                  np.where(df["FIRE_YEAR"] <= 2020, "2015-2020 (test, FOD-Attr exact)", "2021-2024 (test, FOD-Attr filled)"))
print("\nAgreement between FOD-Attributes and LANDFIRE terrain (Pearson r):")
rows = []
for p in sorted(set(period)):
    m = df[period == p]
    rows.append({"period": p, "fires": len(m),
                 "Elevation~ELEV": m["Elevation"].corr(m["ELEV"]),
                 "Slope~SLOPE": m["Slope"].corr(m["SLOPE"]),
                 "TRI_1km~RELIEF_1KM": m["TRI_1km"].corr(m["RELIEF_1KM"]),
                 "TPI_1km~TPI_1KM": m["TPI_1km"].corr(m["TPI_1KM"])})
print(pd.DataFrame(rows).round(3).to_string(index=False))

# ---- Cross-validation on training years ---------------------------------------------------------
train = df[df["FIRE_YEAR"] < TEST_START].copy()
train["NA_L2CODE"] = train["NA_L2CODE"].astype(str)
y = train["LARGE"].astype(int)
print(f"\nCV on {len(train):,} training fires ({y.sum():,} large)")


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
                                                    random_state=0, verbose=-1, n_jobs=4))])
    return cross_val_score(model, train[num_cols + cat_cols], y, groups=train["US_L3CODE"],
                           cv=GroupKFold(n_splits=5), scoring="average_precision", n_jobs=5)


no_fa = [c for c in base_num if c not in fa_terrain]
sets = {"A  Base (35 predictors, FOD-Attributes terrain)": base_num,
        "B  Replace with LANDFIRE (6 terrain)": no_fa + lf_all,
        "C  Replace with LANDFIRE 1 km only (4 terrain)": no_fa + lf_1km,
        "D  Add LANDFIRE to the base": base_num + lf_all}
res = []
for name, cols in sets.items():
    s = cv(cols)
    res.append({"Feature set": name, "n_numeric": len(cols), "CV PR-AUC": s.mean(), "sd": s.std(),
                **{f"fold{k + 1}": v for k, v in enumerate(s)}})
    print(f"{name:52s} {s.mean():.4f} ± {s.std():.4f}  folds {np.round(s, 4)}", flush=True)
res = pd.DataFrame(res)
folds = [f"fold{k}" for k in range(1, 6)]
b = res.loc[0, folds].to_numpy(float)
res["gain"] = res["CV PR-AUC"] - res.loc[0, "CV PR-AUC"]
res["fold_wins"] = (res[folds].to_numpy(float) > b).sum(axis=1)
res["passes_rule"] = ((res["gain"] > 0) & (res["fold_wins"] >= 4)).astype(object)
res["fold_wins"] = res["fold_wins"].astype(float)
res.loc[0, ["fold_wins", "passes_rule"]] = [np.nan, np.nan]   # the base is not compared with itself
res.to_csv("data/results/landfire_terrain_cv_results.csv", index=False)
print("\n" + res.drop(columns=folds).round(4).to_string(index=False))
print("Wrote data/results/landfire_terrain_cv_results.csv")
