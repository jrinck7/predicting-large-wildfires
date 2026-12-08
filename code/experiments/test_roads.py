"""Test road density within 2 km (ROAD_DENS_2KM, code/experiments/gee_terrain_access.js) against the current 31-predictor model.

Only the 1992-2012 road blocks finished in Earth Engine, so the test uses 1992-2012 fires only, with and without
the feature, on the same rows (no missing-value confound). ROAD_DENS_2KM = share of 30 m pixels within 2 km
that touch a TIGER 2016 road.

Test: tuned LightGBM (Table A1 settings, no retuning), five-fold CV with folds grouped by Level III ecoregion,
PR-AUC (average precision). Keep rule (same as the other groups): mean gain and at least 4 of 5 folds up.

Run from the repository root (my_work/Grad Project):  python code/experiments/test_roads.py
"""
import glob

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier            # not in hackathons; scikit-learn-style API
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ft = pd.read_csv("data/features/feature_table.csv.gz")
roads = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("data/raw/gee_roads/roads_*.csv"))])
roads = roads.drop_duplicates("FOD_ID")
df = ft.merge(roads, on="FOD_ID", how="left", validate="one_to_one")

print("Road coverage by year:")
print(df.groupby("FIRE_YEAR")["ROAD_DENS_2KM"].apply(lambda s: s.notna().mean()).round(3).to_string())

cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
base_num = [c for c in ft.columns if c not in cat_cols + ["FOD_ID", "US_L3CODE", "LARGE"]]
train = df[df["FIRE_YEAR"] <= 2012].copy()
assert train["ROAD_DENS_2KM"].notna().mean() > 0.99, "road blocks missing for some 1992-2012 fires"
train["NA_L2CODE"] = train["NA_L2CODE"].astype(str)
y = train["LARGE"].astype(int)
print(f"\n{len(train):,} fires 1992-2012 ({y.sum():,} large); {len(base_num)} numeric + {len(cat_cols)} categorical")
print("ROAD_DENS_2KM:", train["ROAD_DENS_2KM"].describe().round(4).to_dict())
print("Large-fire rate by road-density quartile:")
print(train.groupby(pd.qcut(train["ROAD_DENS_2KM"].rank(method="first"), 4,
                            labels=["Q1 (fewest)", "Q2", "Q3", "Q4 (most)"]), observed=True)["LARGE"]
      .mean().mul(100).round(2).to_string())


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


s0 = cv(base_num)
s1 = cv(base_num + ["ROAD_DENS_2KM"])
print(f"\nBase ({len(base_num)} numeric):  {s0.mean():.4f} ± {s0.std():.4f}  folds {np.round(s0, 4)}")
print(f"+ ROAD_DENS_2KM:      {s1.mean():.4f} ± {s1.std():.4f}  folds {np.round(s1, 4)}")
wins = int((s1 > s0).sum())
gain = s1.mean() - s0.mean()
print(f"Gain {gain:+.4f}, {wins} of 5 folds up -> {'KEEP' if gain > 0 and wins >= 4 else 'do not keep'}")
pd.DataFrame({"Feature set": ["Base (31 predictors), 1992-2012", "+ ROAD_DENS_2KM"],
              "CV PR-AUC": [s0.mean(), s1.mean()], "sd": [s0.std(), s1.std()],
              **{f"fold{k + 1}": [s0[k], s1[k]] for k in range(5)}}).to_csv("data/results/roads_cv_results.csv", index=False)
print("Wrote data/results/roads_cv_results.csv")
