"""Test NLDAS-2 hourly weather up to the discovery hour (code/experiments/nldas/nldas_features.py) against the 37-predictor model.

The model's weather comes from gridMET on the day before discovery. NLDAS-2 adds the hours between that day and
discovery, cut at the start of the discovery hour so nothing after discovery is used:
  NL_T_1H, NL_RH_1H, NL_VPD_1H, NL_WIND_1H     the last full hour before discovery
  NL_T_MAX_12H, NL_RH_MIN_12H, NL_VPD_MAX_12H,
  NL_WIND_MAX_12H, NL_CAPE_MAX_12H              the 12 hours before discovery
  NL_PR_24H                                     rain in the 24 hours before discovery (mm)
10 of 319,148 fires sit on masked water or coastal NLDAS cells and stay missing (imputed with a flag).

Sets (tuned LightGBM, Table A1 settings, no retuning; five-fold CV on 1992-2014, grouped by Level III ecoregion; PR-AUC):
  A  base: 37 predictors (data/features/feature_table.csv.gz)
  B  base + the 10 NLDAS predictors
Keep rule (same as every other group): mean gain over A and at least 4 of 5 folds up.

Run from the repository root (my_work/Grad Project):  python code/experiments/nldas/test_nldas.py
Writes data/results/nldas_cv_results.csv.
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
nl = pd.read_csv("data/experiments/nldas_features.csv.gz")
nl_cols = [c for c in nl.columns if c != "FOD_ID"]
df = ft.merge(nl, on="FOD_ID", how="left", validate="one_to_one")
assert len(df) == len(ft)

cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
base_num = [c for c in ft.columns if c not in cat_cols + ["FOD_ID", "US_L3CODE", "LARGE"]]
print(f"Base: {len(base_num)} numeric + {len(cat_cols)} categorical = {len(base_num) + len(cat_cols)} predictors")
miss = df[nl_cols[0]].isna()
print(f"NLDAS missing for {miss.sum()} fires ({df.loc[miss, 'LARGE'].sum()} large)")

train = df[df["FIRE_YEAR"] < TEST_START].copy()
train["NA_L2CODE"] = train["NA_L2CODE"].astype(str)
y = train["LARGE"].astype(int)
print(f"CV on {len(train):,} training fires ({y.sum():,} large)")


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


sets = {f"A  Base ({len(base_num) + len(cat_cols)} predictors)": base_num,
        f"B  Base + NLDAS hourly weather ({len(nl_cols)})": base_num + nl_cols}
res = []
for name, cols in sets.items():
    s = cv(cols)
    res.append({"Feature set": name, "n_numeric": len(cols), "CV PR-AUC": s.mean(), "sd": s.std(),
                **{f"fold{k + 1}": v for k, v in enumerate(s)}})
    print(f"{name:42s} {s.mean():.4f} ± {s.std():.4f}  folds {np.round(s, 4)}", flush=True)
res = pd.DataFrame(res)
folds = [f"fold{k}" for k in range(1, 6)]
b = res.loc[0, folds].to_numpy(float)
res["gain"] = res["CV PR-AUC"] - res.loc[0, "CV PR-AUC"]
res["fold_wins"] = (res[folds].to_numpy(float) > b).sum(axis=1).astype(float)
res["passes_rule"] = ((res["gain"] > 0) & (res["fold_wins"] >= 4)).astype(object)
res.loc[0, ["fold_wins", "passes_rule"]] = [np.nan, np.nan]   # the base is not compared with itself
res.to_csv("data/results/nldas_cv_results.csv", index=False)
print("\n" + res.drop(columns=folds).round(4).to_string(index=False))
print("Wrote data/results/nldas_cv_results.csv")
