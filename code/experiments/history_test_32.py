"""Large-fire history and burn history tested against the 32-predictor model (with road density).
Run from the repository root (my_work/Grad Project) after burn_history_test.py and large_fire_history_test.py -> data/results/history_cv_results_32.csv
"""
import glob
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
ft = pd.read_csv("data/features/feature_table.csv.gz")
roads = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("data/raw/gee_roads/roads_*.csv"))])[["FOD_ID","ROAD_DENS_2KM"]]
ft = ft.merge(roads, on="FOD_ID", how="left", validate="one_to_one")
ft = ft.merge(pd.read_csv("data/features/burn_history_features.csv.gz", usecols=["FOD_ID","BURN_FRAC_10Y"]), on="FOD_ID", validate="one_to_one")
ft = ft.merge(pd.read_csv("data/features/large_fire_history_features.csv.gz"), on="FOD_ID", validate="one_to_one")
cat = ["FUEL_GROUP","OWNER_DESCR","NWCG_REPORTING_AGENCY","NA_L2CODE"]
hist = ["LFH_COUNT_25KM","LFH_RATE_25KM","BURN_FRAC_10Y"]
base = [c for c in ft if c not in cat + ["FOD_ID","US_L3CODE","LARGE"] + hist]
print(len(base), "numeric base;", ft["ROAD_DENS_2KM"].isna().mean())
train = ft[ft.FIRE_YEAR < 2015].copy(); train["NA_L2CODE"] = train["NA_L2CODE"].astype(str)
def cv(num):
    pre = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="mean", add_indicator=True)), ("scaler", StandardScaler())]), num),
                             ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    m = Pipeline([("preprocessor", pre), ("classifier", LGBMClassifier(n_estimators=1353, learning_rate=0.0066, num_leaves=102, min_child_samples=369,
          subsample=0.9845, subsample_freq=1, colsample_bytree=0.5514, reg_lambda=0.0014, random_state=0, verbose=-1, n_jobs=1))])
    return cross_val_score(m, train[num+cat], train.LARGE, groups=train.US_L3CODE, cv=GroupKFold(5), scoring="average_precision", n_jobs=-1)
r = {}
for k, c in {"base32": base, "+LFH": base+hist[:2], "+burn": base+hist[2:], "+both": base+hist}.items():
    r[k] = cv(c); print(k, round(r[k].mean(),4), r[k].round(4), flush=True)
for k in ["+LFH","+burn","+both"]:
    print(f"{k} vs base32: {r[k].mean()-r['base32'].mean():+.4f}, folds {(r[k]>r['base32']).sum()}/5")
print(f"LFH on top of burn: {r['+both'].mean()-r['+burn'].mean():+.4f}, folds {(r['+both']>r['+burn']).sum()}/5")
print(f"burn on top of LFH: {r['+both'].mean()-r['+LFH'].mean():+.4f}, folds {(r['+both']>r['+LFH']).sum()}/5")
pd.DataFrame({k: v for k, v in r.items()}).to_csv("data/results/history_cv_results_32.csv", index=False)
