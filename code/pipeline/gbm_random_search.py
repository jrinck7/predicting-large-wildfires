"""Random hyperparameter search for gradient boosting (Appendix Table A1).

Run from the repository root (my_work/Grad Project) after the notebook's feature cell has written data/features/feature_table.csv.gz:
    python code/pipeline/gbm_random_search.py

The predictors are read from that snapshot (every column except FOD_ID, the cross-validation group US_L3CODE
and the label LARGE), so the search always uses the notebook's current feature set.
60 random settings, scored by five-fold cross-validation on 1992-2014 with folds grouped by
Level III ecoregion (PR-AUC = average precision). Test years (2015-2024) are not used here;
the notebook evaluates the chosen setting on them once.
Writes data/results/gbm_random_search.csv (all 60 settings) and prints the top 8 for Table A1.
"""
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier             # not in hackathons; scikit-learn-style API
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TEST_START = 2015
s = pd.read_csv("data/features/feature_table.csv.gz")

categorical_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
not_predictors = ["FOD_ID", "US_L3CODE", "LARGE"]
assert all(c in s for c in categorical_cols + not_predictors), "rerun the notebook's feature cell first"
numeric_cols = [c for c in s if c not in categorical_cols + not_predictors]   # same order as the notebook

s["NA_L2CODE"] = s["NA_L2CODE"].astype(str)
train = s[s["FIRE_YEAR"] < TEST_START]
X_train, y_train, groups_train = train[numeric_cols + categorical_cols], train["LARGE"], train["US_L3CODE"]
print(f"{len(numeric_cols)} numeric + {len(categorical_cols)} categorical predictors; "
      f"{len(train):,} training fires")

## Same preprocessing as the notebook (hackathon 0 pattern, plus a categorical branch)
preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
                      ("scaler", StandardScaler())]), numeric_cols),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols)])
pipeline = Pipeline([("preprocessor", preprocessor),
                     ("classifier", LGBMClassifier(random_state=0, verbose=-1, n_jobs=1, subsample_freq=1))])

## Search ranges (unchanged from the first search, so Table A1 stays comparable)
param_dist = {"classifier__n_estimators": randint(200, 1500),
              "classifier__learning_rate": loguniform(0.005, 0.1),
              "classifier__num_leaves": randint(7, 128),
              "classifier__min_child_samples": randint(20, 500),
              "classifier__subsample": uniform(0.5, 0.5),
              "classifier__colsample_bytree": uniform(0.5, 0.5),
              "classifier__reg_lambda": loguniform(1e-3, 10)}

t = time.time()
search = RandomizedSearchCV(pipeline, param_dist, n_iter=60, cv=GroupKFold(n_splits=5),
                            scoring="average_precision", n_jobs=-1, random_state=0)
search.fit(X_train, y_train, groups=groups_train)

cv = pd.DataFrame(search.cv_results_)
params = [c for c in cv if c.startswith("param_")]
cv = cv.sort_values("mean_test_score", ascending=False)[params + ["mean_test_score", "std_test_score"]]
cv.to_csv("data/results/gbm_random_search.csv", index=False)
print(cv.head(8).round(4).to_string(index=False))
print(f"Best CV PR-AUC {search.best_score_:.4f} ± {cv['std_test_score'].iloc[0]:.4f}; "
      f"{(time.time() - t) / 60:.1f} min")
print("Best setting (paste into the notebook's gbm_tuned):")
for k, v in search.best_params_.items():
    print(f"  {k.replace('classifier__', '')} = {v:.4g}" if isinstance(v, float) else
          f"  {k.replace('classifier__', '')} = {v}")
