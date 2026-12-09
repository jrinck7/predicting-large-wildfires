"""Score the first predictor groups added to the eight-predictor model: ignition density and fire year.

Same test as Appendix Table A2: the tuned LightGBM settings (Appendix Table A1, not retuned), five-fold
cross-validation on 1992-2014 with folds grouped by Level III ecoregion, scored by PR-AUC.
Reads data/features/feature_table.csv.gz; writes data/results/density_year_cv_results.csv.
Run from the repository root:  python code/experiments/test_density_year.py
"""
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ft = pd.read_csv("data/features/feature_table.csv.gz")
train = ft[ft["FIRE_YEAR"] < 2015]
y = train["LARGE"].astype(int)
groups = train["US_L3CODE"]

first_num = ["DISCOVERY_DOY", "DISCOVERY_HOUR", "LATITUDE", "LONGITUDE"]
cat_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]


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
    return cross_val_score(model, train[num_cols + cat_cols], y, groups=groups,
                           cv=GroupKFold(n_splits=5), scoring="average_precision", n_jobs=-1)


sets = {"8 predictors": first_num,
        "+ ignition density": first_num + ["IGN_DENSITY"],
        "+ fire year": first_num + ["FIRE_YEAR"],
        "+ ignition density + fire year": first_num + ["FIRE_YEAR", "IGN_DENSITY"]}
rows = []
for name, cols in sets.items():
    s = cv_pr_auc(cols)
    rows.append({"Feature set": name, "CV PR-AUC": s.mean(), "sd": s.std(),
                 **{f"fold{k + 1}": v for k, v in enumerate(s)}})
    print(f"{name:35s} {s.mean():.4f} ± {s.std():.4f}", flush=True)
res = pd.DataFrame(rows)
res.to_csv("data/results/density_year_cv_results.csv", index=False)
print(res.round(4).to_string(index=False))
