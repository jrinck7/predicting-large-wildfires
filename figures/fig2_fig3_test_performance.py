"""Figures 2 and 3: precision-recall, ROC and calibration curves on the held-out test years (2015-2024).

Refits logistic regression (C = 0.01, no class weight) and the tuned gradient-boosting model on
1992-2014 from the saved feature table, with the same preprocessing and settings as the report notebook,
then draws the same plots as notebook cells 24 and 26 and saves them at 300 dpi for the report template.

Run from the project folder:  python figures/fig2_fig3_test_performance.py
Outputs: figures/fig2_pr_roc.png, figures/fig3_calibration.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.calibration import calibration_curve
from lightgbm import LGBMClassifier

## Feature table written by the report notebook: FOD_ID, 37 predictors, ecoregion and label
df = pd.read_csv(os.path.join("data", "features", "feature_table.csv.gz"))
categorical_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]
numeric_cols = [c for c in df.columns if c not in categorical_cols + ["FOD_ID", "US_L3CODE", "LARGE"]]
X, y = df[numeric_cols + categorical_cols], df["LARGE"].astype(int)
test_mask = df["FIRE_YEAR"] >= 2015                     # 2015-2024 is the test set
X_train, X_test, y_train, y_test = X[~test_mask], X[test_mask], y[~test_mask], y[test_mask]

## Same preprocessing as the notebook
def preprocessor():
    return ColumnTransformer(transformers=[
        ("num", Pipeline([("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
                          ("scaler", StandardScaler())]), numeric_cols),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_cols)])

## Best logistic-regression setting and the tuned gradient-boosting settings from the notebook
lr = Pipeline([("preprocessor", preprocessor()),
               ("classifier", LogisticRegression(C=0.01, max_iter=1000))])
gbm = Pipeline([("preprocessor", preprocessor()),
                ("classifier", LGBMClassifier(n_estimators=1353, learning_rate=0.0066, num_leaves=102,
                                              min_child_samples=369, subsample=0.9845, subsample_freq=1,
                                              colsample_bytree=0.5514, reg_lambda=0.0014,
                                              random_state=0, verbose=-1, n_jobs=1))])
p_lr = lr.fit(X_train, y_train).predict_proba(X_test)[:, 1]
p_gbm = gbm.fit(X_train, y_train).predict_proba(X_test)[:, 1]
curves = {"Gradient boosting": (p_gbm, "#0072B2"),
          "Logistic regression": (p_lr, "#E69F00")}

## Figure 2: precision-recall and ROC curves
fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
for name, (p, color) in curves.items():
    precision, recall, _ = precision_recall_curve(y_test, p)
    fpr, tpr, _ = roc_curve(y_test, p)
    ax[0].plot(recall, precision, color=color, label=f"{name} ({average_precision_score(y_test, p):.3f})")
    ax[1].plot(fpr, tpr, color=color, label=f"{name} ({roc_auc_score(y_test, p):.3f})")
base = y_test.mean()
ax[0].axhline(base, color="gray", ls="--", label=f"Random classifier ({base:.3f})")
ax[1].plot([0, 1], [0, 1], color="gray", ls="--", label="Random classifier (0.500)")
ax[0].set(xlabel="Recall (share of large fires flagged)",
          ylabel="Precision (share of flagged fires that were large)",
          title="a  Precision–recall", xlim=(0, 1), ylim=(0, 0.3))
ax[1].set(xlabel="False-positive rate (share of small fires flagged)",
          ylabel="True-positive rate (recall)",
          title="b  Receiver operating characteristic", xlim=(0, 1), ylim=(0, 1))
ax[0].legend(title="Model (area under curve)", loc="upper right", fontsize=8, title_fontsize=8)
ax[1].legend(title="Model (area under curve)", loc="lower right", fontsize=8, title_fontsize=8)
for a in ax:
    a.title.set_ha("left"); a.title.set_x(0)
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig2_pr_roc.png"), dpi=300)
plt.close(fig)

## Figure 3: calibration curves (10 equal-count bins of test fires)
fig, ax = plt.subplots(figsize=(5, 4.5))
for name, (p, color) in curves.items():
    frac_large, mean_pred = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac_large, "o-", color=color, label=name)
lim = 0.15
ax.plot([0, lim], [0, lim], color="gray", ls="--", label="Perfect calibration")
ax.set(xlabel="Mean predicted probability of a large fire", ylabel="Observed share of large fires",
       xlim=(0, lim), ylim=(0, lim))
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join("figures", "fig3_calibration.png"), dpi=300)
plt.close(fig)

for name, (p, _) in curves.items():
    print(f"{name}: PR-AUC {average_precision_score(y_test, p):.4f}, ROC-AUC {roc_auc_score(y_test, p):.4f}")
