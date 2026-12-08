"""Figure 4 data: smooth surfaces of the predicted and observed probability that a natural ignition
becomes a large fire (>= 1,000 acres), from the frozen 37-predictor gradient-boosting model.

Method (Kelsall & Diggle 1995 kernel ratio; Nadaraya-Watson weighted mean):
    predicted(s) = sum_i K(s - s_i) * p_i / sum_i K(s - s_i)
    observed(s)  = sum_i K(s - s_i) * y_i / sum_i K(s - s_i)
with one Gaussian kernel K for numerator and denominator, on the 1 km EPSG:5070 grid of the
ignition-density raster. The kernel is adaptive (nearest-neighbor type): at each cell its standard deviation is
the smallest that holds about K ignitions, between 2 and 40 km, so detail follows the density of ignitions.
The surface is interpolated between 15 fixed bandwidths, so the bandwidth varies continuously (no seams).
p_i is out-of-sample for every fire:
    2015-2024  final model fit on all 1992-2014 fires (reproduces Table 2)
    1992-2014  ecoregion-blocked GroupKFold(5), the same folds as the cross-validation
K is chosen by leave-one-out Bernoulli log-likelihood of the observed outcomes (fixed bandwidths are
scored the same way for comparison). Cells with fewer than 10 ignitions under the widest kernel are not estimated.
Model predictions are cached in data/maps/predictions_oos.csv.gz; pass --refit to fit the models again.
--k-pred K[,K...] also writes the predicted and observed surfaces at those K (e.g. 10 for the stand-alone map,
chosen by figures/fig4_bandwidth_predicted.py; 75 for a comparison version), masked to the same estimated cells.

Inputs:  data/features/feature_table.csv.gz (notebook snapshot)
         $FIRE_DATA/natural_ignition_kde_5.1km_sigma.tif (grid only)
         $FIRE_DATA/ecoregions_l3_albers_nb.gpkg (CONUS mask)
Outputs: data/maps/predictions_oos.csv.gz, data/maps/*.tif
Run from the project root:  python figures/fig4_prediction_surface.py
"""
import os
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import gaussian_filter
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = os.environ["FIRE_DATA"]
OUT = os.path.join("data", "maps")
os.makedirs(OUT, exist_ok=True)
TEST_START = 2015
LEVELS_KM = [2, 3, 4, 5, 6, 7.5, 9, 11, 13, 15, 18, 22, 27, 33, 40]   # fixed bandwidths the adaptive surface blends
KS = [40, 80, 120, 160, 240]          # candidate ignitions per kernel
MIN_IGNITIONS = 10                    # not estimated if the widest kernel holds fewer ignitions

# ---------------------------------------------------------------- model (copied from notebook cells 16, 22, 23)
weather_cols = ["erc", "vpd", "vs", "rmin", "tmmx", "fm100", "fm1000"]
drought_cols = ["pdsi", "spi30d", "spi90d", "eddi30d", "eddi90d"]
fa_cols = ["No_FireStation_5.0km", "No_FireStation_10.0km", "No_FireStation_20.0km", "Evacuation"]
terrain_cols = ["ELEV", "SLOPE", "NORTHNESS", "RELIEF_1KM", "TPI_1KM", "SLOPE_MEAN_1KM"]
road_cols = ["ROAD_DENS_2KM"]
hist_cols = ["LFH_COUNT_25KM", "LFH_RATE_25KM", "BURN_FRAC_10Y"]
numeric_cols = (["DISCOVERY_DOY", "DISCOVERY_HOUR", "LATITUDE", "LONGITUDE", "FIRE_YEAR", "IGN_DENSITY"]
                + weather_cols + drought_cols + ["ERC_PCTL"] + fa_cols + terrain_cols + road_cols + hist_cols)
categorical_cols = ["FUEL_GROUP", "OWNER_DESCR", "NWCG_REPORTING_AGENCY", "NA_L2CODE"]


def make_model():
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean", add_indicator=True)),
        ("scaler", StandardScaler())])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LGBMClassifier(n_estimators=1353, learning_rate=0.0066, num_leaves=102,
                                      min_child_samples=369, subsample=0.9845, subsample_freq=1,
                                      colsample_bytree=0.5514, reg_lambda=0.0014,
                                      random_state=0, verbose=-1, n_jobs=1))])


def fit_predict(train_idx, pred_idx):
    model = make_model().fit(X.iloc[train_idx], y.iloc[train_idx])
    return pred_idx, model.predict_proba(X.iloc[pred_idx])[:, 1]


df = pd.read_csv(os.path.join("data", "features", "feature_table.csv.gz"),
                 dtype={"NA_L2CODE": str, "US_L3CODE": str})
X, y = df[numeric_cols + categorical_cols], df["LARGE"].astype(bool)
test = (df["FIRE_YEAR"] >= TEST_START).to_numpy()
train_idx, test_idx = np.flatnonzero(~test), np.flatnonzero(test)

cache = os.path.join(OUT, "predictions_oos.csv.gz")
if "--refit" in sys.argv or not os.path.exists(cache):
    jobs = [(train_idx, test_idx)]
    gkf = GroupKFold(n_splits=5)
    for tr, va in gkf.split(train_idx, groups=df["US_L3CODE"].iloc[train_idx]):
        jobs.append((train_idx[tr], train_idx[va]))
    results = Parallel(n_jobs=len(jobs))(delayed(fit_predict)(tr, pr) for tr, pr in jobs)

    p = np.full(len(df), np.nan)
    for idx, pr in results:
        p[idx] = pr
    source = np.where(test, "test", "out-of-fold")
    print(f"Test PR-AUC {average_precision_score(y[test], p[test]):.3f} (Table 2: 0.143)")
    fold_ap = [average_precision_score(y.iloc[idx], pr) for idx, pr in results[1:]]
    print(f"Out-of-fold PR-AUC {np.mean(fold_ap):.3f} ± {np.std(fold_ap):.3f} (CV: 0.144 ± 0.029)")
    pd.DataFrame({"FOD_ID": df["FOD_ID"], "p": p, "source": source}).to_csv(cache, index=False)
else:
    cached = pd.read_csv(cache).set_index("FOD_ID").loc[df["FOD_ID"]]
    p = cached["p"].to_numpy()
    print(f"Cached predictions: test PR-AUC {average_precision_score(y[test], p[test]):.3f} (Table 2: 0.143)")

# ---------------------------------------------------------------- grid
with rasterio.open(os.path.join(DATA, "natural_ignition_kde_5.1km_sigma.tif")) as r:
    T, (H, W), crs = r.transform, r.shape, r.crs
xs, ys = Transformer.from_crs(4269, 5070, always_xy=True).transform(df["LONGITUDE"].values,
                                                                     df["LATITUDE"].values)
row, col = ((ys - T.f) / T.e).astype(int), ((xs - T.c) / T.a).astype(int)
pd.DataFrame({"FOD_ID": df["FOD_ID"], "x": xs, "y": ys, "p": p, "LARGE": y.astype(int),
              "source": np.where(test, "test", "out-of-fold")}).to_csv(os.path.join(OUT, "predictions_oos.csv.gz"),
                                                                      index=False)

N, SP, SY = (np.zeros((H, W)) for _ in range(3))
np.add.at(N, (row, col), 1)
np.add.at(SP, (row, col), p)
np.add.at(SY, (row, col), y.to_numpy().astype(float))

eco = gpd.read_file(os.path.join(DATA, "ecoregions_l3_albers_nb.gpkg"), engine="pyogrio").to_crs(crs)
conus = rasterize([(g, 1) for g in eco.geometry], out_shape=(H, W), transform=T, fill=0).astype(bool)


def smooth(a, s):
    return gaussian_filter(a, sigma=s, mode="constant", truncate=4.0)


def own_weight(s):
    """A single fire's kernel weight at its own cell (for leave-one-out)."""
    delta = np.zeros((8 * int(s) + 3,) * 2, "f4")
    delta[delta.shape[0] // 2, delta.shape[1] // 2] = 1
    return smooth(delta, s).max()


yv = y.to_numpy().astype(float)
N, SP, SY = (a.astype("f4") for a in (N, SP, SY))


def loglik(q):
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return float(np.sum(yv * np.log(q) + (1 - yv) * np.log(1 - q)))


# ---------------------------------------------------------------- pass 1: every bandwidth level at the fire cells
fire_q, fire_eff = [], []                      # leave-one-out observed share and ignition count, per level
for s_km in LEVELS_KM:
    s = s_km * 1000 / T.a
    k0 = own_weight(s)
    GN, GY = smooth(N, s), smooth(SY, s)
    den = GN[row, col] - k0
    fire_q.append(np.where(den > 0, (GY[row, col] - k0 * yv) / np.where(den > 0, den, 1), yv.mean()))
    fire_eff.append(den * 2 * np.pi * s ** 2)  # ignitions under the kernel, this fire excluded
fire_q, fire_eff = np.array(fire_q), np.array(fire_eff)


def blend(values, log_eff, K):
    """Interpolate between levels where the ignition count under the kernel reaches K (rows = levels)."""
    out = values[-1].copy()                                    # widest kernel if K is never reached
    done = np.zeros(values.shape[1], bool)
    for j in range(len(LEVELS_KM)):
        reach = ~done & (log_eff[j] >= np.log(K))
        if j == 0:
            out[reach] = values[0][reach]
        else:
            t = np.clip((np.log(K) - log_eff[j - 1]) / np.maximum(log_eff[j] - log_eff[j - 1], 1e-9), 0, 1)
            out[reach] = ((1 - t) * values[j - 1] + t * values[j])[reach]
        done |= reach
    return out


log_eff = np.log(np.maximum(fire_eff, 1e-9))
cv = pd.DataFrame([{"bandwidth": f"fixed {s_km:g} km", "loo_loglik": loglik(fire_q[j])}
                   for j, s_km in enumerate(LEVELS_KM)]
                  + [{"bandwidth": f"adaptive K = {K}", "loo_loglik": loglik(blend(fire_q, log_eff, K))} for K in KS])
print(cv.round(0).to_string(index=False))
best_K = KS[int(np.argmax([loglik(blend(fire_q, log_eff, K)) for K in KS]))]
print(f"Chosen: adaptive, K = {best_K} ignitions per kernel")

# ---------------------------------------------------------------- pass 2: full grid, blended at K
def surfaces(K):
    """Predicted mean, observed share and bandwidth (km) on the full grid, blended where the count reaches K."""
    pred = np.full((H, W), np.nan, "f4")
    obs = np.full((H, W), np.nan, "f4")
    sig = np.full((H, W), np.nan, "f4")
    done = np.zeros((H, W), bool)
    prev = None
    logK = np.log(K)
    for j, s_km in enumerate(LEVELS_KM):
        s = s_km * 1000 / T.a
        GN, GP, GY = smooth(N, s), smooth(SP, s), smooth(SY, s)
        safe = np.where(GN > 0, GN, 1)
        cur = (GP / safe, GY / safe, np.log(np.maximum(GN * 2 * np.pi * s ** 2, 1e-9)))
        reach = conus & ~done & (cur[2] >= logK)
        if prev is None:
            pred[reach], obs[reach], sig[reach] = cur[0][reach], cur[1][reach], s_km
        else:
            t = np.clip((logK - prev[2]) / np.maximum(cur[2] - prev[2], 1e-9), 0, 1)
            pred[reach] = ((1 - t) * prev[0] + t * cur[0])[reach]
            obs[reach] = ((1 - t) * prev[1] + t * cur[1])[reach]
            sig[reach] = np.exp((1 - t) * np.log(LEVELS_KM[j - 1]) + t * np.log(s_km))[reach]
        done |= reach
        prev = cur
    # widest kernel where K is never reached, if it still holds at least MIN_IGNITIONS
    rest = conus & ~done & (prev[2] >= np.log(MIN_IGNITIONS))
    pred[rest], obs[rest], sig[rest] = prev[0][rest], prev[1][rest], LEVELS_KM[-1]
    return pred, obs, sig


pred, obs, sig = surfaces(best_K)
ok = ~np.isnan(pred)

profile = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=crs, transform=T,
               nodata=np.nan, compress="lzw", tiled=True)
tag = f"adaptiveK{best_K}"
for name, arr in [(f"pred_large_prob_{tag}.tif", pred), (f"obs_large_share_{tag}.tif", obs),
                  (f"bandwidth_km_{tag}.tif", sig)]:
    with rasterio.open(os.path.join(OUT, name), "w", **profile) as dst:
        dst.write(arr, 1)

w = N[ok]
print(f"Ignition-weighted mean: predicted {np.sum(pred[ok] * w) / w.sum():.4f}, "
      f"observed {np.sum(obs[ok] * w) / w.sum():.4f}, all fires {yv.mean():.4f}")
print(f"Not estimated: {(~ok & conus).sum() / conus.sum():.1%} of CONUS cells, "
      f"holding {N[~ok & conus].sum() / N.sum():.2%} of ignitions")
print(f"Bandwidth at fires: median {np.nanmedian(sig[row, col]):.1f} km "
      f"(10th-90th percentile {np.nanpercentile(sig[row, col], 10):.1f}-{np.nanpercentile(sig[row, col], 90):.1f} km)")
print(f"Cell correlation predicted vs observed: {np.corrcoef(pred[ok], obs[ok])[0, 1]:.3f}")
for name, a in [("predicted", pred[ok]), ("observed", obs[ok])]:
    print(f"{name}: min {a.min():.4f}, p50 {np.percentile(a, 50):.4f}, p98 {np.percentile(a, 98):.4f}, "
          f"max {a.max():.4f}")

# ---------------------------------------------------------------- optional: predicted surface at its own bandwidth
# (chosen by figures/fig4_bandwidth_predicted.py; same estimated cells as the K above)
if "--k-pred" in sys.argv:
    for k_pred in [int(k) for k in sys.argv[sys.argv.index("--k-pred") + 1].split(",")]:
        pred_k, obs_k, sig_k = surfaces(k_pred)
        for arr in (pred_k, obs_k, sig_k):
            arr[~ok] = np.nan
        for name, arr in [(f"pred_large_prob_adaptiveK{k_pred}.tif", pred_k),
                          (f"obs_large_share_adaptiveK{k_pred}.tif", obs_k),
                          (f"bandwidth_km_adaptiveK{k_pred}.tif", sig_k)]:
            with rasterio.open(os.path.join(OUT, name), "w", **profile) as dst:
                dst.write(arr, 1)
        print(f"K = {k_pred}: bandwidth at fires median {np.nanmedian(sig_k[row, col]):.1f} km "
              f"(10th-90th percentile {np.nanpercentile(sig_k[row, col], 10):.1f}-"
              f"{np.nanpercentile(sig_k[row, col], 90):.1f} km); correlation with K = {best_K}: "
              f"predicted {np.corrcoef(pred_k[ok], pred[ok])[0, 1]:.3f}, observed {np.corrcoef(obs_k[ok], obs[ok])[0, 1]:.3f}")
