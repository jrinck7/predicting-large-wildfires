"""Checks on the Figure 4 kernel bandwidth (run after fig4_prediction_surface.py).

1  Buffered leave-one-out: score each candidate bandwidth by the Bernoulli log-likelihood of each fire's
   outcome, predicted from the surface built without (a) the fire itself, (b) same-day fires within 100 km
   (lightning busts), or (c) every fire within d = 5, 10 or 25 km (Roberts et al. 2017, buffered CV).
3  Temporal holdout: surfaces from 1992-2014 fires, scored on 2015-2024 fires.
4  Simulation recovery: outcomes simulated from the model's out-of-sample probabilities, (A) independently or
   (B) with a shared random effect for fires on the same day in the same Level III ecoregion. The oracle
   bandwidth maximizes the expected log-likelihood of a new outcome against the known probabilities;
   a selector is trustworthy if it picks the oracle's bandwidth.

Candidates: fixed Gaussian bandwidths and adaptive (nearest-neighbor) bandwidths with K ignitions per kernel,
built exactly as in fig4_prediction_surface.py (1 km grid, interpolated between fixed levels).
Output: data/results/fig4_bandwidth_checks.csv (every score) and a summary printed to the log.
Run from the project root:  python figures/fig4_bandwidth_checks.py
"""
import os

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import gaussian_filter
from scipy.signal import oaconvolve
from scipy.spatial import cKDTree
from scipy.special import expit, logit

RNG = np.random.default_rng(547)
LEVELS_KM = [2, 3, 4, 5, 6, 7.5, 9, 11, 13, 15, 18, 22, 27, 33, 40]
KS = [40, 80, 120, 160, 240, 320, 480]
BUFFERS_KM = [5, 10, 25]
N_REPS = 3
TEST_START = 2015

d = pd.read_csv(os.path.join("data", "maps", "predictions_oos.csv.gz"))
ft = pd.read_csv(os.path.join("data", "features", "feature_table.csv.gz"),
                 usecols=["FOD_ID", "FIRE_YEAR", "DISCOVERY_DOY", "US_L3CODE"], dtype={"US_L3CODE": str})
assert (ft["FOD_ID"].to_numpy() == d["FOD_ID"].to_numpy()).all()
with rasterio.open(os.path.join(os.environ["FIRE_DATA"], "natural_ignition_kde_5.1km_sigma.tif")) as r:
    T, (H, W) = r.transform, r.shape
row = ((d["y"] - T.f) / T.e).astype(int).to_numpy()
col = ((d["x"] - T.c) / T.a).astype(int).to_numpy()
y = d["LARGE"].to_numpy().astype(float)
p = d["p"].to_numpy()
n = len(d)
test = (ft["FIRE_YEAR"] >= TEST_START).to_numpy()
day = (ft["FIRE_YEAR"] * 400 + ft["DISCOVERY_DOY"]).to_numpy()
sig_px = [s * 1000 / T.a for s in LEVELS_KM]


def grid(weights, mask=None):
    g = np.zeros((H, W), "f4")
    m = slice(None) if mask is None else mask
    np.add.at(g, (row[m], col[m]), weights[m] if np.ndim(weights) else weights)
    return g


def smooth(a, s):
    return gaussian_filter(a, sigma=s, mode="constant", truncate=4.0)


def peak(s):
    delta = np.zeros((8 * int(s) + 3,) * 2, "f4")
    delta[delta.shape[0] // 2, delta.shape[1] // 2] = 1
    return smooth(delta, s).max()


K0 = [peak(s) for s in sig_px]


def trunc_kernel(s, k0, d_px):
    r = int(np.ceil(d_px))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    rr = dy ** 2 + dx ** 2
    return np.where(rr < d_px ** 2, k0 * np.exp(-rr / (2 * s ** 2)), 0).astype("f4")


# same-day pairs within 100 km (unique i < j), as cell offsets
tree = cKDTree(np.c_[d["x"], d["y"], day * 1e7])
pairs = tree.query_pairs(100_000, output_type="ndarray")
pi, pj = pairs[:, 0], pairs[:, 1]
pr2 = ((row[pi] - row[pj]) ** 2 + (col[pi] - col[pj]) ** 2).astype(float)
print(f"same-day pairs within 100 km: {len(pairs):,}")

N_all = grid(1.0)
GN = np.array([smooth(N_all, s)[row, col] for s in sig_px])                 # levels x fires
TN = {dk: np.array([oaconvolve(N_all, trunc_kernel(s, k0, dk * 1000 / T.a), mode="same")[row, col]
                    for s, k0 in zip(sig_px, K0)]) for dk in BUFFERS_KM}


def pair_sums(vals):
    """Per level: kernel-weighted sum of vals over each fire's same-day neighbors within 100 km."""
    out = np.zeros((len(sig_px), n))
    for L, (s, k0) in enumerate(zip(sig_px, K0)):
        w = np.where(pr2 <= (4 * s) ** 2, k0 * np.exp(-pr2 / (2 * s ** 2)), 0)
        out[L] = np.bincount(pi, w * vals[pj], n) + np.bincount(pj, w * vals[pi], n)
    return out


SD_N = pair_sums(np.ones(n))
AREA = np.array([2 * np.pi * s ** 2 for s in sig_px])[:, None]


def blend(values, counts, K):
    """Adaptive estimate: interpolate between levels where the ignition count under the kernel reaches K."""
    log_eff = np.log(np.maximum(counts * AREA, 1e-9))
    out = values[-1].copy()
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


def ratio(num, den, fallback):
    return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1), fallback)


def candidates(num, den, fallback):
    """Estimates at the evaluation fires for every candidate bandwidth: dict name -> q."""
    q = ratio(num, den, fallback)
    out = {f"fixed {s:g} km": q[L] for L, s in enumerate(LEVELS_KM)}
    out.update({f"adaptive K={K}": blend(q, den, K) for K in KS})
    return out


def loglik(target, q, idx=slice(None)):
    q = np.clip(q[idx], 1e-4, 1 - 1e-4)
    t = target[idx]
    return float(np.sum(t * np.log(q) + (1 - t) * np.log(1 - q)))


def brier(target, q, idx=slice(None)):
    return float(np.mean((target[idx] - q[idx]) ** 2))


def selectors(yv, include_buffers):
    """Leave-out variants on outcome vector yv: dict variant -> {candidate: q}."""
    SY = grid(yv)
    GY = np.array([smooth(SY, s)[row, col] for s in sig_px])
    k0 = np.array(K0)[:, None]
    fb = yv.mean()
    out = {"leave-one-out": candidates(GY - k0 * yv, GN - k0, fb)}
    SD_Y = pair_sums(yv)
    out["same-day 100 km"] = candidates(GY - k0 * yv - SD_Y, GN - k0 - SD_N, fb)
    if include_buffers:
        for dk in BUFFERS_KM:
            TY = np.array([oaconvolve(SY, trunc_kernel(s, k, dk * 1000 / T.a), mode="same")[row, col]
                           for s, k in zip(sig_px, K0)])
            out[f"buffer {dk} km"] = candidates(GY - TY, GN - TN[dk], fb)
    else:
        dk = 10
        TY = np.array([oaconvolve(SY, trunc_kernel(s, k, dk * 1000 / T.a), mode="same")[row, col]
                       for s, k in zip(sig_px, K0)])
        out[f"buffer {dk} km"] = candidates(GY - TY, GN - TN[dk], fb)
    full = candidates(GY, GN, fb)                                           # whole-data surface (for the oracle)
    return out, full


if __name__ == "__main__":
    rows = []

    # ---------------------------------------------------------------- 1: real outcomes, leave-out variants
    sel, _ = selectors(y, include_buffers=True)
    for variant, cands in sel.items():
        for name, q in cands.items():
            rows.append(dict(check="1 real data", variant=variant, rep=0, candidate=name,
                             loglik=loglik(y, q), brier=brier(y, q)))
    print("check 1 done", flush=True)

    # ---------------------------------------------------------------- 3: temporal holdout
    tr = ~test
    GN_tr = np.array([smooth(grid(1.0, tr), s)[row, col] for s in sig_px])
    GY_tr = np.array([smooth(grid(y, tr), s)[row, col] for s in sig_px])
    for name, q in candidates(GY_tr, GN_tr, y[tr].mean()).items():
        rows.append(dict(check="3 temporal holdout", variant="train 1992-2014, score 2015-2024", rep=0,
                         candidate=name, loglik=loglik(y, q, test), brier=brier(y, q, test)))
    print("check 3 done", flush=True)

    # ---------------------------------------------------------------- 4: simulation recovery
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(20)                        # for E over u ~ N(0, 1)
    gh_w = gh_w / gh_w.sum()
    cluster = pd.factorize(pd.Series(day).astype(str) + "_" + ft["US_L3CODE"])[0]
    for scenario in ["A independent", "B clustered (same day, same ecoregion)"]:
        if scenario.startswith("A"):
            p_true = p
        else:
            p_true = np.sum(gh_w[None, :] * expit(logit(np.clip(p, 1e-6, 1 - 1e-6))[:, None] + gh_x[None, :]), axis=1)
        for rep in range(1, N_REPS + 1):
            if scenario.startswith("A"):
                ys = (RNG.random(n) < p).astype(float)
            else:
                u = RNG.normal(size=cluster.max() + 1)[cluster]
                ys = (RNG.random(n) < expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + u)).astype(float)
            sel, full = selectors(ys, include_buffers=False)
            for name, q in full.items():
                rows.append(dict(check=f"4 simulation {scenario}", variant="oracle", rep=rep, candidate=name,
                                 loglik=loglik(p_true, q), brier=brier(p_true, q)))
            for variant, cands in sel.items():
                for name, q in cands.items():
                    rows.append(dict(check=f"4 simulation {scenario}", variant=variant, rep=rep, candidate=name,
                                     loglik=loglik(ys, q), brier=brier(ys, q)))
            print(f"check 4 {scenario} rep {rep} done", flush=True)

    res = pd.DataFrame(rows)
    os.makedirs(os.path.join("data", "results"), exist_ok=True)
    res.to_csv(os.path.join("data", "results", "fig4_bandwidth_checks.csv"), index=False)

    # ---------------------------------------------------------------- summary: chosen candidate per variant
    def best(g, by):
        return g.loc[g[by].idxmax() if by == "loglik" else g[by].idxmin(), "candidate"]


    summ = (res.groupby(["check", "variant", "rep"])
            .apply(lambda g: pd.Series({"best by log-likelihood": best(g, "loglik"),
                                        "best by Brier": best(g, "brier"),
                                        "best fixed (log-lik)": best(g[g.candidate.str.startswith("fixed")], "loglik"),
                                        "best adaptive (log-lik)": best(g[g.candidate.str.startswith("adaptive")], "loglik")}))
            .reset_index())
    pd.set_option("display.width", 250)
    print(summ.to_string(index=False))
