"""Bandwidth for the predicted-probability surface alone (stand-alone map).

The predicted surface smooths the model's out-of-sample probabilities p_i, not 0/1 outcomes, so it carries less
noise and may support a smaller bandwidth than the K = 160 chosen for the outcome surface. Each fire's p_i is
predicted from the surface built without (a) the fire itself, (b) same-day fires within 100 km, or (c) every
fire within 5, 10 or 25 km. Scores: cross-entropy against p_i (higher is better) and squared error.
Reuses the leave-out machinery of fig4_bandwidth_checks.py. Candidates: adaptive K (env FIG4_KS, default
3,5,7,10,14,20,40,80,160) and the fixed levels. The 25 km buffer is not informative for small kernels (little
weight remains beyond 25 km, so the estimate falls back to the widest level); K is chosen from the
leave-one-out, same-day and 5 and 10 km buffer variants.
Result (2026-12-08): optimum K = 7 to 10 in those four variants; K = 10 used for the stand-alone map.
Output: data/results/fig4_bandwidth_predicted.csv and a summary in the log.
Run from the project root:  python figures/fig4_bandwidth_predicted.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig4_bandwidth_checks as bc  # noqa: E402  (loads the data and the neighbor structures)

bc.KS = [int(k) for k in os.environ.get("FIG4_KS", "3,5,7,10,14,20,40,80,160").split(",")]
sel, _ = bc.selectors(bc.p, include_buffers=True)
rows = [dict(variant=v, candidate=name, cross_entropy=bc.loglik(bc.p, q), sq_error=bc.brier(bc.p, q))
        for v, cands in sel.items() for name, q in cands.items()]
res = pd.DataFrame(rows)
res.to_csv(os.path.join("data", "results", "fig4_bandwidth_predicted.csv"), index=False)

res["d"] = res.groupby("variant").cross_entropy.transform(lambda s: s - s.max())
order = [c for c in res.candidate.unique() if c.startswith("adaptive")] + ["fixed 2 km", "fixed 3 km", "fixed 5 km",
                                                                            "fixed 9 km", "fixed 15 km"]
pd.set_option("display.width", 250)
print(res.pivot(index="variant", columns="candidate", values="d")[order].round(1).to_string())
print(res.loc[res.groupby("variant").cross_entropy.idxmax(), ["variant", "candidate"]].to_string(index=False))
print(res.loc[res.groupby("variant").sq_error.idxmin(), ["variant", "candidate"]].to_string(index=False))
