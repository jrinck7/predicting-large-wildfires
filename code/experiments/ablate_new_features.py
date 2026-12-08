"""Add-one / drop-one evidence for the proposed FOD-Attributes predictors (stations, evacuation, terrain).
Run from the repository root (my_work/Grad Project): python code/experiments/ablate_new_features.py  -> data/results/ablation_cv_results_v2.csv
"""
import sys; sys.argv=["x"]
src=open("code/experiments/test_new_features.py").read()
src=src[:src.index('# ---- Coverage report')] + src[src.index('# ---- Cross-validation'):src.index('res = pd.read_csv(RESULTS)')]
exec(src)
st=["FA_No_FireStation_5_0km","FA_No_FireStation_10_0km","FA_No_FireStation_20_0km"]; ev=["FA_Evacuation"]
te=["FA_Elevation","FA_Slope","FA_TRI_1km","FA_TPI_1km"]; gh=["FA_GHM"]
nor=["FA_pr_Normal","FA_tmmx_Normal","FA_rmin_Normal","FA_vpd_Normal","FA_erc_Normal","FA_fm1000_Normal","FA_Aridity_index"]
P=st+ev+te+gh
runs={"+stations":st, "+evacuation":ev, "+terrain":te, "+GHM":gh, "Q (stations+evac+terrain)":st+ev+te,
      "Q - stations":ev+te, "Q - evacuation":st+te, "Q - terrain":st+ev, "Q + GHM":st+ev+te+gh,
      "Q + SDI":st+ev+te+["FA_SDI"], "Q + normals":st+ev+te+nor}
rows=[]
for k,c in runs.items():
    s=cv_pr_auc(base_num+c); rows.append({"set":k,"mean":s.mean(),**{f"f{i+1}":v for i,v in enumerate(s)}}); print(k, round(s.mean(),4), s.round(4), flush=True)
pd.DataFrame(rows).to_csv("data/results/ablation_cv_results_v2.csv",index=False)
# univariate: large-fire rate by quintile, training years
for c in ["FA_No_FireStation_10_0km","FA_Evacuation","FA_TRI_1km","FA_GHM"]:
    q=pd.qcut(train[c].rank(method="first"),5,labels=False)
    r=train.groupby(q)["LARGE"].mean(); miss=train.loc[train[c].isna(),"LARGE"].mean()
    print(c, "large-fire % by quintile (low->high):", (100*r).round(2).tolist(), "| missing:", round(100*miss,2) if train[c].isna().any() else "-")
for v in sorted(train["FA_Evacuation"].dropna().unique()):
    m=train["FA_Evacuation"]==v; print("evac class",v,"n",m.sum(),"large%",round(100*train.loc[m,"LARGE"].mean(),2))
print("stations10=0 large%", round(100*train.loc[train.FA_No_FireStation_10_0km==0,"LARGE"].mean(),2), "share", round((train.FA_No_FireStation_10_0km==0).mean(),3))
