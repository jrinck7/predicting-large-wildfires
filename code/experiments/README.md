# Experiments

Cross-validation tests behind Appendix Table A2 of the report. Each test scored a candidate group of predictors against the model of that time, using the tuned LightGBM settings, five-fold cross-validation on 1992–2014 fires grouped by Level III ecoregion, and PR-AUC. A group was kept only if the mean PR-AUC rose and at least four of five folds improved.

These scripts are a record of how each decision was made. Each read `data/features/feature_table.csv.gz` as it was when the test ran, so rerunning one against the final 37-predictor table gives different numbers. Their results are committed in `data/results/*cv_results*.csv`.

| Script | Tested | Base | Outcome |
|---|---|---|---|
| `test_gridmet_features.py` | gridMET weather and drought, energy release component percentile | density and year | Kept (23 predictors) |
| `concurrent_ignitions.py`, `test_new_features.py` | Concurrent ignitions; FPA FOD-Attributes groups (fire stations, evacuation time, terrain, human modification, vegetation index, preparedness level, climate normals, suppression difficulty) | 23 | Stations, evacuation time and terrain kept (31) |
| `ablate_new_features.py` | Drop-one and add-one checks on the combined FPA FOD-Attributes set | 31 | Confirmed the three groups |
| `test_roads.py`, `gee_terrain_access.js` | Road density within 2 km (TIGER 2016) | 31 | Kept (32) |
| `large_fire_history_test.py`, `burn_history_test.py`, `history_test_32.py` | Large-fire history within 25 km; MTBS burn history | 31, then 32 | Both kept (35) |
| `test_landfire_terrain.py` | LANDFIRE terrain in place of FPA FOD-Attributes terrain | 35 | Replacement kept (37) |
| `nldas/` | NLDAS-2 hourly weather up to the discovery hour | 37 | Not kept (2 of 5 folds) |

`gee_terrain_access.js` produced the road-density data the model uses. Its SRTM terrain half was abandoned for LANDFIRE, so `code/pipeline/gee_roads.js` keeps only the roads part.
