# Predicting large wildfires from natural ignitions

Which lightning-caused ignitions grow into large fires? This project trains a gradient-boosting classifier (LightGBM) to predict, at the time an ignition is discovered, whether it will reach class F or larger (≥ 1,000 acres). It uses 319,148 natural-cause ignitions in the conterminous United States from 1992–2024, of which 2.04% became large. It is the graduate project for CSCI 547 (Machine Learning).

The full report is the notebook [`GradProject_JR.ipynb`](GradProject_JR.ipynb).

## Approach

- **Data.** Fire Program Analysis fire-occurrence database (FPA FOD), 7th edition, joined to fuel, weather, drought, terrain, suppression access and fire history at each ignition. Every predictor uses only information available at discovery. Containment dates and weather after discovery are excluded because they reveal the outcome.
- **Evaluation.** Training uses 1992–2014 and testing uses 2015–2024. Cross-validation folds are grouped by EPA Level III ecoregion, so a region is never in both the training and the validation fold. The headline metric is the area under the precision–recall curve (PR-AUC) at the true 2% base rate.
- **Feature selection.** Each candidate group of predictors was kept only if it raised the mean cross-validated PR-AUC and improved at least four of five folds. Rejected groups are reported in the notebook's Appendix Table A2.
- **Final model.** 37 predictors (33 numeric, 4 categorical), tuned by a 60-setting random search (Appendix Table A1).

## Repository layout

| Path | Contents |
|---|---|
| `GradProject_JR.ipynb` | Report: data cleaning, feature table, models, results |
| `code/pipeline/` | Scripts that build the final model's inputs, and the tuning search |
| `code/experiments/` | Cross-validation tests behind Appendix Table A2, including rejected predictor groups ([README](code/experiments/README.md)) |
| `data/` | Not committed (about 24 GB), except the small result tables (`*cv_results*.csv`, `gbm_random_search*.csv`) |
| `figures/` | Figure 1a and the script that draws it |
| `environment.yml` | Conda environment (Python 3.12) |

## Reproducing the results

Create the environment, then run every command from the repository root:

```
conda env create -f environment.yml
conda activate CSCI547_GradProject
export FIRE_DATA=/path/to/processed      # folder holding the processed inputs listed below
```

1. **Processed inputs** (in `$FIRE_DATA`, made by the earlier CSCI 502 project from the public sources below):
   - `natural_fire_fuel_ecoregion.gpkg`: natural-cause FPA FOD ignitions tagged with LANDFIRE fuel and EPA ecoregion
   - `fire_occurrence_7th_albers.gpkg`: all 2.66 million FPA FOD records in EPSG:5070, used for fire history
   - `natural_ignition_kde_5.1km_sigma.tif`: natural-ignition density surface
   - `../LF2020_FBFM40_CONUS/CSV_Data/LF2020_FBFM40.csv`: LANDFIRE fuel-model lookup table
2. `python code/pipeline/make_gee_points.py` writes `data/features/fires_for_gee.csv`. Upload it to Earth Engine as the table asset `fires_for_gee`.
3. **Earth Engine** (paste each script into the Code Editor, edit the asset path, run the export tasks, and download the CSVs):
   - `code/pipeline/gee_gridmet_extract.js` → `data/raw/gee_gridmet/gridmet_*.csv`
   - `code/pipeline/gee_erc_percentiles.js` → `data/raw/gee_gridmet/erc_percentiles_1992_2014.tif`
   - `code/pipeline/gee_roads.js` → `data/raw/gee_roads/roads_*.csv`
4. **Local feature builds:**
   - `python code/pipeline/get_fod_attributes.py` downloads FPA FOD-Attributes from Zenodo (fire stations, evacuation time).
   - Download the three LANDFIRE LF2020 topography rasters (Elev, SlpD, Asp) into `data/raw/landfire_topo/`, then `python code/pipeline/landfire_terrain.py`.
   - Download the MTBS burned-area perimeters into `data/raw/mtbs/`, then `python code/pipeline/burn_history.py`.
   - `python code/pipeline/large_fire_history.py`
5. Run the notebook through the feature cell. It writes `data/features/feature_table.csv.gz`.
6. `python code/pipeline/gbm_random_search.py` reruns the hyperparameter search (Appendix Table A1). The notebook then fits the chosen setting and scores it once on the 2015–2024 test years.

## Data sources

| Dataset | Source |
|---|---|
| FPA FOD, 7th edition | https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7 |
| LANDFIRE LF2020 fuel models (FBFM40) | https://www.sciencebase.gov/catalog/item/6a1602c7b66b013d45990b82 |
| LANDFIRE LF2020 topography (elevation, slope, aspect) | https://www.landfire.gov/data/FullExtentDownloads |
| EPA Level III ecoregions | https://www.epa.gov/eco-research/level-iii-and-iv-ecoregions-continental-united-states |
| gridMET and gridMET Drought (through Earth Engine) | https://www.climatologylab.org/gridmet.html |
| FPA FOD-Attributes (Pourmohamad et al., 2024) | https://doi.org/10.5281/zenodo.8381129 |
| Census TIGER/Line roads, 2016 (through Earth Engine) | https://developers.google.com/earth-engine/datasets/catalog/TIGER_2016_Roads |
| MTBS burned-area perimeters | https://www.mtbs.gov |
| NLDAS-2 hourly forcing (tested, not used) | https://disc.gsfc.nasa.gov/datasets/NLDAS_FORA0125_H_2.0/summary |

Code comments and report passages marked *(written by Claude)* were drafted with Claude, Anthropic's AI assistant.
