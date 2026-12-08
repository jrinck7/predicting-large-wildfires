"""Download FPA FOD-Attributes (Pourmohamad et al., 2024, ESSD; Zenodo 10.5281/zenodo.8381129) and keep
only the columns that are known at discovery, for the 319,148 cleaned natural ignitions.

Run from the repository root (my_work/Grad Project):  python code/pipeline/get_fod_attributes.py
Output: data/raw/fod_attributes/fod_attributes_selected.csv.gz (FOD_ID + candidate columns), 1992-2020 only
(the dataset is built on FPA FOD 6th edition, which ends in 2020).

Excluded on purpose:
- *_5D_* weather: the window runs from 2 days before to 2 days after ignition (post-discovery information).
- GACC_New fire / New LF / Uncont LF / IMT counts: same-day situation-report counts that can include the fire itself.
- MTBS / ICS-209 IDs, FIRE_SIZE, CONT_*: target leakage.
- Day-of weather (erc, vpd, ...): already in the model from gridMET, sampled the day before discovery.
"""
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

KEEP = [
    # remoteness and suppression access (static)
    "road_county_dis", "road_interstate_dis", "road_common_name_dis", "road_other_dis", "road_state_dis", "road_US_dis",
    "No_FireStation_1.0km", "No_FireStation_5.0km", "No_FireStation_10.0km", "No_FireStation_20.0km",
    "SDI", "Evacuation", "GHM",
    # terrain from the LANDFIRE DEM (static)
    "Elevation", "Slope", "Aspect", "TRI", "TPI", "Elevation_1km", "Slope_1km", "Aspect_1km", "TRI_1km", "TPI_1km",
    # climate normals and aridity (long-term, static)
    "pr_Normal", "tmmx_Normal", "rmin_Normal", "vpd_Normal", "erc_Normal", "fm1000_Normal",
    "Annual_precipitation", "Annual_tempreture", "Aridity_index",
    # vegetation before discovery
    "NDVI-1day", "NDVI_min", "NDVI_max", "NDVI_mean",
    # preparedness level on the discovery date (national; GACC only from 2007)
    "NPL", "GACC_PL",
]

ours = set(pd.read_csv("data/features/fires_for_gee.csv", usecols=["FOD_ID"])["FOD_ID"])
out_dir = os.path.join("data", "raw", "fod_attributes")
os.makedirs(out_dir, exist_ok=True)


def get_year(year):
    """Download one yearly file, keep our fires and the KEEP columns, save a small part file."""
    part = os.path.join(out_dir, f"part_{year}.csv.gz")
    if not os.path.exists(part):                           # parts survive a restart
        name = f"{year}_FPA_FOD_cons.csv"
        path = os.path.join(out_dir, name)
        urllib.request.urlretrieve(f"https://zenodo.org/api/records/8381129/files/{name}/content", path)
        d = pd.read_csv(path, usecols=lambda c: c in ["FOD_ID"] + KEEP, low_memory=False)
        d[d["FOD_ID"].isin(ours)].to_csv(part, index=False)
        os.remove(path)                                    # yearly files are ~150-250 MB each
    print(year, "done", flush=True)
    return pd.read_csv(part)


with ThreadPoolExecutor(max_workers=6) as pool:            # Zenodo serves ~1 MB/s per connection
    parts = list(pool.map(get_year, range(1992, 2021)))

att = pd.concat(parts, ignore_index=True).drop_duplicates("FOD_ID")
att.to_csv(os.path.join(out_dir, "fod_attributes_selected.csv.gz"), index=False)
print(f"{len(att):,} of {len(ours):,} fires matched; columns: {att.shape[1] - 1}")
print(att.describe().T.round(2).to_string())
