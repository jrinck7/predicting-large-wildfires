"""Write the 319,148 cleaned natural ignitions as a CSV to upload to Earth Engine as a table asset.

Run from the repository root (my_work/Grad Project):  python code/pipeline/make_gee_points.py
Output: data/features/fires_for_gee.csv  (FOD_ID, latitude, longitude, date, year)
Then in the Earth Engine Code Editor: Assets > New > CSV file (.csv); Earth Engine detects
the latitude / longitude columns. Name the asset fires_for_gee.
"""
import os
import pandas as pd
import pyogrio

data = os.environ["FIRE_DATA"]
df = pyogrio.read_dataframe(os.path.join(data, "natural_fire_fuel_ecoregion.gpkg"), read_geometry=False,
                            columns=["FOD_ID", "LATITUDE", "LONGITUDE", "DISCOVERY_DATE", "FIRE_YEAR",
                                     "US_L3CODE", "FUEL_CLASS"])

# Same cleaning as the notebook: inside CONUS Level III ecoregions, burnable fuel only
non_burnable = [91, 92, 98, 99, 201, 202, 203, 204, -9999]   # NB1, NB2, NB8, NB9, SB1-4, no data
df = df[df["US_L3CODE"].notna() & ~df["FUEL_CLASS"].astype(int).isin(non_burnable)]

out = pd.DataFrame({"FOD_ID": df["FOD_ID"],
                    "latitude": df["LATITUDE"].round(6),
                    "longitude": df["LONGITUDE"].round(6),
                    "date": df["DISCOVERY_DATE"].dt.strftime("%Y-%m-%d"),
                    "year": df["FIRE_YEAR"]})
os.makedirs("data", exist_ok=True)
out.to_csv(os.path.join("data", "features", "fires_for_gee.csv"), index=False)
print(len(out), "fires written")   # expect 319,148
