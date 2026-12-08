"""Figure 4 basemap: Natural Earth 1:10m layers and the CONUS outline, projected to EPSG:5070 and
clipped to the map frame, written to one GeoPackage for QGIS.

Inputs:  data/raw/natural_earth/ (downloaded from naciscdn.org, date in DOWNLOADED_ON.txt)
         $FIRE_DATA/ecoregions_l3_albers_nb.gpkg
Output:  data/maps/fig4_basemap.gpkg (layers: ocean, countries, states, lakes, lakes_conus, conus, outside,
         ecoregions). The maps draw only conus, outside (white mask over everything beyond CONUS),
         lakes_conus and ecoregions; ocean, countries and states are kept for reference.
Run from the project root:  python figures/fig4_basemap_layers.py
"""
import os

import geopandas as gpd
from shapely.geometry import box

NE = os.path.join("data", "raw", "natural_earth")
OUT = os.path.join("data", "maps", "fig4_basemap.gpkg")
CRS = "EPSG:5070"

eco = gpd.read_file(os.path.join(os.environ["FIRE_DATA"], "ecoregions_l3_albers_nb.gpkg"), engine="pyogrio")
conus = gpd.GeoDataFrame(geometry=[eco.to_crs(CRS).union_all()], crs=CRS)
xmin, ymin, xmax, ymax = conus.total_bounds
pad = 250_000                                              # frame margin around CONUS (m)
frame = box(xmin - pad, ymin - pad, xmax + pad, ymax + pad)
# clip in geographic coordinates with a generous box first, then project and clip to the frame
geo_clip = gpd.GeoSeries([frame], crs=CRS).to_crs(4326).buffer(5).total_bounds


def load(name, query=None):
    g = gpd.read_file(os.path.join(NE, name, f"{name}.shp"), bbox=tuple(geo_clip))
    if query is not None:
        g = g.query(query)
    return gpd.clip(g.to_crs(CRS), frame)


layers = {
    "ocean": load("ne_10m_ocean"),
    "countries": load("ne_10m_admin_0_countries_lakes", "ADM0_A3 != 'USA'")[["NAME", "geometry"]],
    "states": load("ne_10m_admin_1_states_provinces_lakes", "adm0_a3 == 'USA'")[["name", "postal", "geometry"]],
    "lakes": load("ne_10m_lakes", "scalerank <= 4")[["name", "geometry"]],
    "lakes_conus": gpd.clip(load("ne_10m_lakes", "scalerank <= 4")[["name", "geometry"]], conus),
    "conus": conus,
    # frame minus CONUS: drawn white above the hillshade and surfaces, so both show only inside CONUS
    "outside": gpd.GeoDataFrame(geometry=[frame.difference(conus.geometry.iloc[0])], crs=CRS),
    # Level III ecoregion boundaries (85 regions), dissolved by code, drawn as lines
    "ecoregions": gpd.GeoDataFrame(geometry=eco.to_crs(CRS).dissolve("US_L3CODE").boundary, crs=CRS),
}
if os.path.exists(OUT):
    os.remove(OUT)
for name, g in layers.items():
    g.to_file(OUT, layer=name, driver="GPKG")
    print(name, len(g))
print("frame (EPSG:5070):", [round(v) for v in frame.bounds])
