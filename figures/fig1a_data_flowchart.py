"""Figure 1a: data selection, labeling, splitting and preprocessing.

Panel a shows the ignition-density map from the CSCI 502 project poster
(outputs/natural_ignition_kde_poster.png), cropped to the map; its color bar is
rebuilt from the poster's own color-bar pixels so the scale is unchanged.
All counts and the other panels are computed from the data at run time.

Inputs (read-only):  $FIRE_DATA/natural_fire_fuel_ecoregion.gpkg
                     $FIRE_DATA/ecoregions_l3_albers_nb.gpkg
                     $FIRE_DATA/fire_occurrence_7th_albers.gpkg   (record count only)
Run:  python fig1a_data_flowchart.py   (writes .pdf and .png next to this script)
"""
import os
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyogrio
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
from sklearn.model_selection import GroupKFold

DATA = os.environ.get("FIRE_DATA", "/data/processed")
NON_BURNABLE = [91, 92, 98, 99, 201, 202, 203, 204, -9999]   # NB1, NB2, NB8, NB9, SB1-4, no data
THRESHOLD = "F"                                                # example threshold shown in panel b
POSTER = (Path(__file__).resolve().parents[1] / "CSCI502" / "Projects" / "CSCI502_Project2"
          / "outputs" / "natural_ignition_kde_poster.png")

# ---------------------------------------------------------------- data
n_raw = pyogrio.read_info(os.path.join(DATA, "fire_occurrence_7th_albers.gpkg"))["features"]
fires = gpd.read_file(os.path.join(DATA, "natural_fire_fuel_ecoregion.gpkg"), engine="pyogrio",
                      columns=["FUEL_CLASS", "US_L3CODE", "FIRE_SIZE_CLASS"])
n_natural = len(fires)
fires = fires[fires["US_L3CODE"].notna()]
n_conus = len(fires)
fires = fires[~pd.to_numeric(fires["FUEL_CLASS"]).isin(NON_BURNABLE)]
n_clean = len(fires)

size_counts = fires["FIRE_SIZE_CLASS"].value_counts().reindex(list("ABCDEFG"))
n_large = int(size_counts[THRESHOLD:].sum())

eco = gpd.read_file(os.path.join(DATA, "ecoregions_l3_albers_nb.gpkg"), engine="pyogrio")
gkf = GroupKFold(n_splits=5)
fold_of = {}
for k, (_, test_idx) in enumerate(gkf.split(fires, groups=fires["US_L3CODE"])):
    for code in fires["US_L3CODE"].iloc[test_idx].unique():
        fold_of[code] = k
eco["fold"] = eco["US_L3CODE"].map(fold_of)
xmin, ymin, xmax, ymax = eco.total_bounds

# ---------------------------------------------------------------- style
MM = 1 / 25.4
W, H = 175, 122
FS, FS_SMALL = 7, 6
INK, GRID = "#222222", "#9A9A9A"
FOLD_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#CC79A7"]   # Okabe-Ito
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1], zorder=0)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def axes_mm(x, y, w, h):
    """Inset axes placed in millimetres from the bottom-left corner."""
    return fig.add_axes([x / W, y / H, w / W, h / H], zorder=1)


def box(x, y, w, h, text, dashed=False, size=FS, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1",
                                fc="white", ec=GRID if dashed else INK, lw=0.6,
                                ls=(0, (3, 2)) if dashed else "-"))
    tx = x + w / 2 if align == "center" else x + 1.5
    ax.text(tx, y + h / 2, text, ha=align, va="center", fontsize=size, linespacing=1.2)


def arrow(x0, y0, x1, y1, label=None, label_side="right"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2, y0 + 0.6, label, fontsize=FS_SMALL, ha="center", va="bottom")


def map_axes(a, x0, y0):
    a.set_aspect("equal")
    a.set_axis_off()
    # scale bar, 1,000 km, computed in projected metres (EPSG:5070)
    bar = 1_000_000
    a.plot([x0, x0 + bar], [y0, y0], color=INK, lw=0.8, solid_capstyle="butt")
    for xt in (x0, x0 + bar):
        a.plot([xt, xt], [y0, y0 + 45_000], color=INK, lw=0.6)
    a.text(x0 + bar + 60_000, y0, "1,000 km", ha="left", va="center", fontsize=FS_SMALL - 0.5)


# column boundaries (mm)
COLS = [(0, 66), (66, 108), (108, 146), (146, 175)]
HEAD = H - 4                              # top of the header band
for x, _ in COLS[1:]:
    ax.plot([x, x], [3, HEAD - 11], color=GRID, lw=0.6)
titles = ["Select fires", "Label fires and\nchoose predictors", "Split by time\nand ecoregion",
          "Preprocess"]
for (x0, x1), letter, title in zip(COLS, "abcd", titles):
    ax.text(x0 + 2, HEAD, letter, ha="left", va="top", fontsize=FS + 2, fontweight="bold")
    ax.text(x0 + 6, HEAD - 0.2, title, ha="left", va="top", fontsize=FS + 1, fontweight="bold",
            linespacing=1.1)
    ax.plot([x0 + 2, x1 - 4], [HEAD - 9, HEAD - 9], color=INK, lw=0.8)
# flow between panels: a right-pointing chevron on each divider, at the header rule
for x, _ in COLS[1:]:
    ax.add_patch(Polygon([(x - 2.2, HEAD - 6.8), (x + 1.4, HEAD - 9), (x - 2.2, HEAD - 11.2)],
                         closed=True, fc=INK, ec="none"))

# ---------------------------------------------------------------- stage 1
x0 = 2
ax.add_patch(Rectangle((x0, 88), 62, 17, fc="none", ec=GRID, lw=0.6, ls=(0, (3, 2))))
ax.text(x0 + 1.2, 103.8, "Data input", fontsize=FS_SMALL, color="#555555", va="top")
box(x0 + 1.5, 89.5, 19, 11, f"Fire occurrence\ndatabase\n{n_raw:,} fires", size=FS_SMALL)
box(x0 + 21.5, 89.5, 19, 11, "LANDFIRE\nfuel models\n(30 m raster)", size=FS_SMALL)
box(x0 + 41.5, 89.5, 19, 11, "EPA Level III\necoregions\n(85 regions)", size=FS_SMALL)

qx, qw, qh = 4, 30, 6.5
rows = [(78, "Natural cause?", n_natural, f"{n_raw - n_natural:,} human\nor undetermined"),
        (67, "In the conterminous\nUnited States?", n_conus, f"{n_natural - n_conus:,} outside"),
        (56, "On a burnable\nfuel model?", n_clean, f"{n_conus - n_clean:,} urban, barren,\nwater, snow, slash")]
arrow(qx + qw / 2, 88, qx + qw / 2, rows[0][0] + qh)
for j, (y, q, n_keep, n_drop) in enumerate(rows):
    box(qx, y, qw, qh, q)
    arrow(qx + qw, y + qh / 2, qx + qw + 7, y + qh / 2, label="no")
    ax.text(qx + qw + 8, y + qh / 2, n_drop, fontsize=FS_SMALL, va="center", color="#444444")
    y_next = rows[j + 1][0] + qh if j < len(rows) - 1 else 51.5
    arrow(qx + qw / 2, y, qx + qw / 2, y_next)
    ax.text(qx + qw / 2 + 1, (y + y_next) / 2, f"yes  n = {n_keep:,}", fontsize=FS_SMALL,
            va="center", ha="left")

poster = plt.imread(POSTER)[..., :3].copy()
# poster pixel coordinates (rows, columns), measured from the 4724 x 3578 px file
bar = poster[2187:2914, 4140][::-1].copy()  # color-bar pixels, low to high
poster[2040:3210, 4060:4640] = 1.0          # remove the poster legend (rebuilt below)
poster[2950:3150, 140:1520] = 1.0           # remove the poster north arrow and scale bar
crop = poster[340:3170, 90:4630]

MAP_W = 60
m1 = axes_mm(3, 13.5, MAP_W, MAP_W * crop.shape[0] / crop.shape[1])   # top at ~50 mm
m1.imshow(crop, interpolation="lanczos")
m1.set_axis_off()

cb = axes_mm(12, 10, 40, 1.6)
fig.colorbar(plt.cm.ScalarMappable(norm=LogNorm(0.001, 2.5), cmap=ListedColormap(bar)),
             cax=cb, orientation="horizontal", ticks=[0.001, 0.01, 0.1, 1])
cb.set_xticklabels(["0.001", "0.01", "0.1", "1"])
cb.xaxis.set_minor_locator(plt.NullLocator())
cb.tick_params(length=1.5, pad=1)
ax.text(32, 5.6, "Natural ignitions per km², 1992–2024", ha="center", va="top", fontsize=FS_SMALL)

# ---------------------------------------------------------------- stage 2
d = axes_mm(76, 74, 27, 24)
cls = list("ABCDEFG")
ypos = np.arange(len(cls))[::-1]
large = np.array([c >= THRESHOLD for c in cls])
d.scatter(size_counts.values[~large], ypos[~large], s=10, fc="white", ec=INK, lw=0.6, zorder=3)
d.scatter(size_counts.values[large], ypos[large], s=10, fc=INK, ec=INK, lw=0.6, zorder=3)
d.hlines(ypos, 1_000, size_counts.values, color=GRID, lw=0.5, zorder=2)
d.set_xscale("log")
d.set_xlim(1_000, 400_000)
d.set_xticks([1_000, 10_000, 100_000])
d.set_xticklabels(["1,000", "10,000", "100,000"])
d.set_yticks(ypos)
d.set_yticklabels(cls)
d.set_ylim(-0.6, 6.6)
d.axhline(ypos[cls.index(THRESHOLD)] + 0.5, color=INK, lw=0.6, ls=(0, (3, 2)))
d.text(400_000, ypos[cls.index(THRESHOLD)] + 0.35, f"large: {n_large:,}\n({n_large / n_clean:.1%})",
       ha="right", va="top", fontsize=FS_SMALL)
d.set_xlabel("Fires (logarithmic scale)", fontsize=FS_SMALL, labelpad=1.5)
d.set_ylabel("Final size class", fontsize=FS_SMALL, labelpad=1.5)
for s in ("top", "right"):
    d.spines[s].set_visible(False)

# 37 predictors, grouped by source (count in parentheses); abbreviations are defined in the Figure 1 caption
box(67.5, 13, 39, 49,
    "37 predictors known at discovery\n"
    "Fire record (7): day of year, hour,\n"
    "  location, fire year, land owner,\n"
    "  reporting agency\n"
    "Maps (3): fuel group, Level II\n"
    "  ecoregion, ignition density\n"
    "gridMET, day before discovery (13):\n"
    "  ERC and its local percentile, VPD,\n"
    "  wind, humidity, temperature, 100-\n"
    "  and 1,000-h fuel moisture, drought\n"
    "  (PDSI, SPI, EDDI)\n"
    "Suppression access (5): fire\n"
    "  stations within 5, 10, 20 km;\n"
    "  evacuation time; road density\n"
    "  within 2 km\n"
    "LANDFIRE terrain (6): elevation,\n"
    "  slope, northness; 1 km ruggedness,\n"
    "  topographic position, mean slope\n"
    "Fire history, previous 10 years (3):\n"
    "  large fires and large-fire share\n"
    "  within 25 km; share of area burned", size=FS_SMALL - 0.8, align="left")
arrow(87, 65.5, 87, 62)
box(68, 1.5, 38, 9, "Removed: fields recorded after\ndiscovery (for example,\ncontainment date and time)",
    dashed=True, size=FS_SMALL)
arrow(87, 13, 87, 10.5)

# ---------------------------------------------------------------- stage 3
tl_y, tl_x0, tl_x1 = 92, 112, 142
ax.add_patch(Rectangle((tl_x0, tl_y), 22, 4, fc="#E4E4E4", ec=INK, lw=0.5))
ax.add_patch(Rectangle((tl_x0 + 22, tl_y), tl_x1 - tl_x0 - 22, 4, fc="white", ec=INK, lw=0.5,
                       hatch="//////"))
ax.text(tl_x0, tl_y - 1, "1992", ha="center", va="top", fontsize=FS_SMALL)
ax.text(tl_x1, tl_y - 1, "2024", ha="center", va="top", fontsize=FS_SMALL)
ax.text(tl_x0 + 11, tl_y + 5, "training", ha="center", va="bottom", fontsize=FS_SMALL)
ax.text((tl_x0 + 22 + tl_x1) / 2, tl_y + 5, "test", ha="center", va="bottom", fontsize=FS_SMALL)
ax.text(144, 85.5, "Most recent years\nheld out until\nfinal evaluation", ha="right", va="top",
        fontsize=FS_SMALL)
arrow(tl_x0 + 3, tl_y - 5, tl_x0 + 3, 72)

m3 = axes_mm(109, 46, 36, 25)
eco.plot(ax=m3, color=[FOLD_COLORS[k] for k in eco["fold"]], ec="white", lw=0.25)
map_axes(m3, xmin + 50_000, ymin - 60_000)
for k, c in enumerate(FOLD_COLORS):
    yy = 38 - k * 3.4
    ax.add_patch(Rectangle((112, yy), 3, 2.2, fc=c, ec=INK, lw=0.3))
    ax.text(116.5, yy + 1.1, f"Fold {k + 1}", va="center", fontsize=FS_SMALL)
ax.text(127, 14, "Training fires grouped\nby Level III ecoregion\n(5 folds); no ecoregion\nin two folds",
        ha="center", va="center", fontsize=FS_SMALL)

# ---------------------------------------------------------------- stage 4
ax.add_patch(Rectangle((148, 47), 25, 46, fc="none", ec=GRID, lw=0.6, ls=(0, (3, 2))))
ax.text(149, 91.8, "Fit inside each\ntraining fold", fontsize=FS_SMALL, color="#555555", va="top")
box(149.5, 68, 22, 15, "Numeric:\nmean imputation\nwith missing flag,\nstandardization", size=FS_SMALL)
box(149.5, 50, 22, 15, "Categorical:\nmode imputation,\none-hot encoding", size=FS_SMALL)
arrow(160.5, 47, 160.5, 38)
box(149, 21, 24, 17, f"Feature table\n{n_clean:,} fires\nto model fitting\nand evaluation",
    dashed=True, size=FS_SMALL)

here = Path(__file__).with_suffix("")
fig.savefig(here.with_suffix(".pdf"), dpi=600)
fig.savefig(here.with_suffix(".png"), dpi=600)
print(n_raw, n_natural, n_conus, n_clean, n_large, {k: list(fold_of.values()).count(k) for k in range(5)})
