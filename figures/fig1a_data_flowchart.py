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
W, H = 175, 106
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


# ---------------------------------------------------------------- layout (mm)
# Three columns: a | b | c over d. Every panel's content starts at T, just below its header rule,
# and the lowest element of each column sits at BOTTOM, so tops and bottoms line up across panels.
COLS = [(0, 66), (66, 108), (108, 175)]
HEAD = H - 3                     # top of the header text
RULE = HEAD - 5.5                # header rule
T = RULE - 3                     # top of panel content
BOTTOM = 2.2                     # bottom of the lowest element in each column
GAP = 3.5                        # length of every vertical arrow


def header(x0, x1, y, letter, title):
    ax.text(x0 + 2, y, letter, ha="left", va="top", fontsize=FS + 2, fontweight="bold")
    ax.text(x0 + 6, y - 0.2, title, ha="left", va="top", fontsize=FS + 1, fontweight="bold")
    ax.plot([x0 + 2, x1 - 2], [y - 5.5, y - 5.5], color=INK, lw=0.8)


for (x0, x1), letter, title in zip(COLS, "abc", ["Select fires", "Label and predictors",
                                                  "Split by time and ecoregion"]):
    header(x0, x1, HEAD, letter, title)
# dividers between columns, each with a right-pointing chevron at the header rule
for x, _ in COLS[1:]:
    ax.plot([x, x], [BOTTOM, RULE - 2.2], color=GRID, lw=0.6)
    ax.add_patch(Polygon([(x - 2.2, RULE + 2.2), (x + 1.4, RULE), (x - 2.2, RULE - 2.2)],
                         closed=True, fc=INK, ec="none"))

# ---------------------------------------------------------------- stage 1
x0 = 2
ax.add_patch(Rectangle((x0, T - 17), 62, 17, fc="none", ec=GRID, lw=0.6, ls=(0, (3, 2))))
ax.text(x0 + 1.2, T - 1.2, "Data input", fontsize=FS_SMALL, color="#555555", va="top")
box(x0 + 1.5, T - 15.5, 19, 11, f"Fire records\n{n_raw:,}", size=FS_SMALL)
box(x0 + 21.5, T - 15.5, 19, 11, "LANDFIRE fuel\n30 m", size=FS_SMALL)
box(x0 + 41.5, T - 15.5, 19, 11, "Level III\necoregions (85)", size=FS_SMALL)

qx, qw, qh = 4, 30, 6.5
q_top = T - 17 - GAP
rows = [(q_top - qh, "Natural cause?", n_natural, f"{n_raw - n_natural:,} human\nor unknown"),
        (q_top - qh - 11, "Conterminous US?", n_conus, f"{n_natural - n_conus:,} outside"),
        (q_top - qh - 22, "Burnable fuel?", n_clean, f"{n_conus - n_clean:,} non-burnable")]
MAP_W = 60
poster = plt.imread(POSTER)[..., :3].copy()
# poster pixel coordinates (rows, columns), measured from the 4724 x 3578 px file
bar = poster[2187:2914, 4140][::-1].copy()  # color-bar pixels, low to high
poster[2040:3210, 4060:4640] = 1.0          # remove the poster legend (rebuilt below)
poster[2950:3150, 140:1520] = 1.0           # remove the poster north arrow and scale bar
crop = poster[340:3170, 90:4630]
map_h = MAP_W * crop.shape[0] / crop.shape[1]
map_top = BOTTOM + map_h

arrow(qx + qw / 2, T - 17, qx + qw / 2, q_top)
for j, (y, q, n_keep, n_drop) in enumerate(rows):
    box(qx, y, qw, qh, q)
    arrow(qx + qw, y + qh / 2, qx + qw + 7, y + qh / 2, label="no")
    ax.text(qx + qw + 8, y + qh / 2, n_drop, fontsize=FS_SMALL, va="center", color="#444444")
    y_next = rows[j + 1][0] + qh if j < len(rows) - 1 else map_top + 0.5
    arrow(qx + qw / 2, y, qx + qw / 2, y_next)
    ax.text(qx + qw / 2 + 1, (y + y_next) / 2, f"yes  n = {n_keep:,}", fontsize=FS_SMALL,
            va="center", ha="left")

m1 = axes_mm(3, BOTTOM, MAP_W, map_h)
m1.imshow(crop, interpolation="lanczos")
m1.set_axis_off()
# color bar inset in the empty area south of California and west of Texas
cb = axes_mm(4.5, BOTTOM + 4.0, 16, 1.3)
cb.set_zorder(2)
fig.colorbar(plt.cm.ScalarMappable(norm=LogNorm(0.001, 2.5), cmap=ListedColormap(bar)),
             cax=cb, orientation="horizontal", ticks=[0.001, 0.01, 0.1, 1])
cb.set_xticklabels(["0.001", "", "0.1", "1"])           # 0.01 tick unlabeled: labels would touch
cb.xaxis.set_minor_locator(plt.NullLocator())
cb.tick_params(length=1.2, pad=0.8, labelsize=FS_SMALL - 0.5)
cb.set_title("Ignitions per km²", loc="left", fontsize=FS_SMALL - 0.5, pad=1.5)

# ---------------------------------------------------------------- stage 2
d = axes_mm(76, T - 23.5, 27, 22)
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

# 37 predictors, grouped by source: group name and count, one short line of detail
PRED_GROUPS = [("Fire record", 7, "date, hour, location, owner"),
               ("Maps", 3, "fuel, ecoregion, ignition density"),
               ("Weather and drought", 13, "gridMET, day before"),
               ("Suppression access", 5, "fire stations, roads"),
               ("Terrain", 6, "elevation, slope, ruggedness"),
               ("Fire history", 3, "large fires, past 10 years")]
EXCL_H = 7.5
excl_y = BOTTOM
pb_top, pb_bot = T - 31 - GAP, excl_y + EXCL_H + GAP
ax.add_patch(FancyBboxPatch((68, pb_bot), 38, pb_top - pb_bot, boxstyle="round,pad=0,rounding_size=1",
                            fc="white", ec=INK, lw=0.6))
ax.text(87, pb_top - 4, "37 predictors\nknown at discovery", ha="center", va="center",
        fontsize=FS, fontweight="bold", linespacing=1.1)
ax.plot([70, 104], [pb_top - 8, pb_top - 8], color=GRID, lw=0.5)
row_h = (pb_top - 8 - pb_bot - 1.5) / len(PRED_GROUPS)
for j, (name, n, detail) in enumerate(PRED_GROUPS):
    yy = pb_top - 8 - row_h * (j + 0.5) + 1.2
    ax.text(70, yy, name, fontsize=FS_SMALL, fontweight="bold", va="center")
    ax.text(104, yy, str(n), fontsize=FS_SMALL, fontweight="bold", va="center", ha="right")
    ax.text(70, yy - 2.5, detail, fontsize=FS_SMALL - 0.5, color="#555555", va="center")
arrow(87, T - 31, 87, pb_top)
box(68, excl_y, 38, EXCL_H, "Excluded: fields recorded\nafter discovery", dashed=True, size=FS_SMALL)
arrow(87, pb_bot, 87, excl_y + EXCL_H)

# ---------------------------------------------------------------- stage 3 (top of column 3)
tl_y, tl_x0, tl_x1 = T - 7.5, 112, 171
tl_split = tl_x0 + (tl_x1 - tl_x0) * 23 / 33          # 1992-2014 training, 2015-2024 test
ax.add_patch(Rectangle((tl_x0, tl_y), tl_split - tl_x0, 4, fc="#E4E4E4", ec=INK, lw=0.5))
ax.add_patch(Rectangle((tl_split, tl_y), tl_x1 - tl_split, 4, fc="white", ec=INK, lw=0.5,
                       hatch="//////"))
for xx, yr in [(tl_x0, "1992"), (tl_split, "2015"), (tl_x1, "2024")]:
    ax.text(xx, tl_y - 0.8, yr, ha="center", va="top", fontsize=FS_SMALL)
ax.text((tl_x0 + tl_split) / 2, tl_y + 4.8, "training", ha="center", va="bottom", fontsize=FS_SMALL)
ax.text((tl_split + tl_x1) / 2, tl_y + 4.8, "test", ha="center", va="bottom", fontsize=FS_SMALL)

m3_top = tl_y - 3.8 - GAP
arrow((tl_x0 + tl_split) / 2, tl_y - 3.8, (tl_x0 + tl_split) / 2, m3_top)
M3_W = 58
m3_h = M3_W * (ymax - ymin + 100_000) / (xmax - xmin)
m3 = axes_mm(110 + (63 - M3_W) / 2, m3_top - m3_h, M3_W, m3_h)
eco.plot(ax=m3, color=[FOLD_COLORS[k] for k in eco["fold"]], ec="white", lw=0.25)
map_axes(m3, xmin + 50_000, ymin - 60_000)
m3.set_xlim(xmin, xmax)
m3.set_ylim(ymin - 100_000, ymax)
leg_y = m3_top - m3_h - 3.2
for k, c in enumerate(FOLD_COLORS):
    xx = 112 + k * 6.2
    ax.add_patch(Rectangle((xx, leg_y - 1.1), 3, 2.2, fc=c, ec=INK, lw=0.3))
    ax.text(xx + 3.7, leg_y, str(k + 1), va="center", fontsize=FS_SMALL)
ax.text(144, leg_y, "Folds by ecoregion", va="center", fontsize=FS_SMALL)

# ---------------------------------------------------------------- stage 4 (bottom of column 3)
box_h, fit_h = 11, 17.5
d_head = BOTTOM + fit_h + 3 + 5.5                      # header text top, so the rule sits 3 mm above the boxes
div_y = (leg_y - 1.5 + d_head + 0.5) / 2
# c -> d: same chevron as the column dividers, with the divider broken around it
ax.plot([110, 141.5 - 3.2], [div_y, div_y], color=GRID, lw=0.6)
ax.plot([141.5 + 3.2, 173], [div_y, div_y], color=GRID, lw=0.6)
ax.add_patch(Polygon([(139.3, div_y + 1.8), (143.7, div_y + 1.8), (141.5, div_y - 1.8)],
                     closed=True, fc=INK, ec="none"))
header(108, 175, d_head, "d", "Preprocess")
ax.add_patch(Rectangle((110, BOTTOM), 42, fit_h, fc="none", ec=GRID, lw=0.6, ls=(0, (3, 2))))
ax.text(111, BOTTOM + fit_h - 1.2, "Fit inside each training fold", fontsize=FS_SMALL,
        color="#555555", va="top")
box(111.5, BOTTOM + 1.5, 19, box_h, "Numeric:\nimpute, flag,\nscale", size=FS_SMALL)
box(131.5, BOTTOM + 1.5, 19, box_h, "Categorical:\nimpute,\none-hot", size=FS_SMALL)
arrow(152, BOTTOM + 1.5 + box_h / 2, 156, BOTTOM + 1.5 + box_h / 2)
box(156, BOTTOM + 1.5, 17, box_h, f"{n_clean:,}\nfires to\nmodeling", dashed=True, size=FS_SMALL)


here = Path(__file__).with_suffix("")
fig.savefig(here.with_suffix(".pdf"), dpi=600)
fig.savefig(here.with_suffix(".png"), dpi=600)
print(n_raw, n_natural, n_conus, n_clean, n_large, {k: list(fold_of.values()).count(k) for k in range(5)})
