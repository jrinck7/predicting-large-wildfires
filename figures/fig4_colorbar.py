"""Figure 4 color scale: one ramp shared by the QGIS raster style and the legend, in two versions.

    python figures/fig4_colorbar.py --scheme log      continuous, logarithmic, 0.05% to 20%
    python figures/fig4_colorbar.py --scheme decile   ten classes; breaks are the deciles of the predicted surface
                                                      (K = 160) at the 319,148 ignitions, so each class holds
                                                      10% of ignitions; the observed panel uses the same breaks
Both use one ramp built in CIELAB (LCh) space: lightness falls linearly from L* 97 to 18 (perceptually even steps,
readable in grayscale and under color-vision deficiency) while hue moves pale yellow -> orange -> red -> dark brown.
Unlike ColorBrewer YlOrRd, whose upper third stays crimson, the hue keeps changing over 2-20%, where most western
cells fall, so differences there stay visible. (Crameri's lajolla has a similar design; the cmcrameri package is
not installed here.)

Writes
    figures/fig4_ramp_{scheme}.json             stops or classes, colors and legend sizes, read by the QGIS script
    figures/fig4_legend_wide_{scheme}.svg       legend below the two panels of Figure 4
    figures/fig4_legend_compact_{scheme}.svg    legend inside the stand-alone map
Text is kept as SVG text in Arial, so QGIS on Windows renders it in the same font as the layout.
Run from the project root.
"""
import argparse
import json
import os

import matplotlib
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser()
ap.add_argument("--scheme", choices=["log", "decile"], required=True)
SCHEME = ap.parse_args().scheme

LO, HI = 0.0005, 0.20                     # log scheme: 0.05% to 20%; values outside take the end colors
LOG_TICKS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
NO_ESTIMATE = "#C6C6C6"                   # not estimated: gray hillshade (flat ground = 198 of 255)
ECO_LINE = "#7A7A7A"                      # ecoregion boundary color (QGIS uses the same)
SURFACE = os.path.join("data", "maps", "pred_large_prob_adaptiveK160.tif")


def lch_ramp(points, n=256):
    """Colormap interpolated in CIELAB LCh between (position, L*, C*, hue in degrees) points; D65 sRGB output."""
    t = np.linspace(0, 1, n)
    P = np.array(points, float)
    L, C, h = (np.interp(t, P[:, 0], P[:, k]) for k in (1, 2, 3))
    a, b = C * np.cos(np.radians(h)), C * np.sin(np.radians(h))
    fy = (L + 16) / 116
    finv = lambda u: np.where(u ** 3 > 0.008856, u ** 3, (u - 16 / 116) / 7.787)
    xyz = np.array([0.95047 * finv(fy + a / 500), finv(fy), 1.08883 * finv(fy - b / 200)])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    lin = M @ xyz
    rgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, None) ** (1 / 2.4) - 0.055)
    return ListedColormap(np.clip(rgb, 0, 1).T)


cmap = lch_ramp([(0, 97, 28, 100), (0.3, 80, 75, 75), (0.55, 62, 85, 48), (0.75, 45, 75, 33), (1, 18, 35, 35)])
here = os.path.dirname(os.path.abspath(__file__))


def pct(v):
    """Probability as a percent label with two significant figures: 0.0012 -> '0.12', 0.034 -> '3.4'."""
    s = f"{100 * v:.2g}"
    return s if "e" not in s else f"{100 * v:.3f}".rstrip("0")


if SCHEME == "log":
    values = np.geomspace(LO, HI, 41)
    colors = [matplotlib.colors.to_hex(cmap((np.log(v) - np.log(LO)) / (np.log(HI) - np.log(LO)))) for v in values]
    spec = {"type": "log", "lo": LO, "hi": HI, "stops": [[float(v), c] for v, c in zip(values, colors)]}
    norm = LogNorm(LO, HI)
    title = "Probability ignition becomes large (%, log scale)"
else:
    d = pd.read_csv(os.path.join("data", "maps", "predictions_oos.csv.gz"), usecols=["x", "y"])
    with rasterio.open(SURFACE) as r:
        at_fires = np.array([v[0] for v in r.sample(zip(d["x"], d["y"]))])
    at_fires = at_fires[np.isfinite(at_fires)]
    raw = np.quantile(at_fires, np.arange(1, 10) / 10)
    breaks = [float(pct(b)) / 100 for b in raw]               # rounded so the legend labels are the class limits
    print("decile breaks (%):", [pct(b) for b in breaks], "from", len(at_fires), "ignitions")
    print("share of ignitions per class:",
          np.round(np.histogram(at_fires, [0] + breaks + [1])[0] / len(at_fires), 3))
    colors = [matplotlib.colors.to_hex(cmap(t)) for t in np.linspace(0, 1, 10)]
    # QGIS discrete shader: each item colors values up to and including its value
    spec = {"type": "decile", "breaks": breaks, "classes": [[b, c] for b, c in zip(breaks + [1.0], colors)]}
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([0] + breaks + [1], 10)
    title = "Probability that an ignition becomes a large fire (%; each class holds 10% of ignitions)"

MM = 1 / 25.4
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "svg.fonttype": "none",
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "xtick.major.size": 2})


def save(fig, path):
    fig.savefig(path, transparent=True)
    plt.close(fig)
    with open(path) as f:
        svg = f.read()
    with open(path, "w") as f:
        f.write(svg.replace("DejaVu Sans", "Arial"))


def bar(fig, rect, labelsize=6.5):
    """Horizontal color bar: log ticks for the log scheme, ten equal boxes labeled at the breaks for deciles."""
    cb = fig.add_axes(rect)
    if SCHEME == "log":
        cbar = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cb, orientation="horizontal",
                            extend="both", extendfrac=0.04, ticks=LOG_TICKS)
        # matplotlib rasterizes a 256-color bar into an embedded PNG, which QGIS resamples into a thin pale line
        # at the edge; drawing the color cells as vector paths (edges in the face color) avoids it
        cbar.solids.set_rasterized(False)
        cbar.solids.set_edgecolor("face")
        cb.set_xticklabels([pct(t) for t in LOG_TICKS])
        cb.xaxis.set_minor_locator(plt.NullLocator())
    else:
        for i, c in enumerate(colors):
            cb.add_patch(Rectangle((i, 0), 1, 1, fc=c, ec="none"))
        cb.set_xlim(0, 10)
        cb.set_ylim(0, 1)
        cb.set_yticks([])
        cb.set_xticks(range(1, 10))
        cb.set_xticklabels([pct(b) if (labelsize >= 6.5 or i % 2 == 0) else "" for i, b in enumerate(breaks)])
    cb.tick_params(labelsize=labelsize, pad=1)
    return cb


def symbols(fig, x, y_swatch, y_line, w, h, na_label="Not estimated"):
    fig.patches.append(Rectangle((x / w, y_swatch / h), 4 / w, 2.2 / h, transform=fig.transFigure,
                                 fc=NO_ESTIMATE, ec="#8C8C8C", lw=0.3))
    fig.text((x + 5) / w, (y_swatch + 1.1) / h, na_label, fontsize=6.5, va="center",
             linespacing=1.1)
    fig.lines.append(matplotlib.lines.Line2D([x / w, (x + 4) / w], [y_line / h, y_line / h],
                                             transform=fig.transFigure, color=ECO_LINE, lw=0.35))
    fig.text((x + 5) / w, y_line / h, "Level III ecoregion", fontsize=6.5, va="center")


# wide legend (Figure 4): title over the bar, the two symbols to the right of the bar
W, H, BAR = 116, 14, 82
fig = plt.figure(figsize=(W * MM, H * MM))
bar(fig, [0, 5.2 / H, BAR / W, 2.4 / H])
fig.text(0, 9.0 / H, title, fontsize=7, va="bottom")
symbols(fig, BAR + 4, 5.3, 2.6, W, H)
save(fig, os.path.join(here, f"fig4_legend_wide_{SCHEME}.svg"))
spec["legend_wide_mm"] = [W, H]

# compact legend (stand-alone map): two-line title, the bar, then the symbols in rows
W, H = 50, (20 if SCHEME == "log" else 23)
fig = plt.figure(figsize=(W * MM, H * MM))
bar(fig, [0.6 / W, 10.4 / H, (W - 3) / W, 2.4 / H], labelsize=6)
compact_title = (title.replace(" (%", "\n(%") if SCHEME == "log" else
                 "Probability that an ignition becomes\na large fire (%; each class holds\n10% of ignitions)")
fig.text(0, 14.0 / H, compact_title, fontsize=7, va="bottom", linespacing=1.15)
symbols(fig, 0.6, 4.0, 1.4, W, H)
save(fig, os.path.join(here, f"fig4_legend_compact_{SCHEME}.svg"))
spec["legend_compact_mm"] = [W, H]

spec.update({"no_estimate": NO_ESTIMATE, "eco_line": ECO_LINE})
with open(os.path.join(here, f"fig4_ramp_{SCHEME}.json"), "w") as f:
    json.dump(spec, f, indent=1)
print(SCHEME, "written")
