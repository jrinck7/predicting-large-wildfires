"""Figure 4 and the stand-alone prediction map, built in QGIS (run inside QGIS: Python console or MCP).

    ROOT = r"C:\\...\\my_work\\Grad Project"     # project folder as seen from Windows
    SCHEME = "log"                                # or "decile"; PRED_TAG optional (stand-alone surface)
    exec(open(ROOT + r"\\figures\\fig4_prediction_map_qgis.py", encoding="utf-8").read())

Inputs (made in the container, run in this order from the project root):
    figures/fig4_prediction_surface.py --k-pred 10
                                        -> data/maps/{pred_large_prob,obs_large_share}_adaptiveK160.tif (Figure 4)
                                           data/maps/pred_large_prob_adaptiveK10.tif (stand-alone map, Figure A1)
    figures/fig4_basemap_layers.py      -> data/maps/fig4_basemap.gpkg
    figures/fig4_hillshade.py           -> data/maps/hillshade_gray_480m.tif (gray relief where not estimated)
    figures/fig4_colorbar.py --scheme S -> figures/fig4_ramp_S.json, figures/fig4_legend_{wide,compact}_S.svg
Outputs: figures/fig4_prediction_map_S.{pdf,png}, figures/prediction_map_standalone_S.{pdf,png},
         figures/fig4_prediction_map_S.qgz (both layouts, editable)
Only the conterminous US is drawn: the hillshade is multiplied over the surfaces (relief through the colors) and
everything beyond the CONUS outline is masked white.
"""
import json
import os
from urllib.parse import quote

from qgis.core import (Qgis, QgsBilinearRasterResampler, QgsColorRampShader, QgsContrastEnhancement,
                       QgsCoordinateReferenceSystem, QgsSingleBandGrayRenderer,
                       QgsFillSymbol, QgsLayoutExporter, QgsLayoutItemLabel, QgsLayoutItemMap,
                       QgsLayoutItemMapGrid, QgsLayoutItemPicture, QgsLayoutItemScaleBar,
                       QgsLayoutItemShape, QgsLayoutMeasurement, QgsLayoutPoint, QgsLayoutSize,
                       QgsLineSymbol, QgsPrintLayout, QgsProject, QgsRasterLayer, QgsRasterShader,
                       QgsRectangle, QgsSingleBandPseudoColorRenderer, QgsTextFormat, QgsUnitTypes,
                       QgsVectorLayer)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QColor, QFont, QPainter

ROOT = globals().get("ROOT", r"C:\Users\jrinc\OneDrive\Desktop\CSCI547\my_work\Grad Project")
MAPS, FIGS = os.path.join(ROOT, "data", "maps"), os.path.join(ROOT, "figures")
TAG = "adaptiveK160"                    # Figure 4, both panels: bandwidth chosen on the observed outcomes
PRED_TAG = globals().get("PRED_TAG", "adaptiveK10")   # stand-alone map: chosen on the predictions themselves
SCHEME = globals().get("SCHEME", "log")
for t in (TAG, PRED_TAG):
    assert os.path.exists(os.path.join(MAPS, f"pred_large_prob_{t}.tif")), t

FONT = "Arial"
INK, FRAME_GRAY, GRID_GRAY = "#333333", "#555555", "#9AA3AB"
WATER = "#D6E4EE"
SURROUND = "#FFFFFF"            # white beyond the CONUS outline
HILL_OPACITY = 0.6
FRAME = QgsRectangle(-2606069, 22048, 2508225, 3272577)          # EPSG:5070: basemap frame, 150 km less over Canada
ASPECT = FRAME.height() / FRAME.width()
MM = QgsUnitTypes.LayoutMillimeters
ramp = json.load(open(os.path.join(FIGS, f"fig4_ramp_{SCHEME}.json")))

project = QgsProject.instance()
project.clear()
project.setCrs(QgsCoordinateReferenceSystem("EPSG:5070"))
# FIG4_K = K renders only Figure 4, both panels at K ignitions per kernel (comparison versions, file suffix _K{K})
FIG4_K = globals().get("FIG4_K")
SUFFIX = f"_K{FIG4_K}" if FIG4_K else ""
project.setFileName(os.path.join(FIGS, f"fig4_prediction_map_{SCHEME}{SUFFIX}.qgz"))


# ---------------------------------------------------------------- layers
def vector(layer, name, **style):
    lyr = QgsVectorLayer(f"{os.path.join(MAPS, 'fig4_basemap.gpkg')}|layername={layer}", name, "ogr")
    assert lyr.isValid(), layer
    sym = (QgsLineSymbol.createSimple(style) if style.pop("_line", False) else QgsFillSymbol.createSimple(style))
    lyr.renderer().setSymbol(sym)
    return lyr


def surface(fname, name):
    lyr = QgsRasterLayer(os.path.join(MAPS, fname), name)
    assert lyr.isValid(), fname
    if ramp["type"] == "log":
        items = [QgsColorRampShader.ColorRampItem(v, QColor(c), "") for v, c in ramp["stops"]]
        lo, hi = ramp["lo"], ramp["hi"]
        fn = QgsColorRampShader(lo, hi)
        fn.setColorRampType(QgsColorRampShader.Interpolated)
    else:                                               # each class colors values up to and including its limit
        items = [QgsColorRampShader.ColorRampItem(v, QColor(c), "") for v, c in ramp["classes"]]
        lo, hi = 0.0, 1.0
        fn = QgsColorRampShader(lo, hi)
        fn.setColorRampType(QgsColorRampShader.Discrete)
    fn.setColorRampItemList(items)
    fn.setClip(False)                                   # values beyond the ends take the end colors
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(fn)
    r = QgsSingleBandPseudoColorRenderer(lyr.dataProvider(), 1, shader)
    r.setClassificationMin(lo)
    r.setClassificationMax(hi)
    lyr.setRenderer(r)
    lyr.resampleFilter().setZoomedInResampler(QgsBilinearRasterResampler())
    lyr.resampleFilter().setZoomedOutResampler(QgsBilinearRasterResampler())
    return lyr


hill_url = quote("https://server.arcgisonline.com/ArcGIS/rest/services/Elevation/World_Hillshade/MapServer/tile/{z}/{y}/{x}",
                 safe=":/")
# relief: hillshade multiplied over the surfaces at low opacity, so terrain shows through the colors;
# the white "outside" mask above it limits both to the conterminous US
hillshade = QgsRasterLayer(f"type=xyz&url={hill_url}&zmin=0&zmax=13", "Esri World Hillshade", "wms")
hillshade.setBlendMode(QPainter.CompositionMode_Multiply)
hillshade.setOpacity(HILL_OPACITY)

land = vector("conus", "CONUS land (white; the hillshade alone shows where not estimated)", color="white",
              outline_style="no")
# gray hillshade basemap under the surfaces (figures/fig4_hillshade.py, LANDFIRE elevation): it shows only where
# the surface is not estimated. Flat ground is mid-gray, unlike Esri's, which is near white there.
hillshade_base = QgsRasterLayer(os.path.join(MAPS, "hillshade_gray_480m.tif"), "Gray hillshade (basemap)")
assert hillshade_base.isValid()
_r = QgsSingleBandGrayRenderer(hillshade_base.dataProvider(), 1)
_ce = QgsContrastEnhancement(hillshade_base.dataProvider().dataType(1))
_ce.setMinimumValue(0)
_ce.setMaximumValue(255)
_ce.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
_r.setContrastEnhancement(_ce)
hillshade_base.setRenderer(_r)
hillshade_base.resampleFilter().setZoomedInResampler(QgsBilinearRasterResampler())
hillshade_base.resampleFilter().setZoomedOutResampler(QgsBilinearRasterResampler())
outside = vector("outside", "Outside CONUS (mask)", color=SURROUND, outline_style="no")
lakes = vector("lakes_conus", "Lakes", color=WATER, outline_color="#8FA9BC", outline_width="0.1")
eco = vector("ecoregions", "Level III ecoregions", _line=True, color=ramp["eco_line"], width="0.12")
eco.setOpacity(1.0)
conus = vector("conus", "CONUS outline", color="0,0,0,0", outline_color=FRAME_GRAY, outline_width="0.22")
pred = surface(f"pred_large_prob_{TAG}.tif", "Predicted")
obs = surface(f"obs_large_share_{TAG}.tif", "Observed")
pred_alone = surface(f"pred_large_prob_{PRED_TAG}.tif", "Predicted (stand-alone)")
if FIG4_K:
    fig4_a = surface(f"pred_large_prob_adaptiveK{FIG4_K}.tif", f"Predicted (K = {FIG4_K})")
    fig4_b = surface(f"obs_large_share_adaptiveK{FIG4_K}.tif", f"Observed (K = {FIG4_K})")
    project.addMapLayers([fig4_a, fig4_b])
else:
    fig4_a, fig4_b = pred, obs                         # final: both panels at K = 160 (like-for-like comparison)

# draw order, top first
for lyr in [conus, eco, lakes, outside, hillshade, pred, pred_alone, obs, hillshade_base, land]:
    project.addMapLayer(lyr)


def stack(surface_layer):
    return [conus, eco, lakes, outside, hillshade, surface_layer, hillshade_base, land]


# ---------------------------------------------------------------- layout helpers
def text_format(size, bold=False, color=INK):
    f = QgsTextFormat()
    font = QFont(FONT)
    font.setBold(bold)
    f.setFont(font)
    f.setSize(size)
    f.setSizeUnit(QgsUnitTypes.RenderPoints)
    f.setColor(QColor(color))
    return f


def place(item, x, y, w=None, h=None):
    item.attemptMove(QgsLayoutPoint(x, y, MM))
    if w is not None:
        item.attemptResize(QgsLayoutSize(w, h, MM))


def label(layout, text, x, y, w, h, size=7, bold=False, color=INK, valign=Qt.AlignTop, halign=Qt.AlignLeft):
    item = QgsLayoutItemLabel(layout)
    item.setText(text)
    if hasattr(item, "setTextFormat"):
        item.setTextFormat(text_format(size, bold, color))
    else:
        font = QFont(FONT, size)
        font.setBold(bold)
        item.setFont(font)
        item.setFontColor(QColor(color))
    item.setVAlign(valign)
    item.setHAlign(halign)
    item.setMargin(0)
    layout.addLayoutItem(item)
    place(item, x, y, w, h)
    return item


def white_box(layout, x, y, w, h, color="255,255,255,235"):
    box = QgsLayoutItemShape(layout)
    box.setShapeType(QgsLayoutItemShape.Rectangle)
    box.setSymbol(QgsFillSymbol.createSimple({"color": color, "outline_style": "no"}))
    layout.addLayoutItem(box)
    place(box, x, y, w, h)
    return box


def map_item(layout, layers, x, y, w, lat_side):
    m = QgsLayoutItemMap(layout)
    m.setCrs(QgsCoordinateReferenceSystem("EPSG:5070"))
    layout.addLayoutItem(m)
    place(m, x, y, w, w * ASPECT)
    m.setLayers(layers)
    m.setKeepLayerSet(True)
    m.zoomToExtent(FRAME)
    m.setFrameEnabled(True)
    m.setFrameStrokeColor(QColor(FRAME_GRAY))
    m.setFrameStrokeWidth(QgsLayoutMeasurement(0.3, MM))
    m.setBackgroundColor(QColor(SURROUND))
    grid = QgsLayoutItemMapGrid("Graticule", m)
    grid.setCrs(QgsCoordinateReferenceSystem("EPSG:4326"))
    grid.setIntervalX(10)
    grid.setIntervalY(10)
    grid.setStyle(QgsLayoutItemMapGrid.FrameAnnotationsOnly)   # ticks and labels on the frame, no lines
    grid.setFrameStyle(QgsLayoutItemMapGrid.ExteriorTicks)
    grid.setFrameWidth(1.0)
    grid.setFramePenSize(0.2)
    grid.setFramePenColor(QColor(FRAME_GRAY))
    for flag, on in [(QgsLayoutItemMapGrid.FrameTop, False), (QgsLayoutItemMapGrid.FrameBottom, True),
                     (QgsLayoutItemMapGrid.FrameLeft, lat_side == QgsLayoutItemMapGrid.Left),
                     (QgsLayoutItemMapGrid.FrameRight, lat_side == QgsLayoutItemMapGrid.Right)]:
        grid.setFrameSideFlag(flag, on)                      # ticks only on the labeled sides
    grid.setBlendMode(0)
    grid.setAnnotationEnabled(True)
    grid.setAnnotationFormat(QgsLayoutItemMapGrid.DecimalWithSuffix)
    grid.setAnnotationPrecision(0)
    grid.setAnnotationTextFormat(text_format(6, color="#555555"))
    grid.setAnnotationFrameDistance(1.0)
    for side in (QgsLayoutItemMapGrid.Left, QgsLayoutItemMapGrid.Right,
                 QgsLayoutItemMapGrid.Top, QgsLayoutItemMapGrid.Bottom):
        grid.setAnnotationDisplay(QgsLayoutItemMapGrid.HideAll, side)
        grid.setAnnotationPosition(QgsLayoutItemMapGrid.OutsideMapFrame, side)
        grid.setAnnotationDirection(QgsLayoutItemMapGrid.Horizontal, side)
        grid.setFrameDivisions(QgsLayoutItemMapGrid.LongitudeOnly if side == QgsLayoutItemMapGrid.Bottom
                               else QgsLayoutItemMapGrid.LatitudeOnly, side)   # ticks only where labeled
    grid.setAnnotationDisplay(QgsLayoutItemMapGrid.LongitudeOnly, QgsLayoutItemMapGrid.Bottom)
    if lat_side is not None:
        grid.setAnnotationDisplay(QgsLayoutItemMapGrid.LatitudeOnly, lat_side)
    m.grids().addGrid(grid)
    m.updateBoundingRect()
    return m


SCALE_BOX_H = 8.6


def scale_and_north(layout, m, x, y, seg_km, box=True):
    """North arrow with an N and a two-segment scale bar, top-left corner at (x, y), on a light gray box."""
    bar_mm = 2 * seg_km * 1000 / (FRAME.width() / m.rect().width())
    box_w = bar_mm + 22                                    # arrow, bar, and the trailing "kilometers" label
    if box:
        white_box(layout, x, y, box_w, SCALE_BOX_H, color="236,236,236,255")
    label(layout, "N", x + 1.0, y + 0.5, 4, 2.6, size=6.5, bold=True, color="#555555", halign=Qt.AlignHCenter)
    arrow = QgsLayoutItemPicture(layout)
    arrow.setPicturePath(":/images/north_arrows/layout_default_north_arrow.svg")
    arrow.setSvgFillColor(QColor("#777777"))
    arrow.setSvgStrokeColor(QColor("#777777"))
    arrow.setLinkedMap(m)
    arrow.setNorthMode(QgsLayoutItemPicture.GridNorth)
    layout.addLayoutItem(arrow)
    place(arrow, x + 1.5, y + 3.1, 3, 4.8)
    sb = QgsLayoutItemScaleBar(layout)
    layout.addLayoutItem(sb)
    sb.setStyle("Single Box")
    sb.setLinkedMap(m)
    sb.applyDefaultSize(QgsUnitTypes.DistanceKilometers)   # resets units and segments, so set them after
    sb.setUnits(QgsUnitTypes.DistanceKilometers)
    sb.setUnitLabel("kilometers")
    sb.setMapUnitsPerScaleBarUnit(1)                       # "label unit multiplier"; QGIS converts m to km itself
    sb.setNumberOfSegmentsLeft(0)
    sb.setNumberOfSegments(2)
    sb.setUnitsPerSegment(seg_km)
    sb.setHeight(1.3)
    sb.setTextFormat(text_format(6))
    sb.setFillColor(QColor(INK)) if hasattr(sb, "setFillColor") else None
    sb.setSegmentSizeMode(Qgis.ScaleBarSegmentSizeMode.Fixed)
    sb.setLabelVerticalPlacement(Qgis.ScaleBarDistanceLabelVerticalPlacement.BelowSegment)
    sb.setBackgroundEnabled(False)
    sb.setFrameEnabled(False)
    sb.setBoxContentSpace(0)
    sb.resizeToMinimumWidth()
    place(sb, x + 6.5, y + 2.0)
    sb.update()
    return box_w


def legend_svg(layout, name, x, y, w):
    pic = QgsLayoutItemPicture(layout)
    pic.setPicturePath(os.path.join(FIGS, name))
    pic.setResizeMode(QgsLayoutItemPicture.Zoom)
    layout.addLayoutItem(pic)
    lw, lh = ramp["legend_wide_mm"] if "wide" in name else ramp["legend_compact_mm"]
    place(pic, x, y, w, w * lh / lw)
    return pic


def new_layout(name, w, h):
    mgr = project.layoutManager()
    old = mgr.layoutByName(name)
    if old:
        mgr.removeLayout(old)
    lay = QgsPrintLayout(project)
    lay.initializeDefaults()
    lay.setName(name)
    lay.pageCollection().page(0).setPageSize(QgsLayoutSize(w, h, MM))
    mgr.addLayout(lay)
    return lay


def export(lay, stem):
    ex = QgsLayoutExporter(lay)
    pdf = QgsLayoutExporter.PdfExportSettings()
    pdf.dpi = 300
    pdf.rasterizeWholeImage = False
    r1 = ex.exportToPdf(os.path.join(FIGS, stem + ".pdf"), pdf)
    img = QgsLayoutExporter.ImageExportSettings()
    img.dpi = 600
    r2 = ex.exportToImage(os.path.join(FIGS, stem + ".png"), img)
    return r1, r2


FOOT_PROJ = ("Projection: North American Datum of 1983 Conus Albers Equal Area Conic (EPSG:5070); ticks every 10°. "
             "Scale and north are approximate away from the central meridian (96°W).")
FOOT_DATA = ("Data sources: Fire Program Analysis fire-occurrence database, 7th edition (USDA Forest Service); LANDFIRE 2020 (fuel, elevation); "
             "gridMET; FPA FOD-Attributes; US Environmental Protection Agency Level III ecoregions; Natural Earth 1:10m "
             "(downloaded 8 December 2026); Esri World Hillshade.")

# ---------------------------------------------------------------- Figure 4: predicted and observed
PW, X0, GAP = 77, 9, 4
PH = PW * ASPECT
fig4 = new_layout("Figure 4", 175, 10 + PH + 32)
for i, (lyr, letter, title, lat) in enumerate([
        (fig4_a, "a", "Predicted probability (gradient boosting)", QgsLayoutItemMapGrid.Left),
        (fig4_b, "b", "Observed proportion", QgsLayoutItemMapGrid.Right)]):
    x = X0 + i * (PW + GAP)
    label(fig4, letter, x, 3, 5, 6, size=9, bold=True)
    label(fig4, title, x + 4.5, 3.4, PW - 4.5, 6, size=8)
    m = map_item(fig4, stack(lyr), x, 10, PW, lat)
    if i == 0:
        map_a = m
# legend row under the panels: one north arrow and scale bar for both panels, then the shared color bar
LEG_Y = 10 + PH + 6
scale_and_north(fig4, map_a, X0, LEG_Y + 4, 500)
LW = ramp["legend_wide_mm"][0]
legend_svg(fig4, f"fig4_legend_wide_{SCHEME}.svg", 175 - X0 - LW, LEG_Y, LW)
label(fig4, FOOT_DATA + "\n" + FOOT_PROJ, X0, 10 + PH + 21, 175 - 2 * X0, 12, size=6, color="#444444")
print("Figure 4:", export(fig4, f"fig4_prediction_map_{SCHEME}{SUFFIX}"))

# ---------------------------------------------------------------- stand-alone predicted map
if not FIG4_K:
    SW = 157
    SH = SW * ASPECT
    TOP = 13                                               # two-line title above the map
    TITLE = ("Predicted probability a natural-cause ignition becomes a large fire (≥ 1,000 acres),\n"
             "conterminous United States, 1992–2024")
    alone = new_layout("Prediction map", 175, TOP + SH + 16)
    label(alone, TITLE, X0, 3.5, SW, 9, size=9, bold=True)
    m = map_item(alone, stack(pred_alone), X0, TOP, SW, QgsLayoutItemMapGrid.Left)
    CW, CH = ramp["legend_compact_mm"]                    # on the surround below Arizona, clear of Texas
    legend_svg(alone, f"fig4_legend_compact_{SCHEME}.svg", X0 + 3, TOP + SH - CH - 2, CW)
    sb_w = 2 * 500 * 1000 / (FRAME.width() / SW) + 22
    scale_and_north(alone, m, X0 + SW - sb_w - 1.5, TOP + SH - SCALE_BOX_H - 1.5, 500)
    label(alone, FOOT_DATA + "\n" + FOOT_PROJ, X0, TOP + SH + 5, SW, 11, size=6, color="#444444")
    print("Stand-alone:", export(alone, f"prediction_map_standalone_{SCHEME}"))

project.write()
print("saved", project.fileName())
