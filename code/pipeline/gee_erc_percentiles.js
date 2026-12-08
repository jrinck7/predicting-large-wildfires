// Local energy release component (ERC) percentiles at each fire, from TRAINING years only
// (1992-2014), so a day's ERC can be expressed as a local percentile without test-year weather.
// Reducing ~8,400 daily images is too slow for a table export, so this runs in two steps:
//   STEP 1: export the percentile image to an asset (image exports are tiled and can run for hours).
//   STEP 2: after that task finishes, set STEP = 2 and run again to export the asset as a GeoTIFF
//           to Drive; Python samples it at each fire.

var STEP = 1;                                                              // <- 1, then 2
var fires = ee.FeatureCollection('projects/wildfire-ml-research/assets/fires_for_gee');
var ASSET = 'projects/wildfire-ml-research/assets/erc_percentiles_1992_2014';
var gridmet = ee.ImageCollection('IDAHO_EPSCOR/GRIDMET');

// gridMET native 4 km grid as plain values (not server objects), so the export dialog can read them
var proj = gridmet.first().select('erc').projection().getInfo();
// gridMET reports its CRS as WKT, so proj.crs is undefined; it is plain lon/lat, so name it directly
var CRS = 'EPSG:4326';
print('native projection', proj, 'export CRS', CRS);
// CONUS box in plain lon/lat; geodesic false keeps it a simple rectangle on the grid
var conus = ee.Geometry.Rectangle([-125, 24.5, -66.5, 49.5], 'EPSG:4326', false);

if (STEP === 1) {
  var ercClim = gridmet.filterDate('1992-01-01', '2015-01-01').select('erc')
    .reduce(ee.Reducer.percentile([50, 80, 90, 95, 97]))
    .toFloat();
  Export.image.toAsset({
    image: ercClim, description: 'erc_percentiles_image', assetId: ASSET,
    region: conus, crs: CRS, crsTransform: proj.transform,
    pyramidingPolicy: { '.default': 'sample' }, maxPixels: 1e10
  });
} else {
  // Sampling all 319k fires in one table export fails ("Computed value is too large"), so export
  // the small percentile image itself (about 1,400 x 600 pixels x 5 bands) as a GeoTIFF on the native
  // grid, and sample it at each fire locally in Python (code/experiments/test_gridmet_features.py).
  var pct = ee.Image(ASSET);
  print('Bands', pct.bandNames());                                            // erc_p50 ... erc_p97
  Export.image.toDrive({
    image: pct, description: 'erc_percentiles_1992_2014', folder: 'gee_gridmet',
    fileNamePrefix: 'erc_percentiles_1992_2014',
    region: conus, crs: CRS, crsTransform: proj.transform, maxPixels: 1e10
  });
}
