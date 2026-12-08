// gridMET fire weather and drought at each natural ignition, for the day BEFORE discovery,
// so every value is known when the fire is reported.
// Paste into the Earth Engine Code Editor. Input: the fires_for_gee table asset made by
// code/pipeline/make_gee_points.py. Output: one CSV per year in Google Drive folder "gee_gridmet",
// plus one CSV of local ERC percentiles (1992-2014 climatology, training years only).
// In the Tasks tab, click Run on each export (34 tasks).

var fires = ee.FeatureCollection('projects/wildfire-ml-research/assets/fires_for_gee');   // <- edit
var gridmet = ee.ImageCollection('IDAHO_EPSCOR/GRIDMET');   // daily, 4 km, 1979-present
var drought = ee.ImageCollection('GRIDMET/DROUGHT');       // every 5 days, 4 km
print(drought.first().bandNames());
var SCALE = 4638.3;                                       // gridMET pixel size (m)

// Daily fire weather: energy release component, vapor pressure deficit, wind speed,
// minimum relative humidity, maximum temperature, 100- and 1,000-hour dead fuel moisture
var WX = ['erc', 'vpd', 'vs', 'rmin', 'tmmx', 'fm100', 'fm1000'];
// Drought: Palmer index, 30- and 90-day SPI and EDDI.
// Check the band names first: print(drought.first().bandNames());
var DR = ['pdsi', 'spi30d', 'spi90d', 'eddi30d', 'eddi90d'];

// Sample one year: group fires by discovery date, sample that date's images at those fires
function sampleYear(year) {
  var pts = fires.filter(ee.Filter.eq('year', year));
  var dates = ee.List(pts.aggregate_array('date')).distinct();
  var out = ee.FeatureCollection(dates.map(function (ds) {
    var d = ee.Date(ds);
    var prior = d.advance(-1, 'day');
    var wx = gridmet.filterDate(prior, d).first().select(WX);
    // most recent drought image released before discovery (the product is every 5 days)
    var dr = drought.filterDate(prior.advance(-10, 'day'), d)
      .sort('system:time_start', false).first().select(DR);
    return wx.addBands(dr).sampleRegions({
      collection: pts.filter(ee.Filter.eq('date', ds)),
      properties: ['FOD_ID'], scale: SCALE, geometries: false
    });
  })).flatten();
  Export.table.toDrive({
    collection: out, description: 'gridmet_' + year, folder: 'gee_gridmet',
    fileFormat: 'CSV', selectors: ['FOD_ID'].concat(WX).concat(DR)
  });
}
for (var y = 1992; y <= 2024; y++) { sampleYear(y); }

// Local ERC percentiles (1992-2014) are computed separately in code/pipeline/gee_erc_percentiles.js,
// because reducing ~8,400 daily images times out as a table export.
