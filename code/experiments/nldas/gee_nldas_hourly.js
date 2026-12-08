// NLDAS-2 hourly weather around each natural ignition, for the hour-before-discovery features.
// Paste into the Earth Engine Code Editor. Input: the existing fires_for_gee table asset (no new upload).
// Output: one CSV per year in Google Drive folder "gee_nldas". Download them to data/experiments/gee_nldas/ (same folder
// and layout as code/experiments/nldas/nldas_direct.py; the two give the same values, so years from either can be mixed).
//
// Earth Engine only samples the hourly values. The cutoff at the discovery hour is applied in Python
// (code/experiments/nldas/nldas_features.py), which converts each fire's local discovery time to UTC. Doing the windowing in
// Python keeps the Earth Engine cost low (one 52-image stack per discovery date, not one per fire) and lets
// the windows change later without re-running Earth Engine.
//
// For a fire discovered on local date D, the stack holds the 52 hourly images stamped from
// D-1 04:00 UTC through D+1 07:00 UTC. That covers the 24 hours before any discovery hour on D
// in every conterminous US time zone (UTC-4 to UTC-8), including fires with no discovery time,
// whose cutoff is local midnight, plus the image stamped at the latest possible cutoff.
//
// Columns: FOD_ID, then <VAR>_<hh> for hh = 00..51 (hours after D-1 04:00 UTC). Values are scaled
// integers to keep the files small: T = deg C x 10, RH = % x 10, VPD = kPa x 100, WIND = m/s x 10,
// PR = mm x 100, CAPE = J/kg.
//
// Data notes (checked 2026-12-07): the Earth Engine catalog lists temperature in deg C (upstream NLDAS-2 uses K;
// derive() handles both), pressure in Pa, specific humidity in kg/kg, wind in m/s, precipitation in kg/m2
// per hour. NLDAS-2 non-precipitation fields are NARR (32 km, 3-hourly) interpolated to the 1/8-degree grid
// and to hourly; CAPE is from NARR.
// Time stamps (verified 2026-12-07): system:time_start equals the NASA file label, which marks the END of
// the hour (file A...1800 covers 17-18 UTC). Values matched direct downloads of the same hours for 99-100% of
// entries (max difference 1 in the last scaled digit) and did not match one hour earlier or later.
// code/experiments/nldas/nldas_features.py therefore uses the image stamped at each fire's cutoff, the hour just before it.

var fires = ee.FeatureCollection('projects/wildfire-ml-research/assets/fires_for_gee');   // <- edit
var nldas = ee.ImageCollection('NASA/NLDAS/FORA0125_H002');   // hourly, 0.125 deg, 1979-present
var PROJ = nldas.first().select('temperature').projection();  // sample on the native 1/8-degree grid
var NH = 52;                                                  // hours in each stack
var VARS = ['T', 'RH', 'VPD', 'WIND', 'PR', 'CAPE'];
// 2012 comes from code/experiments/nldas/nldas_direct.py. 2008-2011 and 2013-2024 were submitted first (2-6 min each in
// restricted mode, much faster than the NASA download), so 1992-2007 moved here too.
var YEARS = [1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007];

// Band names in toBands() order: hour 00 (all variables), hour 01, ...
var NAMES = [];
for (var i = 0; i < NH; i++) {
  var hh = (i < 10 ? '0' : '') + i;
  for (var j = 0; j < VARS.length; j++) { NAMES.push(VARS[j] + '_' + hh); }
}

// Fire-weather variables from the NLDAS forcing bands
function derive(img) {
  var t = img.select('temperature');
  var tc = t.subtract(t.gt(150).multiply(273.15));              // deg C whether the band is in K or deg C
  var q = img.select('specific_humidity');                      // kg/kg
  var p = img.select('pressure').divide(1000);                  // Pa -> kPa
  var es = tc.multiply(17.27).divide(tc.add(237.3)).exp().multiply(0.6108);   // saturation vapor pressure
  var e = q.multiply(p).divide(q.multiply(0.378).add(0.622));                 // actual vapor pressure
  var rh = e.divide(es).multiply(100).min(100);
  var vpd = es.subtract(e).max(0);
  var wind = img.select('wind_u').hypot(img.select('wind_v'));
  return ee.Image.cat([
    tc.multiply(10), rh.multiply(10), vpd.multiply(100), wind.multiply(10),
    img.select('total_precipitation').multiply(100), img.select('potential_energy')
  ]).round().toInt32().rename(VARS);
}

// Quick check before exporting: band names and one derived image
print('NLDAS bands', nldas.first().bandNames());
print('Hours in one stack (expect 52)',
  nldas.filterDate(ee.Date('2012-07-01').advance(-20, 'hour'),
    ee.Date('2012-07-01').advance(-20 + NH, 'hour')).size());

function sampleYear(year) {
  var pts = fires.filter(ee.Filter.eq('year', year));
  var dates = ee.List(pts.aggregate_array('date')).distinct();
  var out = ee.FeatureCollection(dates.map(function (ds) {
    var start = ee.Date(ds).advance(-20, 'hour');               // D-1 04:00 UTC
    var stack = nldas.filterDate(start, start.advance(NH, 'hour')).sort('system:time_start')
      .map(derive).toBands().rename(NAMES);           // fails loudly if an hour is missing (not 52 images)
    return stack.sampleRegions({
      collection: pts.filter(ee.Filter.eq('date', ds)),
      properties: ['FOD_ID'], projection: PROJ, geometries: false
    });
  })).flatten();
  Export.table.toDrive({
    collection: out, description: 'nldas_' + year, folder: 'gee_nldas',
    fileFormat: 'CSV', selectors: ['FOD_ID'].concat(NAMES)
  });
}
YEARS.forEach(sampleYear);
