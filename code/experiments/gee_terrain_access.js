// Terrain and remoteness at each natural ignition, for all 319,148 fires (1992-2024).
// All layers are static, so every value is known at discovery.
// Paste into the Earth Engine Code Editor. Input: the same fires_for_gee table asset used for gridMET.
// Output: 22 CSVs in Google Drive folder "gee_terrain": terrain_YYYY and roads_YYYY for 11 three-year
// blocks. They are separate tasks so a slow road task cannot hold up terrain. Click Run on each task.
//
// terrain_YYYY:
//   ELEV, SLOPE, NORTHNESS  elevation (m), slope (degrees), cos(aspect) at the ignition point (SRTM 30 m)
//   ELEV_MEAN_1KM           mean elevation within 1 km (TPI = ELEV - ELEV_MEAN_1KM, computed in Python)
//   RELIEF_1KM              standard deviation of elevation within 1 km (terrain ruggedness)
//   SLOPE_MEAN_1KM          mean slope within 1 km
//   GHM                     global human modification index, 0-1 (2016)
// roads_YYYY:
//   ROAD_DENS_2KM           share of 30 m cells within 2 km that hold a TIGER 2016 road
//
// Version 2: the first version computed a road distance transform and 1 km focal statistics over whole
// image tiles and timed out. Statistics are now computed only inside a buffer around each fire.

var fires = ee.FeatureCollection('projects/wildfire-ml-research/assets/fires_for_gee');   // <- edit

var dem = ee.Image('USGS/SRTMGL1_003').select('elevation');
var terrain = ee.Terrain.products(dem);
var slope = terrain.select('slope');
var point = dem.rename('ELEV')
  .addBands(slope.rename('SLOPE'))
  .addBands(terrain.select('aspect').multiply(Math.PI / 180).cos().rename('NORTHNESS'))
  .addBands(ee.ImageCollection('CSP/HM/GlobalHumanModification').first().rename('GHM'));
var area = dem.rename('ELEV').addBands(slope.rename('SLOPE'));
var roads = ee.Image(0).byte().paint(ee.FeatureCollection('TIGER/2016/Roads'), 1).rename('ROAD');

var reducer = ee.Reducer.mean().combine(ee.Reducer.stdDev(), '', true);

// Functions defined once, outside the loop (the Code Editor warns about functions made inside loops)
function buffer1km(f) { return f.buffer(1000); }
function buffer2km(f) { return f.buffer(2000); }
function renameTerrain(f) {
  return f.set({
    ELEV_MEAN_1KM: f.get('ELEV_mean'), RELIEF_1KM: f.get('ELEV_stdDev'),
    SLOPE_MEAN_1KM: f.get('SLOPE_mean')
  });
}
function renameRoads(f) { return f.set('ROAD_DENS_2KM', f.get('mean')); }

for (var y = 1992; y <= 2024; y += 3) {
  var pts = fires.filter(ee.Filter.rangeContains('year', y, y + 2));

  // 1) point values (keeps the point geometry), 2) 1 km buffer statistics over the same features
  var withPoint = point.sampleRegions({ collection: pts, properties: ['FOD_ID'], scale: 30, geometries: true });
  var terr = area.reduceRegions({ collection: withPoint.map(buffer1km), reducer: reducer, scale: 30, tileScale: 4 })
    .map(renameTerrain);
  Export.table.toDrive({
    collection: terr, description: 'terrain_' + y, folder: 'gee_terrain', fileFormat: 'CSV',
    selectors: ['FOD_ID', 'ELEV', 'SLOPE', 'NORTHNESS', 'GHM', 'ELEV_MEAN_1KM', 'RELIEF_1KM', 'SLOPE_MEAN_1KM']
  });

  var rd = roads.reduceRegions({ collection: pts.map(buffer2km), reducer: ee.Reducer.mean(), scale: 30, tileScale: 4 })
    .map(renameRoads);
  Export.table.toDrive({
    collection: rd, description: 'roads_' + y, folder: 'gee_terrain', fileFormat: 'CSV',
    selectors: ['FOD_ID', 'ROAD_DENS_2KM']
  });
}
