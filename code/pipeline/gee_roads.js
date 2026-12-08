// Road density around each natural ignition, for all 319,148 fires (1992-2024): ROAD_DENS_2KM, the share of
// 30 m cells within 2 km that hold a TIGER 2016 road. The road map is static, so every value is known at discovery.
// Paste into the Earth Engine Code Editor. Input: the fires_for_gee table asset (code/pipeline/make_gee_points.py).
// Output: 11 CSVs (roads_YYYY, three-year blocks) in Google Drive folder "gee_terrain"; download them into
// data/raw/gee_roads/. Click Run on each task.
//
// This is the roads half of code/experiments/gee_terrain_access.js, which produced data/raw/gee_roads/roads_*.csv.
// Its terrain half (SRTM) was replaced by LANDFIRE terrain (code/pipeline/landfire_terrain.py).
// Statistics are computed only inside a 2 km buffer around each fire (a whole-tile version timed out).

var fires = ee.FeatureCollection('projects/wildfire-ml-research/assets/fires_for_gee');   // <- edit

var roads = ee.Image(0).byte().paint(ee.FeatureCollection('TIGER/2016/Roads'), 1).rename('ROAD');

// Functions defined once, outside the loop (the Code Editor warns about functions made inside loops)
function buffer2km(f) { return f.buffer(2000); }
function renameRoads(f) { return f.set('ROAD_DENS_2KM', f.get('mean')); }

for (var y = 1992; y <= 2024; y += 3) {
  var pts = fires.filter(ee.Filter.rangeContains('year', y, y + 2));

  var rd = roads.reduceRegions({ collection: pts.map(buffer2km), reducer: ee.Reducer.mean(), scale: 30, tileScale: 4 })
    .map(renameRoads);
  Export.table.toDrive({
    collection: rd, description: 'roads_' + y, folder: 'gee_terrain', fileFormat: 'CSV',
    selectors: ['FOD_ID', 'ROAD_DENS_2KM']
  });
}
