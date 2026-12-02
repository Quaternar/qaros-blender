# Ahr valley flash flood: Blender + ANARI terrain simulation demo

A table-top model of the Ahr valley at Altenahr (Germany), the site of the 2021 flash flood, built
from real elevation and map data and streamed live from Blender to the QAROS Visualizer and to
headsets. In a 60 s loop the river rises 8 m, floods the valley floor and the villages, and drains
again. A rescue helicopter circles the valley, survey drones orbit Altenahr, fire engines and
ambulances drive the main road, and storm clouds pass over.

| What the audience sees | What it shows |
|---|---|
| 5 × 5 km of real terrain on the table, 1:4000 | elevation and buildings from open data, built in seconds |
| The river rising through the villages, then draining | a what-if simulation everyone in the room watches at once |
| 1,500 real buildings standing in the water | the impact, house by house, from any angle: lean in |
| Helicopter, drones and vehicles moving | a live, shared operational picture |
| Point at the water or a building, drag | Blender follows; edit the scenario while people watch |

Everything that moves is a whole object (the water, the aircraft, the vehicles, the clouds): QAROS
updates an object's transform cheaply. The model is about 250,000 triangles in 18 objects, 14 of
them moving, and builds in about 3 s.

## Data

| Data | Source | Licence |
|---|---|---|
| Elevation, zoom 14 (~6 m per pixel) | [AWS Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Mapzen Terrarium): EU-DEM, SRTM, GMTED2010 | open data; each source's [attribution](https://github.com/tilezen/joerd/blob/master/docs/attribution.md) required |
| Buildings, roads, railway, river | [OpenStreetMap](https://www.openstreetmap.org/copyright) via the Overpass API | © OpenStreetMap contributors, ODbL |
| Aerial imagery, 4096 × 4096 px (~1.2 m per pixel) | [RLP DOP20](https://lvermgeo.rlp.de/geodaten-geoshop/opendata) orthophotos, WMS `geo4.service24.rlp.de/wms/rp_dop20.fcgi` | ©GeoBasis-DE / LVermGeoRP, [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0); credited as modified (resampled, draped) |

The first build downloads 16 elevation tiles, one Overpass query and one aerial image (about
5 MB) into `%LOCALAPPDATA%\qaros-demo\ahr-flood`; later builds work offline.

- All three sources allow commercial use with attribution. The plinth carries the credit each
  one requires (`DEM_CREDIT`, `DOP_CREDIT` in `flood_data.py`).
- Rendered images, streams and videos need only those credits.
- A saved `.blend` or exported model holds OpenStreetMap-derived data: handed to others, it may
  fall under the ODbL's share-alike terms. Share the scripts (they download the data), not a
  built file.

## How the flood works

- The water is one sheet at the river's level along the valley: the level comes from OSM's river
  line and the lowest ground under it, smoothed, so the sheet falls with the river (about 45 m
  across the model). Under the hills it stays below ground and is hidden.
- The flood moves the sheet up and down: a river flood that follows the valley, not a lake filling,
  at the cost of one transform per frame.
- Its walls sit just inside the plinth: where the water stands above the model's edge they show
  the flood's cross-section.

## Files

| File | What it is |
|---|---|
| `start_flood_demo.py` | starts everything in Blender: builds the model, add-on on, VisGL, **Start streaming**, fit to the volume, play |
| `build_flood_scene.py` | builds the model (terrain, water, buildings, roads, aircraft, vehicles, clouds) |
| `flood_data.py` | downloads and decodes the elevation tiles and the OSM data |

## Start it

Same as the [turbofan demo](../README.md#start-it), with `flood\start_flood_demo.py` in place of
`start_demo.py`. From a build's Visualizer, arguments one per line:

```text
--python
C:\Repos\qaros-blender\demo\flood\start_flood_demo.py
--
--addon-dir
C:\Repos\qaros-blender\blender
--anari-folder
C:\Repos\Quaternar\build\windows-x64-relWithDebInfo\qar-runtime-launcher
```

`--anari-folder` must hold the `anari_library_qaros.dll` of the hub's own build: a hub refuses an
app that loaded another build's QAROS library. When that folder has no `anari_library_visgl.dll`
(an install tree), add `--backend-dir` with a folder that has it.

## Tuning

At the top of `build_flood_scene.py`:

| Constant | Default | |
|---|---|---|
| `CENTRE`, `SIZE_M` | Altenahr, 5000 | any place: the data is fetched for it |
| `GRID` | 280 | terrain cells per side (triangles grow with its square) |
| `VERTICAL` | 1.5 | height exaggeration |
| `FLOOD_PEAK_M` | 8 | flood height above the calm river |
| `LOOP_S` | 60 | length of the cycle |
| `VEHICLE_SIZE` | 10 | vehicles and aircraft are shown this much larger than real |

## Limitations

- **The model must stay small in Blender units.** The add-on's near and far planes (preferences,
  default 0.1 and 100) are in Blender units and do not follow **Fit scene to volume**. A 5 km
  scene fitted into a 1.2 m volume puts a viewer 3 m away about 12,000 units from it, beyond the
  far plane, and nothing is drawn. The model is therefore built at 1:4000.
- The aerial photo is 1.2 m per pixel over 5 km: houses and roads read, cars do not. It
  shows the valley as it is today, not in 2021. If its download fails, the terrain falls back to
  colours per cell (about 18 m) from slope, aspect and height above the river.
- The calm river shows as pools where the elevation data's valley floor lies lower than the
  estimated river level.
