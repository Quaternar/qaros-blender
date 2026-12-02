# SPDX-License-Identifier: MIT
"""Downloads and decodes the flood demo's data: elevation from the AWS Terrain Tiles (Terrarium
PNG, no account) and buildings, roads, railway and the river from OpenStreetMap (Overpass API).

Both are cached in the cache folder, so only the first build goes online. Heights are decoded with
Blender's image loader, so this runs inside Blender."""
import json
import math
import os
import time
import urllib.parse
import urllib.request

import bpy
import numpy as np

ZOOM = 14
TILE = 256
TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
# The Terrain Tiles' required attribution for Europe (github.com/tilezen/joerd, docs/attribution.md).
DEM_CREDIT = ("Mapzen Terrain Tiles; produced using Copernicus data and information funded by the European Union"
              " - EU-DEM layers; SRTM and GMTED2010 data courtesy of the U.S. Geological Survey")
OVERPASS_URLS = (  # tried in order: the public instances answer 502/504 when busy
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)
USER_AGENT = "qaros-blender-demo"
EARTH = 40075016.686  # equator length, metres


def log(text):
    print(f"[qaros-flood] {text}", flush=True)


def cache_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "qaros-demo", "ahr-flood")


def fetch(url, path, data=None):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    with open(path + ".part", "wb") as out:
        out.write(payload)
    os.replace(path + ".part", path)
    return path


# --- Web Mercator --------------------------------------------------------------------------------


def world_pixel(lat, lon, zoom=ZOOM):
    """Global pixel coordinates (x right, y down) of a latitude and longitude."""
    n = TILE * 2**zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return x, y


def lat_lon(px, py, zoom=ZOOM):
    n = TILE * 2**zoom
    lon = px / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * py / n))))
    return lat, lon


class Area:
    """A square of `size_m` metres centred on (lat, lon): global pixel window and metres per pixel."""

    def __init__(self, lat, lon, size_m):
        self.lat, self.lon = lat, lon
        self.metres_per_pixel = EARTH * math.cos(math.radians(lat)) / (TILE * 2**ZOOM)
        half = size_m / 2.0 / self.metres_per_pixel
        cx, cy = world_pixel(lat, lon)
        self.x0, self.y0 = cx - half, cy - half
        self.x1, self.y1 = cx + half, cy + half
        self.cx, self.cy = cx, cy
        self.size_m = size_m

    def metres(self, px, py):
        """Local metres, x east and y north, from the centre."""
        return (px - self.cx) * self.metres_per_pixel, (self.cy - py) * self.metres_per_pixel

    def bbox(self):
        """(south, west, north, east) in degrees."""
        north, west = lat_lon(self.x0, self.y0)
        south, east = lat_lon(self.x1, self.y1)
        return south, west, north, east


# --- elevation -----------------------------------------------------------------------------------


def tile_heights(path):
    """Heights in metres of one Terrarium tile, rows top (north) to bottom."""
    image = bpy.data.images.load(path, check_existing=False)
    image.colorspace_settings.name = "Non-Color"
    pixels = np.empty(TILE * TILE * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    rgb = np.rint(pixels.reshape(TILE, TILE, 4)[::-1, :, :3] * 255.0)
    return rgb[..., 0] * 256.0 + rgb[..., 1] + rgb[..., 2] / 256.0 - 32768.0


def heights(area):
    """(heights, origin_x, origin_y): the mosaic of every tile the area touches, global pixel origin."""
    tx0, ty0 = int(area.x0 // TILE), int(area.y0 // TILE)
    tx1, ty1 = int(area.x1 // TILE), int(area.y1 // TILE)
    rows = []
    for ty in range(ty0, ty1 + 1):
        row = []
        for tx in range(tx0, tx1 + 1):
            path = os.path.join(cache_dir(), "tiles", f"{ZOOM}_{tx}_{ty}.png")
            fetch(TILE_URL.format(z=ZOOM, x=tx, y=ty), path)
            row.append(tile_heights(path))
        rows.append(np.concatenate(row, axis=1))
    log(f"elevation: {(tx1 - tx0 + 1) * (ty1 - ty0 + 1)} tiles at zoom {ZOOM}")
    return np.concatenate(rows, axis=0), tx0 * TILE, ty0 * TILE


# --- aerial imagery ------------------------------------------------------------------------------

# Rhineland-Palatinate's 20 cm digital orthophotos (DOP20), open data under the Datenlizenz
# Deutschland - Namensnennung 2.0. Free, no account; the WMS serves Web Mercator (EPSG:3857), the
# demo's own grid, so the image drapes over the terrain with planar UVs and no reprojection.
DOP_URL = "https://geo4.service24.rlp.de/wms/rp_dop20.fcgi"
# dl-de/by-2-0 asks for provider, licence and a note that the data was changed (resampled, draped).
DOP_CREDIT = "©GeoBasis-DE / LVermGeoRP 2026, dl-de/by-2-0 (modified)"
MERCATOR_HALF = math.pi * 6378137.0  # EPSG:3857 x of the antimeridian, metres


def mercator(px, py, zoom=ZOOM):
    """EPSG:3857 metres of global pixel coordinates."""
    n = TILE * 2**zoom
    return px / n * 2 * MERCATOR_HALF - MERCATOR_HALF, MERCATOR_HALF - py / n * 2 * MERCATOR_HALF


def orthophoto(area, size=4096):
    """Path of a size x size JPEG of the area (north up), or None when the service cannot be reached."""
    west, north = mercator(area.x0, area.y0)
    east, south = mercator(area.x1, area.y1)
    params = {
        "SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetMap", "LAYERS": "rp_dop20", "STYLES": "",
        "CRS": "EPSG:3857", "BBOX": f"{west:.2f},{south:.2f},{east:.2f},{north:.2f}",
        "WIDTH": size, "HEIGHT": size, "FORMAT": "image/jpeg",
    }
    path = os.path.join(cache_dir(), f"dop20_{area.lat:.4f}_{area.lon:.4f}_{area.size_m:.0f}_{size}.jpg")
    try:
        fetch(DOP_URL + "?" + urllib.parse.urlencode(params), path)
    except OSError as error:
        log(f"aerial imagery unavailable ({error}); the terrain keeps its plain colours")
        return None
    with open(path, "rb") as f:
        if f.read(3) != b"\xff\xd8\xff":  # a WMS error comes back as XML
            log("aerial imagery: the service answered with an error; the terrain keeps its plain colours")
            os.remove(path)
            return None
    log(f"aerial imagery: {size} x {size} px, {area.size_m / size:.1f} m per pixel")
    return path


# --- OpenStreetMap ---------------------------------------------------------------------------------


def osm(area):
    """Overpass JSON elements (ways with geometry) for buildings, roads, railway and rivers."""
    south, west, north, east = area.bbox()
    box = f"{south:.6f},{west:.6f},{north:.6f},{east:.6f}"
    query = (
        "[out:json][timeout:90];("
        f'way["building"]({box});'
        f'way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential)$"]({box});'
        f'way["railway"="rail"]({box});'
        f'way["waterway"="river"]({box});'
        ");out geom;"
    )
    path = os.path.join(cache_dir(), f"osm_{box.replace(',', '_')}.json")
    data = urllib.parse.urlencode({"data": query}).encode()
    for attempt, url in enumerate(OVERPASS_URLS * 2):
        try:
            fetch(url, path, data=data)
            break
        except OSError as error:  # HTTPError and URLError are OSErrors
            log(f"Overpass {url} failed ({error}); trying the next one")
            time.sleep(2 * attempt)
    else:
        raise RuntimeError("no Overpass instance answered: try again later")
    with open(path, encoding="utf-8") as f:
        elements = json.load(f)["elements"]
    log(f"OpenStreetMap: {len(elements)} ways")
    return elements
