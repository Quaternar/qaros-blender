# SPDX-License-Identifier: MIT
"""The flood demo scene: the Ahr valley at Altenahr (Germany) as a table-top terrain model, flooded
and drained again in a 60 s loop, with a rescue helicopter, survey drones and emergency vehicles.

Built from real data, downloaded on the first build and cached (flood_data.py):
- elevation: AWS Terrain Tiles (Mapzen Terrarium), zoom 14, about 6 m per pixel;
- buildings, roads, railway and the river: OpenStreetMap, © OpenStreetMap contributors, ODbL;
- aerial imagery: RLP DOP20 orthophotos (20 cm), one 4096 px image draped on the terrain,
  ©GeoBasis-DE / LVermGeoRP, dl-de/by-2-0.

Built to stream well, not only to look good:
- everything that moves (the water, the helicopter and its rotors, the drones, the vehicles, the
  storm clouds) moves as whole objects: QAROS updates an object's transform cheaply, while changing
  vertices every frame is expensive;
- the water is one sheet shaped like the river's level along the valley (the river falls about
  45 m across the model): moving it up floods the valley floor the way a river flood does, not
  like a lake filling;
- one image texture: the aerial photo on the terrain (about 1.2 m per pixel); without it (the
  download failed) the terrain is coloured by slope, height above the river and orientation;
  everything else has plain colours;
- about 250,000 triangles in 18 objects, 14 of them moving.

The model is 1:4000 with the heights exaggerated 1.5 times, so it is about 1.25 m wide.

    blender -b --python demo/flood/build_flood_scene.py -- [--save out.blend]

or import it and call `build()` (start_flood_demo.py does)."""
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Vector, kdtree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flood_data  # noqa: E402

CENTRE = (50.515, 6.989)  # Altenahr
SIZE_M = 5000.0
GRID = 280  # terrain cells per side: ~18 m
WATER_GRID = 160
VERTICAL = 1.5  # height exaggeration
MODEL_SCALE = 1.0 / 4000.0  # see the add-on's near/far note in the README
PLINTH_M = 120.0  # plinth depth below the lowest point, metres before exaggeration
EDGE_INSET_M = 2.0  # the water's walls sit inside the terrain's walls, hidden behind them

FPS = 24
LOOP_S = 60
FLOOD_PEAK_M = 8.0  # the 2021 flood rose about 7-10 m at Altenahr
RIVER_FREEBOARD_M = -1.2  # calm water against the estimated river level: the DEM's valley floor is flat
VEHICLE_SIZE = 10.0  # vehicles, helicopter and drones are shown this much larger than real
# The attributions each source requires (flood_data.py, README): two lines on the plinth.
CREDIT = ("Elevation: " + flood_data.DEM_CREDIT + "\n"
          + "Aerial: " + flood_data.DOP_CREDIT
          + "  ·  Buildings, roads, river: © OpenStreetMap contributors (ODbL)")


def log(text):
    print(f"[qaros-flood] {text}", flush=True)


# --- materials ------------------------------------------------------------------------------------

PALETTE = {  # linear colours: VisGL shows them brighter than Blender's Workbench preview
    "meadow": ((0.13, 0.25, 0.06), 0.0, 0.8),
    "forest": ((0.025, 0.08, 0.025), 0.0, 0.9),
    "vineyard": ((0.22, 0.16, 0.07), 0.0, 0.8),
    "field": ((0.17, 0.24, 0.07), 0.0, 0.8),
    "rock": ((0.18, 0.15, 0.12), 0.0, 0.9),
    "plinth": ((0.05, 0.03, 0.02), 0.0, 0.5),
    "water": ((0.015, 0.07, 0.16), 0.0, 0.08),
    "flood": ((0.14, 0.10, 0.05), 0.0, 0.3),  # muddy water at the walls
    "wall": ((0.86, 0.84, 0.78), 0.0, 0.7),
    "roof_red": ((0.45, 0.12, 0.08), 0.0, 0.6),
    "roof_slate": ((0.12, 0.13, 0.15), 0.0, 0.5),
    "roof_grey": ((0.38, 0.38, 0.40), 0.0, 0.6),
    "road": ((0.16, 0.16, 0.17), 0.0, 0.7),
    "rail": ((0.28, 0.22, 0.18), 0.3, 0.6),
    "fire_red": ((0.75, 0.04, 0.03), 0.0, 0.4),
    "white": ((0.92, 0.92, 0.92), 0.0, 0.4),
    "rescue_yellow": ((0.95, 0.70, 0.02), 0.0, 0.35),
    "dark": ((0.04, 0.04, 0.05), 0.2, 0.5),
    "glass": ((0.10, 0.16, 0.22), 0.0, 0.1),
    "blue_light": ((0.05, 0.25, 1.0), 0.0, 0.3),
    "drone": ((0.20, 0.21, 0.23), 0.3, 0.4),
    "cloud": ((0.16, 0.17, 0.19), 0.0, 1.0),
    "brass": ((0.80, 0.60, 0.30), 1.0, 0.3),
    "engraving": ((0.05, 0.04, 0.03), 0.0, 0.6),
}
EMISSIVE = {"blue_light": 6.0}


def materials():
    mats = {}
    for name, (colour, metallic, roughness) in PALETTE.items():
        mat = bpy.data.materials.new(name)
        if bpy.app.version < (5, 0, 0):
            mat.use_nodes = True
        node = mat.node_tree.nodes["Principled BSDF"]
        node.inputs["Base Color"].default_value = (*colour, 1.0)
        node.inputs["Metallic"].default_value = metallic
        node.inputs["Roughness"].default_value = roughness
        if name in EMISSIVE:
            node.inputs["Emission Color"].default_value = (*colour, 1.0)
            node.inputs["Emission Strength"].default_value = EMISSIVE[name]
        mat.diffuse_color = (*colour, 1.0)
        mats[name] = mat
    return mats


def mesh_object(name, verts, faces, face_materials, mat_names, mats, parent, smooth=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(v) for v in verts], [], [tuple(f) for f in faces])
    for key in mat_names:
        mesh.materials.append(mats[key])
    if face_materials is not None:
        mesh.polygons.foreach_set("material_index", np.asarray(face_materials, dtype=np.int32))
    mesh.polygons.foreach_set("use_smooth", np.full(len(mesh.polygons), smooth, dtype=bool))
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    bpy.context.scene.collection.objects.link(obj)
    return obj


# --- terrain --------------------------------------------------------------------------------------


class Terrain:
    """Heights on a GRID x GRID cell lattice over the area, metres, and bilinear lookups."""

    def __init__(self, area, heights, ox, oy):
        self.area = area
        n = GRID + 1
        px = np.linspace(area.x0, area.x1, n) - ox
        py = np.linspace(area.y0, area.y1, n) - oy
        gx, gy = np.meshgrid(px, py)  # rows north -> south
        self.z = bilinear(heights, gx, gy)
        self.base = float(self.z.min())
        half = SIZE_M / 2.0
        self.xs = np.linspace(-half, half, n)
        self.ys = np.linspace(half, -half, n)  # row 0 is north

    def height(self, x, y):
        """Terrain height (metres, unexaggerated) at local x east, y north."""
        half = SIZE_M / 2.0
        cx = (np.asarray(x) + half) / SIZE_M * GRID
        cy = (half - np.asarray(y)) / SIZE_M * GRID
        return bilinear(self.z, np.clip(cx, 0, GRID), np.clip(cy, 0, GRID))

    def zed(self, metres):
        """Model height of a terrain height in metres."""
        return (np.asarray(metres) - self.base + PLINTH_M) * VERTICAL


def bilinear(grid, x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x0 = np.clip(np.floor(x).astype(int), 0, grid.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, grid.shape[0] - 2)
    fx, fy = x - x0, y - y0
    a = grid[y0, x0] * (1 - fx) + grid[y0, x0 + 1] * fx
    b = grid[y0 + 1, x0] * (1 - fx) + grid[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


# --- river ----------------------------------------------------------------------------------------


class River:
    """The river's water level along its course, from OSM's river line and the terrain under it."""

    def __init__(self, terrain, elements):
        points = []
        for way in elements:
            if way.get("tags", {}).get("waterway") != "river":
                continue
            line = [local(terrain.area, node) for node in way["geometry"]]
            # Outside the model the terrain lookup clamps to its edge: those points would read hills.
            points.extend(p for p in densify(line, 12.0) if inside(*p, 20))
        if not points:
            raise RuntimeError("OpenStreetMap has no river in the area")
        pts = np.array(points)
        # The DEM smooths the narrow river bed: take the lowest ground within 15 m.
        offsets = [(dx, dy) for dx in (-15, 0, 15) for dy in (-15, 0, 15)]
        ground = np.min([terrain.height(pts[:, 0] + dx, pts[:, 1] + dy) for dx, dy in offsets], axis=0)
        self.tree = kdtree.KDTree(len(pts))
        for i, (x, y) in enumerate(pts):
            self.tree.insert((x, y, 0.0), i)
        self.tree.balance()
        self.points = pts
        # Smooth along the river: the level of each point is the mean of its 25 nearest.
        self.level = np.array([np.mean([ground[j] for _co, j, _d in self.tree.find_n((x, y, 0.0), 25)]) for x, y in pts])
        log(f"river: {len(pts)} points, level {self.level.min():.0f}-{self.level.max():.0f} m")

    def level_at(self, x, y):
        """Water level (metres) at local (x, y): inverse-distance mean of the nearest river points."""
        found = self.tree.find_n((x, y, 0.0), 6)
        weights = np.array([1.0 / (d + 1.0) for _co, _i, d in found])
        levels = np.array([self.level[i] for _co, i, _d in found])
        return float((weights * levels).sum() / weights.sum())


def local(area, node):
    px, py = flood_data.world_pixel(node["lat"], node["lon"])
    return area.metres(px, py)


def densify(line, step):
    out = []
    for (x0, y0), (x1, y1) in zip(line, line[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        for k in range(n):
            out.append((x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n))
    if line:
        out.append(line[-1])
    return out


def inside(x, y, margin=0.0):
    half = SIZE_M / 2.0 - margin
    return -half <= x <= half and -half <= y <= half


# --- terrain mesh ---------------------------------------------------------------------------------


def build_terrain(terrain, river, mats, parent):
    n = GRID + 1
    gx, gy = np.meshgrid(terrain.xs, terrain.ys)
    z = terrain.zed(terrain.z)
    verts = np.stack([gx.ravel(), gy.ravel(), z.ravel()], axis=1)
    index = np.arange(n * n).reshape(n, n)
    faces = np.stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()], axis=1)

    # Per face: slope, aspect and height above the river decide the colour.
    cell = SIZE_M / GRID
    zc = terrain.z
    dzdx = ((zc[:-1, 1:] + zc[1:, 1:]) - (zc[:-1, :-1] + zc[1:, :-1])) / (2 * cell)
    dzdy = ((zc[:-1, :-1] + zc[:-1, 1:]) - (zc[1:, :-1] + zc[1:, 1:])) / (2 * cell)  # rows run south
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    facing_south = dzdy > 0.15  # ground rises to the north: the slope faces south
    centre_h = (zc[:-1, :-1] + zc[1:, 1:]) / 2
    cx = (gx[:-1, :-1] + gx[1:, 1:]) / 2
    cy = (gy[:-1, :-1] + gy[1:, 1:]) / 2
    above = centre_h - np.vectorize(river.level_at)(cx, cy)
    names = ["forest", "meadow", "vineyard", "field", "rock"]
    kind = np.zeros(slope.shape, dtype=np.int32)  # forest
    kind[(above < 7) & (slope < 14)] = 1
    kind[facing_south & (slope > 14) & (slope < 40) & (above > 6) & (above < 200)] = 2
    kind[(slope < 9) & (above > 140)] = 3
    kind[slope > 40] = 4
    photo = flood_data.orthophoto(terrain.area)
    if photo:
        obj = mesh_object("Terrain", verts, faces, None, ["aerial"], {"aerial": photo_material(photo)}, parent, smooth=True)
        drape_uvs(obj, verts)
    else:
        obj = mesh_object("Terrain", verts, faces, kind.ravel(), names, mats, parent, smooth=True)
    build_plinth(terrain, mats, parent)
    return obj


def photo_material(path):
    """Principled material showing the aerial image on Base Color (matte: fields and forest)."""
    mat = bpy.data.materials.new("aerial")
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Roughness"].default_value = 0.9
    image = tree.nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(path, check_existing=True)
    image.extension = "EXTEND"
    tree.links.new(image.outputs["Color"], shader.inputs["Base Color"])
    mat.diffuse_color = (0.08, 0.12, 0.05, 1.0)
    return mat


def drape_uvs(obj, verts):
    """Planar UVs, image north up: u east, v north over the model's square."""
    mesh = obj.data
    half = SIZE_M / 2.0
    uv = np.stack([(verts[:, 0] + half) / SIZE_M, (verts[:, 1] + half) / SIZE_M], axis=1)
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    layer = mesh.uv_layers.new(name="Aerial")
    layer.data.foreach_set("uv", uv[corners].astype(np.float32).ravel())


def build_plinth(terrain, mats, parent):
    """Walls from the terrain's edge down to the base, and the base."""
    n = GRID + 1
    z = terrain.zed(terrain.z)
    edges = [
        [(terrain.xs[i], terrain.ys[0], z[0, i]) for i in range(n)],  # north, west -> east
        [(terrain.xs[-1], terrain.ys[j], z[j, -1]) for j in range(n)],  # east, north -> south
        [(terrain.xs[i], terrain.ys[-1], z[-1, i]) for i in reversed(range(n))],  # south, east -> west
        [(terrain.xs[0], terrain.ys[j], z[j, 0]) for j in reversed(range(n))],  # west, south -> north
    ]
    verts, faces = [], []
    for edge in edges:
        for (x0, y0, z0), (x1, y1, z1) in zip(edge, edge[1:]):
            k = len(verts)
            verts += [(x0, y0, z0), (x0, y0, 0.0), (x1, y1, 0.0), (x1, y1, z1)]
            faces.append((k, k + 1, k + 2, k + 3))
    half = SIZE_M / 2.0
    k = len(verts)
    verts += [(-half, -half, 0.0), (-half, half, 0.0), (half, half, 0.0), (half, -half, 0.0)]
    faces.append((k, k + 1, k + 2, k + 3))
    return mesh_object("Plinth", verts, faces, None, ["plinth"], mats, parent)


# --- water ----------------------------------------------------------------------------------------


def build_water(terrain, river, mats, parent):
    """A sheet at the river's level everywhere (under the hills it stays below ground), with walls
    down to the base just inside the plinth's walls: where the flood stands above the model's edge
    they show its cross-section."""
    m = WATER_GRID + 1
    half = SIZE_M / 2.0 - EDGE_INSET_M
    xs = np.linspace(-half, half, m)
    ys = np.linspace(half, -half, m)
    level = np.array([[river.level_at(x, y) for x in xs] for y in ys]) + RIVER_FREEBOARD_M
    z = terrain.zed(level)
    gx, gy = np.meshgrid(xs, ys)
    verts = list(np.stack([gx.ravel(), gy.ravel(), z.ravel()], axis=1))
    index = np.arange(m * m).reshape(m, m)
    faces = list(np.stack([index[:-1, :-1].ravel(), index[1:, :-1].ravel(), index[1:, 1:].ravel(), index[:-1, 1:].ravel()], axis=1))
    mat_index = [0] * len(faces)
    rims = [index[0, :], index[:, -1], index[-1, ::-1], index[::-1, 0]]
    for rim in rims:
        for a, b in zip(rim, rim[1:]):
            k = len(verts)
            va, vb = verts[a], verts[b]
            verts += [(va[0], va[1], 1.0), (vb[0], vb[1], 1.0)]  # down to just above the base
            faces.append((a, k, k + 1, b))
            mat_index.append(1)
    obj = mesh_object("Flood water", verts, faces, mat_index, ["water", "flood"], mats, parent)
    flood_cycle(obj)
    return obj


def flood_cycle(water):
    """Calm, rise to the peak, hold, recede, calm: the first and last keys match, so it loops."""
    keys = [(0, 0.0), (6, 0.0), (28, FLOOD_PEAK_M), (36, FLOOD_PEAK_M), (54, 0.0), (LOOP_S, 0.0)]
    for seconds, metres in keys:
        water.location.z = metres * VERTICAL
        water.keyframe_insert("location", index=2, frame=1 + seconds * FPS)


# --- town -----------------------------------------------------------------------------------------


def build_buildings(terrain, elements, mats, parent):
    bm = bmesh.new()
    roofs = ["roof_red", "roof_slate", "roof_grey"]
    count = 0
    for way in elements:
        tags = way.get("tags", {})
        if "building" not in tags or "geometry" not in way:
            continue
        ring = [local(terrain.area, node) for node in way["geometry"]]
        if len(ring) > 2 and ring[0] == ring[-1]:
            ring = ring[:-1]
        if len(ring) < 3 or not all(inside(x, y, 10) for x, y in ring):
            continue
        area2 = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]))
        if abs(area2) < 2.0:
            continue
        if area2 < 0:
            ring.reverse()
        height = building_height(tags)
        ground = terrain.height(np.array([p[0] for p in ring]), np.array([p[1] for p in ring]))
        base = float(terrain.zed(ground.min() - 2.0))
        top = float(terrain.zed(ground.max())) + height * VERTICAL
        bottom_verts = [bm.verts.new((x, y, base)) for x, y in ring]
        top_verts = [bm.verts.new((x, y, top)) for x, y in ring]
        roof = 1 + (way["id"] % 3)
        try:
            cap = bm.faces.new(top_verts)
            cap.material_index = roof
        except ValueError:
            continue
        for i in range(len(ring)):
            j = (i + 1) % len(ring)
            try:
                side = bm.faces.new((bottom_verts[i], bottom_verts[j], top_verts[j], top_verts[i]))
                side.material_index = 0
            except ValueError:
                pass
        count += 1
    mesh = bpy.data.meshes.new("Buildings")
    bm.to_mesh(mesh)
    bm.free()
    for key in ["wall", *roofs]:
        mesh.materials.append(mats[key])
    obj = bpy.data.objects.new("Buildings", mesh)
    obj.parent = parent
    bpy.context.scene.collection.objects.link(obj)
    log(f"buildings: {count}")
    return obj


def building_height(tags):
    for key in ("height", "building:height"):
        try:
            return float(tags[key].split()[0])
        except (KeyError, ValueError, IndexError):
            pass
    try:
        return float(tags["building:levels"]) * 3.0 + 2.0
    except (KeyError, ValueError):
        return 4.0 if tags.get("building") in {"garage", "shed", "roof", "carport"} else 8.0


ROAD_WIDTH = {"motorway": 14, "trunk": 12, "primary": 10, "secondary": 9, "tertiary": 8, "unclassified": 6, "residential": 6}


def ribbon(bm, line, width, z_of, material):
    if len(line) < 2:
        return
    left, right = [], []
    for i, (x, y) in enumerate(line):
        ax, ay = line[max(i - 1, 0)]
        bx, by = line[min(i + 1, len(line) - 1)]
        dx, dy = bx - ax, by - ay
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length * width / 2, dx / length * width / 2
        z = z_of(x, y)
        left.append(bm.verts.new((x + nx, y + ny, z)))
        right.append(bm.verts.new((x - nx, y - ny, z)))
    for i in range(len(line) - 1):
        face = bm.faces.new((left[i], right[i], right[i + 1], left[i + 1]))
        face.material_index = material


def build_roads(terrain, elements, mats, parent):
    bm = bmesh.new()

    def z_of(x, y):
        return float(terrain.zed(terrain.height(x, y))) + 1.5 * VERTICAL

    for way in elements:
        tags = way.get("tags", {})
        kind = tags.get("highway")
        rail = tags.get("railway") == "rail"
        if (kind not in ROAD_WIDTH and not rail) or "geometry" not in way:
            continue
        line = [p for p in densify([local(terrain.area, n) for n in way["geometry"]], 15.0) if inside(*p, 5)]
        if tags.get("bridge") or tags.get("tunnel"):
            continue  # draped on the ground a bridge dips into the valley and a tunnel climbs the hill
        ribbon(bm, line, 5.0 if rail else ROAD_WIDTH[kind] * 1.4, z_of, 1 if rail else 0)
    mesh = bpy.data.meshes.new("Roads")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mats["road"])
    mesh.materials.append(mats["rail"])
    obj = bpy.data.objects.new("Roads and railway", mesh)
    obj.parent = parent
    bpy.context.scene.collection.objects.link(obj)
    return obj


def main_road(terrain, elements):
    """The longest chain of primary road ways, as local points: where the vehicles drive."""
    ways = []
    for way in elements:
        if way.get("tags", {}).get("highway") == "primary" and "geometry" in way and not way["tags"].get("tunnel"):
            ways.append([local(terrain.area, n) for n in way["geometry"]])
    if not ways:
        return None

    def key(p):
        return (round(p[0], 0), round(p[1], 0))

    chain = max(ways, key=path_length)
    ways.remove(chain)
    grown = True
    while grown:
        grown = False
        for way in list(ways):
            for candidate in (way, way[::-1]):
                if key(candidate[0]) == key(chain[-1]):
                    chain = chain + candidate[1:]
                elif key(candidate[-1]) == key(chain[0]):
                    chain = candidate[:-1] + chain
                else:
                    continue
                ways.remove(way)
                grown = True
                break
    return [p for p in densify(chain, 10.0) if inside(*p, 40)]


def path_length(line):
    return sum(math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(line, line[1:]))


# --- vehicles -------------------------------------------------------------------------------------


def parts_object(name, parts, mats, parent):
    """An object from boxes and cylinders: parts = [(kind, centre, size, material, rotation_z)]."""
    bm = bmesh.new()
    keys = []
    for kind, centre, size, material, *rest in parts:
        before = set(bm.faces)
        from mathutils import Euler, Matrix

        rot = Euler(rest[0] if rest else (0, 0, 0)).to_matrix().to_4x4()
        matrix = Matrix.Translation(centre) @ rot @ Matrix.Diagonal((*size, 1.0))
        if kind == "box":
            bmesh.ops.create_cube(bm, size=1.0, matrix=matrix)
        elif kind == "cyl":
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.5, radius2=0.5, depth=1.0, matrix=matrix)
        elif kind == "ball":
            bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=10, radius=0.5, matrix=matrix)
        if material not in keys:
            keys.append(material)
        for face in set(bm.faces) - before:
            face.material_index = keys.index(material)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for key in keys:
        mesh.materials.append(mats[key])
    obj = bpy.data.objects.new(name, mesh)
    obj.parent = parent
    bpy.context.scene.collection.objects.link(obj)
    return obj


def fire_truck(name, mats, parent):
    s = VEHICLE_SIZE
    return parts_object(name, [
        ("box", (0, 0, 1.6 * s), (8.0 * s, 2.5 * s, 2.4 * s), "fire_red"),
        ("box", (3.2 * s, 0, 2.2 * s), (1.6 * s, 2.52 * s, 1.0 * s), "glass"),
        ("box", (-0.5 * s, 0, 2.95 * s), (5.5 * s, 2.0 * s, 0.3 * s), "white"),
        ("box", (2.6 * s, 0, 3.0 * s), (0.4 * s, 1.6 * s, 0.25 * s), "blue_light"),
        ("box", (0, 0, 0.5 * s), (7.0 * s, 2.3 * s, 0.6 * s), "dark"),
    ], mats, parent)


def ambulance(name, mats, parent):
    s = VEHICLE_SIZE
    return parts_object(name, [
        ("box", (0, 0, 1.5 * s), (6.0 * s, 2.2 * s, 2.3 * s), "white"),
        ("box", (-0.2 * s, 0, 1.4 * s), (6.02 * s, 2.22 * s, 0.35 * s), "fire_red"),
        ("box", (2.4 * s, 0, 2.0 * s), (1.0 * s, 2.24 * s, 0.9 * s), "glass"),
        ("box", (2.0 * s, 0, 2.75 * s), (0.4 * s, 1.4 * s, 0.25 * s), "blue_light"),
        ("box", (0, 0, 0.45 * s), (5.2 * s, 2.0 * s, 0.5 * s), "dark"),
    ], mats, parent)


def drive(vehicle, road, terrain, start, speed, step=6):
    """Keys the vehicle along the road and back, a closed tour, starting `start` (0..1) along it."""
    tour = road + road[::-1]
    lengths = np.concatenate([[0.0], np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(tour, tour[1:])])])
    total = lengths[-1]
    frames = list(range(1, LOOP_S * FPS + 2, step))
    laps = max(1, round(speed * LOOP_S / total))  # whole laps per loop, so it loops seamlessly
    yaws = []
    for frame in frames:
        t = ((frame - 1) / (LOOP_S * FPS) * laps + start) % 1.0
        d = t * total
        i = min(int(np.searchsorted(lengths, d, side="right")) - 1, len(tour) - 2)
        a, b = tour[i], tour[i + 1]
        f = (d - lengths[i]) / max(lengths[i + 1] - lengths[i], 1e-6)
        x, y = a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        side = 6.0 if i < len(road) else 6.0  # keep right in both directions
        x += math.sin(heading) * side
        y -= math.cos(heading) * side
        yaws.append(heading)
        vehicle.location = (x, y, float(terrain.zed(terrain.height(x, y))))
        vehicle.keyframe_insert("location", frame=frame)
    for frame, yaw in zip(frames, np.unwrap(yaws)):
        vehicle.rotation_euler = (0.0, 0.0, float(yaw))
        vehicle.keyframe_insert("rotation_euler", index=2, frame=frame)
    linear(vehicle)


def linear(obj):
    for curve in fcurves(obj):
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"


def fcurves(obj):
    action = obj.animation_data.action
    curves = getattr(action, "fcurves", None)
    if curves is not None and len(curves):
        return list(curves)
    result = []
    for layer in getattr(action, "layers", ()):
        for strip in layer.strips:
            for bag in strip.channelbags:
                result.extend(bag.fcurves)
    return result


# --- aircraft -------------------------------------------------------------------------------------


def helicopter(mats, parent):
    s = VEHICLE_SIZE
    body = parts_object("Rescue helicopter", [
        ("ball", (0, 0, 0), (7.0 * s, 2.6 * s, 2.8 * s), "rescue_yellow"),
        ("ball", (2.2 * s, 0, 0.3 * s), (2.6 * s, 2.3 * s, 2.0 * s), "glass"),
        ("box", (-6.0 * s, 0, 0.5 * s), (7.0 * s, 0.6 * s, 0.7 * s), "rescue_yellow"),
        ("box", (-9.3 * s, 0, 1.6 * s), (1.6 * s, 0.25 * s, 2.4 * s), "rescue_yellow"),
        ("box", (0, 1.1 * s, -1.9 * s), (5.0 * s, 0.25 * s, 0.25 * s), "dark"),
        ("box", (0, -1.1 * s, -1.9 * s), (5.0 * s, 0.25 * s, 0.25 * s), "dark"),
        ("cyl", (0, 0, 1.7 * s), (0.6 * s, 0.6 * s, 0.9 * s), "dark"),
    ], mats, parent)
    rotor = parts_object("Main rotor", [
        ("box", (0, 0, 0), (11.0 * s, 0.5 * s, 0.12 * s), "dark"),
        ("box", (0, 0, 0), (0.5 * s, 11.0 * s, 0.12 * s), "dark"),
    ], mats, body)
    rotor.location = (0, 0, 2.2 * s)
    spin(rotor, "z", turns_per_second=1.5)
    tail = parts_object("Tail rotor", [("box", (0, 0, 0), (2.4 * s, 0.1 * s, 0.3 * s), "dark")], mats, body)
    tail.location = (-9.3 * s, 0.25 * s, 2.0 * s)
    tail.rotation_euler = (math.pi / 2, 0, 0)
    spin(tail, "y", turns_per_second=3.0)
    return body


def spin(obj, axis, turns_per_second):
    """Turns per loop rounded to whole turns, keyed every second frame so it never aliases backwards."""
    index = "xyz".index(axis)
    turns = round(turns_per_second * LOOP_S)
    base = obj.rotation_euler[index]
    for frame in (1, 1 + LOOP_S * FPS):
        obj.rotation_euler[index] = base + 2 * math.pi * turns * (frame - 1) / (LOOP_S * FPS)
        obj.keyframe_insert("rotation_euler", index=index, frame=frame)
    linear(obj)


def fly(obj, path, step=4, bank=0.0):
    """Keys `obj` along a closed path(t) -> (x, y, z), t in 0..1 over the loop, nose along the path."""
    frames = list(range(1, LOOP_S * FPS + 2, step))
    yaws, rolls = [], []
    for frame in frames:
        t = (frame - 1) / (LOOP_S * FPS)
        x, y, z = path(t)
        nx, ny, _nz = path(t + 0.002)
        yaws.append(math.atan2(ny - y, nx - x))
        obj.location = (x, y, z)
        obj.keyframe_insert("location", frame=frame)
    yaws = np.unwrap(yaws)
    for i, frame in enumerate(frames):
        turn = (yaws[min(i + 1, len(yaws) - 1)] - yaws[max(i - 1, 0)]) / 2
        obj.rotation_euler = (float(-turn * bank), 0.0, float(yaws[i]))
        obj.keyframe_insert("rotation_euler", frame=frame)
    linear(obj)


def drone(name, mats, parent):
    s = VEHICLE_SIZE * 1.5
    parts = [("box", (0, 0, 0), (0.5 * s, 0.5 * s, 0.18 * s), "drone"),
             ("box", (0.25 * s, 0, 0.05 * s), (0.08 * s, 0.08 * s, 0.08 * s), "blue_light")]
    for ax, ay in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        parts.append(("box", (ax * 0.3 * s, ay * 0.3 * s, 0), (0.6 * s, 0.06 * s, 0.05 * s), "drone", (0, 0, math.atan2(ay, ax))))
        parts.append(("cyl", (ax * 0.55 * s, ay * 0.55 * s, 0.06 * s), (0.45 * s, 0.45 * s, 0.02 * s), "dark"))
    return parts_object(name, parts, mats, parent)


def cloud(name, mats, parent, seed):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(9):
        r = rng.uniform(120, 240)
        parts.append(("ball", (rng.uniform(-380, 380), rng.uniform(-160, 160), rng.uniform(-30, 50)), (r * 1.7, r * 1.3, r * 0.6), "cloud"))
    return parts_object(name, parts, mats, parent)


# --- scene ----------------------------------------------------------------------------------------


def text_object(name, body, size, location, mat, parent):
    curve = bpy.data.curves.new(name, "FONT")
    curve.body = body
    curve.align_x = "CENTER"
    curve.align_y = "CENTER"
    curve.size = size
    curve.extrude = size * 0.05
    curve.materials.append(mat)
    obj = bpy.data.objects.new(name, curve)
    obj.location = location
    obj.rotation_euler = (math.pi / 2, 0.0, 0.0)  # upright on the plinth's south face
    obj.parent = parent
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_lights(scene):
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = 2.5
    sun.angle = math.radians(2.0)
    obj = bpy.data.objects.new("Sun", sun)
    obj.rotation_euler = (math.radians(50), 0.0, math.radians(-40))
    scene.collection.objects.link(obj)


def clear():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for data in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.curves, bpy.data.actions, bpy.data.images):
        for block in list(data):
            if block.users == 0:
                data.remove(block)
    for collection in list(bpy.context.scene.collection.children):
        bpy.data.collections.remove(collection)


def build(scene=None):
    """Replaces the current scene with the flood demo."""
    t0 = time.monotonic()
    scene = scene or bpy.context.scene
    clear()
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    area = flood_data.Area(*CENTRE, SIZE_M)
    heights, ox, oy = flood_data.heights(area)
    elements = flood_data.osm(area)
    mats = materials()
    root = bpy.data.objects.new("Ahr valley model", None)
    root.scale = (MODEL_SCALE,) * 3
    scene.collection.objects.link(root)

    terrain = Terrain(area, heights, ox, oy)
    river = River(terrain, elements)
    build_terrain(terrain, river, mats, root)
    build_water(terrain, river, mats, root)
    build_buildings(terrain, elements, mats, root)
    build_roads(terrain, elements, mats, root)
    hz = PLINTH_M * VERTICAL * 0.5
    text_object("Title", "AHR VALLEY  ·  FLASH FLOOD SIMULATION", 95.0, (0, -SIZE_M / 2 - 3, hz + 40), mats["brass"], root)
    text_object("Credits", CREDIT, 28.0, (0, -SIZE_M / 2 - 3, hz - 50), mats["brass"], root)

    road = main_road(terrain, elements)
    if road:
        vehicles = [fire_truck("Fire engine 1", mats, root), fire_truck("Fire engine 2", mats, root),
                    ambulance("Ambulance 1", mats, root), ambulance("Ambulance 2", mats, root)]
        for i, vehicle in enumerate(vehicles):
            drive(vehicle, road, terrain, start=i / len(vehicles) + 0.03 * i, speed=55.0)
        log(f"main road: {path_length(road) / 1000:.1f} km, {len(vehicles)} vehicles")

    top = float(terrain.zed(terrain.z.max()))
    heli = helicopter(mats, root)
    fly(heli, lambda t: (1500 * math.cos(2 * math.pi * t), 900 * math.sin(4 * math.pi * t) * 0.8, top + 120 + 60 * math.sin(2 * math.pi * t)), bank=4.0)
    town = (0.0, 0.0)
    for i in range(3):
        d = drone(f"Survey drone {i + 1}", mats, root)
        radius, phase = 350 + 180 * i, i / 3
        level = float(terrain.zed(river.level_at(*town))) + (90 + 25 * i) * VERTICAL
        turns = 2 + i

        def path(t, radius=radius, phase=phase, level=level, turns=turns):
            a = 2 * math.pi * (turns * t + phase)
            return (town[0] + radius * math.cos(a), town[1] + radius * math.sin(a), level + 15 * math.sin(6 * math.pi * t))

        fly(d, path, bank=2.0)
    for i in range(3):
        c = cloud(f"Storm cloud {i + 1}", mats, root, seed=7 + i)
        y, height = -1200 + 1200 * i, top + 650 + 90 * i
        for seconds, x in ((0, -4200 - 300 * i), (8, -4200 - 300 * i), (26, -700 + 900 * i), (40, -400 + 900 * i), (58, 4300 + 300 * i), (LOOP_S, 4300 + 300 * i)):
            c.location = (x, y, height)
            c.keyframe_insert("location", frame=1 + seconds * FPS)
        # Out of sight off the model at the start and the end: hidden there, so the jump is unseen.
        for seconds, hidden in ((0, True), (8, False), (58, True)):
            c.hide_viewport = hidden
            c.hide_render = hidden
            c.keyframe_insert("hide_viewport", frame=1 + seconds * FPS)
            c.keyframe_insert("hide_render", frame=1 + seconds * FPS)

    build_lights(scene)
    scene.frame_start = 1
    scene.frame_end = LOOP_S * FPS
    scene.render.fps = FPS
    scene.frame_set(1)
    total = 0
    for obj in scene.objects:
        if obj.type == "MESH":
            obj.data.calc_loop_triangles()
            total += len(obj.data.loop_triangles)
    log(f"built: {sum(1 for o in scene.objects if o.type == 'MESH')} meshes, {total:,} triangles, {time.monotonic() - t0:.0f} s")
    return scene


def frame_viewports():
    """Points every 3D view at the model from the south-east, in Material Preview."""
    if bpy.app.background:
        return
    from mathutils import Euler

    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.shading.type = "MATERIAL"
            space.overlay.show_floor = False
            region = space.region_3d
            region.view_location = (0.0, 0.0, 0.1)
            region.view_distance = 2.2
            region.view_rotation = Euler((math.radians(55), 0.0, math.radians(25)), "XYZ").to_quaternion()


def main(argv):
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    build()
    frame_viewports()
    if "--save" in args:
        path = bpy.path.abspath(args[args.index("--save") + 1])
        bpy.ops.wm.save_as_mainfile(filepath=path)
        log(f"saved {path}")


if __name__ == "__main__":
    main(sys.argv)
