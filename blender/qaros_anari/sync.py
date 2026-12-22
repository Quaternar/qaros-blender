# SPDX-License-Identifier: MIT
"""Mirrors Blender's evaluated scene into one ANARI world, independent of any viewport or render
engine. Meshes become one triangle geometry per material slot, shared by every instance of the same
object; lights map to ANARI lights, the World to an `hdri` light where the backend has one;
transforms change from Blender's Z-up to ANARI's Y-up.

Two halves, so Blender's UI thread never waits for the qaros scene lock (a target holds it for its
whole render and readback): SceneCapture reads the depsgraph into a Snapshot of plain arrays on the
UI thread, and SceneMirror applies snapshots to the device on a SyncWorker thread. A snapshot the
worker has not started yet absorbs the next one, so a drag sends only the latest transforms."""
import dataclasses
import math
import threading
import time

import numpy as np

from . import anari, baking, block_compression, freed_memory, texel_graph, textures
from .materials import (
    COLOR_KEY_PREFIX,
    FALLBACK_MATERIAL,
    MaterialDescription,
    MaterialDiagnostics,
    material_description,
    material_export,
    material_key,
)
from .texture_graph import MAX_CHANNELS, SOCKETS, Coordinates, channel_slot, clip_in_transform, coordinate_channels
from .shading import WIRE_KEY, WIRE_MATERIAL, Shading, shaded_description, wire_radius
from .world import image_pixels, image_source, studio_environment, world_environment

# Blender world (Z up, -Y forward) -> app volume (Y up, -Z forward): (x, y, z) -> (x, z, -y).
Z_UP_TO_Y_UP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float32
)
GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
# Longer side (texels) of an image while it is painted (SceneCapture.paint): a sixteenth of a 4096
# image's texels, so a repaint costs the stream no visible hitch and arrives quickly; the full image
# follows once painting pauses.
PAINT_PREVIEW_SIZE = 1024
# Image reads one capture may spend on Blender's UI thread (seconds) before it leaves the remaining
# images to later captures (SceneCapture.capture_textures): about 90 ms per 4096 x 4096 image,
# 25 ms per 2048 x 2048 one.
IMAGE_READ_SECONDS = 0.06


def source_texels(source):
    """The texels a capture copies out of Blender to read a texture `source`: those of its images."""
    images = bpy_images()
    total = 0
    for name in baking.source_images(source):
        image = images.get(name)
        if image is not None:
            columns, rows = image.size
            total += columns * rows
    return total


def bpy_images():
    """bpy.data.images; imported here so the worker half of this module never needs bpy."""
    import bpy

    return bpy.data.images


def bpy_materials():
    import bpy

    return bpy.data.materials


def column_major(matrix):
    """A Blender 4x4 Matrix in app-volume space, as ANARI's column-major FLOAT32_MAT4."""
    converted = Z_UP_TO_Y_UP @ np.array(matrix, dtype=np.float32)
    return converted.T.flatten().tolist()


def direction_in_volume(matrix, local):
    """`local` direction of a Blender object, in app-volume space, normalised."""
    world = np.array(matrix.to_3x3(), dtype=np.float32) @ np.array(local, dtype=np.float32)
    converted = Z_UP_TO_Y_UP[:3, :3] @ world
    length = float(np.linalg.norm(converted))
    return (converted / length).tolist() if length > 0 else [0.0, -1.0, 0.0]


def mesh_arrays(mesh):
    """Per-corner positions and normals plus triangle corner indices, each triangle's material
    slot, each corner's vertex and whether each triangle is flat-shaded; mesh_parts welds."""
    mesh.calc_loop_triangles()
    corners = len(mesh.loops)
    triangles = len(mesh.loop_triangles)
    vertex_positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", vertex_positions)
    corner_vertices = np.empty(corners, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_vertices)
    positions = vertex_positions.reshape(-1, 3)[corner_vertices]
    normals = np.empty(corners * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", normals)
    indices = np.empty(triangles * 3, dtype=np.uint32)
    mesh.loop_triangles.foreach_get("loops", indices)
    slots = np.empty(triangles, dtype=np.int32)
    mesh.loop_triangles.foreach_get("material_index", slots)
    polygons = np.empty(triangles, dtype=np.int32)
    mesh.loop_triangles.foreach_get("polygon_index", polygons)
    smooth = np.empty(len(mesh.polygons), dtype=bool)
    mesh.polygons.foreach_get("use_smooth", smooth)
    flat = ~smooth[polygons]
    return positions, normals.reshape(-1, 3), indices.reshape(-1, 3), slots, corner_vertices, flat


def corner_uvs(mesh, name=""):
    """The UV map `name` of `mesh` per corner ("" or missing: the active render map, which Blender's
    Image Texture reads by default), as float32 (corners, 2), or None without UV maps."""
    layers = mesh.uv_layers
    layer = layers.get(name) if name else None
    if layer is None:
        layer = next((uv for uv in layers if uv.active_render), None) or layers.active
    if layer is None:
        return None
    uvs = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    layer.uv.foreach_get("vector", uvs)
    return uvs.reshape(-1, 2)


def texture_space(evaluated, positions):
    """(location, half size) of the Generated coordinates' box: the object data's texture space
    (Auto Texture Space: its bounds), else the bounds of `positions`. A flat side gets size 1, as
    Blender gives it."""
    data = getattr(evaluated, "data", None)
    location = getattr(data, "texture_space_location", None)
    size = getattr(data, "texture_space_size", None)
    if location is None or size is None:
        low, high = positions.min(axis=0), positions.max(axis=0)
        location, size = (low + high) * 0.5, (high - low) * 0.5
    location = np.asarray(location, dtype=np.float64)
    size = np.asarray(size, dtype=np.float64)
    return location, np.where(np.abs(size) < 1e-12, 1.0, size)


def object_space(evaluated, target):
    """The 4x4 taking `evaluated`'s local positions into object `target`'s space; None for its own
    space or a target that no longer exists."""
    if not target:
        return None
    import bpy

    other = bpy.data.objects.get(target)
    if other is None:
        return None
    return np.array(other.matrix_world.inverted_safe() @ evaluated.matrix_world, dtype=np.float64)


def corner_polygons(mesh):
    """Each corner's polygon index (Blender stores a polygon's corners contiguously, in order)."""
    totals = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", totals)
    return np.repeat(np.arange(len(totals), dtype=np.int32), totals), totals


def project(points, projection, normals=None):
    """Blender's Image Texture projection of `points` (corners, 3) to (corners, 2), as Cycles
    computes it. Box takes the corners' object-space `normals`: the side facing the normal's largest
    axis (Blend 0)."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    if projection == "SPHERE" or projection == "TUBE":
        x, y, z = (x - 0.5) * 2.0, (y - 0.5) * 2.0, (z - 0.5) * 2.0
        radial = np.hypot(x, y)
        u = np.where(radial > 0.0, 0.5 - np.arctan2(x, y) / (2.0 * np.pi), 0.0)
        if projection == "TUBE":
            v = np.where(radial > 0.0, (z + 1.0) * 0.5, 0.0)
        else:
            length = np.sqrt(x * x + y * y + z * z)
            cosine = np.clip(z / np.where(length > 0.0, length, 1.0), -1.0, 1.0)
            v = np.where(length > 0.0, 1.0 - np.arccos(cosine) / np.pi, 0.0)
        return np.stack([u, v], axis=1)
    if projection == "BOX":
        axis = np.argmax(np.abs(normals), axis=1)
        side = normals[np.arange(len(normals)), axis]
        u = np.select([axis == 0, axis == 1], [np.where(side < 0.0, 1.0 - y, y), np.where(side > 0.0, 1.0 - x, x)],
                      np.where(side > 0.0, 1.0 - y, y))
        v = np.select([axis == 0, axis == 1], [z, z], x)
        return np.stack([u, v], axis=1)
    return np.stack([x, y], axis=1)


def close_wrap_seams(values, polygons, totals, poles):
    """Sphere and Tube wrap u from 1 back to 0 within a polygon; Blender evaluates per pixel, a
    vertex attribute interpolates across the whole range. Lifts the low side of such a polygon past 1
    (the sampler repeats), which also splits the welded vertices at the seam. A corner on the axis
    (`poles`: u undefined, 0 in Cycles, which no pixel quite reaches) takes its polygon's mean u."""
    if not len(totals):
        return values
    starts = np.concatenate([[0], np.cumsum(totals)[:-1]])
    u = values[:, 0]
    defined = np.where(poles, np.nan, u)
    spread = np.fmax.reduceat(defined, starts) - np.fmin.reduceat(defined, starts)
    wraps = (np.nan_to_num(spread) > 0.5)[polygons]
    u = np.where(wraps & (u < 0.5), u + 1.0, u)
    counts = np.add.reduceat((~poles).astype(np.float64), starts)
    means = np.add.reduceat(np.where(poles, 0.0, u), starts) / np.maximum(counts, 1.0)
    values[:, 0] = np.where(poles & (counts > 0)[polygons], means[polygons], u)
    return values


def corner_coordinates(evaluated, mesh, channel, positions, uv_maps):
    """`channel` (TextureReference.channel) of `mesh` per corner as float32 (corners, 2), or None
    without the UV map it reads. `positions` are the corners' local positions; `uv_maps` caches the
    mesh's UV maps by name."""
    if not isinstance(channel, Coordinates):
        _uv, name = channel
        if name not in uv_maps:
            uv_maps[name] = corner_uvs(mesh, name)
        return uv_maps[name]
    if channel.source == "uv":
        uvs = corner_coordinates(evaluated, mesh, ("uv", channel.target), positions, uv_maps)
        if uvs is None:
            return None
        points = np.concatenate([uvs.astype(np.float64), np.zeros((len(uvs), 1))], axis=1)
    elif channel.source == "generated":
        location, size = texture_space(evaluated, positions)
        points = (positions.astype(np.float64) - location) / size * 0.5 + 0.5
    else:
        points = positions.astype(np.float64)
        space = object_space(evaluated, channel.target)
        if space is not None:
            points = points @ space[:3, :3].T + space[:3, 3]
    if channel.mapping is not None:
        mapping = np.array(channel.mapping, dtype=np.float64).reshape(4, 4).T
        points = points @ mapping[:3, :3].T + mapping[:3, 3]
    normals = None
    polygons, totals = corner_polygons(mesh)
    if channel.projection == "BOX":
        polygon_normals = np.empty(len(mesh.polygons) * 3, dtype=np.float32)
        mesh.polygons.foreach_get("normal", polygon_normals)
        normals = polygon_normals.reshape(-1, 3)[polygons]
    values = project(points, channel.projection, normals)
    if channel.projection in ("SPHERE", "TUBE"):
        poles = (np.abs(points[:, 0] - 0.5) < 1e-6) & (np.abs(points[:, 1] - 0.5) < 1e-6)
        values = close_wrap_seams(values, polygons, totals, poles)
    return np.ascontiguousarray(values, dtype=np.float32)


def coordinate_targets(textures):
    """Names of the objects whose space `textures` read (Object coordinates of a named object)."""
    return {texture.coordinates.target for _key, texture in textures
            if texture.coordinates is not None and texture.coordinates.source == "object" and texture.coordinates.target}


def weld_corners(corners, corner_vertices, normals=None, uvs=None):
    """One output vertex per (Blender vertex, normal, UV) among `corners`, the triangle corner
    indices of one part; the normal is left out when `normals` is None (flat faces, sent without
    normals) and the UV when `uvs` is None. A rasterizing backend shades every vertex it is given;
    per-corner vertices made VisGL's frames about 2.8 times slower for the same triangles. A UV
    seam keeps its two vertices apart. Returns the corners kept and the triangles re-indexed into
    them."""
    corners = corners.ravel()
    if normals is None and uvs is None:
        keys = corner_vertices[corners]
    else:
        fields = [("vertex", np.int32)]
        if normals is not None:
            fields.append(("normal", np.float32, 3))
        if uvs is not None:
            fields.append(("uv", np.float32, uvs.shape[1]))  # every coordinate channel
        keys = np.empty(len(corners), dtype=fields)
        keys["vertex"] = corner_vertices[corners]
        if normals is not None:
            keys["normal"] = normals[corners]
        if uvs is not None:
            keys["uv"] = uvs[corners]
    _, first, remapped = np.unique(keys, return_index=True, return_inverse=True)
    return corners[first], remapped.reshape(-1, 3).astype(np.uint32)


# Faces with no material take their colour from the mesh's active colour attribute (a USD file's
# displayColor, vertex paint), as Blender's Solid view and Hydra show them. Each distinct
# face colour becomes a material of its own (key: COLOR_KEY_PREFIX and the colour), so objects of
# one colour still merge into one chunk. Colours are compared at 12 bits per channel.
COLOR_STEPS = 4095
# More distinct face colours than this on one object (a gradient, a colour map) would split it
# into that many draws; it is then streamed in its mean colour instead.
MAX_ATTRIBUTE_COLORS = 16
MEAN_COLOR_WARNING = (
    f"Colour attribute has more than {MAX_ATTRIBUTE_COLORS} face colours; streaming its mean colour."
)


def corner_colors(mesh, corner_vertices):
    """The active colour attribute of `mesh` per corner, linear RGB, or None without one."""
    attribute = mesh.color_attributes.active_color
    if attribute is None or attribute.domain not in ("POINT", "CORNER"):
        return None
    values = np.empty(len(attribute.data) * 4, dtype=np.float32)
    attribute.data.foreach_get("color", values)
    values = values.reshape(-1, 4)[:, :3]
    return values[corner_vertices] if attribute.domain == "POINT" else values


def color_key(steps):
    return COLOR_KEY_PREFIX + "".join(f"{int(step):03x}" for step in steps)


def color_groups(triangle_colors):
    """Splits triangles by colour: [(material key, description, triangle mask)], one per distinct
    colour, or one in the mean colour (with a warning) above MAX_ATTRIBUTE_COLORS."""
    steps = np.clip(np.round(triangle_colors * COLOR_STEPS), 0, COLOR_STEPS).astype(np.int32)
    distinct, inverse = np.unique(steps, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    if len(distinct) > MAX_ATTRIBUTE_COLORS:
        mean = np.round(steps.mean(axis=0)).astype(np.int32)
        description = MaterialDescription(
            base_color=tuple(float(v) / COLOR_STEPS for v in mean), warnings=(MEAN_COLOR_WARNING,)
        )
        return [(color_key(mean), description, np.ones(len(steps), dtype=bool))]
    return [
        (color_key(color), MaterialDescription(base_color=tuple(float(v) / COLOR_STEPS for v in color)),
         inverse == index)
        for index, color in enumerate(distinct)
    ]


def slot_groups(material, in_slot, indices, colors):
    """(material key, description or None, triangle mask) for the triangles of one material slot:
    the slot's material, or its faces' attribute colours when it has none. A None description
    means: describe `material` when the key is new."""
    if material is not None or colors is None:
        return [(material_key(material), None, in_slot)]
    triangle_colors = colors[indices[in_slot]].mean(axis=1)
    groups = []
    for key, description, mask in color_groups(triangle_colors):
        selected = np.zeros(len(in_slot), dtype=bool)
        selected[np.flatnonzero(in_slot)[mask]] = True
        groups.append((key, description, selected))
    return groups


def mesh_parts(evaluated, materials, targets=None):
    """One part per used material slot (or attribute colour of a slot without one) and shading of
    `evaluated`: (positions, normals, triangles, material key) as arrays the worker can send without
    bpy. Flat-shaded faces form their own part with normals None: every backend then shades with the
    geometric normal, and their corners can share vertices (3.5 times faster on VisGL than one
    vertex per corner). None when it has no faces. Adds a plain description of every material it
    uses to `materials`. A part whose material draws an image carries three more items: its first
    texture coordinates (float32 (vertices, 2), vertex.attribute0; part_uvs), the normal map's
    tangents (part_tangents) and its second texture coordinates (vertex.attribute1;
    part_coordinates), each None when absent. Coordinates are in object space, so merged chunks
    keep them. `targets`, a set, receives the objects whose space the coordinates read."""
    mesh = evaluated.to_mesh()
    try:
        if mesh is None or not mesh.polygons:
            return None
        positions, normals, indices, slots, corner_vertices, flat = mesh_arrays(mesh)
        material_slots = evaluated.material_slots
        colors = corner_colors(mesh, corner_vertices)
        uv_maps = {}  # UV map name -> per-corner UVs, read once per mesh
        computed = {}  # channel -> per-corner coordinates, computed once per mesh
        parts = []
        for slot in np.unique(slots):
            material = material_slots[int(slot)].material if slot < len(material_slots) else None
            for key, description, selected_triangles in slot_groups(material, slots == slot, indices, colors):
                if key not in materials:
                    materials[key] = description if description is not None else material_description(material)
                textures = getattr(materials[key], "textures", ())
                channels = coordinate_channels(textures)[:MAX_CHANNELS]
                for channel in channels:
                    if channel not in computed:
                        computed[channel] = corner_coordinates(evaluated, mesh, channel, positions, uv_maps)
                if targets is not None:
                    targets.update(coordinate_targets(textures))
                values = [computed[channel] for channel in channels] + [None] * (MAX_CHANNELS - len(channels))
                normal = next((texture for name, texture in textures if name == "normal"), None)
                tangent_values = values[channel_slot(textures, normal)] if normal is not None else None
                welded = [v for v in values if v is not None]
                weld_values = np.concatenate(welded, axis=1) if welded else None
                for flat_faces in (False, True):
                    selected = indices[selected_triangles & (flat == flat_faces)]
                    if not len(selected):
                        continue
                    used, remapped = weld_corners(selected, corner_vertices, None if flat_faces else normals, weld_values)
                    part = (
                        np.ascontiguousarray(positions[used]),
                        None if flat_faces else np.ascontiguousarray(normals[used]),
                        np.ascontiguousarray(remapped),
                        key,
                    )
                    if channels:
                        first, second = (None if v is None else np.ascontiguousarray(v[used]) for v in values)
                        tangents = None
                        if tangent_values is not None:
                            tangents = part_tangents_from(part[0], part[1], part[2], tangent_values[used])
                        part += (first, tangents, second)
                    parts.append(part)
        return parts
    finally:
        evaluated.to_mesh_clear()


def mesh_wire(evaluated, materials):
    """The edges of `evaluated` as one wire part, (positions, None, segments, WIRE_KEY) with
    segments of two vertex indices, for Wireframe shading; None without edges. Blender's own edges,
    not the triangles': a quad shows four sides, as the viewport draws it."""
    mesh = evaluated.to_mesh()
    try:
        if mesh is None or not len(mesh.edges):
            return None
        positions = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", positions)
        edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        materials.setdefault(WIRE_KEY, WIRE_MATERIAL)
        return [(
            np.ascontiguousarray(positions.reshape(-1, 3)),
            None,
            np.ascontiguousarray(edges.reshape(-1, 2).astype(np.uint32)),
            WIRE_KEY,
        )]
    finally:
        evaluated.to_mesh_clear()


def is_wire(part):
    """Whether a part is a wire (segments of two vertices) rather than triangles."""
    return part[2].ndim == 2 and part[2].shape[1] == 2


def part_uvs(part):
    """A part's per-vertex UVs, or None: only parts whose material draws an image carry them."""
    return part[4] if len(part) > 4 else None


def part_coordinates(part):
    """A part's second per-vertex texture coordinates (vertex.attribute1), or None."""
    return part[6] if len(part) > 6 else None


def uv_areas(part):
    """(surface area, UV area) of a part's triangles, in object space; (0, 0) without UVs."""
    uvs = part_uvs(part)
    if uvs is None or part[2].ndim != 2 or part[2].shape[1] != 3 or not len(part[2]):
        return 0.0, 0.0
    corners = part[0].astype(np.float64)[part[2]]
    surface = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()
    t = uvs.astype(np.float64)[part[2]]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    return float(surface), float(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())


def bump_references(description):
    """The (input key, TextureReference) of `description` whose pixels are a bump (texel_graph)."""
    return [(name, texture) for name, texture in getattr(description, "textures", ())
            if texture.source[0] == "derived" and texel_graph.is_bump(texture.source[1])]


# A bump's world length per UV unit is rounded to steps of 2^(1/8) (9 %): slight scaling of an object
# does not evaluate its material's images again.
UV_SCALE_STEPS = 8
# Meshes sharing a bumped material whose UV densities differ more than this get a note.
UV_SCALE_SPREAD = 1.25


def rounded_scale(length):
    if not length or not math.isfinite(length):
        return None
    return 2.0 ** (round(math.log2(length) * UV_SCALE_STEPS) / UV_SCALE_STEPS)


def area_scale(transform):
    """How a column-major transform scales areas: |det|^(2/3) of its 3x3 (exact for a uniform scale)."""
    m = np.asarray(transform, dtype=np.float64).reshape(4, 4)[:3, :3]
    return abs(float(np.linalg.det(m))) ** (2.0 / 3.0)


def uv_scales(meshes, instances, keys, areas_of):
    """material key -> ((world, object) length of one UV unit, spread): over every instance of a mesh
    drawing it, area-weighted; spread is the ratio of the densest to the sparsest mesh's density."""
    sums = {}
    for name, transform in instances:
        parts = meshes.get(name)
        if not parts:
            continue
        factor = area_scale(transform)
        for key, (surface, uv) in areas_of(name, parts).items():
            if key not in keys or uv <= 0.0 or surface <= 0.0:
                continue
            entry = sums.setdefault(key, [0.0, 0.0, 0.0, []])
            entry[0] += surface * factor
            entry[1] += surface
            entry[2] += uv
            entry[3].append(math.sqrt(surface * factor / uv))
    return {key: ((math.sqrt(world / total), math.sqrt(objects / total)), max(lengths) / min(lengths))
            for key, (world, objects, total, lengths) in sums.items()}


def with_uv_scales(description, scales):
    """`description` with each bump drawn at `scales` ((world, object) length of one UV unit, or
    None), and a note when its meshes' UV densities differ."""
    lengths, spread = scales if scales is not None else ((None, None), 1.0)
    textures_ = []
    for name, texture in description.textures:
        if texture.source[0] == "derived" and texel_graph.is_bump(texture.source[1]):
            program = texture.source[1]
            length = rounded_scale(lengths[1] if program[1][4] else lengths[0])
            texture = dataclasses.replace(
                texture, source=("derived", texel_graph.with_world_per_uv(program, length)) + texture.source[2:])
        textures_.append((name, texture))
    warnings = description.warnings
    if spread > UV_SCALE_SPREAD and UV_SPREAD_NOTE not in warnings:
        warnings = warnings + (UV_SPREAD_NOTE,)
    return dataclasses.replace(description, textures=tuple(textures_), warnings=warnings)


UV_SPREAD_NOTE = ("Bump is drawn at the average UV density of the meshes using this material; on meshes "
                  "whose UVs are denser or sparser it is drawn weaker or stronger than in Blender.")


def part_tangents(part):
    """A part's per-vertex tangents (x, y, z, handedness), or None: only normal-mapped parts."""
    return part[5] if len(part) > 5 else None


def part_tangents_from(positions, normals, indices, uvs):
    """Per-vertex tangents for a normal map: each triangle's UV-space u direction, summed over the
    triangles of each vertex, made perpendicular to the vertex normal (the triangle normals'
    sum on flat parts), with w the handedness of its v direction, as glTF and ANARI read them.
    Works on any polygon, unlike Blender's calc_tangents (triangles and quads only)."""
    p = positions[indices]  # (triangles, 3 corners, 3)
    t = uvs[indices]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(det) > 1e-12, 1.0 / np.where(det == 0, 1.0, det), 0.0)[:, None]
    tangent = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    bitangent = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    count = len(positions)
    tangents = np.zeros((count, 3), dtype=np.float64)
    bitangents = np.zeros((count, 3), dtype=np.float64)
    face_normals = np.cross(e1, e2)
    sums = np.zeros((count, 3), dtype=np.float64)
    for corner in range(3):
        np.add.at(tangents, indices[:, corner], tangent)
        np.add.at(bitangents, indices[:, corner], bitangent)
        np.add.at(sums, indices[:, corner], face_normals)
    n = normals.astype(np.float64) if normals is not None else sums
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    tangents -= n * np.sum(n * tangents, axis=1, keepdims=True)
    length = np.linalg.norm(tangents, axis=1, keepdims=True)
    # A vertex with no UV extent (degenerate UVs) gets any direction perpendicular to its normal.
    fallback = np.cross(n, np.where(np.abs(n[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]))
    tangents = np.where(length > 1e-12, tangents / np.maximum(length, 1e-12), fallback)
    handedness = np.where(np.sum(np.cross(n, tangents) * bitangents, axis=1) < 0.0, -1.0, 1.0)
    return np.ascontiguousarray(np.concatenate([tangents, handedness[:, None]], axis=1), dtype=np.float32)


def streams(obj):
    """Whether the object's QAROS setting (Object > QAROS > Stream) leaves it in the stream."""
    if obj is None:
        return True
    return bool(getattr(getattr(obj, "original", obj), "qaros_stream", True))


def transform_scale(transform):
    """The largest axis scale of a column-major FLOAT32_MAT4: wires keep their width under it."""
    columns = np.array(transform, dtype=np.float64).reshape(4, 4)[:3, :3]
    return max(float(np.linalg.norm(columns, axis=1).max()), 1e-6)


def same_mesh_parts(previous, current):
    """Material edits may tag the evaluated geometry dirty. Rebuild only when exported geometry
    or slot assignments changed, even if an actual mesh edit arrived in the same update."""
    if previous is None or current is None:
        return previous is current
    def same(left, right):
        if left is None or right is None:
            return left is right
        return np.array_equal(left, right)

    return len(previous) == len(current) and all(
        old[3] == new[3] and all(same(left, right) for left, right in zip(old[:3], new[:3]))
        and same(part_uvs(old), part_uvs(new)) and same(part_tangents(old), part_tangents(new))
        and same(part_coordinates(old), part_coordinates(new))
        for old, new in zip(previous, current)
    )


def area_light_area(light, matrix):
    """The emitting area of a Blender area light in world units: its size follows the object's
    scale (Cycles does the same)."""
    scale_x, scale_y = matrix.col[0].to_3d().length, matrix.col[1].to_3d().length
    width = light.size * scale_x
    height = (light.size_y if light.shape in ("RECTANGLE", "ELLIPSE") else light.size) * scale_y
    return width * height * (math.pi / 4.0 if light.shape in ("DISK", "ELLIPSE") else 1.0)


def light_strength_scale(light, matrix):
    """What Cycles multiplies a light's Power or Strength by (measured against Cycles):
    2^Exposure, and with Normalize off its emitting size: a sun's disk solid angle, a point or
    spot's sphere surface (its radius ignores the object's scale), an area light's area."""
    scale = 2.0 ** getattr(light, "exposure", 0.0)
    if getattr(light, "normalize", True):
        return scale
    if light.type == "SUN":
        return scale * math.pi * (light.angle / 2.0) ** 2
    if light.type in ("POINT", "SPOT"):
        return scale * 4.0 * math.pi * light.shadow_soft_size ** 2
    if light.type == "AREA":
        return scale * area_light_area(light, matrix)
    return scale


def light_parameters(light, matrix):
    """(ANARI light subtype, [(parameter, type, value)]) for a Blender light, or None. Intensities
    are those Cycles renders with: a sun's Strength is irradiance, a point or spot of P watts has
    intensity P/(4 pi) W/sr, an area light of P watts P/pi on its axis (a Lambertian emitter)."""
    color = ("color", anari.FLOAT32_VEC3, tuple(light.color))
    strength = light.energy * light_strength_scale(light, matrix)
    if light.type == "SUN":
        return "directional", [
            ("direction", anari.FLOAT32_VEC3, direction_in_volume(matrix, (0, 0, -1))),
            ("irradiance", anari.FLOAT32, strength),
            color,
        ]
    if light.type not in ("POINT", "SPOT", "AREA"):
        return None
    position = ("position", anari.FLOAT32_VEC3,
                (Z_UP_TO_Y_UP[:3, :3] @ np.array(matrix.translation, dtype=np.float32)).tolist())
    direction = ("direction", anari.FLOAT32_VEC3, direction_in_volume(matrix, (0, 0, -1)))
    if light.type == "SPOT":
        cone = light.spot_size
        return "spot", [
            position, direction,
            ("intensity", anari.FLOAT32, strength / (4.0 * math.pi)),
            ("openingAngle", anari.FLOAT32, cone),
            ("falloffAngle", anari.FLOAT32, cone / 2.0 * light.spot_blend),
            color,
        ]
    if light.type == "AREA":
        # A spot over the front hemisphere, fading to its rim like a cosine, rather than ANARI's
        # quad light: VisRTX and OSPRay sample a quad at one random point per pixel per frame, which
        # a headset's ever-moving view never averages out (grain); VisGL has no quad light.
        return "spot", [
            position, direction,
            ("intensity", anari.FLOAT32, strength / math.pi),
            ("openingAngle", anari.FLOAT32, math.pi),
            ("falloffAngle", anari.FLOAT32, math.pi / 2.0),
            color,
        ]
    return "point", [
        position,
        ("intensity", anari.FLOAT32, strength / (4.0 * math.pi)),
        # A true point, as Helide and Blender's viewport treat it. VisRTX defaults to a
        # one-unit sphere sampled at one random point per pixel per frame, which a headset's
        # ever-moving view never averages out: lit faces showed as black-and-white static.
        ("radius", anari.FLOAT32, 0.0),
        color,
    ]


# A scene without lights would stream black; light it from above, like a studio.
STUDIO_LIGHT = ("directional", [
    ("direction", anari.FLOAT32_VEC3, (-0.3, -1.0, -0.5)),
    ("irradiance", anari.FLOAT32, 2.0),
])


class Snapshot:
    """What one sync changes, in plain data: `meshes` object name -> parts (None: no faces) for
    every object rebuilt, `instances` (object name, column-major transform), `lights` and
    `environment` (world.Environment or None) for the whole scene, `materials` material key ->
    plain material description for new or changed materials, `textures` image source -> the texels
    of images not sent before (textures.TexturePixels, or ImagePixels / DerivedPixels the worker
    decodes). `full` rebuilds every object."""

    def __init__(self, full):
        self.full = full
        self.wire_radius = None  # Wireframe shading: the wires' radius in Blender units
        self.meshes = {}
        self.materials = {}
        self.textures = {}
        self.instances = []
        self.lights = []
        self.environment = None

    def absorb(self, newer):
        """Keep the latest description per material. A newer full capture replaces older scene
        data; incremental captures retain changes still waiting to be applied."""
        self.full = self.full or newer.full
        self.wire_radius = newer.wire_radius or self.wire_radius
        if newer.full:
            self.meshes = newer.meshes.copy()
            self.materials = newer.materials.copy()
        else:
            self.meshes.update(newer.meshes)
            self.materials.update(newer.materials)
        # Pixels are sent once per image (SceneCapture.sent_textures): a full capture keeps them.
        self.textures.update(newer.textures)
        self.instances = newer.instances
        self.lights = newer.lights
        self.environment = newer.environment
        return self


POINT_TYPES = {"POINTCLOUD", "GAUSSIAN_SPLAT"}
SPLAT_ATTRIBUTES = ("f_dc_0", "opacity", "scale_0", "rot_0")


def unstreamed_reason(evaluated):
    """Why the stream leaves `evaluated` out although it is visible, or None when it is drawn: a
    point cloud or Gaussian splat object, or a mesh with vertices but no faces (a 3DGS PLY imported
    as loose vertices). Text for the status list and the log."""
    name = evaluated.original.name
    if evaluated.type in POINT_TYPES:
        return f"'{name}': Gaussian splats and point clouds are not streamed"
    if evaluated.type == "MESH":
        mesh = evaluated.data
        if len(mesh.vertices) and not len(mesh.polygons):
            if all(attribute in mesh.attributes for attribute in SPLAT_ATTRIBUTES):
                return f"'{name}': Gaussian splats and point clouds are not streamed"
            return f"'{name}': has no faces: not streamed"
    return None


def scene_bounds(depsgraph):
    """(lower, upper) of every visible object the stream draws, in the app volume's space (Y up)
    the device renders, or None without one: what "Fit scene to volume" sends as qar.fitBox. Each
    object counts by its bounding box, so a rotated object adds a little more than its surface."""
    corners = []
    for instance in depsgraph.object_instances:
        evaluated = instance.object
        if evaluated.type not in GEOMETRY_TYPES:
            continue
        if not instance.is_instance and not evaluated.original.visible_get():
            continue
        if not streams(evaluated.original) or (instance.is_instance and not streams(instance.parent)):
            continue
        if unstreamed_reason(evaluated) is not None:
            continue
        local = np.array([tuple(corner) + (1.0,) for corner in evaluated.bound_box], dtype=np.float32)
        world = Z_UP_TO_Y_UP @ np.array(instance.matrix_world, dtype=np.float32)
        corners.append((local @ world.T)[:, :3])
    if not corners:
        return None
    points = np.concatenate(corners)
    return points.min(axis=0).tolist(), points.max(axis=0).tolist()


class StudioImage:
    """A studio HDRI's pixels, copied once from the image Blender loaded, with the attributes
    world.image_pixels and world.image_source read: the image itself is removed again."""

    class Colorspace:
        def __init__(self, name):
            self.name = name

    class Pixels:
        def __init__(self, values):
            self.values = values

        def foreach_get(self, out):
            out[:] = self.values

    def __init__(self, image):
        self.name = image.name
        self.filepath_raw = image.filepath_raw
        self.size = tuple(image.size)
        self.channels = image.channels
        self.is_float = bool(image.is_float)
        self.colorspace_settings = self.Colorspace(image.colorspace_settings.name)
        values = np.empty(self.size[0] * self.size[1] * self.channels, dtype=np.float32)
        image.pixels.foreach_get(values)
        self.pixels = self.Pixels(values)


class SceneCapture:
    """UI thread: reads the depsgraph into snapshots. Remembers which objects it has sent, so an
    object is extracted again only when its geometry changed or it is new."""

    def __init__(self, on_warning=None, material_support=None):
        self.meshes = {}
        self.materials = {}
        self.diagnostics = MaterialDiagnostics(on_warning)
        self.on_warning = on_warning
        self.unstreamed = {}  # object name -> reason, for the objects now in the scene
        self.reported_unstreamed = set()
        self.material_support = material_support
        self.on_warning = on_warning
        self.environment_pixels = {}  # the World image's source -> its pixels, read once
        self.studio_images = {}  # the studio HDRI's path -> (source, pixels), read once
        self.world_reported = set()  # World warnings already logged
        # How the stream shades (shading.py). A change takes a full capture: Streamer.follow_shading.
        self.shading = Shading()
        self.wire_radius = None
        # image source -> its pixels (None: no pixels), read once; once sent, a textures.SentPixels
        # (Quaternar/Quaternar#854): the texels are not kept, the backend has them.
        self.texture_pixels = {}
        self.sent_textures = set()  # image sources whose pixels the worker has had
        self.max_texture_size = textures.MAX_TEXTURE_SIZE  # Texture size preference: longer side, texels
        self.painting = set()  # names of the images being painted, sent at PAINT_PREVIEW_SIZE (paint)
        # Keys of materials with images not read yet: the reads of one capture ran out of time
        # (capture_textures); Streamer captures them again until none is left.
        self.deferred_materials = set()
        self.read_seconds_per_texel = 0.0  # of the last image read: predicts the next one's time
        self.capture_started = time.perf_counter()  # perf_counter() at the start of the last capture
        self.bakes = baking.BakeQueue()  # Cycles bakes asked for by materials (baking.py)
        self.bake_size = baking.DEFAULT_BAKE_SIZE  # Bake size preference: square, texels
        self.bump_scales = {}  # bumped material key -> the UV scales its bumps were last drawn at
        self.part_areas = {}  # object name -> (its parts, {material key: (surface, UV area)})
        # object name -> the objects whose space its texture coordinates read (Object coordinates
        # of a named object): moving either changes them (moved_dependents).
        self.coordinate_targets = {}

    def moved_dependents(self, moved):
        """Objects whose texture coordinates change when the objects `moved` move: they read the
        space of one of them, or moved themselves relative to the object whose space they read."""
        return {name for name, targets in self.coordinate_targets.items() if name in moved or targets & moved}

    def capture(self, depsgraph, dirty_objects, full, materials=None):
        """`dirty_objects`: names whose evaluated geometry may have changed. `materials`: plain
        descriptions already captured on the UI thread for changed materials."""
        self.capture_started = time.perf_counter()  # image reads keep the capture within a budget
        snapshot = Snapshot(full)
        snapshot.materials.update(materials or {})
        if dirty_objects:
            self.invalidate_objects(set(dirty_objects))
        if full:
            self.meshes.clear()
            self.materials.clear()
            if self.shading.wire:
                self.wire_radius = wire_radius(*(scene_bounds(depsgraph) or (None, None)))
        snapshot.wire_radius = self.wire_radius if self.shading.wire else None
        extracted = set()
        seen = set()
        unstreamed = {}
        for instance in depsgraph.object_instances:
            evaluated = instance.object
            original = evaluated.original
            if not instance.is_instance and not original.visible_get():
                continue
            # Object > QAROS > Stream off, on the object or on what instances it.
            if not streams(original) or (instance.is_instance and not streams(instance.parent)):
                continue
            reason = unstreamed_reason(evaluated)
            if reason is not None:
                unstreamed[original.name] = reason
                if original.name not in self.reported_unstreamed:
                    self.reported_unstreamed.add(original.name)
                    if self.on_warning is not None:
                        self.on_warning(reason)
                continue
            if evaluated.type in GEOMETRY_TYPES:
                name = original.name
                seen.add(name)
                if name not in extracted and (name in dirty_objects or name not in self.meshes):
                    if self.shading.wire:
                        parts = mesh_wire(evaluated, snapshot.materials)
                    else:
                        targets = set()
                        parts = mesh_parts(evaluated, snapshot.materials, targets)
                        self.coordinate_targets[name] = targets
                    if name not in self.meshes or not same_mesh_parts(self.meshes[name], parts):
                        snapshot.meshes[name] = parts
                        self.meshes[name] = parts
                    extracted.add(name)
                snapshot.instances.append((name, column_major(instance.matrix_world)))
            elif evaluated.type == "LIGHT" and self.shading.scene_lights:
                light = light_parameters(evaluated.data, instance.matrix_world)
                if light is not None:
                    snapshot.lights.append(light)
        self.unstreamed = unstreamed
        self.meshes = {name: parts for name, parts in self.meshes.items() if name in seen}
        self.part_areas = {name: areas for name, areas in self.part_areas.items() if name in seen}
        self.coordinate_targets = {name: t for name, t in self.coordinate_targets.items() if name in seen and t}
        self.apply_bump_scales(snapshot)
        if self.shading.scene_world:
            snapshot.environment = self.capture_environment(depsgraph.scene)
        else:
            snapshot.environment = self.capture_studio()
        self.capture_textures(snapshot)
        # Solid and Wireframe replace the exported materials (shading.shaded_description).
        descriptions = {
            key: shaded_description(key, description, self.shading)
            for key, description in snapshot.materials.items()
        }
        snapshot.materials = {
            key: description for key, description in descriptions.items()
            if self.materials.get(key) != description
        }
        self.materials.update(descriptions)
        self.drop_unused_derived()
        used_keys = {part[3] for parts in self.meshes.values() if parts for part in parts}
        self.diagnostics.update(self.materials, used_keys, self.material_support)
        return snapshot

    def mesh_areas(self, name, parts):
        """{material key: (surface, UV area)} of an object's parts, object space, kept per parts."""
        cached = self.part_areas.get(name)
        if cached is not None and cached[0] is parts:
            return cached[1]
        areas = {}
        for part in parts:
            surface, uv = uv_areas(part)
            total = areas.get(part[3], (0.0, 0.0))
            areas[part[3]] = (total[0] + surface, total[1] + uv)
        self.part_areas[name] = (parts, areas)
        return areas

    def apply_bump_scales(self, snapshot):
        """Gives every bumped material the length of one UV unit on the meshes drawing it (a bump's
        slope is per unit of length, its image per UV unit). A material described in this capture
        takes it now; one whose meshes were scaled or changed since is described again."""
        bumped = {key for key, description in list(self.materials.items()) + list(snapshot.materials.items())
                  if bump_references(description)}
        if not bumped:
            return
        scales = uv_scales(self.meshes, snapshot.instances, bumped, self.mesh_areas)
        for key in bumped:
            scale = scales.get(key)
            drawn = None if scale is None else (tuple(rounded_scale(v) for v in scale[0]), scale[1] > UV_SCALE_SPREAD)
            description = snapshot.materials.get(key)
            if description is None and self.bump_scales.get(key) != drawn:
                description = material_description(bpy_materials().get(key)) if key in bpy_materials() else None
            if description is not None and bump_references(description):
                snapshot.materials[key] = with_uv_scales(description, scale)
            self.bump_scales[key] = drawn

    def invalidate_images(self, names):
        """Images Blender changed (painted, reloaded): their pixels, and the derived textures and
        bakes that read them, are made and sent again with the next capture that carries the
        materials using them (a bake once it has run again)."""
        for identity in [identity for identity in self.texture_pixels if baking.source_images(identity[0]) & names]:
            if identity[0][0] == "baked":
                self.bakes.request(identity)  # the old bake stays drawn until the new one is done
                continue
            del self.texture_pixels[identity]
            self.sent_textures.discard(identity)

    def paint(self, names):
        """Images being painted: sent again (invalidate_images) at most PAINT_PREVIEW_SIZE a side
        until finish_painting, so each repaint of a large image does not upload, mip and compress
        all of it while the brush moves."""
        self.painting |= set(names)
        self.invalidate_images(set(names))

    def finish_painting(self):
        """Painting paused: the painted images are sent again at full size with the next capture
        that carries their materials. Their names, empty when none was painted."""
        names, self.painting = self.painting, set()
        if names:
            self.invalidate_images(names)
        return names

    def image_size(self, name):
        """The longer side image `name` is sent at, in texels."""
        if name in self.painting:
            return min(PAINT_PREVIEW_SIZE, self.max_texture_size)
        return self.max_texture_size

    def drop_unused_derived(self):
        """Forgets the texels of derived textures no material draws any more: every edit of their
        nodes makes a new program, and each holds a whole image. (Bakes are replaced in store_bake.)"""
        used = {texture.pixels_key for description in self.materials.values()
                for _name, texture in getattr(description, "textures", ())}
        for identity in [i for i in self.texture_pixels if i[0][0] == "derived" and i not in used]:
            del self.texture_pixels[identity]
            self.sent_textures.discard(identity)

    def invalidate_objects(self, names):
        """Objects whose geometry changed: bakes made on them that depend on the object run again."""
        self.bakes.objects_changed(names)

    def set_max_texture_size(self, size):
        """A changed Texture size preference: every image is read and sent again at it with the next
        capture that carries its materials (as a repaint). False when `size` is the current one."""
        if size == self.max_texture_size:
            return False
        self.max_texture_size = size
        self.texture_pixels.clear()
        self.sent_textures.clear()
        self.bakes.forget()
        return True

    def set_bake_size(self, size):
        """A changed Bake size preference: every bake runs again at it. False when unchanged."""
        if size == self.bake_size:
            return False
        self.bake_size = size
        for identity in [identity for identity in self.texture_pixels if identity[0][0] == "baked"]:
            del self.texture_pixels[identity]
            self.sent_textures.discard(identity)
        self.bakes.forget()
        return True

    def store_bake(self, identity, pixels, object_name, reason):
        """A finished bake (baking.bake_input): its texels, sent with the next capture that carries
        its material, or why it failed (shown in Diagnostics). True when it changes what is drawn."""
        if pixels is None:
            if reason == "superseded":
                return False
            self.bakes.failed[identity] = reason
            return True
        source = identity[0]
        self.texture_pixels[identity] = textures.from_linear(pixels, identity[1], self.max_texture_size, identity[2])
        self.sent_textures.discard(identity)
        self.bakes.objects[identity] = object_name
        self.bakes.failed.pop(identity, None)
        for other in [i for i in self.texture_pixels if i[0][0] == "baked" and i[0][1:3] == source[1:3] and i != identity]:
            del self.texture_pixels[other]  # an older graph's bake of the same input
        return True

    def read_pixels(self, texture, warnings):
        """The texels of `texture`: copied now and decoded on the worker (an image, a derived texture),
        or a finished bake's TexturePixels; None while a bake is pending or when there are none
        (`warnings` then says why)."""
        source = texture.source
        if source[0] == "derived":
            pixels, missing = textures.derived_pixels(texture, bpy_images(), self.max_texture_size)
            if pixels is None:
                warnings.append(f"Image '{missing}' has no pixels; using the constant value.")
            return pixels
        if source[0] == "baked":
            reason = self.bakes.request(texture.pixels_key)
            label = SOCKETS.get(source[2], source[2])
            if reason is not None:
                warnings.append(f"{label} could not be baked: {reason}; using its constant value.")
            else:
                warnings.append(f"{label} is being baked with Cycles; using its constant value until it is done.")
            return None
        image = bpy_images().get(source[1])
        # Only the copy happens here: the worker decodes (textures.ImagePixels.resolve).
        size = self.image_size(source[1])
        pixels = textures.image_pixels(image, size, texture.encoding, texture.clip) if image else None
        if pixels is None:
            warnings.append(f"Image '{source[1]}' has no pixels; using the constant value.")
        return pixels

    def capture_textures(self, snapshot):
        """Reads the pixels of every image the snapshot's materials draw, once per image, encoding
        and Clip padding, and puts those the worker has not had into the snapshot (keyed
        TextureReference.pixels_key). Derived textures are evaluated here too; a baked one waits for
        its bake (Streamer.run_bakes). Each textured input's constant becomes what the image gives on
        average, the fallback of a backend without samplers; an image without pixels (a missing
        file) leaves the input untextured, with a warning.
        A capture reads no image that would take it past IMAGE_READ_SECONDS from `started` (its
        start), judged by the time per texel of the reads so far; not even its first image when
        geometry extracted in it already took it past that: the images left are read by later
        captures of the materials in `deferred_materials`, whose inputs keep their constant until
        then, so a scene of many large images does not stop Blender in one go. Those captures
        extract no geometry, so each reads at least one image."""
        started = self.capture_started
        reads = 0
        for key, description in list(snapshot.materials.items()):
            self.deferred_materials.discard(key)
            kept, changes, warnings = [], {}, []
            for name, texture in getattr(description, "textures", ()):
                identity = texture.pixels_key
                if identity not in self.texture_pixels:
                    costly = texture.source[0] != "baked"  # a bake's pixels are read when it is done
                    texels = source_texels(texture.source) if costly else 0
                    expected = time.perf_counter() - started + self.read_seconds_per_texel * texels
                    over = bool(snapshot.meshes) and time.perf_counter() - started > IMAGE_READ_SECONDS
                    if costly and (reads or over) and expected > IMAGE_READ_SECONDS:
                        self.deferred_materials.add(key)
                        continue
                    reads += costly
                    read_started = time.perf_counter()
                    pixels = self.read_pixels(texture, warnings)
                    if texels:
                        self.read_seconds_per_texel = (time.perf_counter() - read_started) / texels
                    if pixels is None:
                        if texture.source[0] != "baked":
                            self.texture_pixels[identity] = None
                        continue
                    self.texture_pixels[identity] = pixels
                pixels = self.texture_pixels[identity]
                if pixels is None:
                    warnings.append(f"{baking.source_label(texture.source)} has no pixels; using the constant value.")
                    continue
                kept.append((name, texture))
                if pixels.clipped and not pixels.float_texels and pixels.encoding != "hdr":
                    warnings.append(f"{baking.source_label(texture.source)} holds values above 1; they are drawn at 1.")
                average = texture.apply(pixels.mean)
                if name == "base_color":
                    changes["base_color"] = tuple(max(0.0, v) for v in average[:3])
                elif name == "emission":
                    changes["emission_color"] = tuple(max(0.0, v) for v in average[:3])
                elif name == "sheen_tint":
                    changes["sheen_tint"] = tuple(max(0.0, v) for v in average[:3])
                elif name in ("metallic", "roughness", "opacity", "coat_weight", "coat_roughness", "sheen_roughness",
                              "transmission_weight"):
                    changes[name] = min(1.0, max(0.0, average[0]))
                if identity not in self.sent_textures:
                    snapshot.textures[identity] = pixels
                    self.sent_textures.add(identity)
                    self.texture_pixels[identity] = textures.SentPixels.of(pixels)
            if changes or warnings or len(kept) != len(getattr(description, "textures", ())):
                snapshot.materials[key] = dataclasses.replace(
                    description, textures=tuple(kept), warnings=description.warnings + tuple(warnings), **changes
                )

    def capture_studio(self):
        """The viewport's studio HDRI (Material Preview, or Rendered without the World), or None.
        Its file is read once per path; the image is loaded only for that and removed again, so
        it never shows in the user's file."""
        path = self.shading.studio_light
        if not path:
            return None
        cached = self.studio_images.get(path)
        if cached is None:
            try:
                import bpy

                loaded = bpy.data.images.load(path, check_existing=False)
            except Exception as error:  # noqa: BLE001 - the scene then goes without the studio light
                if path not in self.world_reported:
                    self.world_reported.add(path)
                    if self.on_warning is not None:
                        self.on_warning(f"Studio light {path} cannot be read: {error}")
                return None
            try:
                image = StudioImage(loaded)
            finally:
                bpy.data.images.remove(loaded)
            cached = (image_source(image), image_pixels(image))
            self.studio_images.clear()
            self.studio_images[path] = cached
        source, pixels = cached
        return studio_environment(source, pixels, self.shading.studio_strength, self.shading.studio_rotation)

    def capture_environment(self, scene):
        """The scene's World as a plain environment; each reason it is approximated is logged once."""
        environment = world_environment(getattr(scene, "world", None), self.environment_pixels)
        for reason in environment.warnings if environment is not None else ():
            if reason not in self.world_reported:
                self.world_reported.add(reason)
                if self.on_warning is not None:
                    self.on_warning(f"World: {reason}")
        return environment


# A rasterizing backend (VisGL) pays a fixed cost per surface, per eye, per user: about 6 us on an
# RTX 3070 Ti, so a few thousand separate objects cannot hold 30 fps. Once a material has this many
# static single-material objects, they are merged into chunks of at most BATCH_MAX_OBJECTS, so an
# object leaving a chunk rebuilds only its chunk. An object that left one (it moved or changed
# shape) rejoins once it has been still for SETTLE_SECONDS, so a drag costs one chunk rebuild when
# it starts and one when it ends instead of per-object draws for the rest of the session.
BATCH_MIN_OBJECTS = 16
BATCH_MAX_OBJECTS = 64
SETTLE_SECONDS = 2.0
VOLUME_POLL_SECONDS = 0.25  # how often the sync worker checks where the app volume is


def part_key(part):
    """The chunk a part can join: its material, whether it carries normals and whether it carries
    UVs. Smooth and flat parts never share a chunk: one geometry has normals or none; likewise UVs
    (an image material on a mesh without a UV map has none) and second texture coordinates."""
    return part[3], part[1] is not None, part_uvs(part) is not None, part_coordinates(part) is not None


class Chunk:
    """Parts of static objects with one material and shading, merged into one surface and drawn by
    one identity instance. An object with several parts sits in one chunk per part."""

    def __init__(self, key):
        self.key = key  # (material key, whether its parts carry normals)
        self.members = []  # (object name, index into its parts)
        self.entry = None  # (group, owned, triangles) as build_group returns it
        self.instance = None
        self.dirty = True


SCIVIS_MATTE_ONLY = "OSPRay streams with its SciVis renderer, which shades matte materials only"
VISRTX_MATTE_ONLY = (
    "VisRTX materials preference is Matte: physically based materials sample the ambient light at "
    "random, which a moving view shows as grain"
)


def streaming_renderer(backend, visrtx_matte=False):
    """The renderer subtype, its integer parameters and why the stream uses matte materials only
    (None: the backend's preferred model) for `backend`.

    - OSPRay's default is its path tracer: at one sample per pixel and a view that moves every
      frame it never converges, so every frame is grain. Its SciVis renderer without ambient
      occlusion is noise-free and several times faster, but shades only matte materials.
    - VisRTX shades a physically based material with one random sample of the ambient light per
      pixel, ambient occlusion off or not: faces lit only by it show grain in a moving view. A
      matte material takes the ambient light as a constant. The add-on's VisRTX materials
      preference chooses: physically based (metal and highlights, with that grain; the default)
      or matte (`visrtx_matte`, smooth)."""
    if backend == "ospray":
        return "scivis", {"aoSamples": 0}, SCIVIS_MATTE_ONLY
    if backend == "visrtx" and visrtx_matte:
        return "default", {}, VISRTX_MATTE_ONLY
    return "default", {}, None


VISGL_NORMAL_MAP = "ANARI_VISGL_NORMAL_MAP"


def normal_map_reason(backend, extensions):
    """Why `backend` draws no normal map although it advertises `normal`, or None. VisGL took the
    parameter and ignored it until the QAROS build that lists VISGL_NORMAL_MAP."""
    if backend == "visgl" and VISGL_NORMAL_MAP not in extensions:
        return "This QAROS draws no normal maps on VisGL; update QAROS or use VisRTX"
    return None


VISGL_PBR_LOBES = "ANARI_VISGL_PBR_LOBES"


def pbr_lobes_reason(backend, extensions):
    """Why `backend` draws no coat or sheen although it advertises clearcoat and sheenColor, or
    None. VisGL took the parameters and ignored them until the QAROS build that lists
    VISGL_PBR_LOBES."""
    if backend == "visgl" and VISGL_PBR_LOBES not in extensions:
        return "This QAROS draws no coat or sheen on VisGL; update QAROS or use VisRTX"
    return None


VISGL_PBR_TRANSMISSION = "ANARI_VISGL_PBR_TRANSMISSION"
VISGL_PBR_IRIDESCENCE = "ANARI_VISGL_PBR_IRIDESCENCE"


def pbr_transmission_reason(backend, extensions):
    """Why `backend` draws no transmission although it advertises `transmission`, or None. VisGL
    took the parameter and drew the surface opaque until the QAROS build that lists
    VISGL_PBR_TRANSMISSION."""
    if backend == "visgl" and VISGL_PBR_TRANSMISSION not in extensions:
        return "This QAROS draws no transmission on VisGL; update QAROS or use VisRTX"
    return None


def pbr_iridescence_reason(backend, extensions):
    """Why `backend` draws no thin film although it advertises `iridescence`, or None. VisGL took
    the parameter and ignored it until the QAROS build that lists VISGL_PBR_IRIDESCENCE."""
    if backend == "visgl" and VISGL_PBR_IRIDESCENCE not in extensions:
        return "This QAROS draws no thin film on VisGL; update QAROS or use VisRTX"
    return None


def renderer_material_support(matte_only, support):
    """`support` narrowed to the matte model when `matte_only` gives a reason and the backend has
    one; otherwise unchanged."""
    if matte_only is None or support.subtype == "matte" or support.matte is None:
        return support
    matte = support.matte
    matte.fallback_reason = matte_only
    return matte


class SceneMirror:
    """Owns every ANARI object it creates on `device` and the world the stream renders. Never
    touches bpy: it runs on the SyncWorker thread. `backend` is the one qaros forwards to."""

    def __init__(self, device, backend=None, volume_cube=None, visrtx_matte=False, compress_textures=False):
        self.device = device
        # Returns qar.volumeCube (16 floats, column-major) or None. None as the callable: no culling.
        self.volume_cube = volume_cube
        self.cube = None  # 4x4 row-major numpy matrix: scene point -> the app volume's unit cube
        self.bounds = {}  # object name -> (low, high) corners of its parts, object space
        self.culled = 0  # instances outside the volume in the last placement
        subtype, self.renderer_parameters, matte_only = streaming_renderer(backend, visrtx_matte)
        # Before publishing the first frame: no target can hold the backend gate yet. Later
        # material updates and panel redraws use this copied metadata, never query the backend.
        self.material_support = renderer_material_support(matte_only, device.material_support())
        extensions = device.extensions()
        self.material_support.normal_map_reason = normal_map_reason(backend, extensions)
        self.material_support.pbr_lobes_reason = pbr_lobes_reason(backend, extensions)
        self.material_support.pbr_transmission_reason = pbr_transmission_reason(backend, extensions)
        self.material_support.pbr_iridescence_reason = pbr_iridescence_reason(backend, extensions)
        # Compress textures preference, where the device takes BC7 and BC6H blocks: images go as
        # compressedImage2D samplers, a quarter (BC7) or a sixteenth (BC6H) of the memory.
        self.compress_textures = compress_textures and block_compression.supported(extensions, backend)
        # The World becomes an hdri light only where one can light the scene: OSPRay's SciVis
        # renderer ignores one, and VisGL has one only from the QAROS build on (lighting only,
        # never drawn, so it advertises no `visible`).
        self.environment_support = subtype != "scivis" and device.environment_support(
            require_visible=backend != "visgl"
        )
        self.world = device.new("World")
        self.renderer_subtype = subtype
        self.renderer = device.new("Renderer", subtype)
        self.groups = {}  # object name -> (group, [surfaces, geometries], triangles), None: no faces
        self.materials = {}  # material key -> material
        self.images = {}  # image source -> device-owned array of its texels (2D) or blocks (1D)
        self.image_formats = {}  # image key -> compressed format of its array, None: uncompressed
        self.image_sizes = {}  # image key -> (width, height) of its array, border included
        self.samplers = {}  # (TextureReference, attribute slot) -> image2D sampler, shared by every material using it
        self.material_parameters = {}  # material key -> names of the parameters last written
        self.repainted = False  # an image's pixels changed: the world needs a commit
        self.material_models = {}  # material key -> selected cached support
        self.surface_materials = {}  # surface -> material key, for rebinding shared materials
        self.material_descriptions = {}  # material key -> latest plain description
        self.instances = []
        self.instance_slots = {}  # (object name, occurrence) -> (instance, group, transform)
        self.lights = []  # every light in the world: the lamps, then the environment
        self.lamps = []  # lights built from `light_parameters`
        self.light_parameters = None  # the captured lights `lamps` were built from
        self.environment = None  # the hdri light, or None
        self.environment_description = None  # the world.Environment it was built from
        self.parts = {}  # object name -> latest captured parts (None: no faces)
        self.chunks = []  # Chunk, each one surface of merged static objects
        self.batched = {}  # object name -> (chunk, transform baked into it)
        self.dynamic = {}  # object that left a chunk -> when it last moved or changed (monotonic)
        self.captured = []  # the latest snapshot's instances, which settle() places again
        # The selection outline: every instance of an object carries the object's ANARI `id`, the
        # same for the whole session, and qar.selection names the selected object's.
        self.object_ids = {}  # object name -> id of its instances
        self.selected = ()  # names of the objects the stream outlines (a model: its root and parts)
        self.wire_radius = 0.01  # Wireframe shading: the wires' radius in the scene's units

    @property
    def objects(self):
        return sum(1 for entry in self.groups.values() if entry is not None) + len(self.batched)

    @property
    def triangles(self):
        standalone = sum(entry[2] for entry in self.groups.values() if entry is not None)
        return standalone + sum(chunk.entry[2] for chunk in self.chunks if chunk.entry)

    def configure_renderer(self, ambient, background):
        device = self.device
        device.set(self.renderer, "ambientRadiance", anari.FLOAT32, ambient)
        # Constant ambient light, no ambient occlusion. VisRTX traces one random occlusion ray per
        # pixel per frame by default, and a headset's view moves every frame, so its image never
        # converges: faces lit only by the ambient term showed as static noise fixed to the view.
        # Backends without the parameter ignore it.
        device.set(self.renderer, "ambientSamples", anari.INT32, 0)
        for name, value in self.renderer_parameters.items():
            device.set(self.renderer, name, anari.INT32, value)
        device.set(self.renderer, "background", anari.FLOAT32_VEC4, background)
        device.commit(self.renderer)

    # Materials ---------------------------------------------------------------------------------

    def material(self, key):
        if key not in self.materials:
            self.update_material(key, self.material_descriptions.get(key, FALLBACK_MATERIAL))
        return self.materials[key]

    def write_material(self, handle, parameters):
        for name, data_type, value in parameters:
            self.device.set(handle, name, data_type, value)
        self.device.commit(handle)

    def compressed_format(self, pixels):
        """The compressedImage2D format `pixels` are sent in, or None for an uncompressed image2D:
        BC6H for HDR emission, BC7 (sRGB for colour) otherwise; only with Compress textures on a
        device that takes them, and sides that are whole blocks (4 texels)."""
        if not self.compress_textures or not block_compression.compressible(pixels.width, pixels.height):
            return None
        if pixels.float_texels:
            return "BC6H_UFLOAT"
        return "BC7_SRGB" if pixels.encoding == "srgb" else "BC7"

    def image_array(self, pixels, image_format):
        """A device array of `pixels`: their texels (2D), or their blocks in `image_format` (1D)."""
        if image_format is None:
            return self.device.array2d(pixels.anari_type, pixels.width, pixels.height, pixels.data, pixels.item_bytes)
        texels = np.frombuffer(pixels.data, dtype=np.float32 if pixels.float_texels else np.uint8)
        texels = texels.reshape(pixels.height, pixels.width, 4)
        encode = block_compression.encode_bc6h if pixels.float_texels else block_compression.encode_bc7
        blocks = encode(texels)
        return self.device.array(anari.UINT8, len(blocks), blocks, 1)

    def set_sampler_image(self, handle, identity):
        """`handle`'s image parameters for the array of `identity` (and its format and size when
        compressed)."""
        image_format = self.image_formats[identity]
        if image_format is None:
            self.device.set(handle, "image", anari.ARRAY2D, self.images[identity])
            return
        self.device.set(handle, "image", anari.ARRAY1D, self.images[identity])
        self.device.set(handle, "format", anari.STRING, image_format)
        self.device.set(handle, "size", anari.UINT64_VEC2, self.image_sizes[identity])

    def add_images(self, pixels_by_identity):
        """A device array per image, encoding and Clip padding (TextureReference.pixels_key ->
        TexturePixels); the pixels are not kept. New pixels for an image the worker has (a repaint,
        a new Texture size) replace its array in every sampler drawing it; when they change between
        compressed and uncompressed (a Texture size whose sides are no longer whole blocks), the
        materials drawing it get new samplers of the other subtype."""
        for identity, pixels in pixels_by_identity.items():
            if pixels is None:
                continue
            image_format = self.compressed_format(pixels)
            array = self.image_array(pixels, image_format)
            previous = self.images.get(identity)
            previous_format = self.image_formats.get(identity)
            self.images[identity] = array
            self.image_sizes[identity] = (pixels.width, pixels.height)
            self.image_formats[identity] = image_format
            if previous is None:
                continue
            if (previous_format is None) != (image_format is None):
                self.replace_samplers(identity)
            else:
                for (texture, _slot), handle in self.samplers.items():
                    if texture.pixels_key == identity:
                        self.set_sampler_image(handle, identity)
                        if texture.clip:  # the border's share of the image changes with its size
                            self.device.set(handle, "inTransform", anari.FLOAT32_MAT4, self.in_transform(texture))
                        self.device.commit(handle)
            self.device.release(previous)
            self.repainted = True

    def replace_samplers(self, identity):
        """Drops the samplers drawing `identity` and writes the materials that used them again, which
        makes new samplers of the image's current subtype."""
        stale = {key: handle for key, handle in self.samplers.items() if key[0].pixels_key == identity}
        if not stale:
            return
        for key in stale:
            del self.samplers[key]
        for key, description in self.material_descriptions.items():
            used = any(texture.pixels_key == identity for _name, texture in getattr(description, "textures", ()))
            if used and key in self.materials:
                self.update_material(key, description)
        for handle in stale.values():
            self.device.release(handle)

    def sampler(self, texture, slot=0):
        """The sampler drawing `texture` through the mesh's texture coordinates vertex.attribute<slot>
        (texture_graph.channel_slot): image2D, or compressedImage2D for a compressed image; None while
        its image has no pixels here."""
        if (texture, slot) in self.samplers:
            return self.samplers[(texture, slot)]
        if texture.pixels_key not in self.images:
            return None
        device = self.device
        compressed = self.image_formats[texture.pixels_key] is not None
        handle = device.new("Sampler", "compressedImage2D" if compressed else "image2D")
        self.set_sampler_image(handle, texture.pixels_key)
        device.set(handle, "inAttribute", anari.STRING, f"attribute{slot}")
        device.set(handle, "filter", anari.STRING, texture.interpolation)
        wrap = "clampToEdge" if texture.clip else texture.extension
        device.set(handle, "wrapMode1", anari.STRING, wrap)
        device.set(handle, "wrapMode2", anari.STRING, wrap)
        in_transform = self.in_transform(texture)
        if in_transform is not None:
            device.set(handle, "inTransform", anari.FLOAT32_MAT4, in_transform)
        if texture.out_transform is not None:
            device.set(handle, "outTransform", anari.FLOAT32_MAT4, texture.out_transform)
        if texture.out_offset is not None:
            device.set(handle, "outOffset", anari.FLOAT32_VEC4, texture.out_offset)
        device.commit(handle)
        self.samplers[(texture, slot)] = handle
        return handle

    def in_transform(self, texture):
        """The sampler's inTransform (column-major, None: identity): the texture's Mapping, and for
        Clip the step onto its padded image's inner texels."""
        if not texture.clip:
            return texture.in_transform
        return clip_in_transform(texture.in_transform, self.image_sizes[texture.pixels_key])

    def resolve_textures(self, parameters, description):
        """`parameters` with each TextureReference replaced by its sampler, or by the input's
        constant (what the image gives on average) when the image has no pixels here; a normal
        map without pixels is left out."""
        constants = {
            "baseColor": (anari.FLOAT32_VEC3, description.base_color),
            "color": (anari.FLOAT32_VEC3, description.base_color),
            "metallic": (anari.FLOAT32, description.metallic),
            "roughness": (anari.FLOAT32, description.roughness),
            "opacity": (anari.FLOAT32, description.opacity),
            "emissive": (anari.FLOAT32_VEC3, description.emissive),
            "clearcoat": (anari.FLOAT32, description.coat_weight),
            "clearcoatRoughness": (anari.FLOAT32, description.coat_roughness),
            "sheenColor": (anari.FLOAT32_VEC3, description.sheen_color),
            "sheenRoughness": (anari.FLOAT32, description.sheen_roughness),
            "transmission": (anari.FLOAT32, description.transmission_weight),
        }
        resolved = []
        for name, data_type, value in parameters:
            if data_type == anari.SAMPLER:
                handle = self.sampler(value, channel_slot(getattr(description, "textures", ()), value))
                if handle is None:
                    if name in constants:
                        resolved.append((name, *constants[name]))
                    continue
                value = handle
            resolved.append((name, data_type, value))
        return resolved

    def update_material(self, key, description):
        support, parameters, _warnings = material_export(description, self.material_support)
        parameters = self.resolve_textures(parameters, description)
        previous = self.materials.get(key)
        names = {name for name, _type, _value in parameters}
        if previous is not None and self.material_models[key].subtype == support.subtype:
            # A parameter no longer sent (a removed normal map) would keep its old sampler.
            for stale in self.material_parameters.get(key, set()) - names:
                self.device.unset(previous, stale)
            self.write_material(previous, parameters)
            self.material_parameters[key] = names
            return
        self.material_parameters[key] = names
        replacement = self.device.new("Material", support.subtype)
        try:
            self.write_material(replacement, parameters)
            # Surfaces retain their material. Transfer every reference before releasing our old
            # owner, including when several objects or material slots share the same material.
            for surface, material_key in self.surface_materials.items():
                if material_key == key:
                    self.device.set(surface, "material", anari.MATERIAL, replacement)
                    self.device.commit(surface)
        except Exception:
            self.device.release(replacement)
            raise
        self.materials[key] = replacement
        self.material_models[key] = support
        if previous is not None:
            self.device.release(previous)

    def update_materials(self, descriptions):
        self.material_descriptions.update(descriptions)
        for key, description in descriptions.items():
            if key in self.materials:
                self.update_material(key, description)
        if descriptions:
            self.release_unused_derived()

    def resolved_textures(self, snapshot):
        """The snapshot's texels, decoded here on the worker (textures.ImagePixels) and derived ones
        evaluated here (textures.DerivedPixels); derived ones no material will draw any more (an
        edit replaced them while the worker was busy, and the snapshots were merged) are skipped
        instead."""
        descriptions = {**self.material_descriptions, **snapshot.materials}
        used = {texture.pixels_key for description in descriptions.values()
                for _name, texture in getattr(description, "textures", ())}
        resolved = {}
        for identity, pixels in snapshot.textures.items():
            if isinstance(pixels, textures.DerivedPixels) and identity not in used:
                continue
            if isinstance(pixels, (textures.DerivedPixels, textures.ImagePixels)):
                pixels = pixels.resolve()
            resolved[identity] = pixels
        return resolved

    def release_unused_derived(self):
        """Releases the samplers and arrays of derived and baked textures no material draws any more:
        each edit of their nodes makes a new one (an image keeps its array: it is read only once)."""
        used = {texture.pixels_key for description in self.material_descriptions.values()
                for _name, texture in getattr(description, "textures", ())}
        for key in [k for k in self.samplers if k[0].source[0] != "image" and k[0].pixels_key not in used]:
            self.device.release(self.samplers.pop(key))
        for identity in [i for i in self.images if i[0][0] != "image" and i not in used]:
            self.device.release(self.images.pop(identity))
            self.image_sizes.pop(identity, None)
            self.image_formats.pop(identity, None)

    # Geometry ----------------------------------------------------------------------------------

    def build_group(self, parts, scale=1.0):
        """One group per object: a triangle geometry and surface per part, or a cylinder geometry
        per wire part (Wireframe shading) whose radius `scale`, the instance's, keeps the scene's
        wire width."""
        device = self.device
        owned = []
        surfaces = []
        triangles = 0
        for part in parts:
            positions, normals, indices, key = part[:4]
            uvs = part_uvs(part)
            wire = is_wire(part)
            geometry = device.new("Geometry", "cylinder" if wire else "triangle")
            owned.append(geometry)
            arrays = [
                ("vertex.position", anari.FLOAT32_VEC3, positions, 12),
                ("primitive.index", anari.UINT32_VEC2, indices, 8) if wire
                else ("primitive.index", anari.UINT32_VEC3, indices, 12),
            ]
            if normals is not None:
                arrays.append(("vertex.normal", anari.FLOAT32_VEC3, normals, 12))
            if uvs is not None:  # read by the image's sampler (inAttribute attribute0)
                arrays.append(("vertex.attribute0", anari.FLOAT32_VEC2, uvs, 8))
            second = part_coordinates(part)
            if second is not None:  # read by samplers of the material's second channel (attribute1)
                arrays.append(("vertex.attribute1", anari.FLOAT32_VEC2, second, 8))
            tangents = part_tangents(part)
            if tangents is not None:  # read by a normal map
                arrays.append(("vertex.tangent", anari.FLOAT32_VEC4, tangents, 16))
            for name, data_type, data, item_bytes in arrays:
                array = device.array(data_type, len(data), data, item_bytes)
                device.set(geometry, name, anari.ARRAY1D, array)
                device.release(array)
            if wire:
                device.set(geometry, "radius", anari.FLOAT32, self.wire_radius / scale)
            device.commit(geometry)
            surface = device.new("Surface")
            owned.append(surface)
            device.set(surface, "geometry", anari.GEOMETRY, geometry)
            device.set(surface, "material", anari.MATERIAL, self.material(key))
            device.commit(surface)
            self.surface_materials[surface] = key
            surfaces.append(surface)
            triangles += 0 if wire else len(indices)
        group = device.new("Group")
        surface_array = device.array(anari.SURFACE, len(surfaces), list(surfaces))
        device.set(group, "surface", anari.ARRAY1D, surface_array)
        device.release(surface_array)
        device.commit(group)
        return group, owned, triangles

    def drop_group(self, name):
        self.release_entry(self.groups.pop(name, None))

    def release_entry(self, entry):
        if entry:
            group, owned, _triangles = entry
            for handle in owned:
                self.surface_materials.pop(handle, None)
                self.device.release(handle)
            self.device.release(group)

    # Batches -----------------------------------------------------------------------------------

    def leave_batch(self, name):
        chunks, _transform = self.batched.pop(name)
        for chunk in chunks:
            chunk.members = [member for member in chunk.members if member[0] != name]
            chunk.dirty = True

    def join_batch(self, name, transform):
        """Every part of `name` into a chunk of its material and shading."""
        chunks = []
        for index, part in enumerate(self.parts[name]):
            key = part_key(part)
            chunk = next((c for c in self.chunks if c.key == key and len(c.members) < BATCH_MAX_OBJECTS), None)
            if chunk is None:
                chunk = Chunk(key)
                self.chunks.append(chunk)
            chunk.members.append((name, index))
            chunk.dirty = True
            if chunk not in chunks:
                chunks.append(chunk)
        self.batched[name] = (chunks, transform)

    def mergeable(self, name, count):
        parts = self.parts.get(name)
        return (count == 1 and bool(parts) and name not in self.batched and name not in self.dynamic
                and name not in self.selected)

    def update_batches(self, counts, transforms, now):
        """Batched objects that moved, changed shape or gained instances leave their chunk and stay
        standalone until they have been still for SETTLE_SECONDS; enough static objects of one
        material join one."""
        for name, (_chunk, transform) in list(self.batched.items()):
            moved = counts.get(name) != 1 or transforms[name] != transform
            # The selected object needs an instance of its own: a chunk's instance has no one id.
            if moved or name in self.selected:
                self.leave_batch(name)
                if moved and name in counts:
                    self.dynamic[name] = now
        for name in [name for name, changed in self.dynamic.items() if now - changed >= SETTLE_SECONDS]:
            del self.dynamic[name]
        # An object joins when every one of its parts has enough company: then none of its parts
        # stays behind as a draw of its own.
        candidates = [name for name, count in counts.items() if self.mergeable(name, count)]
        company = {}
        for chunk in self.chunks:
            company[chunk.key] = company.get(chunk.key, 0) + len(chunk.members)
        for name in candidates:
            for key in {part_key(part) for part in self.parts[name]}:
                company[key] = company.get(key, 0) + 1
        for name in candidates:
            if all(company[part_key(part)] >= BATCH_MIN_OBJECTS for part in self.parts[name]):
                self.drop_group(name)
                self.instance_slots.pop((name, 0), None)
                self.join_batch(name, transforms[name])
        for chunk in [c for c in self.chunks if c.dirty]:
            self.rebuild_chunk(chunk)

    def rebuild_chunk(self, chunk):
        """One surface for the whole chunk: its objects' parts with their transforms baked in. The
        chunk's previous instance leaves with the next instance list."""
        self.release_entry(chunk.entry)
        chunk.entry, chunk.instance, chunk.dirty = None, None, False
        if not chunk.members:
            self.chunks.remove(chunk)
            return
        material, smooth, _textured, _coordinates = chunk.key
        positions, normals, indices, uvs, tangents, second = [], [], [], [], [], []
        offset = 0
        for name, index in chunk.members:
            part = self.parts[name][index]
            part_positions, part_normals, part_indices, _key = part[:4]
            matrix = np.array(self.batched[name][1], dtype=np.float32).reshape(4, 4).T
            rotation = matrix[:3, :3]
            mirrored = np.linalg.det(rotation) < 0
            if part_uvs(part) is not None:  # one material: every member has UVs or none has
                uvs.append(part_uvs(part))
            if part_coordinates(part) is not None:  # object-space coordinates: kept as they are
                second.append(part_coordinates(part))
            if part_tangents(part) is not None:
                # Tangents follow the surface like positions; a mirroring transform flips handedness.
                turned = part_tangents(part)[:, :3] @ rotation.T
                turned /= np.maximum(np.linalg.norm(turned, axis=1, keepdims=True), 1e-12)
                sign = -1.0 if mirrored else 1.0
                tangents.append(np.concatenate([turned, part_tangents(part)[:, 3:] * sign], axis=1))
            if mirrored and part_indices.ndim == 2 and part_indices.shape[1] == 3:  # triangles, not wires
                # Baking a mirroring transform reverses each triangle's winding; turn it back, so the
                # front face stays the side its normals face (VisGL lights a back face's flipped normal).
                part_indices = part_indices[:, (0, 2, 1)]
            positions.append(part_positions @ rotation.T + matrix[:3, 3])
            if smooth:
                baked = part_normals @ np.linalg.inv(rotation)
                lengths = np.linalg.norm(baked, axis=1, keepdims=True)
                normals.append(baked / np.where(lengths > 0, lengths, 1))
            indices.append(part_indices + np.uint32(offset))
            offset += len(part_positions)
        merged = (
            np.ascontiguousarray(np.concatenate(positions), dtype=np.float32),
            np.ascontiguousarray(np.concatenate(normals), dtype=np.float32) if smooth else None,
            np.ascontiguousarray(np.concatenate(indices), dtype=np.uint32),
            material,
        )
        def joined(arrays):
            """Every member's array joined; None unless every member has one (one material)."""
            if len(arrays) != len(chunk.members):
                return None
            return np.ascontiguousarray(np.concatenate(arrays), dtype=np.float32)

        textured = (joined(uvs), joined(tangents), joined(second))
        if any(item is not None for item in textured):
            merged += textured
        chunk.entry = self.build_group([merged])
        chunk.instance = self.device.new("Instance", "transform")
        self.device.set(chunk.instance, "group", anari.GROUP, chunk.entry[0])
        self.device.commit(chunk.instance)

    def drop_batches(self):
        for chunk in self.chunks:
            self.release_entry(chunk.entry)
        self.chunks, self.batched = [], {}
        self.dynamic.clear()

    # Lights ------------------------------------------------------------------------------------

    def build_light(self, light):
        subtype, parameters = light
        handle = self.device.new("Light", subtype)
        for name, data_type, value in parameters:
            self.device.set(handle, name, data_type, value)
        self.device.commit(handle)
        return handle

    # Apply -------------------------------------------------------------------------------------

    def apply(self, snapshot):
        """Rebuild the snapshot's objects (all when `full`), then the world's instance and light
        lists. Objects no instance uses any more are released."""
        device = self.device
        if snapshot.full:
            for name in list(self.groups):
                self.drop_group(name)
            self.drop_batches()
            self.parts.clear()
            self.bounds.clear()
        if snapshot.wire_radius:
            self.wire_radius = snapshot.wire_radius
        self.add_images(self.resolved_textures(snapshot))
        self.update_materials(snapshot.materials)
        now = time.monotonic()
        for name, parts in snapshot.meshes.items():
            self.parts[name] = parts
            self.bounds.pop(name, None)
            self.drop_group(name)
            if name in self.batched:
                self.leave_batch(name)
            if not snapshot.full:
                self.dynamic[name] = now
        self.captured = snapshot.instances
        changed = bool(snapshot.full or snapshot.meshes or snapshot.materials or self.repainted)
        self.repainted = False
        changed |= self.place(snapshot.instances, now)
        environment = snapshot.environment if self.environment_support else None
        # The studio light stands in for lamps only when nothing else lights the scene.
        lamps = snapshot.lights or ([] if environment is not None else [STUDIO_LIGHT])
        changed |= self.update_lights(lamps, environment)
        if changed:
            device.commit(self.world)

    def settle_deadline(self):
        """When the earliest standalone object becomes still enough to rejoin a chunk (monotonic
        seconds), or None."""
        return min(self.dynamic.values()) + SETTLE_SECONDS if self.dynamic else None

    def settle(self, now=None):
        """Merges objects that have been still for SETTLE_SECONDS back into chunks. Runs on the
        worker when no snapshot arrives: once a drag ends, nothing else would."""
        now = time.monotonic() if now is None else now
        if self.settle_deadline() is None or self.settle_deadline() > now:
            return False
        changed = self.place(self.captured, now)
        if changed:
            self.device.commit(self.world)
        return changed

    # Culling -----------------------------------------------------------------------------------

    def object_bounds(self, name):
        if name not in self.bounds:
            parts = self.parts.get(name) or []
            if not parts:
                return None
            corners = np.concatenate([part[0] for part in parts])
            self.bounds[name] = (corners.min(axis=0), corners.max(axis=0))
        return self.bounds[name]

    def inside_volume(self, name, transform):
        """Whether any of the object's bounding box can be inside the app volume. Conservative: the
        box's eight corners in the volume's unit cube, tested as one axis-aligned box. Content
        outside the volume is not rendered at all: the mixer would cut it away, but not what it
        hid inside the volume."""
        bounds = self.object_bounds(name)
        if self.cube is None or bounds is None:
            return True
        low, high = bounds
        corners = np.array([[x, y, z, 1.0] for x in (low[0], high[0]) for y in (low[1], high[1])
                            for z in (low[2], high[2])], dtype=np.float64)
        to_scene = np.array(transform, dtype=np.float64).reshape(4, 4).T
        cube = (corners @ (self.cube @ to_scene).T)[:, :3]
        return bool(np.all(cube.min(axis=0) <= 1.0) and np.all(cube.max(axis=0) >= -1.0))

    def refresh_volume(self, now=None):
        """Reads where the app volume is; when it moved, scaled or appeared, places the captured
        scene again. True when the world changed."""
        if self.volume_cube is None:
            return False
        values = self.volume_cube()
        cube = None if values is None else np.array(values, dtype=np.float64).reshape(4, 4).T
        unchanged = (cube is None and self.cube is None) or (
            cube is not None and self.cube is not None and np.allclose(cube, self.cube, atol=1e-6)
        )
        if unchanged:
            return False
        self.cube = cube
        changed = self.place(self.captured, time.monotonic() if now is None else now)
        if changed:
            self.device.commit(self.world)
        return changed

    def place(self, captured, now):
        """Chunks, standalone groups and the world's instance list for `captured`, without the
        instances outside the app volume. True when the instance list or an instance changed."""
        names = {name for name, _transform in captured}
        # A culled object keeps its mesh: it comes back when the volume reaches it.
        self.parts = {name: parts for name, parts in self.parts.items() if name in names}
        self.bounds = {name: bounds for name, bounds in self.bounds.items() if name in names}
        visible = [(name, transform) for name, transform in captured if self.inside_volume(name, transform)]
        self.culled = len(captured) - len(visible)
        captured = visible
        counts, transforms = {}, {}
        for name, transform in captured:
            counts[name] = counts.get(name, 0) + 1
            transforms[name] = transform
        self.dynamic = {name: changed for name, changed in self.dynamic.items() if name in counts}
        for name in self.dynamic:
            slot = self.instance_slots.get((name, 0))
            if slot is not None and slot[2] != transforms[name]:
                self.dynamic[name] = now
        batches_before = [chunk.instance for chunk in self.chunks]
        self.update_batches(counts, transforms, now)
        for name in counts:
            if name not in self.batched and name not in self.groups and name in self.parts:
                parts = self.parts[name]
                self.groups[name] = self.build_group(parts, transform_scale(transforms[name])) if parts else None
        changed = [chunk.instance for chunk in self.chunks] != batches_before
        return self.update_instances(captured) or changed

    def update_instances(self, captured):
        """Keep every instance whose object and transform are unchanged, and move the others in
        place. Recreating them all on every edit made each drag or animation frame cost a new
        object per instance, and made rasterizing backends treat the whole scene as new. Batched
        objects are drawn by their chunk's instance."""
        device = self.device
        slots = {}
        occurrences = {}
        moved = False
        used = {name for name, _transform in captured}
        for name, transform in captured:
            if name in self.batched:
                continue
            entry = self.groups.get(name)
            if entry is None:
                continue
            key = (name, occurrences.get(name, 0))
            occurrences[name] = key[1] + 1
            handle, group, previous = self.instance_slots.get(key, (None, None, None))
            if handle is None or group != entry[0]:
                handle = device.new("Instance", "transform")
                device.set(handle, "group", anari.GROUP, entry[0])
                device.set(handle, "id", anari.UINT32, self.object_id(name))
            elif previous == transform:
                slots[key] = (handle, group, previous)
                continue
            device.set(handle, "transform", anari.FLOAT32_MAT4, transform)
            device.commit(handle)
            slots[key] = (handle, entry[0], transform)
            moved = True
        for name in [name for name in self.groups if name not in used]:
            self.drop_group(name)
        instances = [slot[0] for slot in slots.values()] + [chunk.instance for chunk in self.chunks]
        self.instance_slots = slots
        if instances == self.instances:
            return moved
        self.replace_list("instance", anari.INSTANCE, instances, "instances", keep=set(instances))
        return True

    # Selection outline ---------------------------------------------------------------------------

    def object_id(self, name):
        """The ANARI `id` of `name`'s instances, given once and kept for the session: the device
        matches qar.selection against the instanceId channel."""
        if name not in self.object_ids:
            self.object_ids[name] = len(self.object_ids) + 1
        return self.object_ids[name]

    def selection_parameter(self):
        """qar.selection for the selected objects: their ids separated by commas, or empty for none."""
        return ",".join(str(self.object_id(name)) for name in self.selected)

    def select(self, names, now=None):
        """Outlines `names` (None: nothing; one name; or several, a model's root and its parts) in
        the stream. A batched object first leaves its chunk, so it is drawn by an instance with its
        own id; the world is committed before the device names the ids. True when the selection
        changed."""
        names = () if names is None else ((names,) if isinstance(names, str) else tuple(names))
        if names == self.selected:
            return False
        self.selected = names
        if self.place(self.captured, time.monotonic() if now is None else now):
            self.device.commit(self.world)
        self.device.set(self.device.handle, "qar.selection", anari.STRING, self.selection_parameter())
        self.device.commit()
        return True

    def update_lights(self, captured, environment=None):
        """The world's lamps from `captured` and its hdri light from `environment`. An environment
        whose image is unchanged (a new strength or rotation) is updated in place, without sending
        the image again."""
        lamps_changed = captured != self.light_parameters
        environment_changed = environment != self.environment_description
        if not lamps_changed and not environment_changed:
            return False
        lamps = [self.build_light(light) for light in captured] if lamps_changed else self.lamps
        if environment_changed:
            self.update_environment(environment)
        lights = lamps + ([self.environment] if self.environment is not None else [])
        self.replace_list("light", anari.LIGHT, lights, "lights", keep=set(lights))
        self.lamps = lamps
        self.light_parameters = captured
        return True

    def update_environment(self, environment):
        """Points self.environment at an hdri light for `environment` (None: no light). The
        previous light is left for update_lights to release once the world no longer lists it."""
        previous = self.environment_description
        if environment is None:
            self.environment = None
        elif self.environment is None or previous is None or previous.source != environment.source:
            self.environment = self.device.new("Light", "hdri")
            rows, columns = environment.pixels.shape[:2]
            radiance = self.device.array2d(anari.FLOAT32_VEC3, columns, rows, environment.pixels, 12)
            self.device.set(self.environment, "radiance", anari.ARRAY2D, radiance)
            self.device.release(radiance)
            # Lights the scene without being drawn behind it: the stream's background stays clear.
            self.device.set(self.environment, "visible", anari.BOOL, 0)
        if environment is not None:
            self.device.set(self.environment, "scale", anari.FLOAT32, environment.strength)
            self.device.set(self.environment, "direction", anari.FLOAT32_VEC3, environment.direction)
            self.device.set(self.environment, "up", anari.FLOAT32_VEC3, environment.up)
            self.device.commit(self.environment)
        self.environment_description = environment

    def replace_list(self, parameter, data_type, handles, attribute, keep=frozenset()):
        """Point the world at `handles`, releasing the previous ones except those in `keep`."""
        device = self.device
        if handles:
            array = device.array(data_type, len(handles), list(handles))
            device.set(self.world, parameter, anari.ARRAY1D, array)
            device.release(array)
        else:
            device.unset(self.world, parameter)
        for handle in getattr(self, attribute):
            if handle not in keep:
                device.release(handle)
        setattr(self, attribute, handles)

    def close(self):
        device = self.device
        for name in list(self.groups):
            self.drop_group(name)
        self.drop_batches()
        self.parts.clear()
        for handle in self.instances + self.lights + list(self.materials.values()):
            device.release(handle)
        for handle in list(self.samplers.values()) + list(self.images.values()):
            device.release(handle)
        self.samplers, self.images, self.image_sizes, self.image_formats = {}, {}, {}, {}
        self.instances, self.lights, self.materials = [], [], {}
        self.lamps, self.environment, self.environment_description = [], None, None
        self.instance_slots, self.light_parameters = {}, None
        self.material_models.clear()
        self.surface_materials.clear()
        self.material_descriptions.clear()
        self.material_parameters.clear()
        device.release(self.world)
        device.release(self.renderer)


# SyncWorker.selection when no new selection waits.
UNCHANGED = object()


class SyncWorker:
    """The one thread that applies snapshots to the mirror. `submit` never blocks: a snapshot the
    worker has not started yet absorbs the newer one. After a failed apply, `failed` stays set until
    the UI reads it, so it can send a full snapshot."""

    def __init__(self, mirror, on_error):
        self.mirror = mirror
        self.on_error = on_error
        self.condition = threading.Condition()
        self.pending = None
        self.selection = UNCHANGED  # object name to outline next, None for none
        self.closing = False
        self.applying = False
        self.failed = False
        self.thread = threading.Thread(target=self.run, name="qaros-anari-sync", daemon=True)
        self.thread.start()

    def submit(self, snapshot):
        with self.condition:
            self.pending = snapshot if self.pending is None else self.pending.absorb(snapshot)
            self.condition.notify_all()

    def select(self, names):
        """Outlines `names` (None: nothing; a name or several) once the snapshots submitted before
        are applied."""
        with self.condition:
            self.selection = names
            self.condition.notify_all()

    def take_failure(self):
        with self.condition:
            failed, self.failed = self.failed, False
            return failed

    def run(self):
        while True:
            with self.condition:
                if (self.pending is None and self.selection is UNCHANGED and not self.closing
                        and not self.settle_due()):
                    self.condition.wait(self.poll_wait())
                if self.closing:
                    return
                snapshot, self.pending = self.pending, None
                selection, self.selection = self.selection, UNCHANGED
                self.applying = True
            failed = False
            try:
                # The app volume moves and scales under gestures without any Blender edit.
                self.mirror.refresh_volume()
                if snapshot is not None:
                    self.mirror.apply(snapshot)
                elif self.settle_due():
                    self.mirror.settle()
                if selection is not UNCHANGED:
                    self.mirror.select(selection)
            except Exception as error:  # noqa: BLE001 - reported, the next sync is a full one
                failed = True
                if snapshot is None:
                    # Not again until the full sync that follows a failure; it would fail again.
                    self.mirror.dynamic.clear()
                self.on_error(error)
            # Its texels: the backend has its own copy now, and the next wait can be long. Blender's
            # allocator keeps them cached until asked to give them back.
            sent_texels = snapshot is not None and bool(snapshot.textures)
            snapshot = None
            if sent_texels:
                freed_memory.release()
            with self.condition:
                self.applying = False
                self.failed = self.failed or failed
                self.condition.notify_all()

    # The mirror is only touched by this thread: these read it between applies, under the lock.
    def poll_wait(self):
        """Until the next settle or volume check, whichever comes first."""
        settle = self.settle_wait()
        return VOLUME_POLL_SECONDS if settle is None else min(settle, VOLUME_POLL_SECONDS)

    def settle_wait(self):
        deadline = self.mirror.settle_deadline()
        return None if deadline is None else max(0.0, deadline - time.monotonic())

    def settle_due(self):
        deadline = self.mirror.settle_deadline()
        return deadline is not None and deadline <= time.monotonic()

    def wait_idle(self, timeout=None):
        """Until every submitted snapshot is applied (tests, and before a full stop)."""
        with self.condition:
            return self.condition.wait_for(
                lambda: self.pending is None and self.selection is UNCHANGED and not self.applying, timeout
            )

    def close(self):
        """Stops after the snapshot being applied; one still pending is dropped."""
        with self.condition:
            self.closing = True
            self.pending = None
            self.selection = UNCHANGED
            self.condition.notify_all()
        self.thread.join()
