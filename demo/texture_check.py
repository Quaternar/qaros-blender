# SPDX-License-Identifier: MIT
"""Streams a textured test scene, to check image textures end to end, on VisGL by default. Every
image is generated here or by Blender: no files needed.

| Object | What it checks |
|---|---|
| Floor | Blender's colour grid, tiled 2x by a Mapping node and tinted by a Mix (Multiply) |
| Sphere | UV grid colour, a generated tangent-space normal map (bumps), roughness and metallic from Separate Color |
| Cube | an image's alpha on Alpha: see-through squares |
| Torus | an image on Emission Color at strength 3: glows |
| Screen | an image this script repaints twice a second: a moving bar (repaints reach the stream) |

    blender --python demo/texture_check.py -- [--addon-dir DIR] [--anari-folder DIR] [--backend NAME]
        [--compress]

`--compress` turns on the Compress textures preference: BC7 and BC6H blocks where the backend takes
them."""
import math
import sys

import addon_utils
import bpy
import numpy as np


def options(argv):
    args = argv[argv.index("--") + 1:] if "--" in argv else []

    def value(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    return value("--addon-dir"), value("--anari-folder"), value("--backend", "visgl"), "--compress" in args


def generated(name, generated_type, size=1024):
    img = bpy.data.images.new(name, size, size)
    img.generated_type = generated_type
    return img


def from_pixels(name, pixels, non_colour=False):
    """An image of `pixels` (rows, columns, 4), row 0 at the bottom."""
    rows, columns = pixels.shape[:2]
    img = bpy.data.images.new(name, columns, rows, alpha=True)
    if non_colour:
        img.colorspace_settings.name = "Non-Color"  # before the pixels: a change resets them
    img.pixels.foreach_set(np.ascontiguousarray(pixels, dtype=np.float32).ravel())
    img.pack()
    return img


def material(name):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    return mat, mat.node_tree, mat.node_tree.nodes["Principled BSDF"]


def image_node(tree, img):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    return node


def floor_material():
    mat, tree, shader = material("Floor: tiled and tinted")
    texture = image_node(tree, generated("Colour grid", "COLOR_GRID"))
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
    coordinates = tree.nodes.new("ShaderNodeTexCoord")
    tree.links.new(coordinates.outputs["UV"], mapping.inputs["Vector"])
    tree.links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
    mix = tree.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    sockets = {s.identifier: s for s in mix.inputs}
    sockets["Factor_Float"].default_value = 0.6
    sockets["B_Color"].default_value = (1.0, 0.85, 0.55, 1.0)
    tree.links.new(texture.outputs["Color"], sockets["A_Color"])
    tree.links.new(mix.outputs["Result"], shader.inputs["Base Color"])
    return mat


def bumps(size=512, count=10):
    """A tangent-space normal map of round bumps, Non-Color."""
    u = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(u, u)
    phase_x, phase_y = 2 * np.pi * count * x, 2 * np.pi * count * y
    dx = 0.9 * np.cos(phase_x) * np.sin(phase_y)
    dy = 0.9 * np.sin(phase_x) * np.cos(phase_y)
    normal = np.stack([-dx, -dy, np.ones_like(dx)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    return np.concatenate([normal * 0.5 + 0.5, np.ones((size, size, 1))], axis=2)


def sphere_material():
    mat, tree, shader = material("Sphere: normal map, roughness, metallic")
    colour = image_node(tree, generated("UV grid", "UV_GRID"))
    tree.links.new(colour.outputs["Color"], shader.inputs["Base Color"])
    separate = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(colour.outputs["Color"], separate.inputs["Color"])
    tree.links.new(separate.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(separate.outputs["Blue"], shader.inputs["Metallic"])
    normal_image = image_node(tree, from_pixels("Bumps", bumps(), non_colour=True))
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(normal_image.outputs["Color"], normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    return mat


def cutout_material(size=256, cells=6):
    mat, tree, shader = material("Cube: alpha cut-out")
    u = (np.arange(size) + 0.5) / size
    x, y = np.meshgrid(u, u)
    holes = ((np.floor(x * cells) + np.floor(y * cells)) % 2 == 0).astype(np.float32)
    pixels = np.empty((size, size, 4), dtype=np.float32)
    pixels[:, :] = (0.9, 0.35, 0.05, 1.0)
    pixels[:, :, 3] = holes
    texture = image_node(tree, from_pixels("Holes", pixels))
    tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(texture.outputs["Alpha"], shader.inputs["Alpha"])
    return mat


def emissive_material():
    mat, tree, shader = material("Torus: emission image")
    texture = image_node(tree, generated("Glow grid", "COLOR_GRID", 256))
    tree.links.new(texture.outputs["Color"], shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 3.0
    shader.inputs["Base Color"].default_value = (0.02, 0.02, 0.02, 1.0)
    return mat


SCREEN = (64, 128)  # rows, columns


def screen_material():
    mat, tree, shader = material("Screen: repainted")
    img = from_pixels("Screen", np.zeros(SCREEN + (4,), dtype=np.float32) + (0.05, 0.05, 0.1, 1.0))
    texture = image_node(tree, img)
    texture.interpolation = "Closest"
    tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    return mat


TICK = [0]


def repaint():
    """Moves a bright bar across the screen image: Blender reports the change like a paint stroke."""
    img = bpy.data.images.get("Screen")
    if img is None:
        return None
    rows, columns = SCREEN
    pixels = np.zeros((rows, columns, 4), dtype=np.float32) + (0.05, 0.05, 0.1, 1.0)
    start = (TICK[0] * 8) % columns
    pixels[:, start:start + 8] = (0.1, 0.9, 0.3, 1.0)
    TICK[0] += 1
    img.pixels.foreach_set(pixels.astype(np.float32).ravel())
    img.update()
    img.update_tag()
    return 0.5


def add(primitive, mat, **kwargs):
    primitive(**kwargs)
    obj = bpy.context.active_object
    obj.data.materials.append(mat)
    return obj


def build():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    # Sized for a 1.2 m app volume without fitting: the add-on starts streaming by itself.
    add(bpy.ops.mesh.primitive_plane_add, floor_material(), size=1.0)
    add(bpy.ops.mesh.primitive_uv_sphere_add, sphere_material(), radius=0.17, location=(-0.27, -0.05, 0.17),
        segments=64, ring_count=32)
    bpy.ops.object.shade_smooth()
    add(bpy.ops.mesh.primitive_cube_add, cutout_material(), size=0.26, location=(0.08, -0.05, 0.13),
        rotation=(0, 0, math.radians(30)))
    add(bpy.ops.mesh.primitive_torus_add, emissive_material(), major_radius=0.1, minor_radius=0.035,
        location=(0.33, -0.1, 0.05))
    bpy.ops.object.shade_smooth()
    add(bpy.ops.mesh.primitive_plane_add, screen_material(), size=1.0, location=(0.0, 0.3, 0.22),
        rotation=(math.radians(90), 0, 0), scale=(0.45, 0.22, 1.0))
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(45), 0, math.radians(-30))
    bpy.context.scene.collection.objects.link(sun)


def material_preview():
    """The stream follows the viewport's shading: Solid draws no textures."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "MATERIAL"


addon_dir, anari_folder, backend, compress = options(sys.argv)
if addon_dir:
    # Blender enabled the installed add-on at startup: unload it, so the checkout's code runs.
    addon_utils.disable("qaros_anari")
    for module in [m for m in sys.modules if m == "qaros_anari" or m.startswith("qaros_anari.")]:
        del sys.modules[module]
    sys.path.insert(0, addon_dir)
build()
material_preview()
addon_utils.enable("qaros_anari", default_set=True)
print(f"[texture-check] add-on loaded from {sys.modules['qaros_anari'].__file__}", flush=True)
prefs = bpy.context.preferences.addons["qaros_anari"].preferences
prefs.backend = backend
if anari_folder:
    prefs.anari_folder = anari_folder
prefs.compress_textures = compress
bpy.app.timers.register(repaint, first_interval=5.0, persistent=True)
print("[texture-check] scene built, add-on enabled", flush=True)
