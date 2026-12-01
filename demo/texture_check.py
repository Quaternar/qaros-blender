# SPDX-License-Identifier: MIT
"""Streams a textured test scene, to check image textures end to end: a plane, a sphere and a cube
with Blender's generated UV and colour grids (no files needed), on VisGL by default.

    blender --python demo/texture_check.py -- [--addon-dir DIR] [--anari-folder DIR] [--backend NAME]"""
import math
import sys

import addon_utils
import bpy


def options(argv):
    args = argv[argv.index("--") + 1:] if "--" in argv else []

    def value(name, default=None):
        return args[args.index(name) + 1] if name in args else default

    return value("--addon-dir"), value("--anari-folder"), value("--backend", "visgl")


def textured(name, generated_type, size=1024):
    img = bpy.data.images.new(name, size, size)
    img.generated_type = generated_type
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True
    tree = mat.node_tree
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    tree.links.new(node.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
    return mat


def build():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    uv_grid = textured("UV grid", "UV_GRID")
    colour_grid = textured("Colour grid", "COLOR_GRID")
    # Sized for a 1.2 m app volume without fitting: the add-on starts streaming by itself.
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    bpy.context.active_object.data.materials.append(colour_grid)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, location=(-0.25, 0, 0.2), segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    bpy.context.active_object.data.materials.append(uv_grid)
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(0.25, 0, 0.15), rotation=(0, 0, math.radians(30)))
    bpy.context.active_object.data.materials.append(uv_grid)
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


addon_dir, anari_folder, backend = options(sys.argv)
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
print("[texture-check] scene built, add-on enabled", flush=True)
