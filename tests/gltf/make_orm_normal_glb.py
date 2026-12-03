# SPDX-License-Identifier: MIT
"""Writes orm_normal.glb beside this script: a 2 m plane facing -Y (Blender) with a packed
occlusion/roughness/metallic image and a tangent-space normal map, as glTF files from other tools
carry them. Exported by Blender's own glTF add-on, so importing it back gives the node tree the
importer builds (Separate Color into Roughness and Metallic, a Normal Map node).

| Image | Texels |
|---|---|
| ORM (8 x 8, non-colour) | left half: occlusion 1, roughness 1, metallic 0; right half: occlusion 1, roughness 0.3, metallic 1 |
| Normal (8 x 8, non-colour) | (0.85, 0.5, 0.85): tilted towards +X (the plane's U) |

    blender -b --factory-startup --python tests/gltf/make_orm_normal_glb.py"""
import math
from pathlib import Path

import bpy
import numpy as np

OUT = Path(__file__).resolve().parent / "orm_normal.glb"


def data_image(name, pixels):
    img = bpy.data.images.new(name, pixels.shape[1], pixels.shape[0], alpha=True)
    img.colorspace_settings.name = "Non-Color"  # before the pixels: a change resets them
    img.pixels.foreach_set(np.ascontiguousarray(pixels, dtype=np.float32).ravel())
    img.pack()
    return img


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.mesh.primitive_plane_add(size=2.0, rotation=(math.pi / 2, 0, 0))
    plane = bpy.context.active_object
    plane.name = "OrmNormal"
    material = bpy.data.materials.new("OrmNormal")
    if bpy.app.version < (5, 0, 0):
        material.use_nodes = True
    tree = material.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)

    orm = np.empty((8, 8, 4), dtype=np.float32)
    orm[:, :4] = (1.0, 1.0, 0.0, 1.0)
    orm[:, 4:] = (1.0, 0.3, 1.0, 1.0)
    orm_node = tree.nodes.new("ShaderNodeTexImage")
    orm_node.image = data_image("ORM", orm)
    separate = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(orm_node.outputs["Color"], separate.inputs["Color"])
    tree.links.new(separate.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(separate.outputs["Blue"], shader.inputs["Metallic"])

    normal_node = tree.nodes.new("ShaderNodeTexImage")
    normal_node.image = data_image("Normal", np.tile(np.array((0.85, 0.5, 0.85, 1.0), dtype=np.float32), (8, 8, 1)))
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(normal_node.outputs["Color"], normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    plane.data.materials.append(material)

    bpy.ops.export_scene.gltf(filepath=str(OUT), export_format="GLB", use_selection=False, export_cameras=False,
                              export_lights=False, export_apply=True)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)", flush=True)


main()
