# SPDX-License-Identifier: MIT
"""Image textures: an Image Texture feeding Base Color streams as an ANARI image2D sampler over the
mesh's UVs; a backend without samplers draws the image's mean colour. Needs no ANARI device (a
recording fake stands in for it):

    blender -b --factory-startup --python-exit-code 1 --python test_blender_textures.py"""
from pathlib import Path
import sys
import unittest

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from qaros_anari import anari, blender_support, materials, sync, textures  # noqa: E402

RED = (1.0, 0.0, 0.0, 1.0)
BLUE = (0.0, 0.0, 1.0, 1.0)


def image(name, size=(8, 4), colours=(RED, BLUE), float_buffer=False):
    """An image whose left half is colours[0] and right half colours[1], row 0 at the bottom."""
    width, height = size
    img = bpy.data.images.new(name, width, height, alpha=True, float_buffer=float_buffer)
    pixels = np.empty((height, width, 4), dtype=np.float32)
    pixels[:, : width // 2] = colours[0]
    pixels[:, width // 2:] = colours[1]
    img.pixels.foreach_set(pixels.ravel())
    return img


def textured_material(name, img, uv_map=None, interpolation="Linear", extension="REPEAT"):
    material = bpy.data.materials.new(name)
    blender_support.enable_nodes(material)
    tree = material.node_tree
    shader = tree.nodes["Principled BSDF"]
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = img
    texture.interpolation = interpolation
    texture.extension = extension
    tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    if uv_map is not None:
        node = tree.nodes.new("ShaderNodeUVMap")
        node.uv_map = uv_map
        tree.links.new(node.outputs["UV"], texture.inputs["Vector"])
    return material


def plane(name, material, location=(0, 0, 0)):
    bpy.ops.mesh.primitive_plane_add(location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(material)
    return obj


class TextureDevice:
    """Records objects and typed writes; advertises samplers when `samplers` is True."""

    def __init__(self, samplers=True):
        parameters = [("baseColor", anari.FLOAT32_VEC3), ("opacity", anari.FLOAT32)]
        if samplers:
            parameters.append(("baseColor", anari.SAMPLER))
        self.support = anari.MaterialSupport("physicallyBased", parameters, (), image_samplers=samplers)
        self.objects = {}

    def material_support(self):
        return self.support

    def environment_support(self, require_visible=True):
        return False

    def new(self, kind, subtype=None):
        handle = len(self.objects) + 1
        self.objects[handle] = {"kind": kind, "subtype": subtype, "parameters": {}, "types": {}}
        return handle

    def array(self, _data_type, _count, _data=None, _item_bytes=None):
        return self.new("Array")

    def array2d(self, data_type, width, height, data, item_bytes):
        handle = self.new("Array2D")
        self.objects[handle]["parameters"].update(
            type=data_type, size=(width, height), bytes=len(memoryview(data).cast("B")), item_bytes=item_bytes
        )
        return handle

    def set(self, handle, name, data_type, value):
        self.objects[handle]["parameters"][name] = value
        self.objects[handle]["types"][name] = data_type

    def unset(self, handle, name):
        self.objects[handle]["parameters"].pop(name, None)

    def commit(self, handle=None):
        pass

    def release(self, handle):
        self.objects[handle]["released"] = True

    def of_kind(self, kind):
        return [h for h, o in self.objects.items() if o["kind"] == kind and not o.get("released")]


class DescriptionTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.img = image("Checker")

    def test_image_texture_on_base_color_becomes_a_texture_reference(self):
        description = materials.material_description(textured_material("Tex", self.img))
        texture = description.base_color_texture
        self.assertIsNotNone(texture)
        self.assertEqual(texture.source[1], "Checker")
        self.assertEqual((texture.uv_map, texture.interpolation, texture.extension), ("", "linear", "repeat"))
        self.assertFalse(description.warnings)

    def test_uv_map_node_closest_and_extend_are_kept(self):
        material = textured_material("Tex", self.img, uv_map="Second", interpolation="Closest", extension="EXTEND")
        texture = materials.material_description(material).base_color_texture
        self.assertEqual((texture.uv_map, texture.interpolation, texture.extension), ("Second", "nearest", "clampToEdge"))

    def test_a_mix_before_the_image_is_not_evaluated(self):
        material = textured_material("Tex", self.img)
        tree = material.node_tree
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        tree.links.new(mix.outputs["Result"], tree.nodes["Principled BSDF"].inputs["Base Color"])
        description = materials.material_description(material)
        self.assertIsNone(description.base_color_texture)
        self.assertEqual(description.warnings, ("Base Color is linked; using viewport colour.",))

    def test_an_image_node_without_an_image_uses_the_viewport_colour(self):
        material = textured_material("Tex", self.img)
        next(n for n in material.node_tree.nodes if n.type == "TEX_IMAGE").image = None
        description = materials.material_description(material)
        self.assertIsNone(description.base_color_texture)
        self.assertIn("no image", description.warnings[0])


class PixelTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_bytes_are_srgb_rgba_bottom_row_first(self):
        img = image("Halves", (8, 4), ((0.5, 0.25, 1.0, 1.0), BLUE))
        pixels = textures.texture_pixels(img)
        self.assertEqual((pixels.width, pixels.height), (8, 4))
        data = np.frombuffer(pixels.data, dtype=np.uint8).reshape(4, 8, 4)
        # An 8-bit sRGB image already holds display values: 0.5 -> 128.
        np.testing.assert_array_equal(data[0, 0], (128, 64, 255, 255))
        np.testing.assert_array_equal(data[0, -1], (0, 0, 255, 255))

    def test_float_images_are_encoded_to_srgb(self):
        img = image("Linear", (4, 2), ((0.2140, 0.2140, 0.2140, 1.0), BLUE), float_buffer=True)
        data = np.frombuffer(textures.texture_pixels(img).data, dtype=np.uint8).reshape(2, 4, 4)
        self.assertAlmostEqual(int(data[0, 0, 0]), 128, delta=1)  # linear 0.214 is sRGB 0.5

    def test_large_images_are_averaged_down_and_the_mean_is_linear(self):
        img = image("Big", (64, 32), (RED, BLUE))
        pixels = textures.texture_pixels(img, max_size=16)
        self.assertEqual((pixels.width, pixels.height), (16, 8))
        np.testing.assert_allclose(pixels.mean, (0.5, 0.0, 0.5), atol=1e-3)


class MeshTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = textured_material("Tex", image("Checker"))

    def parts(self, obj):
        found = {}
        bpy.context.view_layer.update()
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return sync.mesh_parts(evaluated, found), found

    def test_textured_parts_carry_uvs_per_vertex(self):
        parts, found = self.parts(plane("Plane", self.material))
        self.assertIsNotNone(found["Tex"].base_color_texture)
        (part,) = parts
        uvs = sync.part_uvs(part)
        self.assertEqual(uvs.shape, (len(part[0]), 2))
        self.assertEqual(sorted(map(tuple, uvs.round(3))), [(0, 0), (0, 1), (1, 0), (1, 1)])

    def test_uv_seams_split_welded_vertices(self):
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        cube.data.materials.append(self.material)
        (part,) = self.parts(cube)[0]  # flat faces: no normals, so only the seams split vertices
        self.assertGreater(len(part[0]), 8)
        self.assertEqual(len(part[0]), len(sync.part_uvs(part)))

    def test_untextured_parts_stay_four_items(self):
        plain = bpy.data.materials.new("Plain")
        (part,) = self.parts(plane("Plane", plain))[0]
        self.assertEqual(len(part), 4)
        self.assertIsNone(sync.part_uvs(part))


class CaptureTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = textured_material("Tex", image("Checker", colours=(RED, RED)))
        plane("A", self.material)
        self.capture = sync.SceneCapture()

    def snapshot(self, full=True):
        bpy.context.view_layer.update()
        return self.capture.capture(bpy.context.evaluated_depsgraph_get(), (), full)

    def test_pixels_are_sent_once_and_the_base_colour_is_their_mean(self):
        first = self.snapshot()
        (source,) = first.textures
        self.assertEqual(source[1], "Checker")
        np.testing.assert_allclose(first.materials["Tex"].base_color, (1.0, 0.0, 0.0), atol=1e-3)
        self.assertFalse(self.snapshot().textures, "pixels sent again")

    def test_an_image_without_pixels_streams_untextured(self):
        missing = bpy.data.images.new("Missing", 1, 1)
        missing.source = "FILE"
        missing.filepath = "//does-not-exist.png"
        next(n for n in self.material.node_tree.nodes if n.type == "TEX_IMAGE").image = missing
        snapshot = self.snapshot()
        self.assertIsNone(snapshot.materials["Tex"].base_color_texture)
        self.assertTrue(any("no pixels" in w for w in snapshot.materials["Tex"].warnings))


class MirrorTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = textured_material("Tex", image("Checker"))

    def apply(self, device, count=1):
        for i in range(count):
            plane(f"P{i}", self.material, location=(i * 3, 0, 0))
        bpy.context.view_layer.update()
        mirror = sync.SceneMirror(device)
        mirror.apply(sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True))
        return mirror

    def test_a_sampler_colours_the_material(self):
        device = TextureDevice()
        self.apply(device)
        (sampler,) = device.of_kind("Sampler")
        parameters = device.objects[sampler]["parameters"]
        self.assertEqual(device.objects[sampler]["subtype"], "image2D")
        self.assertEqual((parameters["inAttribute"], parameters["filter"], parameters["wrapMode1"]),
                         ("attribute0", "linear", "repeat"))
        image_array = device.objects[parameters["image"]]["parameters"]
        self.assertEqual((image_array["type"], image_array["size"], image_array["bytes"]),
                         (anari.UFIXED8_RGBA_SRGB, (8, 4), 8 * 4 * 4))
        (material,) = device.of_kind("Material")
        self.assertEqual(device.objects[material]["parameters"]["baseColor"], sampler)
        self.assertEqual(device.objects[material]["types"]["baseColor"], anari.SAMPLER)
        (geometry,) = device.of_kind("Geometry")
        self.assertIn("vertex.attribute0", device.objects[geometry]["parameters"])

    def test_merged_chunks_keep_their_uvs_and_share_one_sampler(self):
        device = TextureDevice()
        mirror = self.apply(device, sync.BATCH_MIN_OBJECTS)
        self.assertEqual([chunk.key for chunk in mirror.chunks], [("Tex", False, True)])
        self.assertEqual(len(device.of_kind("Sampler")), 1)
        geometry = next(h for h in mirror.chunks[0].entry[1] if device.objects[h]["kind"] == "Geometry")
        self.assertIn("vertex.attribute0", device.objects[geometry]["parameters"])

    def test_without_samplers_the_mean_colour_is_drawn(self):
        device = TextureDevice(samplers=False)
        self.apply(device)
        self.assertFalse(device.of_kind("Sampler"))
        (material,) = device.of_kind("Material")
        np.testing.assert_allclose(device.objects[material]["parameters"]["baseColor"], (0.5, 0.0, 0.5), atol=1e-3)
        _support, _parameters, warnings = materials.material_export(
            materials.material_description(self.material), device.support
        )
        self.assertIn("cannot draw image textures", warnings[0])


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
