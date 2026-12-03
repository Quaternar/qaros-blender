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

    def __init__(self, samplers=True, extensions=()):
        self.extension_names = tuple(extensions)
        parameters =[("baseColor", anari.FLOAT32_VEC3), ("opacity", anari.FLOAT32), ("alphaMode", anari.STRING),
                      ("metallic", anari.FLOAT32), ("roughness", anari.FLOAT32), ("emissive", anari.FLOAT32_VEC3)]
        if samplers:  # as VisGL and VisRTX advertise them
            parameters += [(name, anari.SAMPLER) for name in ("baseColor", "opacity", "metallic", "roughness",
                                                               "emissive", "normal")]
        self.support = anari.MaterialSupport(
            "physicallyBased", parameters, ("opaque", "blend"), image_samplers=samplers
        )
        self.objects = {}

    def material_support(self):
        return self.support

    def extensions(self):
        return self.extension_names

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
        self.assertEqual(description.warnings, ("Base Color is linked; a Mix with no image; using its constant value.",))
        np.testing.assert_allclose(description.base_color, (0.8, 0.8, 0.8), atol=1e-6)

    def test_an_image_node_without_an_image_uses_the_viewport_colour(self):
        material = textured_material("Tex", self.img)
        next(n for n in material.node_tree.nodes if n.type == "TEX_IMAGE").image = None
        description = materials.material_description(material)
        self.assertIsNone(description.base_color_texture)
        self.assertIn("no image", description.warnings[0])


def node(material, kind):
    return material.node_tree.nodes.new(kind)


def link(material, output, socket):
    material.node_tree.links.new(output, socket)


def shader(material):
    return material.node_tree.nodes["Principled BSDF"]


def image_node(material):
    return next(n for n in material.node_tree.nodes if n.type == "TEX_IMAGE")


class GraphTests(unittest.TestCase):
    """The nodes between an image and an input become the sampler's transforms."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.img = image("Checker")
        self.material = textured_material("Tex", self.img)

    def description(self):
        return materials.material_description(self.material)

    def test_separate_color_channels_feed_metallic_and_roughness(self):
        separate = node(self.material, "ShaderNodeSeparateColor")
        link(self.material, image_node(self.material).outputs["Color"], separate.inputs["Color"])
        link(self.material, separate.outputs["Green"], shader(self.material).inputs["Roughness"])
        link(self.material, separate.outputs["Blue"], shader(self.material).inputs["Metallic"])
        description = self.description()
        roughness, metallic = description.texture("roughness"), description.texture("metallic")
        self.assertEqual((roughness.encoding, metallic.encoding), ("linear", "linear"))
        self.assertEqual(roughness.apply((0.1, 0.6, 0.3, 1.0))[0], 0.6)
        self.assertEqual(metallic.apply((0.1, 0.6, 0.3, 1.0))[0], 0.3)
        self.assertFalse(description.warnings)

    def test_image_colour_into_a_value_is_its_luminance(self):
        link(self.material, image_node(self.material).outputs["Color"], shader(self.material).inputs["Roughness"])
        value = self.description().texture("roughness").apply((1.0, 0.0, 0.0, 1.0))[0]
        self.assertAlmostEqual(value, 0.2126, places=4)

    def test_image_alpha_feeds_opacity(self):
        link(self.material, image_node(self.material).outputs["Alpha"], shader(self.material).inputs["Alpha"])
        self.assertEqual(self.description().texture("opacity").apply((0.0, 0.0, 0.0, 0.25))[0], 0.25)

    def test_mapping_becomes_the_input_transform(self):
        mapping = node(self.material, "ShaderNodeMapping")
        coordinates = node(self.material, "ShaderNodeTexCoord")
        mapping.inputs["Scale"].default_value = (4.0, 2.0, 1.0)
        mapping.inputs["Location"].default_value = (0.5, 0.0, 0.0)
        link(self.material, coordinates.outputs["UV"], mapping.inputs["Vector"])
        link(self.material, mapping.outputs["Vector"], image_node(self.material).inputs["Vector"])
        matrix = materials.rows(self.description().base_color_texture.in_transform)
        self.assertEqual((matrix[0][0], matrix[1][1], matrix[0][3]), (4.0, 2.0, 0.5))

    def test_a_mix_with_a_constant_colour_becomes_the_output_transform(self):
        mix = node(self.material, "ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        by_id = {s.identifier: s for s in mix.inputs}
        by_id["Factor_Float"].default_value = 1.0
        by_id["B_Color"].default_value = (0.5, 1.0, 0.25, 1.0)
        link(self.material, image_node(self.material).outputs["Color"], by_id["A_Color"])
        link(self.material, mix.outputs["Result"], shader(self.material).inputs["Base Color"])
        texture = self.description().base_color_texture
        self.assertEqual(texture.apply((1.0, 1.0, 1.0, 1.0))[:3], (0.5, 1.0, 0.25))

    def test_emission_strength_scales_the_emission_image(self):
        link(self.material, image_node(self.material).outputs["Color"], shader(self.material).inputs["Emission Color"])
        shader(self.material).inputs["Emission Strength"].default_value = 3.0
        description = self.description()
        self.assertEqual(description.texture("emission").apply((0.5, 0.5, 0.5, 1.0))[:3], (1.5, 1.5, 1.5))
        self.assertEqual(description.emission_strength, 1.0)

    def test_a_normal_map_feeds_normal(self):
        normal_map = node(self.material, "ShaderNodeNormalMap")
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])
        texture = self.description().texture("normal")
        self.assertEqual(texture.encoding, "linear")

    def test_unevaluated_nodes_are_reported_once_each(self):
        value = node(self.material, "ShaderNodeValue")
        link(self.material, value.outputs[0], shader(self.material).inputs["Metallic"])
        ramp = node(self.material, "ShaderNodeValToRGB")
        link(self.material, ramp.outputs["Color"], shader(self.material).inputs["Base Color"])
        warnings = self.description().warnings
        self.assertEqual(len(warnings), 2)
        self.assertIn("Metallic is linked; Value is not evaluated", warnings[1])

    def test_solid_texture_colour_keeps_the_base_color_image(self):
        from qaros_anari import shading

        description = self.description()
        solid = shading.Shading(shading.SOLID, color_type="TEXTURE")
        shaded = shading.shaded_description("Tex", description, solid)
        self.assertEqual(shaded.base_color_texture, description.base_color_texture)
        self.assertFalse(shaded.is_principled)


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
        np.testing.assert_allclose(pixels.mean, (0.5, 0.0, 0.5, 1.0), atol=1e-3)

    def test_data_images_are_sent_linear(self):
        img = image("Rough", (4, 2), ((0.5, 0.5, 0.5, 1.0), BLUE))  # an sRGB image used as data
        pixels = textures.texture_pixels(img, encoding="linear")
        self.assertEqual(pixels.anari_type, anari.UFIXED8_VEC4)
        data = np.frombuffer(pixels.data, dtype=np.uint8).reshape(2, 4, 4)
        self.assertAlmostEqual(int(data[0, 0, 0]), 55, delta=1)  # sRGB 0.5 is linear 0.214
        data_image = bpy.data.images.new("Data", 4, 2, alpha=True)
        data_image.colorspace_settings.name = "Non-Color"  # before the pixels: a change resets them
        data_image.pixels.foreach_set(np.tile(np.array((0.5, 0.5, 0.5, 1.0), dtype=np.float32), 8))
        raw = np.frombuffer(textures.texture_pixels(data_image, encoding="linear").data, dtype=np.uint8).reshape(2, 4, 4)
        self.assertAlmostEqual(int(raw[0, 0, 0]), 128, delta=1)  # non-colour data is sent as it is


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
        ((source, encoding),) = first.textures
        self.assertEqual((source[1], encoding), ("Checker", "srgb"))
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

    def test_a_repainted_image_is_sent_again(self):
        self.snapshot()
        img = bpy.data.images["Checker"]
        img.pixels.foreach_set(np.tile(np.array(BLUE, dtype=np.float32), 8 * 4))
        self.capture.invalidate_images({"Checker"})
        again = self.snapshot(full=False)
        self.assertFalse(again.textures, "only materials that changed carry textures")
        again = self.capture.capture(
            bpy.context.evaluated_depsgraph_get(), (), False, materials.material_descriptions(bpy.data.materials)
        )
        (pixels,) = again.textures.values()
        np.testing.assert_allclose(again.materials["Tex"].base_color, (0.0, 0.0, 1.0), atol=1e-3)
        self.assertEqual(np.frombuffer(pixels.data, dtype=np.uint8)[2], 255)


class MirrorTests(unittest.TestCase):
    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = textured_material("Tex", image("Checker"))

    def apply(self, device, count=1, backend=None):
        for i in range(count):
            plane(f"P{i}", self.material, location=(i * 3, 0, 0))
        bpy.context.view_layer.update()
        mirror = sync.SceneMirror(device, backend)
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

    def test_every_textured_input_gets_a_sampler_and_normal_maps_get_tangents(self):
        separate = node(self.material, "ShaderNodeSeparateColor")
        link(self.material, image_node(self.material).outputs["Color"], separate.inputs["Color"])
        link(self.material, separate.outputs["Green"], shader(self.material).inputs["Roughness"])
        link(self.material, image_node(self.material).outputs["Alpha"], shader(self.material).inputs["Alpha"])
        normal_map = node(self.material, "ShaderNodeNormalMap")
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])
        device = TextureDevice()
        self.apply(device)
        (material,) = device.of_kind("Material")
        types = device.objects[material]["types"]
        for name in ("baseColor", "roughness", "opacity", "normal"):
            self.assertEqual(types[name], anari.SAMPLER, name)
        self.assertEqual(device.objects[material]["parameters"]["alphaMode"], "blend")
        arrays = [device.objects[h]["parameters"]["type"] for h in device.of_kind("Array2D")]
        self.assertEqual(sorted(arrays), sorted([anari.UFIXED8_RGBA_SRGB, anari.UFIXED8_VEC4]))
        roughness = device.objects[device.objects[material]["parameters"]["roughness"]]["parameters"]
        self.assertIn("outTransform", roughness)
        (geometry,) = device.of_kind("Geometry")
        self.assertIn("vertex.tangent", device.objects[geometry]["parameters"])

    def link_normal_map(self):
        normal_map = node(self.material, "ShaderNodeNormalMap")
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])

    def test_visgl_draws_the_normal_map_when_it_lists_the_extension(self):
        self.link_normal_map()
        device = TextureDevice(extensions=("ANARI_KHR_GEOMETRY_TRIANGLE", sync.VISGL_NORMAL_MAP))
        self.apply(device, backend="visgl")
        (material,) = device.of_kind("Material")
        self.assertEqual(device.objects[material]["types"]["normal"], anari.SAMPLER)

    def test_an_older_visgl_leaves_the_normal_map_out_and_says_why(self):
        # It advertises `normal` (TextureDevice does) but ignores it: only the extension tells.
        self.link_normal_map()
        device = TextureDevice(extensions=("ANARI_KHR_GEOMETRY_TRIANGLE",))
        mirror = self.apply(device, backend="visgl")
        (material,) = device.of_kind("Material")
        self.assertNotIn("normal", device.objects[material]["parameters"])
        self.assertEqual(device.objects[material]["types"]["baseColor"], anari.SAMPLER)
        _support, _parameters, warnings = materials.material_export(
            materials.material_description(self.material), mirror.material_support
        )
        self.assertTrue(any("update QAROS" in w and "Normal drawn flat" in w for w in warnings), warnings)

    def test_the_extension_matters_only_on_visgl(self):
        self.assertIsNone(sync.normal_map_reason("visrtx", ()))
        self.assertIsNone(sync.normal_map_reason(None, ()))
        self.assertIsNone(sync.normal_map_reason("visgl", (sync.VISGL_NORMAL_MAP,)))
        self.assertIsNotNone(sync.normal_map_reason("visgl", ()))

    def test_removing_a_normal_map_unsets_it(self):
        normal_map = node(self.material, "ShaderNodeNormalMap")
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])
        device = TextureDevice()
        mirror = self.apply(device)
        for link_ in list(shader(self.material).inputs["Normal"].links):
            self.material.node_tree.links.remove(link_)
        mirror.update_materials({"Tex": materials.material_description(self.material)})
        (material,) = device.of_kind("Material")
        self.assertNotIn("normal", device.objects[material]["parameters"])

    def test_new_pixels_replace_the_image_in_its_sampler(self):
        device = TextureDevice()
        capture = sync.SceneCapture()
        plane("P", self.material)
        bpy.context.view_layer.update()
        mirror = sync.SceneMirror(device)
        mirror.apply(capture.capture(bpy.context.evaluated_depsgraph_get(), (), True))
        (sampler,) = device.of_kind("Sampler")
        before = device.objects[sampler]["parameters"]["image"]
        capture.invalidate_images({"Checker"})
        mirror.apply(capture.capture(
            bpy.context.evaluated_depsgraph_get(), (), False, materials.material_descriptions(bpy.data.materials)
        ))
        after = device.objects[sampler]["parameters"]["image"]
        self.assertNotEqual(before, after)
        self.assertTrue(device.objects[before].get("released"))


class TangentTests(unittest.TestCase):
    def test_tangents_follow_u_and_are_perpendicular_to_the_normal(self):
        positions = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0]], dtype=np.float32)
        normals = np.array([[0, 0, 1]] * 3, dtype=np.float32)
        indices = np.array([[0, 1, 2]], dtype=np.uint32)
        uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)
        tangents = sync.part_tangents_from(positions, normals, indices, uvs)
        np.testing.assert_allclose(tangents[:, :3], [[1, 0, 0]] * 3, atol=1e-6)
        np.testing.assert_allclose(tangents[:, 3], [1, 1, 1])
        mirrored = sync.part_tangents_from(positions, normals, indices, uvs * [1, -1])
        np.testing.assert_allclose(mirrored[:, 3], [-1, -1, -1])


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
