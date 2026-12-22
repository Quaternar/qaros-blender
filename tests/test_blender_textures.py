# SPDX-License-Identifier: MIT
"""Image textures: an Image Texture feeding Base Color streams as an ANARI image2D sampler over the
mesh's UVs; a backend without samplers draws the image's mean colour. Needs no ANARI device (a
recording fake stands in for it):

    blender -b --factory-startup --python-exit-code 1 --python test_blender_textures.py"""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from qaros_anari import anari, blender_support, block_compression, materials, sync, textures  # noqa: E402
from qaros_anari.texture_graph import Coordinates  # noqa: E402

# One capture reads every image: these tests check what is read, not when (the read budget has
# its own tests, DeferredReadTests in test_blender_textures.py).
sync.IMAGE_READ_SECONDS = float("inf")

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

    def array(self, data_type, count, data=None, item_bytes=None):
        handle = self.new("Array")
        if data is not None and not isinstance(data, list):
            self.objects[handle]["parameters"].update(type=data_type, count=count, data=bytes(data))
        return handle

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

    def normal_map_strength(self, strength):
        """The normal TextureReference and warnings with a Normal Map node of `strength`."""
        normal_map = node(self.material, "ShaderNodeNormalMap")
        normal_map.inputs["Strength"].default_value = strength
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])
        description = self.description()
        return description.texture("normal"), description.warnings

    def test_normal_map_strength_bends_the_normal_as_blender_does(self):
        """Blender: normalize(N + (n - N) * max(strength, 0)), N the tangent frame's (0, 0, 1) and n
        the texel's unit normal. The device normalises the sampler's 2c - 1."""
        def unit(v):
            v = np.asarray(v, dtype=np.float64)
            return v / np.linalg.norm(v)

        flat = np.array((0.0, 0.0, 1.0))
        texels = [unit(v) for v in ((0.6, 0.0, 0.8), (-0.3, 0.5, 0.81), (0.0, -0.9, 0.44), (0.0, 0.0, 1.0))]
        for strength in (0.0, 0.25, 0.5, 2.0, 5.0, -1.0):
            texture, warnings = self.normal_map_strength(strength)
            self.assertFalse(warnings, warnings)
            for n in texels:
                colour = tuple((n + 1.0) / 2.0) + (1.0,)
                streamed = unit(np.array(texture.apply(colour)[:3]) * 2.0 - 1.0)
                blender = unit(flat + (n - flat) * max(strength, 0.0))
                with self.subTest(strength=strength, n=tuple(n)):
                    np.testing.assert_allclose(streamed, blender, atol=1e-6)

    def test_normal_map_strength_1_leaves_the_texel_as_it_is(self):
        texture, warnings = self.normal_map_strength(1.0)
        self.assertIsNone(texture.out_transform)
        self.assertIsNone(texture.out_offset)
        self.assertFalse(warnings)

    def test_a_linked_normal_map_strength_is_drawn_at_1(self):
        normal_map = node(self.material, "ShaderNodeNormalMap")
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])
        link(self.material, node(self.material, "ShaderNodeValue").outputs[0], normal_map.inputs["Strength"])
        description = self.description()
        self.assertIsNone(description.texture("normal").out_transform)
        self.assertIn("Normal Map Strength is linked; drawn at 1.", description.warnings)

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


TEXELS = [(0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0, 1.0), (0.1, 0.6, 0.3, 1.0), (0.9, 0.25, 0.7, 0.5)]


def mix_node(material, blend_type, factor, other, image_in="A", clamp=False):
    """A Mix (Color) of the Tex image with the constant colour `other`; returns its Result socket."""
    mix = node(material, "ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = blend_type
    mix.clamp_result = clamp
    by_id = {s.identifier: s for s in mix.inputs}
    by_id["Factor_Float"].default_value = factor
    by_id["B_Color" if image_in == "A" else "A_Color"].default_value = (*other, 1.0)
    link(material, image_node(material).outputs["Color"], by_id[f"{image_in}_Color"])
    return next(s for s in mix.outputs if s.identifier == "Result_Color")


def math_node(material, operation, inputs, clamp=False):
    """A Math node; `inputs` holds constants, or an output socket to link."""
    math_node = node(material, "ShaderNodeMath")
    math_node.operation = operation
    math_node.use_clamp = clamp
    for socket, value in zip(math_node.inputs, inputs):
        if isinstance(value, float):
            socket.default_value = value
        else:
            link(material, value, socket)
    return math_node.outputs["Value"]


class NodeChainTests(unittest.TestCase):
    """Nodes between the image and the input that stay affine on its texels, checked against Blender's
    own formulas (its GPU and SVM node code); anything that clips the image's values is not followed."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = textured_material("Tex", image("Checker"))

    def into(self, output, socket_name):
        link(self.material, output, shader(self.material).inputs[socket_name])
        return materials.material_description(self.material)

    def assert_colour(self, description, blender, key="base_color"):
        texture = description.texture(key)
        self.assertIsNotNone(texture, description.warnings)
        self.assertFalse(description.warnings, description.warnings)
        for texel in TEXELS:
            np.testing.assert_allclose(texture.apply(texel)[:3], blender(np.array(texel[:3])), atol=1e-6,
                                       err_msg=str(texel))

    def assert_value(self, description, key, blender):
        texture = description.texture(key)
        self.assertIsNotNone(texture, description.warnings)
        self.assertFalse(description.warnings, description.warnings)
        for texel in TEXELS:
            self.assertAlmostEqual(texture.apply(texel)[0], blender(np.array(texel[:3])), places=6, msg=str(texel))

    def assert_not_followed(self, description, socket_name, reason):
        """The sampler cannot repeat the chain (`reason`): the input streams as a texture of its own,
        the chain evaluated per texel (texel_graph; checked against Cycles in test_blender_texel_graph)."""
        key = {"Base Color": "base_color", "Roughness": "roughness"}[socket_name]
        self.assertEqual(description.texture(key).source[0], "derived", reason)
        self.assertFalse(description.warnings)

    def test_mix_add_subtract_and_screen_with_a_constant(self):
        f, b = 0.4, np.array((0.2, 0.5, 0.9))
        blender = {  # result of (A, B) by factor f
            "ADD": lambda a, b: a + f * b,
            "SUBTRACT": lambda a, b: a - f * b,
            "SCREEN": lambda a, b: 1.0 - (1.0 - f + f * (1.0 - b)) * (1.0 - a),
        }
        for blend_type, formula in blender.items():
            for image_in in ("A", "B"):
                with self.subTest(blend_type=blend_type, image_in=image_in):
                    self.setUp()
                    description = self.into(mix_node(self.material, blend_type, f, b, image_in), "Base Color")
                    if image_in == "A":
                        self.assert_colour(description, lambda c: formula(c, b))
                    else:
                        self.assert_colour(description, lambda c: formula(b, c))

    def test_a_mix_that_clamps_is_affine_only_where_it_clips_nothing(self):
        description = self.into(mix_node(self.material, "MIX", 0.5, (0.2, 0.4, 0.6), clamp=True), "Base Color")
        self.assert_colour(description, lambda c: 0.5 * c + 0.5 * np.array((0.2, 0.4, 0.6)))
        self.setUp()
        description = self.into(mix_node(self.material, "ADD", 0.5, (0.2, 0.4, 0.6), clamp=True), "Base Color")
        self.assert_not_followed(description, "Base Color", "a Mix that clips the image's values")

    def test_invert(self):
        for factor in (1.0, 0.3):
            with self.subTest(factor=factor):
                self.setUp()
                invert = node(self.material, "ShaderNodeInvert")
                invert.inputs["Fac"].default_value = factor
                link(self.material, image_node(self.material).outputs["Color"], invert.inputs["Color"])
                description = self.into(invert.outputs["Color"], "Base Color")
                self.assert_colour(description, lambda c: (1 - factor) * c + factor * (1 - c))

    def bright_contrast(self, bright, contrast):
        node_ = node(self.material, "ShaderNodeBrightContrast")
        node_.inputs["Bright"].default_value = bright
        node_.inputs["Contrast"].default_value = contrast
        link(self.material, image_node(self.material).outputs["Color"], node_.inputs["Color"])
        return self.into(node_.outputs["Color"], "Base Color")

    def test_bright_contrast_that_keeps_colours_above_0(self):
        bright, contrast = 0.2, 0.3
        self.assert_colour(self.bright_contrast(bright, contrast),
                           lambda c: np.maximum(0.0, (1 + contrast) * c + bright - contrast / 2))

    def test_bright_contrast_that_clips_dark_colours_is_derived(self):
        self.assert_not_followed(self.bright_contrast(0.0, 0.4), "Base Color",
                                 "a Brightness/Contrast that clips the image's values")

    def green_into_math(self):
        separate = node(self.material, "ShaderNodeSeparateColor")
        link(self.material, image_node(self.material).outputs["Color"], separate.inputs["Color"])
        return separate.outputs["Green"]

    def test_math_with_constants_on_a_value(self):
        cases = (
            ("ADD", (None, 0.2), lambda g: g + 0.2),
            ("ADD", (0.2, None), lambda g: 0.2 + g),
            ("SUBTRACT", (None, 0.1), lambda g: g - 0.1),
            ("SUBTRACT", (1.0, None), lambda g: 1.0 - g),
            ("MULTIPLY", (0.5, None), lambda g: 0.5 * g),
            ("DIVIDE", (None, 4.0), lambda g: g / 4.0),
            ("DIVIDE", (None, 0.0), lambda g: 0.0),  # Blender's safe division
            ("MULTIPLY_ADD", (None, 0.5, 0.25), lambda g: g * 0.5 + 0.25),
            ("MULTIPLY_ADD", (0.5, None, 0.25), lambda g: 0.5 * g + 0.25),
            ("MULTIPLY_ADD", (0.5, 0.4, None), lambda g: 0.2 + g),
        )
        for operation, inputs, blender in cases:
            with self.subTest(operation=operation, inputs=inputs):
                self.setUp()
                green = self.green_into_math()
                output = math_node(self.material, operation, [green if v is None else v for v in inputs])
                self.assert_value(self.into(output, "Roughness"), "roughness", lambda c: blender(c[1]))

    def test_chained_math_and_a_clamp_that_clips_nothing(self):
        scaled = math_node(self.material, "MULTIPLY", [self.green_into_math(), 0.5], clamp=True)
        shifted = math_node(self.material, "ADD", [scaled, 0.2])
        clamp = node(self.material, "ShaderNodeClamp")
        link(self.material, shifted, clamp.inputs["Value"])
        self.assert_value(self.into(clamp.outputs["Result"], "Roughness"), "roughness", lambda c: 0.5 * c[1] + 0.2)

    def test_math_and_clamp_that_clip_are_derived(self):
        doubled = math_node(self.material, "MULTIPLY", [self.green_into_math(), 2.0], clamp=True)
        self.assert_not_followed(self.into(doubled, "Roughness"), "Roughness", "a Math that clips the image's values")
        self.setUp()
        clamp = node(self.material, "ShaderNodeClamp")
        clamp.inputs["Min"].default_value = 0.2
        link(self.material, self.green_into_math(), clamp.inputs["Value"])
        self.assert_not_followed(self.into(clamp.outputs["Result"], "Roughness"), "Roughness",
                                 "a Clamp that clips the image's values")

    def test_math_that_is_not_affine_is_derived(self):
        power = math_node(self.material, "POWER", [self.green_into_math(), 2.0])
        self.assert_not_followed(self.into(power, "Roughness"), "Roughness", "a Math Power")

    def test_a_value_into_a_colour_is_grey(self):
        output = math_node(self.material, "MULTIPLY", [self.green_into_math(), 0.5])
        self.assert_colour(self.into(output, "Base Color"), lambda c: np.repeat(0.5 * c[1], 3))
        self.assertEqual(self.into(output, "Base Color").base_color_texture.apply((0.0, 0.0, 0.0, 0.0))[3], 1.0)

    def test_a_colour_node_into_a_value_is_its_luminance(self):
        invert = node(self.material, "ShaderNodeInvert")
        link(self.material, image_node(self.material).outputs["Color"], invert.inputs["Color"])
        self.assert_value(self.into(invert.outputs["Color"], "Roughness"), "roughness",
                          lambda c: float(np.dot(1 - c, (0.2126, 0.7152, 0.0722))))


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

    def test_an_8_bit_image_waits_for_the_worker_as_bytes(self):
        img = image("Halves", (8, 4), ((0.5, 0.25, 1.0, 1.0), BLUE))
        pixels = textures.image_pixels(img)
        self.assertEqual(pixels.values.dtype, np.uint8)
        np.testing.assert_array_equal(pixels.values[0, 0], (128, 64, 255, 255))
        resolved = pixels.resolve()
        self.assertIsNone(pixels.values, "the copy is dropped once decoded")
        self.assertIs(pixels.resolve(), resolved, "decoded once")

    def test_decoding_on_the_worker_gives_what_one_pass_on_the_ui_thread_gave(self):
        rng = np.random.default_rng(7)
        cases = [  # (colour space, float buffer, encoding, max size, border)
            ("sRGB", False, "srgb", 64, False), ("sRGB", False, "linear", 64, False),
            ("sRGB", False, "hdr", 64, True), ("Non-Color", False, "srgb", 64, False),
            ("Non-Color", False, "linear", 16, True), ("sRGB", False, "srgb", 16, False),
            ("Linear Rec.709", True, "srgb", 64, False), ("Linear Rec.709", True, "linear", 16, False),
            ("Linear Rec.709", True, "hdr", 64, True), ("Linear Rec.709", True, "hdr", 16, False),
        ]
        for colour_space, float_buffer, encoding, max_size, border in cases:
            with self.subTest(colour_space=colour_space, float_buffer=float_buffer, encoding=encoding,
                              max_size=max_size, border=border):
                img = bpy.data.images.new("Random", 40, 24, alpha=True, float_buffer=float_buffer)
                img.colorspace_settings.name = colour_space  # before the pixels: a change resets them
                values = rng.random((24, 40, 4), dtype=np.float32)
                if float_buffer:
                    values[..., :3] *= 3.0
                    values[0, 0, 0], values[0, 1, 1] = np.nan, np.inf
                img.pixels.foreach_set(values.ravel())
                expected = one_pass_pixels(img, max_size, encoding, border)
                pixels = textures.image_pixels(img, max_size, encoding, border)
                self.assertEqual((pixels.encoding, pixels.clipped, pixels.float_texels),
                                 (expected.encoding, expected.clipped or expected.float_texels, expected.float_texels))
                # The mean is the texels' own in linear light, as the one pass gave it at full size
                # (from an averaged-down copy it averaged display values first).
                full_size = one_pass_pixels(img, textures.MAX_TEXTURE_SIZE, encoding, border)
                np.testing.assert_allclose(pixels.mean, full_size.mean, rtol=1e-4, atol=1e-5)
                got = pixels.resolve()
                self.assertEqual((got.width, got.height, got.encoding, got.float_texels),
                                 (expected.width, expected.height, expected.encoding, expected.float_texels))
                kind = np.float32 if expected.float_texels else np.uint8
                a = np.frombuffer(got.data, dtype=kind).astype(np.float64)
                b = np.frombuffer(expected.data, dtype=kind).astype(np.float64)
                np.testing.assert_allclose(a, b, atol=1e-5 if expected.float_texels else 1.0)
                bpy.data.images.remove(img)


def one_pass_pixels(image, max_size, encoding, border):
    """textures.texture_pixels as it was before the worker decoded images (one pass, floats): the
    reference ImagePixels must match."""
    columns, rows = image.size
    channels = image.channels
    values = np.empty(columns * rows * channels, dtype=np.float32)
    image.pixels.foreach_get(values)
    pixels = textures.rgba(np.nan_to_num(values.reshape(rows, columns, channels), nan=0.0,
                                         posinf=textures.HDR_LIMIT, neginf=0.0), channels)
    clipped = bool(image.is_float) and bool((pixels[:, :, :3] > 1.0 + 0.5 / 255.0).any())
    if encoding == "hdr":
        if clipped:
            return textures.float_pixels(pixels, min(max_size, textures.MAX_HDR_TEXTURE_SIZE), border)
        encoding = "srgb"
    display = not image.is_float and image.colorspace_settings.name == "sRGB"
    if encoding == "srgb" and not display:
        pixels = np.concatenate([textures.linear_to_srgb(pixels[:, :, :3]), pixels[:, :, 3:]], axis=2)
    elif encoding == "linear" and display:
        pixels = np.concatenate([textures.srgb_to_linear(np.clip(pixels[:, :, :3], 0.0, 1.0)), pixels[:, :, 3:]], axis=2)
    pixels = textures.box_downsample(np.clip(pixels, 0.0, 1.0), max_size)
    step = max(1, max(pixels.shape[:2]) // 256)
    sample = pixels[::step, ::step].astype(np.float64)
    rgb = textures.srgb_to_linear(sample[:, :, :3]) if encoding == "srgb" else sample[:, :, :3]
    mean = tuple(float(c) for c in rgb.mean(axis=(0, 1))) + (float(sample[:, :, 3].mean()),)
    pixels = textures.bordered(pixels, border)
    data = np.ascontiguousarray(np.round(pixels * 255.0).astype(np.uint8))
    return textures.TexturePixels(pixels.shape[1], pixels.shape[0], data.tobytes(), mean, encoding, clipped)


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
        ((source, encoding, clip),) = first.textures
        self.assertEqual((source[1], encoding, clip), ("Checker", "srgb", False))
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
        self.assertEqual(np.frombuffer(pixels.resolve().data, dtype=np.uint8)[2], 255)


GLTF = Path(__file__).resolve().parent / "gltf" / "orm_normal.glb"


class GltfTests(unittest.TestCase):
    """What Blender's glTF importer builds: an occlusion/roughness/metallic image through Separate
    Color, a normal map whose Normal Map node names the UV map (tests/gltf/make_orm_normal_glb.py)."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_packed_orm_and_normal_map_become_samplers_without_warnings(self):
        bpy.ops.import_scene.gltf(filepath=str(GLTF))
        description = materials.material_description(bpy.data.materials["OrmNormal"])
        roughness, metallic, normal = (description.texture(k) for k in ("roughness", "metallic", "normal"))
        self.assertEqual((roughness.source[1], metallic.source[1]), ("ORM", "ORM"))
        texel = (1.0, 0.3, 0.7, 1.0)  # occlusion, roughness, metallic
        self.assertEqual((roughness.apply(texel)[0], metallic.apply(texel)[0]), (0.3, 0.7))
        self.assertEqual((normal.source[1], normal.encoding), ("Normal", "linear"))
        self.assertEqual(description.warnings, ())

    def test_images_on_two_named_uv_maps_read_one_attribute_each(self):
        material = textured_material("Tex", image("Checker"), uv_map="First")
        image_on_uv_map(material, "Rough", "Second", "Roughness")
        description = materials.material_description(material)
        self.assertEqual(description.warnings, ())
        obj = plane("Plane", material)
        obj.data.uv_layers.new(name="Second")
        obj.data.uv_layers[0].name = "First"
        obj.data.uv_layers["Second"].uv.foreach_set("vector", np.full(8, 0.25, dtype=np.float32))
        bpy.context.view_layer.update()
        (part,) = sync.mesh_parts(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()), {})
        self.assertEqual(sorted(map(tuple, sync.part_uvs(part).round(3))), [(0, 0), (0, 1), (1, 0), (1, 1)])
        np.testing.assert_allclose(sync.part_coordinates(part), 0.25)

    def test_images_on_three_uv_maps_warn(self):
        material = textured_material("Tex", image("Checker"), uv_map="First")
        image_on_uv_map(material, "Rough", "Second", "Roughness")
        image_on_uv_map(material, "Metal", "Third", "Metallic")
        self.assertEqual(materials.material_description(material).warnings,
                         ("Images read 3 different texture coordinates; those past the first 2 are drawn "
                          "through the first.",))


def image_on_uv_map(material, name, uv_map, socket):
    """An Image Texture `name` reading UV map `uv_map` into the Principled input `socket`."""
    tree = material.node_tree
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = image(name)
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = uv_map
    tree.links.new(uv.outputs["UV"], texture.inputs["Vector"])
    tree.links.new(texture.outputs["Color"], tree.nodes["Principled BSDF"].inputs[socket])
    return texture


def texture_coordinates(material, output, projection="FLAT", mapping_scale=None, target=None):
    """The material's Image Texture reading Texture Coordinate `output` (through a Mapping that
    scales by `mapping_scale`), in `projection`."""
    texture = image_node(material)
    texture.projection = projection
    coordinates = node(material, "ShaderNodeTexCoord")
    coordinates.object = target
    vector = coordinates.outputs[output]
    if mapping_scale is not None:
        mapping = node(material, "ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = mapping_scale
        link(material, vector, mapping.inputs["Vector"])
        vector = mapping.outputs["Vector"]
    link(material, vector, texture.inputs["Vector"])
    return texture


class CoordinateTests(unittest.TestCase):
    """Generated and Object coordinates, and Sphere, Tube and Box projection, computed per vertex as
    Cycles computes them per pixel (Quaternar/Quaternar#861)."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = textured_material("Tex", image("Checker"))

    def values(self, obj):
        bpy.context.view_layer.update()
        (part,) = sync.mesh_parts(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()), {})
        return part, sync.part_uvs(part)

    def test_generated_spans_the_texture_space(self):
        texture_coordinates(self.material, "Generated")
        description = materials.material_description(self.material)
        self.assertEqual(description.warnings, ())
        self.assertEqual(description.base_color_texture.coordinates, Coordinates("generated", "", None, "FLAT"))
        self.assertIsNone(description.base_color_texture.in_transform)
        part, values = self.values(plane("Plane", self.material))
        np.testing.assert_allclose(values, (part[0][:, :2] + 1.0) * 0.5, atol=1e-6)

    def test_object_coordinates_go_through_the_mapping(self):
        texture_coordinates(self.material, "Object", mapping_scale=(0.5, 2.0, 1.0))
        part, values = self.values(plane("Plane", self.material))
        np.testing.assert_allclose(values, part[0][:, :2] * (0.5, 2.0), atol=1e-6)

    def test_object_coordinates_of_another_object_follow_both_transforms(self):
        empty = bpy.data.objects.new("Empty", None)
        bpy.context.collection.objects.link(empty)
        empty.location = (1.0, 0.0, 0.0)
        texture_coordinates(self.material, "Object", target=empty)
        obj = plane("Plane", self.material, location=(0.0, 3.0, 0.0))
        part, values = self.values(obj)
        np.testing.assert_allclose(values, part[0][:, :2] + (-1.0, 3.0), atol=1e-6)
        capture = sync.SceneCapture()
        capture.capture(bpy.context.evaluated_depsgraph_get(), (), True)
        self.assertEqual(capture.moved_dependents({"Empty"}), {"Plane"})
        self.assertEqual(capture.moved_dependents({"Plane"}), {"Plane"})
        self.assertEqual(capture.moved_dependents({"Other"}), set())

    def test_sphere_projection_wraps_without_spanning_the_seam(self):
        texture_coordinates(self.material, "Generated", projection="SPHERE")
        bpy.ops.mesh.primitive_uv_sphere_add()
        sphere = bpy.context.active_object
        sphere.data.materials.append(self.material)
        part, values = self.values(sphere)
        spans = np.ptp(values[part[2].astype(np.int64)][:, :, 0], axis=1)
        self.assertLess(spans.max(), 0.5, "a triangle interpolates across the seam")
        east = np.argmin(np.linalg.norm(part[0] - (1.0, 0.0, 0.0), axis=1))
        np.testing.assert_allclose((values[east, 0] % 1.0, values[east, 1]), (0.25, 0.5), atol=1e-6)
        north = np.argmax(part[0][:, 2])
        self.assertAlmostEqual(float(values[north, 1]), 1.0, places=5)

    def test_tube_projection_reads_height_along_z(self):
        texture_coordinates(self.material, "Generated", projection="TUBE")
        bpy.ops.mesh.primitive_cylinder_add(depth=2.0)
        cylinder = bpy.context.active_object
        cylinder.data.materials.append(self.material)
        part, values = self.values(cylinder)
        side = np.abs(part[0][:, 2]) > 0.99
        np.testing.assert_allclose(values[side, 1], (part[0][side, 2] + 1.0) * 0.5, atol=1e-6)

    def test_box_projection_maps_each_face_onto_its_side(self):
        texture_coordinates(self.material, "Generated", projection="BOX")
        bpy.ops.mesh.primitive_cube_add()
        cube = bpy.context.active_object
        cube.data.materials.append(self.material)
        part, values = self.values(cube)
        self.assertGreater(len(part[0]), 8, "sides meeting at an edge read different texels")
        np.testing.assert_allclose(values.min(), 0.0, atol=1e-6)
        np.testing.assert_allclose(values.max(), 1.0, atol=1e-6)
        triangles = part[2].astype(np.int64)
        top = np.unique(triangles[(part[0][triangles][:, :, 2] > 0.99).all(axis=1)])
        generated = (part[0][top] + 1.0) * 0.5
        # Cycles' Box: a side facing +Z reads (1 - y, x).
        np.testing.assert_allclose(values[top], np.stack([1.0 - generated[:, 1], generated[:, 0]], axis=1), atol=1e-6)

    def test_box_blend_is_noted(self):
        texture_coordinates(self.material, "Generated", projection="BOX").projection_blend = 0.3
        self.assertIn("Base Color: Box projection Blend is drawn as 0 (one side per face).",
                      materials.material_description(self.material).warnings)

    def test_normal_coordinates_are_still_not_streamed(self):
        texture_coordinates(self.material, "Normal")
        description = materials.material_description(self.material)
        self.assertIsNone(description.base_color_texture)
        self.assertTrue(any("Normal" in w for w in description.warnings), description.warnings)

    def test_uv_and_generated_images_send_two_attributes(self):
        texture_coordinates(self.material, "Generated")
        image_on_uv_map(self.material, "Rough", "UVMap", "Roughness")
        device = TextureDevice()
        plane("Plane", self.material)
        bpy.context.view_layer.update()
        sync.SceneMirror(device, None).apply(sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True))
        (geometry,) = device.of_kind("Geometry")
        self.assertIn("vertex.attribute1", device.objects[geometry]["parameters"])
        (material,) = device.of_kind("Material")
        parameters = device.objects[material]["parameters"]
        attribute = {name: device.objects[parameters[name]]["parameters"]["inAttribute"]
                     for name in ("baseColor", "roughness")}
        self.assertEqual(attribute, {"baseColor": "attribute1", "roughness": "attribute0"})


def saved(folder, name, rgba, size=(4, 4), file_format="PNG", depth="8", float_buffer=False):
    """`rgba` written to `folder/name` by Blender (Standard view: the values as they are) and loaded."""
    scene = bpy.context.scene
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    settings = scene.render.image_settings
    settings.file_format = file_format
    settings.color_depth = depth
    settings.color_mode = "RGBA"
    img = bpy.data.images.new("tmp " + name, size[0], size[1], alpha=True, float_buffer=float_buffer)
    img.pixels.foreach_set(np.tile(np.array(rgba, dtype=np.float32), size[0] * size[1]))
    path = str(Path(folder) / name)
    img.save_render(path, scene=scene)
    bpy.data.images.remove(img)
    return path


def first_texel(pixels):
    return tuple(int(v) for v in np.frombuffer(pixels.data, dtype=np.uint8)[:4])


class ImageKindTests(unittest.TestCase):
    """Each kind of image Blender loads: streamed whole, in part (and the warning says which part), or
    not at all (the input keeps its constant, and the warning says why)."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # a loaded movie stays open
        self.addCleanup(self.folder.cleanup)

    def described(self, img):
        return materials.material_description(textured_material("Tex", img))

    def test_16_bit_png_sends_what_the_8_bit_png_sends(self):
        eight = textures.texture_pixels(bpy.data.images.load(saved(self.folder.name, "a8.png", (0.5, 0.25, 1.0, 1.0))))
        sixteen = bpy.data.images.load(saved(self.folder.name, "a16.png", (0.5, 0.25, 1.0, 1.0), depth="16"))
        self.assertTrue(sixteen.is_float, "Blender loads a 16-bit PNG as linear floats")
        pixels = textures.texture_pixels(sixteen)
        np.testing.assert_allclose(first_texel(pixels), first_texel(eight), atol=1)
        self.assertFalse(pixels.clipped)
        self.assertFalse(self.described(sixteen).warnings, self.described(sixteen).warnings)

    def test_exr_streams_as_linear_and_values_above_one_are_clipped_with_a_warning(self):
        linear = bpy.data.images.load(
            saved(self.folder.name, "grey.exr", (0.214, 0.214, 0.214, 1.0), file_format="OPEN_EXR", depth="32",
                  float_buffer=True))
        pixels = textures.texture_pixels(linear)
        self.assertAlmostEqual(first_texel(pixels)[0], 128, delta=1)  # linear 0.214 is sRGB 0.5
        self.assertFalse(pixels.clipped)
        bright = bpy.data.images.load(
            saved(self.folder.name, "bright.exr", (4.0, 0.5, 0.0, 1.0), file_format="OPEN_EXR", depth="32",
                  float_buffer=True))
        self.assertTrue(textures.texture_pixels(bright).clipped)
        plane("A", textured_material("Tex", bright))
        bpy.context.view_layer.update()
        snapshot = sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True)
        self.assertIsNotNone(snapshot.materials["Tex"].base_color_texture)
        self.assertIn("Image 'bright.exr' holds values above 1; they are drawn at 1.", snapshot.materials["Tex"].warnings)

    def test_a_packed_image_streams_without_its_file(self):
        path = saved(self.folder.name, "packed.png", RED)
        img = bpy.data.images.load(path)
        img.pack()
        Path(path).unlink()
        img.reload()
        self.assertEqual(first_texel(textures.texture_pixels(img)), (255, 0, 0, 255))
        self.assertFalse(self.described(img).warnings)

    def test_udim_streams_its_first_tile_and_says_so(self):
        saved(self.folder.name, "tile.1001.png", RED)
        saved(self.folder.name, "tile.1002.png", BLUE)
        img = bpy.data.images.load(str(Path(self.folder.name) / "tile.1001.png"))
        img.source = "TILED"
        img.filepath = str(Path(self.folder.name) / "tile.<UDIM>.png")
        img.reload()
        self.assertEqual(first_texel(textures.texture_pixels(img)), (255, 0, 0, 255))
        description = self.described(img)
        self.assertIsNotNone(description.base_color_texture)
        self.assertEqual(description.warnings, (
            "Base Color: UDIM image 'tile.1001.png' streams its tile 1001 only; the other tiles are left out.",))

    def test_a_movie_streams_its_first_frame_and_says_so(self):
        scene = bpy.context.scene
        scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 16, 16, 100
        scene.frame_start, scene.frame_end = 1, 2
        scene.render.image_settings.media_type = "VIDEO"
        scene.render.image_settings.file_format = "FFMPEG"
        scene.render.ffmpeg.format = "MPEG4"
        scene.render.ffmpeg.codec = "H264"
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.filepath = str(Path(self.folder.name) / "movie_")
        scene.camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
        scene.collection.objects.link(scene.camera)
        bpy.ops.render.render(animation=True)
        (movie,) = Path(self.folder.name).glob("movie_*")
        img = bpy.data.images.load(str(movie))
        self.assertEqual(img.source, "MOVIE")
        self.assertIsNotNone(textures.texture_pixels(img))
        description = self.described(img)
        self.assertIsNotNone(description.base_color_texture)
        self.assertEqual(description.warnings, (
            f"Base Color: movie '{img.name}' streams its first frame as a still image.",))

    def test_an_image_sequence_keeps_the_constant_and_says_why(self):
        saved(self.folder.name, "seq_0001.png", RED)
        saved(self.folder.name, "seq_0002.png", BLUE)
        img = bpy.data.images.load(str(Path(self.folder.name) / "seq_0001.png"))
        img.source = "SEQUENCE"
        description = self.described(img)
        self.assertIsNone(description.base_color_texture)
        self.assertEqual(description.warnings, (
            "Base Color is linked; image sequence 'seq_0001.png' is not streamed (Blender holds no pixels for it "
            "here); using its constant value.",))


def emission_material(name, img):
    """Black Base Color, `img` on Emission Color."""
    material = bpy.data.materials.new(name)
    blender_support.enable_nodes(material)
    tree = material.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    texture = tree.nodes.new("ShaderNodeTexImage")
    texture.image = img
    tree.links.new(texture.outputs["Color"], shader.inputs["Emission Color"])
    return material


class HdrEmissionTests(unittest.TestCase):
    """An emission image from a float image keeps its values above 1 (linear float32 texels); every
    other input, and a float image that stays within 1, goes as 8-bit texels."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def captured(self, material):
        plane("A", material)
        bpy.context.view_layer.update()
        return sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True)

    def test_a_float_emission_image_keeps_values_above_one(self):
        bright = image("Glow", colours=((4.0, 0.5, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), float_buffer=True)
        snapshot = self.captured(emission_material("Glow", bright))
        description = snapshot.materials["Glow"]
        self.assertEqual(description.texture("emission").encoding, "hdr")
        self.assertFalse(description.warnings, description.warnings)
        (pixels,) = snapshot.textures.values()
        self.assertTrue(pixels.float_texels)
        self.assertAlmostEqual(pixels.mean[0], 2.0, places=5)  # known before the worker decodes
        pixels = pixels.resolve()
        self.assertEqual((pixels.anari_type, pixels.item_bytes), (anari.FLOAT32_VEC4, 16))
        texels = np.frombuffer(pixels.data, dtype=np.float32).reshape(pixels.height, pixels.width, 4)
        np.testing.assert_allclose(texels[0, 0], (4.0, 0.5, 0.0, 1.0))
        self.assertAlmostEqual(pixels.mean[0], 2.0, places=5)  # the image's mean, unclipped

    def test_the_same_float_image_on_base_color_is_clipped_with_a_warning(self):
        bright = image("Glow", colours=((4.0, 0.5, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), float_buffer=True)
        snapshot = self.captured(textured_material("Tex", bright))
        self.assertEqual(snapshot.materials["Tex"].base_color_texture.encoding, "srgb")
        self.assertIn("Image 'Glow' holds values above 1; they are drawn at 1.", snapshot.materials["Tex"].warnings)
        (pixels,) = snapshot.textures.values()
        self.assertFalse(pixels.float_texels)

    def test_a_float_emission_image_within_one_goes_as_8_bit(self):
        dim = image("Dim", colours=((0.214, 0.214, 0.214, 1.0), (0.0, 0.0, 0.0, 1.0)), float_buffer=True)
        pixels = textures.texture_pixels(dim, encoding="hdr")
        self.assertFalse(pixels.float_texels)
        self.assertEqual(pixels.anari_type, anari.UFIXED8_RGBA_SRGB)
        self.assertAlmostEqual(int(np.frombuffer(pixels.data, dtype=np.uint8)[0]), 128, delta=1)

    def test_an_8_bit_emission_image_stays_srgb(self):
        snapshot = self.captured(emission_material("Glow", image("Glow")))
        self.assertEqual(snapshot.materials["Glow"].texture("emission").encoding, "srgb")

    def test_float_texels_are_averaged_down_to_the_hdr_limit(self):
        wide = image("Wide", size=(textures.MAX_HDR_TEXTURE_SIZE + 2, 2),
                     colours=((8.0, 8.0, 8.0, 1.0), (2.0, 2.0, 2.0, 1.0)), float_buffer=True)
        pixels = textures.texture_pixels(wide, encoding="hdr")
        self.assertTrue(pixels.float_texels)
        self.assertLessEqual(max(pixels.width, pixels.height), textures.MAX_HDR_TEXTURE_SIZE)
        self.assertEqual(len(pixels.data), pixels.width * pixels.height * 16)
        self.assertAlmostEqual(pixels.mean[0], 5.0, delta=0.01)

    def test_infinite_texels_become_the_hdr_limit(self):
        img = image("Inf", colours=((math.inf, 1.0, 1.0, 1.0), (2.0, 2.0, 2.0, 1.0)), float_buffer=True)
        texels = np.frombuffer(textures.texture_pixels(img, encoding="hdr").data, dtype=np.float32)
        self.assertEqual(texels[0], textures.HDR_LIMIT)

    def test_the_mirror_sends_float_texels_as_a_float32_array(self):
        plane("A", emission_material("Glow", image(
            "Glow", colours=((4.0, 0.5, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), float_buffer=True)))
        bpy.context.view_layer.update()
        device = TextureDevice()
        mirror = sync.SceneMirror(device)
        mirror.apply(sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True))
        (array,) = device.of_kind("Array2D")
        parameters = device.objects[array]["parameters"]
        self.assertEqual((parameters["type"], parameters["size"], parameters["bytes"], parameters["item_bytes"]),
                         (anari.FLOAT32_VEC4, (8, 4), 8 * 4 * 16, 16))
        (material,) = device.of_kind("Material")
        self.assertEqual(device.objects[material]["types"]["emissive"], anari.SAMPLER)


COMPRESSED = (block_compression.EXTENSION, block_compression.BC67)


class CompressionTests(unittest.TestCase):
    """Compress textures: images go as compressedImage2D samplers of BC7 (BC6H for HDR emission)
    blocks where the device lists ANARI_EXT_SAMPLER_COMPRESSED_FORMAT_BC67, else as image2D."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def stream(self, material, extensions=COMPRESSED, compress=True):
        plane("A", material)
        bpy.context.view_layer.update()
        device = TextureDevice(extensions=extensions)
        mirror = sync.SceneMirror(device, compress_textures=compress)
        capture = sync.SceneCapture()
        mirror.apply(capture.capture(bpy.context.evaluated_depsgraph_get(), (), True))
        return device, mirror

    def sampler(self, device):
        (sampler,) = device.of_kind("Sampler")
        return device.objects[sampler]

    def test_colour_goes_as_srgb_bc7_blocks(self):
        device, _mirror = self.stream(textured_material("Tex", image("Checker")))
        sampler = self.sampler(device)
        self.assertEqual(sampler["subtype"], "compressedImage2D")
        parameters, types = sampler["parameters"], sampler["types"]
        self.assertEqual((parameters["format"], parameters["size"]), ("BC7_SRGB", (8, 4)))
        self.assertEqual((types["image"], types["size"]), (anari.ARRAY1D, anari.UINT64_VEC2))
        array = device.objects[parameters["image"]]["parameters"]
        self.assertEqual((array["type"], array["count"], len(array["data"])), (anari.UINT8, 32, 32))
        self.assertEqual(sampler["parameters"]["inAttribute"], "attribute0")

    def test_hdr_emission_goes_as_bc6h_blocks(self):
        glow = image("Glow", colours=((4.0, 0.5, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)), float_buffer=True)
        device, _mirror = self.stream(emission_material("Glow", glow))
        self.assertEqual(self.sampler(device)["parameters"]["format"], "BC6H_UFLOAT")

    def test_uncompressed_without_the_preference_or_the_extension(self):
        for extensions, compress in ((COMPRESSED, False), ((block_compression.EXTENSION,), True), ((), True)):
            with self.subTest(extensions=extensions, compress=compress):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                device, mirror = self.stream(textured_material("Tex", image("Checker")), extensions, compress)
                self.assertEqual(self.sampler(device)["subtype"], "image2D")
                self.assertEqual(mirror.compress_textures, False)

    def test_visgl_needs_the_build_that_updates_compressed_images(self):
        for extensions, compressed in ((COMPRESSED, False), (COMPRESSED + (block_compression.VISGL_IMAGE_UPDATE,), True)):
            with self.subTest(extensions=extensions):
                bpy.ops.wm.read_factory_settings(use_empty=True)
                plane("A", textured_material("Tex", image("Checker")))
                bpy.context.view_layer.update()
                device = TextureDevice(extensions=extensions)
                mirror = sync.SceneMirror(device, "visgl", compress_textures=True)
                mirror.apply(sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True))
                self.assertEqual(self.sampler(device)["subtype"], "compressedImage2D" if compressed else "image2D")

    def test_sides_that_are_not_whole_blocks_go_uncompressed(self):
        device, _mirror = self.stream(textured_material("Tex", image("Odd", size=(6, 4))))
        self.assertEqual(self.sampler(device)["subtype"], "image2D")

    def test_a_repaint_to_another_form_gives_the_material_a_new_sampler(self):
        device, mirror = self.stream(textured_material("Tex", image("Checker")))
        (old,) = device.of_kind("Sampler")
        (identity,) = mirror.images
        odd = textures.texture_pixels(image("Odd", size=(6, 4)))
        mirror.add_images({identity: odd})
        (new,) = device.of_kind("Sampler")
        self.assertNotEqual(new, old)
        self.assertEqual(device.objects[new]["subtype"], "image2D")
        (material,) = device.of_kind("Material")
        self.assertEqual(device.objects[material]["parameters"]["baseColor"], new)
        # And back to whole blocks: compressed again.
        mirror.add_images({identity: textures.texture_pixels(image("Even", size=(8, 8)))})
        (again,) = device.of_kind("Sampler")
        self.assertEqual(device.objects[again]["subtype"], "compressedImage2D")
        self.assertEqual(device.objects[again]["parameters"]["size"], (8, 8))

    def test_a_repaint_of_the_same_form_keeps_the_sampler(self):
        device, mirror = self.stream(textured_material("Tex", image("Checker")))
        (sampler,) = device.of_kind("Sampler")
        (identity,) = mirror.images
        mirror.add_images({identity: textures.texture_pixels(image("Bigger", size=(16, 8)))})
        self.assertEqual(device.of_kind("Sampler"), [sampler])
        self.assertEqual(device.objects[sampler]["parameters"]["size"], (16, 8))


class TextureSizeTests(unittest.TestCase):
    """The Texture size preference (SceneCapture.max_texture_size): images are averaged down to it,
    and a change sends every image again at the new size."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        plane("A", textured_material("Tex", image("Big", size=(2048, 16))))
        bpy.context.view_layer.update()

    def capture(self, capture):
        return capture.capture(bpy.context.evaluated_depsgraph_get(), (), True,
                               materials.material_descriptions(bpy.data.materials))

    def test_images_are_averaged_down_to_the_texture_size(self):
        capture = sync.SceneCapture()
        capture.max_texture_size = 1024
        (pixels,) = self.capture(capture).textures.values()
        pixels = pixels.resolve()
        self.assertEqual((pixels.width, pixels.height), (1024, 8))

    def test_a_changed_texture_size_sends_every_image_again(self):
        capture = sync.SceneCapture()
        (full,) = self.capture(capture).textures.values()
        self.assertEqual(full.resolve().width, 2048)
        self.assertFalse(self.capture(capture).textures, "an unchanged image is sent again")
        self.assertTrue(capture.set_max_texture_size(1024))
        (smaller,) = self.capture(capture).textures.values()
        self.assertEqual(smaller.resolve().width, 1024)
        self.assertFalse(capture.set_max_texture_size(1024), "the same size counts as a change")

    def test_a_sent_image_keeps_only_its_summary_in_the_capture(self):
        capture = sync.SceneCapture()
        first = self.capture(capture)
        (sent,) = first.textures.values()
        (kept,) = capture.texture_pixels.values()
        self.assertIsInstance(kept, textures.SentPixels, "the capture keeps a sent image's texels")
        self.assertEqual(kept.mean, sent.mean)
        second = self.capture(capture)
        self.assertFalse(second.textures, "an unchanged image is sent again")
        self.assertEqual(second.materials, first.materials, "the input's constant changes without the texels")

    def test_the_texture_size_also_bounds_float_emission_images(self):
        capture = sync.SceneCapture()
        capture.max_texture_size = 1024
        bpy.data.objects["A"].data.materials[0] = emission_material(
            "Glow", image("Glow", size=(2048, 16), colours=((4.0, 4.0, 4.0, 1.0), (0.0, 0.0, 0.0, 1.0)),
                          float_buffer=True))
        bpy.context.view_layer.update()
        (pixels,) = [pixels for pixels in self.capture(capture).textures.values() if pixels.float_texels]
        self.assertEqual(pixels.resolve().width, 1024)

    def test_a_painted_image_is_sent_small_until_painting_pauses(self):
        capture = sync.SceneCapture()
        self.capture(capture)
        capture.paint({"Big"})
        (painted,) = self.capture(capture).textures.values()
        self.assertEqual(painted.resolve().width, sync.PAINT_PREVIEW_SIZE)
        self.assertEqual(capture.finish_painting(), {"Big"})
        (full,) = self.capture(capture).textures.values()
        self.assertEqual(full.resolve().width, 2048)
        self.assertEqual(capture.finish_painting(), set(), "nothing painted since")
        self.assertFalse(self.capture(capture).textures, "an unchanged image is sent again")

    def test_a_smaller_texture_size_also_bounds_a_painted_image(self):
        capture = sync.SceneCapture()
        capture.max_texture_size = 512
        capture.paint({"Big"})
        (painted,) = self.capture(capture).textures.values()
        self.assertEqual(painted.resolve().width, 512)


class DeferredReadTests(unittest.TestCase):
    """Image reads stop at sync.IMAGE_READ_SECONDS per capture (here 0: none in a capture that
    extracted geometry, one in any other); later captures of the materials left read the rest."""

    class Worker:
        def __init__(self):
            self.snapshots = []

        def submit(self, snapshot):
            self.snapshots.append(snapshot)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        for i in range(3):
            plane(f"P{i}", textured_material(f"M{i}", image(f"I{i}", colours=((0.0, 0.0, 1.0, 1.0),) * 2)),
                  location=(3 * i, 0, 0))
        bpy.context.view_layer.update()
        self.budget = sync.IMAGE_READ_SECONDS
        sync.IMAGE_READ_SECONDS = 0.0

    def tearDown(self):
        sync.IMAGE_READ_SECONDS = self.budget

    def test_one_capture_reads_until_its_budget_and_later_ones_read_the_rest(self):
        capture = sync.SceneCapture()
        first = capture.capture(bpy.context.evaluated_depsgraph_get(), (), True,
                                materials.material_descriptions(bpy.data.materials))
        self.assertFalse(first.textures, "the geometry took the capture's time")
        self.assertEqual(len(capture.deferred_materials), 3)
        for key in capture.deferred_materials:
            self.assertIsNone(first.materials[key].base_color_texture, "untextured until read")
            self.assertFalse(first.materials[key].warnings, "waiting is not a problem to report")
        sent = set()
        for _ in range(3):
            pending = {key: d for key, d in materials.material_descriptions(bpy.data.materials).items()
                       if key in capture.deferred_materials}
            later = capture.capture(bpy.context.evaluated_depsgraph_get(), (), False, pending)
            self.assertEqual(len(later.textures), 1)
            sent |= set(later.textures)
            (key,) = [key for key in later.materials if later.materials[key].base_color_texture is not None]
            np.testing.assert_allclose(later.materials[key].base_color, (0.0, 0.0, 1.0), atol=1e-3)
        self.assertEqual(len(sent), 3)
        self.assertFalse(capture.deferred_materials)

    def test_the_streamer_captures_the_materials_left_until_none_is(self):
        import qaros_anari

        streamer = qaros_anari.Streamer()
        streamer.device = object()  # running
        streamer.capture = sync.SceneCapture()
        streamer.worker = self.Worker()
        try:
            streamer.capture_materials()
            self.assertTrue(bpy.app.timers.is_registered(streamer.read_deferred_timer))
            for _ in range(2):
                self.assertEqual(streamer.read_deferred_images(), qaros_anari.DEFERRED_READ_SECONDS)
            self.assertIsNone(streamer.read_deferred_images(), "the last image read: no more ticks")
            textured = [d for s in streamer.worker.snapshots for d in s.materials.values()
                        if d.base_color_texture is not None]
            self.assertEqual(len(textured), 3)
            self.assertEqual(sum(len(s.textures) for s in streamer.worker.snapshots), 3)
        finally:
            if bpy.app.timers.is_registered(streamer.read_deferred_timer):
                bpy.app.timers.unregister(streamer.read_deferred_timer)


class ClipTests(unittest.TestCase):
    """Clip: ANARI has no clamp-to-border wrap, so the image gets one transparent black texel around
    it, is sampled clampToEdge, and UV [0, 1] maps onto its inner texels."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)

    def test_clip_is_a_bordered_image_of_its_own(self):
        img = image("Checker")
        description = materials.material_description(textured_material("Tex", img, extension="CLIP"))
        texture = description.base_color_texture
        self.assertEqual((texture.extension, texture.pixels_key), ("clip", (texture.source, "srgb", True)))
        plain = textures.texture_pixels(img)
        padded = textures.texture_pixels(img, border=True)
        self.assertEqual((padded.width, padded.height), (plain.width + 2, plain.height + 2))
        texels = np.frombuffer(padded.data, dtype=np.uint8).reshape(padded.height, padded.width, 4)
        self.assertFalse(texels[0].any() or texels[-1].any() or texels[:, 0].any() or texels[:, -1].any())
        np.testing.assert_array_equal(texels[1:-1, 1:-1].ravel(), np.frombuffer(plain.data, dtype=np.uint8))
        self.assertEqual(padded.mean, plain.mean, "the border counts in the average")

    def test_a_float_emission_image_gets_its_border_too(self):
        img = image("Glow", colours=((4.0, 4.0, 4.0, 1.0), (1.0, 1.0, 1.0, 1.0)), float_buffer=True)
        padded = textures.texture_pixels(img, encoding="hdr", border=True)
        texels = np.frombuffer(padded.data, dtype=np.float32).reshape(padded.height, padded.width, 4)
        self.assertEqual((padded.width, padded.height), (10, 6))
        self.assertFalse(texels[0].any())
        self.assertEqual(texels[1, 1, 0], 4.0)

    def test_the_in_transform_maps_uv_0_and_1_onto_the_inner_texel_edges(self):
        from qaros_anari.texture_graph import clip_in_transform, rows

        for mapping in (None, column_major_scale(2.0)):
            matrix = np.array(rows(clip_in_transform(mapping, (10, 6))))
            scale = 2.0 if mapping else 1.0
            with self.subTest(mapping=mapping is not None):
                np.testing.assert_allclose(matrix @ (0, 0, 0, 1), (1 / 10, 1 / 6, 0, 1))
                np.testing.assert_allclose(matrix @ (1 / scale, 1 / scale, 0, 1), (9 / 10, 5 / 6, 0, 1))

    def test_the_sampler_clamps_to_the_border_and_follows_a_new_size(self):
        plane("A", textured_material("Tex", image("Checker"), extension="CLIP"))
        bpy.context.view_layer.update()
        device = TextureDevice()
        mirror = sync.SceneMirror(device)
        capture = sync.SceneCapture()
        mirror.apply(capture.capture(bpy.context.evaluated_depsgraph_get(), (), True))
        (sampler,) = device.of_kind("Sampler")
        parameters = device.objects[sampler]["parameters"]
        self.assertEqual((parameters["wrapMode1"], parameters["wrapMode2"]), ("clampToEdge", "clampToEdge"))
        self.assertEqual(device.objects[parameters["image"]]["parameters"]["size"], (10, 6))
        np.testing.assert_allclose(np.array(rows_of(parameters["inTransform"])) @ (1, 1, 0, 1), (0.9, 5 / 6, 0, 1))
        capture.set_max_texture_size(4)  # the Texture size preference: the image is sent again, smaller
        mirror.apply(capture.capture(bpy.context.evaluated_depsgraph_get(), (), False,
                                     materials.material_descriptions(bpy.data.materials)))
        parameters = device.objects[sampler]["parameters"]
        self.assertEqual(device.objects[parameters["image"]]["parameters"]["size"], (6, 4))
        np.testing.assert_allclose(np.array(rows_of(parameters["inTransform"])) @ (1, 1, 0, 1), (5 / 6, 3 / 4, 0, 1))


def column_major_scale(factor):
    """A Mapping that scales UVs by `factor`, as the column-major inTransform texture_graph makes."""
    from qaros_anari.texture_graph import column_major, diagonal

    return column_major(diagonal((factor, factor, 1.0, 1.0)))


def rows_of(column_major):
    from qaros_anari.texture_graph import rows

    return rows(column_major)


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
        self.assertEqual([chunk.key for chunk in mirror.chunks], [("Tex", False, True, False)])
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

    def test_a_matte_backend_draws_the_base_color_image_and_names_every_other_image(self):
        # Helide: matte only, colour and opacity as samplers, no alpha blending.
        separate = node(self.material, "ShaderNodeSeparateColor")
        link(self.material, image_node(self.material).outputs["Color"], separate.inputs["Color"])
        link(self.material, separate.outputs["Green"], shader(self.material).inputs["Roughness"])
        link(self.material, separate.outputs["Blue"], shader(self.material).inputs["Metallic"])
        link(self.material, image_node(self.material).outputs["Alpha"], shader(self.material).inputs["Alpha"])
        link(self.material, image_node(self.material).outputs["Color"], shader(self.material).inputs["Emission Color"])
        shader(self.material).inputs["Emission Strength"].default_value = 1.0
        normal_map = node(self.material, "ShaderNodeNormalMap")
        link(self.material, image_node(self.material).outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], shader(self.material).inputs["Normal"])
        device = TextureDevice()
        device.support = anari.MaterialSupport(
            "matte", [("color", anari.FLOAT32_VEC3), ("color", anari.SAMPLER), ("opacity", anari.FLOAT32),
                      ("opacity", anari.SAMPLER), ("alphaMode", anari.STRING)], ("opaque",), image_samplers=True
        )
        self.apply(device)
        (material,) = device.of_kind("Material")
        self.assertEqual(device.objects[material]["subtype"], "matte")
        types = device.objects[material]["types"]
        self.assertEqual(types["color"], anari.SAMPLER)
        self.assertEqual(device.objects[material]["parameters"]["alphaMode"], "opaque")
        for name in ("opacity", "roughness", "metallic", "emissive", "normal"):
            self.assertNotEqual(types.get(name), anari.SAMPLER, name)
        _support, _parameters, warnings = materials.material_export(
            materials.material_description(self.material), device.support
        )
        text = "\n".join(warnings)
        self.assertIn("Alpha's image is drawn opaque", text)
        for name in ("metallic", "roughness", "emission", "the normal map"):
            self.assertIn(f"matte materials; {name} is approximated", text)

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


LOBES = (("clearcoat", anari.FLOAT32), ("clearcoatRoughness", anari.FLOAT32),
         ("sheenColor", anari.FLOAT32_VEC3), ("sheenRoughness", anari.FLOAT32))


def lobe_device(extensions=()):
    """A TextureDevice that also advertises clearcoat and sheen, constant and sampled, as VisGL and
    VisRTX do."""
    device = TextureDevice(extensions=extensions)
    sampled = tuple((name, anari.SAMPLER) for name, _type in LOBES)
    device.support = anari.MaterialSupport(
        "physicallyBased", tuple(device.support.parameters) + LOBES + sampled, ("opaque", "blend"),
        image_samplers=True,
    )
    return device


class CoatSheenTests(unittest.TestCase):
    """Principled Coat and Sheen: Coat Weight and Roughness go as clearcoat and clearcoatRoughness,
    Sheen Weight x Tint as sheenColor and Sheen Roughness as sheenRoughness, images on them as
    samplers. A VisGL before the QAROS build that lists VISGL_PBR_LOBES draws neither."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = bpy.data.materials.new("Lobes")
        blender_support.enable_nodes(self.material)
        self.shader = shader(self.material)

    def link_image(self, socket, img):
        texture = node(self.material, "ShaderNodeTexImage")
        texture.image = img
        link(self.material, texture.outputs["Color"], self.shader.inputs[socket])

    def apply(self, device, backend="visgl"):
        plane("P", self.material)
        bpy.context.view_layer.update()
        mirror = sync.SceneMirror(device, backend)
        mirror.apply(sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True))
        (material,) = device.of_kind("Material")
        return mirror, device.objects[material]

    def test_the_description_reads_coat_and_sheen(self):
        self.shader.inputs["Coat Weight"].default_value = 0.7
        self.shader.inputs["Coat Roughness"].default_value = 0.2
        self.shader.inputs["Sheen Weight"].default_value = 0.5
        self.shader.inputs["Sheen Tint"].default_value = (1.0, 0.5, 0.0, 1.0)
        self.shader.inputs["Sheen Roughness"].default_value = 0.3
        description = materials.material_description(self.material)
        self.assertAlmostEqual(description.coat_weight, 0.7, places=5)
        self.assertAlmostEqual(description.coat_roughness, 0.2, places=5)
        np.testing.assert_allclose(description.sheen_color, (0.5, 0.25, 0.0), atol=1e-6)
        self.assertAlmostEqual(description.sheen_roughness, 0.3, places=5)
        self.assertFalse(description.warnings)

    def test_a_tinted_coat_or_another_coat_ior_is_drawn_clear_with_a_note(self):
        self.shader.inputs["Coat Weight"].default_value = 1.0
        self.shader.inputs["Coat IOR"].default_value = 1.8
        warnings = materials.material_description(self.material).warnings
        self.assertTrue(any("Coat IOR" in w for w in warnings), warnings)
        self.shader.inputs["Coat Weight"].default_value = 0.0
        self.assertFalse(materials.material_description(self.material).warnings, "no coat, no note")

    def test_images_without_their_weight_are_left_out(self):
        self.link_image("Coat Roughness", image("Rough"))
        self.link_image("Sheen Tint", image("Tint"))
        description = materials.material_description(self.material)
        self.assertIsNone(description.texture("coat_roughness"))
        self.assertIsNone(description.texture("sheen_tint"))

    def test_the_sheen_weight_goes_into_the_tint_image(self):
        self.shader.inputs["Sheen Weight"].default_value = 0.5
        self.link_image("Sheen Tint", image("Tint"))
        description = materials.material_description(self.material)
        texture = description.texture("sheen_tint")
        self.assertIsNotNone(texture)
        self.assertEqual(description.sheen_weight, 1.0)
        np.testing.assert_allclose(rows_of(texture.out_transform)[0][0], 0.5, atol=1e-6)

    def test_visgl_with_the_extension_draws_coat_and_sheen(self):
        self.shader.inputs["Coat Weight"].default_value = 0.8
        self.shader.inputs["Sheen Weight"].default_value = 1.0
        self.link_image("Sheen Tint", image("Tint", colours=(RED, RED)))
        _mirror, material = self.apply(lobe_device(("ANARI_KHR_GEOMETRY_TRIANGLE", sync.VISGL_PBR_LOBES)))
        self.assertAlmostEqual(material["parameters"]["clearcoat"], 0.8, places=5)
        self.assertEqual(material["types"]["clearcoatRoughness"], anari.FLOAT32)
        self.assertEqual(material["types"]["sheenColor"], anari.SAMPLER)
        self.assertEqual(material["types"]["sheenRoughness"], anari.FLOAT32)

    def test_an_older_visgl_gets_constants_and_a_note(self):
        self.shader.inputs["Sheen Weight"].default_value = 1.0
        self.link_image("Sheen Tint", image("Tint", colours=(RED, RED)))
        mirror, material = self.apply(lobe_device(("ANARI_KHR_GEOMETRY_TRIANGLE",)))
        self.assertEqual(material["types"]["sheenColor"], anari.FLOAT32_VEC3)
        np.testing.assert_allclose(material["parameters"]["sheenColor"], (1.0, 0.0, 0.0), atol=1e-3)
        _support, _parameters, warnings = materials.material_export(
            materials.material_description(self.material), mirror.material_support
        )
        self.assertTrue(any("update QAROS" in w and "Sheen is not drawn" in w for w in warnings), warnings)

    def test_a_coat_weight_image_averages_into_the_constant(self):
        grey = (0.25, 0.25, 0.25, 1.0)
        weight = image("Weight", colours=(grey, grey))
        # Data, as Blender marks a weight map; the switch regenerates the image, so fill it after.
        weight.colorspace_settings.name = "Non-Color"
        weight.pixels.foreach_set(np.tile(np.array(grey, dtype=np.float32), 8 * 4))
        self.link_image("Coat Weight", weight)
        _mirror, material = self.apply(lobe_device(), backend="visrtx")
        self.assertEqual(material["types"]["clearcoat"], anari.SAMPLER)
        snapshot = sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True)
        self.assertAlmostEqual(snapshot.materials["Lobes"].coat_weight, 0.25, delta=0.01)

    def test_the_extension_matters_only_on_visgl(self):
        self.assertIsNone(sync.pbr_lobes_reason("visrtx", ()))
        self.assertIsNone(sync.pbr_lobes_reason(None, ()))
        self.assertIsNone(sync.pbr_lobes_reason("visgl", (sync.VISGL_PBR_LOBES,)))
        self.assertIsNotNone(sync.pbr_lobes_reason("visgl", ()))


GLASS = (("transmission", anari.FLOAT32), ("transmission", anari.SAMPLER), ("iridescence", anari.FLOAT32),
         ("iridescenceThickness", anari.FLOAT32), ("iridescenceIor", anari.FLOAT32))
GLASS_EXTENSIONS = ("ANARI_KHR_GEOMETRY_TRIANGLE", sync.VISGL_PBR_TRANSMISSION, sync.VISGL_PBR_IRIDESCENCE)


def glass_device(extensions=()):
    """A TextureDevice that also advertises transmission and iridescence, as VisGL and VisRTX do."""
    device = TextureDevice(extensions=extensions)
    device.support = anari.MaterialSupport(
        "physicallyBased", tuple(device.support.parameters) + GLASS, ("opaque", "blend"), image_samplers=True,
    )
    return device


class TransmissionThinFilmTests(unittest.TestCase):
    """Principled Transmission Weight goes as transmission (an image as a sampler), Thin Film
    Thickness and IOR as iridescence 1, iridescenceThickness and iridescenceIor. A VisGL before the
    QAROS build that lists VISGL_PBR_TRANSMISSION / VISGL_PBR_IRIDESCENCE draws neither."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = bpy.data.materials.new("Glass")
        blender_support.enable_nodes(self.material)
        self.shader = shader(self.material)

    def apply(self, device, backend="visgl"):
        plane("P", self.material)
        bpy.context.view_layer.update()
        mirror = sync.SceneMirror(device, backend)
        mirror.apply(sync.SceneCapture().capture(bpy.context.evaluated_depsgraph_get(), (), True))
        (material,) = device.of_kind("Material")
        return mirror, device.objects[material]

    def test_the_description_reads_transmission_and_thin_film(self):
        self.shader.inputs["Transmission Weight"].default_value = 0.9
        self.shader.inputs["Thin Film Thickness"].default_value = 320.0
        self.shader.inputs["Thin Film IOR"].default_value = 1.45
        description = materials.material_description(self.material)
        self.assertAlmostEqual(description.transmission_weight, 0.9, places=5)
        self.assertAlmostEqual(description.thin_film_thickness, 320.0, places=3)
        self.assertAlmostEqual(description.thin_film_ior, 1.45, places=5)
        self.assertFalse(description.warnings)

    def test_visgl_with_the_extensions_draws_glass_with_a_film(self):
        self.shader.inputs["Transmission Weight"].default_value = 1.0
        self.shader.inputs["Thin Film Thickness"].default_value = 250.0
        _mirror, material = self.apply(glass_device(GLASS_EXTENSIONS))
        parameters = material["parameters"]
        self.assertAlmostEqual(parameters["transmission"], 1.0, places=5)
        self.assertEqual(parameters["iridescence"], 1.0)
        self.assertAlmostEqual(parameters["iridescenceThickness"], 250.0, places=3)
        self.assertAlmostEqual(parameters["iridescenceIor"], 1.33, places=5)

    def test_no_film_sends_iridescence_zero(self):
        _mirror, material = self.apply(glass_device(GLASS_EXTENSIONS))
        self.assertEqual(material["parameters"]["iridescence"], 0.0)
        self.assertEqual(material["parameters"]["transmission"], 0.0)

    def test_a_transmission_image_goes_as_a_sampler(self):
        texture = node(self.material, "ShaderNodeTexImage")
        texture.image = image("Glass")
        link(self.material, texture.outputs["Color"], self.shader.inputs["Transmission Weight"])
        _mirror, material = self.apply(glass_device(GLASS_EXTENSIONS), backend="visrtx")
        self.assertEqual(material["types"]["transmission"], anari.SAMPLER)

    def test_an_older_visgl_gets_a_note(self):
        self.shader.inputs["Transmission Weight"].default_value = 1.0
        self.shader.inputs["Thin Film Thickness"].default_value = 250.0
        mirror, _material = self.apply(glass_device(("ANARI_KHR_GEOMETRY_TRIANGLE",)))
        _support, _parameters, warnings = materials.material_export(
            materials.material_description(self.material), mirror.material_support
        )
        self.assertTrue(any("update QAROS" in w and "Transmission is not drawn" in w for w in warnings), warnings)
        self.assertTrue(any("update QAROS" in w and "Thin Film is not drawn" in w for w in warnings), warnings)

    def test_the_extensions_matter_only_on_visgl(self):
        for reason, extension in ((sync.pbr_transmission_reason, sync.VISGL_PBR_TRANSMISSION),
                                  (sync.pbr_iridescence_reason, sync.VISGL_PBR_IRIDESCENCE)):
            self.assertIsNone(reason("visrtx", ()))
            self.assertIsNone(reason("visgl", (extension,)))
            self.assertIsNotNone(reason("visgl", ()))


def private_bytes():
    """This process's private memory (Windows), as Task Manager's commit size shows it."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage",
                "PeakPagefileUsage", "PrivateUsage")]

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    return counters.PrivateUsage


@unittest.skipUnless(sys.platform == "win32", "Blender replaces malloc with TBB's only on Windows")
class FreedMemoryTests(unittest.TestCase):
    def test_texels_freed_on_the_worker_leave_blenders_memory(self):
        from qaros_anari import freed_memory
        import gc
        import threading

        texels = [[np.full((2048, 2048, 4), index, np.uint8) for index in range(10)]]  # 160 MB
        allocated = private_bytes()
        released = []

        def worker():  # SceneCapture reads on Blender's thread, the SyncWorker frees and releases
            texels[0] = None
            gc.collect()
            released.append(freed_memory.release())

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
        self.assertEqual(released, [True], "tbbmalloc is not Blender's allocator any more")
        self.assertLess(private_bytes(), allocated - 100 * 2**20, "the freed texels stayed in Blender")


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
