# SPDX-License-Identifier: MIT
"""Image textures rendered by the real qaros device and the selected backend (streaming off): a plane
in front of the camera, a grazing sun, one textured input at a time. Checks that each image changes
the rendered pixels the way Blender's own renders do, where the backend draws that input. Run from
the folder that holds anari.dll and anari_library_qaros.dll (QAR_TEST_BACKEND names the backend):

    blender -b --factory-startup --python-exit-code 1 --python test_blender_textures_rendered.py"""
import math
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from qaros_anari import anari, baking, block_compression, sync  # noqa: E402

# One capture reads every image: these tests check what is read, not when (the read budget has
# its own tests, DeferredReadTests in test_blender_textures.py).
sync.IMAGE_READ_SECONDS = float("inf")

# Registered by the add-on's register(), which these tests do not run.
bpy.types.Material.qaros_bake_inputs = baking.bake_inputs_property()

FOLDER = os.getcwd()
SIZE = 64
BACKEND = os.environ.get("QAR_TEST_BACKEND") or os.environ.get("QAR_ANARI_BACKEND", "")


def uniform(name, rgba):
    img = bpy.data.images.new(name, 8, 8, alpha=True)
    img.colorspace_settings.name = "Non-Color"  # before the pixels: a change resets them
    img.pixels.foreach_set(np.tile(np.array(rgba, dtype=np.float32), 64))
    return img


def halves(name, left, right, size=8):
    img = bpy.data.images.new(name, size, size, alpha=True)
    pixels = np.empty((size, size, 4), dtype=np.float32)
    pixels[:, :size // 2] = left
    pixels[:, size // 2:] = right
    img.pixels.foreach_set(pixels.ravel())
    return img


def image_node(tree, img):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    return node


class RenderedTextureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = anari.Library(FOLDER, "qaros", lambda severity, text: None)
        cls.device = cls.library.new_device()
        cls.device.set(cls.device.handle, "qar.stream", anari.BOOL, 0)
        cls.device.commit()
        # The renderer and material model the stream uses on this backend (OSPRay: SciVis, matte).
        cls.support = sync.renderer_material_support(
            sync.streaming_renderer(BACKEND or None)[2], cls.device.material_support()
        )

    def scene(self, setup, sun_rotation=(math.radians(90), 0.0, math.radians(-70)), smooth=False):
        """A 2 m plane facing the camera (Blender -Y), a sun, the material setup(tree, shader) makes.

        smooth: Shade Smooth, so the plane is sent with vertex normals (flat faces are sent without)."""
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.mesh.primitive_plane_add(size=2.0, rotation=(math.pi / 2, 0, 0))
        plane = bpy.context.active_object
        for polygon in plane.data.polygons:
            polygon.use_smooth = smooth
        material = bpy.data.materials.new("Textured")
        if bpy.app.version < (5, 0, 0):
            material.use_nodes = True
        shader = material.node_tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        setup(material.node_tree, shader)
        plane.data.materials.append(material)
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = sun_rotation
        bpy.context.scene.collection.objects.link(sun)
        bpy.context.view_layer.update()

    def render(self, inspect=None, compress=False, bake=False):
        """The frame as (SIZE, SIZE, RGBA) ints; `inspect(mirror)` runs once the scene is applied.
        `compress`: the Compress textures preference. `bake`: runs the one bake the capture asks
        for, as the add-on's bake timer does, and renders the capture that follows it."""
        device = self.device
        # The backend qaros chose, as the add-on passes it: an older VisGL leaves normal maps out.
        mirror = sync.SceneMirror(device, device.property_string("qar.backend"), compress_textures=compress)
        mirror.configure_renderer(0.05, (0.0, 0.0, 0.0, 0.0))
        capture = sync.SceneCapture(material_support=mirror.material_support)
        snapshot = capture.capture(bpy.context.evaluated_depsgraph_get(), (), True)
        if bake:
            self.run_bake(capture)
            snapshot = capture.capture(bpy.context.evaluated_depsgraph_get(), (), True)
        mirror.apply(snapshot)
        if inspect is not None:
            inspect(mirror)
        camera = device.new("Camera", "perspective")
        frame = device.new("Frame")
        try:
            device.set(camera, "position", anari.FLOAT32_VEC3, (0.0, 0.0, 4.0))
            device.set(camera, "direction", anari.FLOAT32_VEC3, (0.0, 0.0, -1.0))
            device.set(camera, "up", anari.FLOAT32_VEC3, (0.0, 1.0, 0.0))
            device.commit(camera)
            device.set(frame, "world", anari.WORLD, mirror.world)
            device.set(frame, "renderer", anari.RENDERER, mirror.renderer)
            device.set(frame, "camera", anari.CAMERA, camera)
            device.set(frame, "size", anari.UINT32_VEC2, (SIZE, SIZE))
            device.set(frame, "channel.color", anari.DATA_TYPE, anari.UFIXED8_RGBA_SRGB)
            device.set(frame, "channel.depth", anari.DATA_TYPE, anari.FLOAT32)
            device.commit(frame)
            self.assertTrue(device.render(frame))
            self.assertTrue(device.render(frame))
            _width, _height, rgba = device.frame_color(frame)
        finally:
            device.release(frame)
            device.release(camera)
            mirror.close()
        return np.frombuffer(rgba, dtype=np.uint8).reshape(SIZE, SIZE, 4).astype(np.int32)

    @staticmethod
    def left(img):
        return img[24:40, 8:24]

    @staticmethod
    def right(img):
        return img[24:40, 40:56]

    @staticmethod
    def centre(img):
        return img[24:40, 24:40, :3].mean()

    def test_base_color_image(self):
        def setup(tree, shader):
            node = image_node(tree, halves("Halves", (1, 0, 0, 1), (0, 0, 1, 1)))
            tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        self.scene(setup)
        img = self.render()
        left, right = self.left(img)[:, :, :3].mean(axis=(0, 1)), self.right(img)[:, :, :3].mean(axis=(0, 1))
        self.assertGreater(left[0], left[2] + 20)
        self.assertGreater(right[2], right[0] + 20)

    def test_object_coordinates_render_through_the_second_attribute(self):
        """Base Color reads Object coordinates mirrored by a Mapping while Roughness reads the UV map:
        the backend samples vertex.attribute1, and the halves swap sides."""
        def setup(tree, shader):
            node = image_node(tree, halves("Halves", (1, 0, 0, 1), (0, 0, 1, 1)))
            coordinates = tree.nodes.new("ShaderNodeTexCoord")
            mapping = tree.nodes.new("ShaderNodeMapping")
            mapping.inputs["Scale"].default_value = (-0.5, 0.5, 1.0)
            mapping.inputs["Location"].default_value = (0.5, 0.5, 0.0)
            tree.links.new(coordinates.outputs["Object"], mapping.inputs["Vector"])
            tree.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
            tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
            rough = image_node(tree, uniform("Rough", (0.5, 0.5, 0.5, 1.0)))
            tree.links.new(rough.outputs["Color"], shader.inputs["Roughness"])

        def inspect(mirror):  # a matte backend (Helide) draws no roughness image: no attribute0 sampler
            self.assertIn(1, {slot for _texture, slot in mirror.samplers})
        self.scene(setup)
        img = self.render(inspect)
        left, right = self.left(img)[:, :, :3].mean(axis=(0, 1)), self.right(img)[:, :, :3].mean(axis=(0, 1))
        self.assertGreater(left[2], left[0] + 20)
        self.assertGreater(right[0], right[2] + 20)

    def test_an_inverted_image_renders_as_the_inverse_image(self):
        """Invert between image and Base Color (the sampler's output transform) renders as an image
        holding the inverted colours."""
        def inverted(tree, shader):
            node = image_node(tree, halves("Halves", (1, 0, 0, 1), (0, 0, 1, 1)))
            invert = tree.nodes.new("ShaderNodeInvert")
            tree.links.new(node.outputs["Color"], invert.inputs["Color"])
            tree.links.new(invert.outputs["Color"], shader.inputs["Base Color"])

        def baked(tree, shader):
            node = image_node(tree, halves("Baked", (0, 1, 1, 1), (1, 1, 0, 1)))
            tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        self.scene(inverted)
        chain = self.render()
        self.scene(baked)
        image = self.render()
        for half in (self.left, self.right):
            np.testing.assert_allclose(half(chain)[:, :, :3].mean(axis=(0, 1)), half(image)[:, :, :3].mean(axis=(0, 1)),
                                       atol=3)
        self.assertGreater(self.left(chain)[:, :, 1].mean(), self.left(chain)[:, :, 0].mean() + 20)  # cyan

    def run_bake(self, capture):
        self.assertEqual(len(capture.bakes.pending), 1, "the material asks for one bake")
        identity, source = capture.bakes.take()
        pixels, obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), source, 64)
        self.assertIsNone(reason)
        self.assertTrue(capture.store_bake(identity, pixels, obj, reason))

    def assert_renders_as_red_and_blue_halves(self, setup, bake=False):
        """`setup`'s Base Color renders as an image red on the left and blue on the right, of the
        size the derived (8) or baked (64) image has (repeat wraps the edge texels over the plane's
        border); the input's constant (grey) would not."""
        def plain(tree, shader):
            node = image_node(tree, halves("Plain", (1, 0, 0, 1), (0, 0, 1, 1), 64 if bake else 8))
            tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
        self.scene(setup)
        if bake:
            bpy.data.materials["Textured"].qaros_bake_inputs = True  # tags the material, as a click does
            bpy.context.view_layer.update()
        worked_out = self.render(bake=bake)
        self.scene(plain)
        image = self.render()
        for half in (self.left, self.right):
            np.testing.assert_allclose(half(worked_out)[:, :, :3].mean(axis=(0, 1)),
                                       half(image)[:, :, :3].mean(axis=(0, 1)), atol=4)
        self.assertGreater(self.left(worked_out)[:, :, 0].mean(), self.left(worked_out)[:, :, 2].mean() + 20)
        self.assertGreater(self.right(worked_out)[:, :, 2].mean(), self.right(worked_out)[:, :, 0].mean() + 20)

    @staticmethod
    def red_to_blue(tree, constant):
        ramp = tree.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.interpolation = "CONSTANT" if constant else "LINEAR"
        low, high = ramp.color_ramp.elements
        low.position, low.color = 0.0, (1.0, 0.0, 0.0, 1.0)
        high.position, high.color = (0.5 if constant else 1.0), (0.0, 0.0, 1.0, 1.0)
        return ramp

    def test_a_color_ramp_on_an_image_renders_as_the_image_it_works_out(self):
        """Black and white halves through a red-to-blue Color Ramp: a derived image, worked out
        per texel, renders as an image holding red and blue."""
        def ramped(tree, shader):
            node = image_node(tree, halves("Halves", (0, 0, 0, 1), (1, 1, 1, 1)))
            ramp = self.red_to_blue(tree, constant=False)
            tree.links.new(node.outputs["Color"], ramp.inputs["Fac"])
            tree.links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
        self.assert_renders_as_red_and_blue_halves(ramped)

    def test_a_baked_procedural_texture_renders_as_its_bake(self):
        """A Gradient texture over the UV map through a Constant ramp (red below 0.5, blue above),
        with Bake Unsupported Inputs: baked with Cycles, rendered as an image holding the halves."""
        def gradient(tree, shader):
            coordinates = tree.nodes.new("ShaderNodeTexCoord")
            texture = tree.nodes.new("ShaderNodeTexGradient")
            ramp = self.red_to_blue(tree, constant=True)
            tree.links.new(coordinates.outputs["UV"], texture.inputs["Vector"])
            tree.links.new(texture.outputs["Fac"], ramp.inputs["Fac"])
            tree.links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
        self.assert_renders_as_red_and_blue_halves(gradient, bake=True)

    def test_clip_draws_black_outside_the_image(self):
        """U scaled by 2: the plane's right half reads outside the image. Clip draws it black, as
        Blender does; Extend repeats the image's edge there."""
        def scaled(extension):
            def setup(tree, shader):
                node = image_node(tree, uniform("White", (1.0, 1.0, 1.0, 1.0)))
                node.extension = extension
                mapping = tree.nodes.new("ShaderNodeMapping")
                mapping.inputs["Scale"].default_value = (2.0, 1.0, 1.0)
                coordinates = tree.nodes.new("ShaderNodeTexCoord")
                tree.links.new(coordinates.outputs["UV"], mapping.inputs["Vector"])
                tree.links.new(mapping.outputs["Vector"], node.inputs["Vector"])
                tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])
            return setup

        brightness = {}
        for extension in ("CLIP", "EXTEND"):
            self.scene(scaled(extension))
            img = self.render()
            brightness[extension] = (self.left(img)[:, :, :3].mean(), self.right(img)[:, :, :3].mean())
        (clip_left, clip_right), (extend_left, extend_right) = brightness["CLIP"], brightness["EXTEND"]
        self.assertGreater(clip_left, 40, brightness)
        self.assertAlmostEqual(clip_left, extend_left, delta=4, msg=brightness)
        self.assertLess(clip_right, extend_right - 40, brightness)

    def test_non_metals_reflect_by_ior_and_specular_ior_level(self):
        """Sun from behind the camera: the highlight grows with Specular IOR Level as F0 does, and
        IOR 1 reflects nothing, on VisGL (through ior) and VisRTX (ior, specular and specularColor)."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def reflecting(level, ior=1.5, tint=(1.0, 1.0, 1.0, 1.0)):
            def setup(tree, shader):
                shader.inputs["Base Color"].default_value = (0.2, 0.2, 0.2, 1.0)
                shader.inputs["Roughness"].default_value = 0.4
                shader.inputs["Specular IOR Level"].default_value = level
                shader.inputs["IOR"].default_value = ior
                shader.inputs["Specular Tint"].default_value = tint
            return setup

        head_on = (math.radians(90), 0.0, 0.0)
        colour = {}
        for label, setup in (("level 0", reflecting(0.0)), ("level 0.5", reflecting(0.5)),
                             ("level 1", reflecting(1.0)), ("ior 1", reflecting(0.5, ior=1.0)),
                             ("red tint", reflecting(0.5, tint=(1.0, 0.0, 0.0, 1.0)))):
            self.scene(setup, head_on)
            colour[label] = self.render()[24:40, 24:40, :3].mean(axis=(0, 1))
        brightness = {label: float(value.mean()) for label, value in colour.items()}
        self.assertGreater(brightness["level 0.5"], brightness["level 0"] + 20, brightness)
        self.assertGreater(brightness["level 1"], brightness["level 0.5"] + 10, brightness)
        self.assertAlmostEqual(brightness["ior 1"], brightness["level 0"], delta=3, msg=brightness)
        if self.draws_lobes():  # a VisGL before VISGL_PBR_LOBES ignores specularColor
            red = colour["red tint"]
            self.assertGreater(red[0], red[1] + 20, colour)

    def draws_lobes(self):
        """Whether the backend draws specularColor, clearcoat and sheen: VisRTX, and VisGL from the
        QAROS build that lists VISGL_PBR_LOBES."""
        backend = self.device.property_string("qar.backend")
        return backend == "visrtx" or (backend == "visgl" and sync.VISGL_PBR_LOBES in self.device.extensions())

    def test_coat_and_sheen_change_the_render(self):
        """Coat Weight adds a glossy highlight under a sun from behind the camera; Sheen Tint adds its
        colour under a grazing sun, on a dark rough base."""
        if self.support.subtype != "physicallyBased" or not self.draws_lobes():
            self.skipTest(f"{BACKEND} draws no coat or sheen")

        def base(coat=0.0, sheen=0.0):
            def setup(tree, shader):
                shader.inputs["Base Color"].default_value = (0.2, 0.2, 0.2, 1.0)
                shader.inputs["Roughness"].default_value = 1.0
                shader.inputs["Coat Weight"].default_value = coat
                shader.inputs["Coat Roughness"].default_value = 0.3
                shader.inputs["Sheen Weight"].default_value = sheen
                shader.inputs["Sheen Tint"].default_value = (1.0, 0.0, 0.0, 1.0)
                shader.inputs["Sheen Roughness"].default_value = 1.0
            return setup

        head_on = (math.radians(90), 0.0, 0.0)
        brightness = {}
        for label, setup in (("bare", base()), ("coated", base(coat=1.0))):
            self.scene(setup, head_on)
            brightness[label] = self.centre(self.render())
        self.assertGreater(brightness["coated"], brightness["bare"] + 20, brightness)
        self.scene(base(sheen=1.0))
        red, _green, blue = self.render()[24:40, 24:40, :3].mean(axis=(0, 1))
        self.assertGreater(red, blue + 15, (red, blue))

    def draws_glass(self):
        """Whether the backend draws Transmission and Thin Film: VisRTX, and VisGL from the QAROS
        build that lists VISGL_PBR_TRANSMISSION and VISGL_PBR_IRIDESCENCE."""
        backend = self.device.property_string("qar.backend")
        extensions = self.device.extensions()
        return backend == "visrtx" or (backend == "visgl" and sync.VISGL_PBR_TRANSMISSION in extensions
                                       and sync.VISGL_PBR_IRIDESCENCE in extensions)

    def test_thin_film_colours_the_highlight(self):
        """A 250 nm film of IOR 1.3 on a black, fairly smooth base turns the head-on highlight red
        (thin-film Fresnel 0.048, 0.027, 0.005); without the film it is grey."""
        if self.support.subtype != "physicallyBased" or not self.draws_glass():
            self.skipTest(f"{BACKEND} draws no thin film")

        def base(thickness):
            def setup(tree, shader):
                shader.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                shader.inputs["Roughness"].default_value = 0.4
                shader.inputs["Thin Film Thickness"].default_value = thickness
                shader.inputs["Thin Film IOR"].default_value = 1.3
            return setup

        head_on = (math.radians(90), 0.0, 0.0)
        colour = {}
        for label, thickness in (("plain", 0.0), ("film", 250.0)):
            self.scene(base(thickness), head_on)
            colour[label] = self.render()[24:40, 24:40, :3].mean(axis=(0, 1))
        red, _green, blue = colour["film"]
        self.assertGreater(red, blue + 15, colour)
        plain_red, _green, plain_blue = colour["plain"]
        self.assertLess(abs(plain_red - plain_blue), 10, colour)

    def value_pair(self, socket, value, metallic):
        """(rendered with the value as an image, rendered with it as a constant)."""
        def textured(tree, shader):
            shader.inputs["Metallic"].default_value = metallic
            node = image_node(tree, uniform(f"{socket} {value}", (value, value, value, 1.0)))
            tree.links.new(node.outputs["Color"], shader.inputs[socket])

        def constant(tree, shader):
            shader.inputs["Metallic"].default_value = metallic
            shader.inputs[socket].default_value = value
        self.scene(textured)
        image = self.centre(self.render())
        self.scene(constant)
        return image, self.centre(self.render())

    def test_roughness_and_metallic_images_render_as_their_constants(self):
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")
        for socket, metallic in (("Roughness", 1.0), ("Metallic", 0.0)):
            low = self.value_pair(socket, 0.0, metallic)
            high = self.value_pair(socket, 1.0, metallic)
            with self.subTest(socket=socket):
                self.assertAlmostEqual(low[0], low[1], delta=2.0)
                self.assertAlmostEqual(high[0], high[1], delta=2.0)
                self.assertGreater(abs(low[1] - high[1]), 10.0, "the constant itself changes nothing here")

    def test_alpha_image_cuts_out(self):
        if not self.support.supports_blend:
            self.skipTest(f"{BACKEND} draws no alpha blending")

        def setup(tree, shader):
            node = image_node(tree, halves("Alpha", (1, 1, 1, 0), (1, 1, 1, 1)))
            tree.links.new(node.outputs["Alpha"], shader.inputs["Alpha"])
        self.scene(setup)
        img = self.render()
        self.assertLess(self.left(img)[:, :, 3].mean(), 10)
        self.assertGreater(self.right(img)[:, :, 3].mean(), 40)

    def test_emission_image(self):
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def setup(tree, shader):
            shader.inputs["Base Color"].default_value = (0, 0, 0, 1)
            node = image_node(tree, halves("Glow", (0, 1, 0, 1), (1, 0, 0, 1)))
            tree.links.new(node.outputs["Color"], shader.inputs["Emission Color"])
            shader.inputs["Emission Strength"].default_value = 2.0
        self.scene(setup)
        img = self.render()
        left, right = self.left(img)[:, :, :3].mean(axis=(0, 1)), self.right(img)[:, :, :3].mean(axis=(0, 1))
        self.assertGreater(left[1], left[0] + 20)
        self.assertGreater(right[0], right[1] + 20)

    def test_a_float_emission_image_glows_above_one(self):
        """A float image of 4 at Emission Strength 0.25 glows like a constant 1 at strength 1, as in
        Blender; 8-bit texels would cut it to 1, a quarter of that."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def emission(rgba, strength, textured):
            def setup(tree, shader):
                shader.inputs["Base Color"].default_value = (0, 0, 0, 1)
                shader.inputs["Emission Strength"].default_value = strength
                if not textured:
                    shader.inputs["Emission Color"].default_value = rgba
                    return
                img = bpy.data.images.new("Glow", 8, 8, alpha=True, float_buffer=True)
                img.pixels.foreach_set(np.tile(np.array(rgba, dtype=np.float32), 64))
                tree.links.new(image_node(tree, img).outputs["Color"], shader.inputs["Emission Color"])
            return setup

        self.scene(emission((0.2, 0.2, 0.2, 1.0), 1.0, False))
        dark = self.centre(self.render())
        self.scene(emission((0.8, 0.8, 0.8, 1.0), 0.25, True))
        quarter = self.centre(self.render())
        self.scene(emission((0.8, 0.8, 0.8, 1.0), 1.0, False))
        constant = self.centre(self.render())
        self.scene(emission((3.2, 3.2, 3.2, 1.0), 0.25, True))
        image = self.centre(self.render())
        self.assertAlmostEqual(quarter, dark, delta=3.0, msg="a float image within 1 renders as its constant")
        self.assertGreater(constant, dark + 40, "the constants themselves render alike")
        self.assertAlmostEqual(image, constant, delta=3.0, msg="the image's values above 1 were cut")

    def test_compressed_images_render_as_uncompressed_ones(self):
        """Compress textures: BC7 colour, BC6H for a float emission image above 1, through the qaros
        device to the backend, render as the uncompressed images do."""
        if not block_compression.supported(self.device.extensions(), self.device.property_string("qar.backend")):
            self.skipTest(f"{BACKEND} takes no BC7 or BC6H images, or keeps the first (an older QAROS)")

        def base_color(tree, shader):
            node = image_node(tree, halves("Halves", (1, 0, 0, 1), (0, 0, 1, 1)))
            tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])

        def hdr_emission(tree, shader):
            shader.inputs["Base Color"].default_value = (0, 0, 0, 1)
            shader.inputs["Emission Strength"].default_value = 0.25
            img = bpy.data.images.new("Glow", 8, 8, alpha=True, float_buffer=True)
            pixels = np.empty((8, 8, 4), dtype=np.float32)
            pixels[:, :4] = (3.2, 0.4, 0.4, 1.0)
            pixels[:, 4:] = (0.4, 3.2, 0.4, 1.0)
            img.pixels.foreach_set(pixels.ravel())
            tree.links.new(image_node(tree, img).outputs["Color"], shader.inputs["Emission Color"])

        formats = []

        def formats_of(mirror):
            formats.extend(sorted(f for f in mirror.image_formats.values() if f))

        setups = [("base colour", base_color, "BC7_SRGB")]
        if self.support.subtype == "physicallyBased":
            setups.append(("float emission", hdr_emission, "BC6H_UFLOAT"))
        for name, setup, expected in setups:
            with self.subTest(name):
                formats.clear()
                self.scene(setup)
                plain = self.render()
                compressed = self.render(formats_of, compress=True)
                self.assertEqual(formats, [expected])
                for region in (self.left, self.right):
                    difference = np.abs(region(compressed)[:, :, :3].mean(axis=(0, 1))
                                        - region(plain)[:, :, :3].mean(axis=(0, 1)))
                    self.assertLess(float(difference.max()), 4.0, f"{difference} {region(compressed)[0, 0]}")
                self.assertGreater(float(np.abs(self.left(plain) - self.right(plain)).mean()), 40.0,
                                   "the halves differ")

    def test_every_image_input_with_a_flat_normal_map_renders_as_without_it(self):
        """All image inputs on one material: a flat normal map changes nothing. Catches a backend whose
        shader for that many samplers fails (VisGL cut it short and drew the surface black)."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def textured(normal_map):
            def setup(tree, shader):
                links = tree.links
                links.new(image_node(tree, uniform("Colour", (0.8, 0.6, 0.4, 1.0))).outputs["Color"],
                          shader.inputs["Base Color"])
                links.new(image_node(tree, uniform("Metal", (0.0, 0.0, 0.0, 1.0))).outputs["Color"],
                          shader.inputs["Metallic"])
                links.new(image_node(tree, uniform("Rough", (0.5, 0.5, 0.5, 1.0))).outputs["Color"],
                          shader.inputs["Roughness"])
                links.new(image_node(tree, uniform("Glow", (0.0, 0.0, 0.0, 1.0))).outputs["Color"],
                          shader.inputs["Emission Color"])
                if normal_map:
                    node = tree.nodes.new("ShaderNodeNormalMap")
                    links.new(image_node(tree, uniform("Flat", (0.5, 0.5, 1.0, 1.0))).outputs["Color"],
                              node.inputs["Color"])
                    links.new(node.outputs["Normal"], shader.inputs["Normal"])
            return setup

        for smooth in (False, True):
            self.scene(textured(False), smooth=smooth)
            without = self.centre(self.render())
            self.scene(textured(True), smooth=smooth)
            with_map = self.centre(self.render())
            with self.subTest(smooth=smooth):
                self.assertGreater(without, 20.0, "the lit plane itself is dark")
                self.assertAlmostEqual(with_map, without, delta=4.0)

    def test_normal_map_tilts_light_as_cycles_does(self):
        self.check_normal_map(smooth=False)

    def test_normal_map_on_smooth_faces_tilts_light_as_cycles_does(self):
        self.check_normal_map(smooth=True)

    def check_normal_map(self, smooth):
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def normal_map(rgba):
            def setup(tree, shader):
                node = tree.nodes.new("ShaderNodeNormalMap")
                tree.links.new(image_node(tree, uniform(f"Normal {rgba}", rgba)).outputs["Color"], node.inputs["Color"])
                tree.links.new(node.outputs["Normal"], shader.inputs["Normal"])
            return setup

        # Cycles, same scene: with the sun from +X, tilting towards +X darkens and towards -X brightens;
        # with the sun from above, tilting towards +Y (the plane's V, up) brightens.
        brightness = {}
        for label, rgba, sun in (("+x", (0.85, 0.5, 0.85, 1.0), None), ("-x", (0.15, 0.5, 0.85, 1.0), None),
                                 ("+y", (0.5, 0.85, 0.85, 1.0), (math.radians(20), 0.0, 0.0)),
                                 ("-y", (0.5, 0.15, 0.85, 1.0), (math.radians(20), 0.0, 0.0))):
            if sun is None:
                self.scene(normal_map(rgba), smooth=smooth)
            else:
                self.scene(normal_map(rgba), sun, smooth=smooth)
            brightness[label] = self.centre(self.render())
        self.assertGreater(brightness["-x"], brightness["+x"] + 40, brightness)
        self.assertGreater(brightness["+y"], brightness["-y"] + 40, brightness)

    def test_normal_map_strength_renders_as_the_normal_it_bends_to(self):
        """A map tilted gently towards the sun at Strength s renders as a map at Strength 1 of the
        normal Blender bends it to, normalize(N + (n - N) * s): the device applies the sampler's
        folded transform. The sun grazes the plane, so more tilt towards it is brighter."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def normal_map(rgba, strength):
            def setup(tree, shader):
                node = tree.nodes.new("ShaderNodeNormalMap")
                node.inputs["Strength"].default_value = strength
                tree.links.new(image_node(tree, uniform(f"Normal {rgba}", rgba)).outputs["Color"], node.inputs["Color"])
                tree.links.new(node.outputs["Normal"], shader.inputs["Normal"])
            return setup

        def bent(rgba, strength):
            n = np.array(rgba[:3]) * 2.0 - 1.0
            n /= np.linalg.norm(n)
            flat = np.array((0.0, 0.0, 1.0))
            bent = flat + (n - flat) * strength
            return tuple((bent / np.linalg.norm(bent) + 1.0) / 2.0) + (1.0,)

        tilted = (0.4, 0.5, 0.98, 1.0)  # about 12 degrees towards -X, the sun's side
        for smooth in (False, True):
            brightness = {}
            for label, rgba, strength in (("map 1", tilted, 1.0), ("flat", (0.5, 0.5, 1.0, 1.0), 1.0),
                                          ("s 0", tilted, 0.0), ("s 0.5", tilted, 0.5), ("bent 0.5", bent(tilted, 0.5), 1.0),
                                          ("s 2", tilted, 2.0), ("bent 2", bent(tilted, 2.0), 1.0)):
                self.scene(normal_map(rgba, strength), smooth=smooth)
                brightness[label] = self.centre(self.render())
            with self.subTest(smooth=smooth):
                self.assertAlmostEqual(brightness["s 0"], brightness["flat"], delta=3, msg=brightness)
                self.assertAlmostEqual(brightness["s 0.5"], brightness["bent 0.5"], delta=4, msg=brightness)
                self.assertAlmostEqual(brightness["s 2"], brightness["bent 2"], delta=4, msg=brightness)
                self.assertGreater(brightness["s 0.5"], brightness["flat"] + 5, brightness)
                self.assertGreater(brightness["map 1"], brightness["s 0.5"] + 5, brightness)
                self.assertGreater(brightness["s 2"], brightness["map 1"] + 5, brightness)

    def test_bump_renders_as_the_normal_map_of_its_slope(self):
        """A Bump on a height rising evenly along U (Extend) bends the 2 m plane's normal by the
        slope per metre, Distance x 1 / 2: it renders as a uniform normal map of that tilt."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")
        distance = 0.4

        def ramp():
            img = bpy.data.images.new("Ramp", 64, 8, alpha=True, float_buffer=True)
            img.colorspace_settings.name = "Non-Color"
            pixels = np.ones((8, 64, 4), dtype=np.float32)
            pixels[..., :3] = ((np.arange(64) + 0.5) / 64)[None, :, None]
            img.pixels.foreach_set(pixels.ravel())
            return img

        def bumped(tree, shader):
            node = image_node(tree, ramp())
            node.extension = "EXTEND"
            bump = tree.nodes.new("ShaderNodeBump")
            bump.inputs["Distance"].default_value = distance
            tree.links.new(node.outputs["Color"], bump.inputs["Height"])
            tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])

        n = np.array((-distance / 2.0, 0.0, 1.0))
        n /= np.linalg.norm(n)

        def mapped(tree, shader):
            node = tree.nodes.new("ShaderNodeNormalMap")
            rgba = tuple(n * 0.5 + 0.5) + (1.0,)
            tree.links.new(image_node(tree, uniform("Tilted", rgba)).outputs["Color"], node.inputs["Color"])
            tree.links.new(node.outputs["Normal"], shader.inputs["Normal"])

        brightness = {}
        for label, setup in (("bump", bumped), ("normal map", mapped), ("flat", lambda tree, shader: None)):
            self.scene(setup)
            brightness[label] = self.centre(self.render())
        self.assertAlmostEqual(brightness["bump"], brightness["normal map"], delta=4, msg=brightness)
        self.assertGreater(brightness["bump"], brightness["flat"] + 10, brightness)

    def mirrored_grid(self, rgba, mirroring, smooth=False):
        """16 small planes with one normal-mapped material, so they merge into one chunk: 8 as they are
        on the left (Blender -X), 8 mirrored on the right, by flipping their UV islands in U (`uv`) or
        by a negative X scale (`scale`)."""
        bpy.ops.wm.read_factory_settings(use_empty=True)
        material = bpy.data.materials.new("Bumped")
        if bpy.app.version < (5, 0, 0):
            material.use_nodes = True
        tree = material.node_tree
        shader = tree.nodes["Principled BSDF"]
        shader.inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
        # Diffuse only: a highlight depends on where each half sits in view, the halves compare lighting.
        shader.inputs["Specular IOR Level"].default_value = 0.0
        node = tree.nodes.new("ShaderNodeNormalMap")
        tree.links.new(image_node(tree, uniform("Normal", rgba)).outputs["Color"], node.inputs["Color"])
        tree.links.new(node.outputs["Normal"], shader.inputs["Normal"])
        for column in range(4):
            for row in range(4):
                x, z = -1.5 + column, -1.5 + row
                bpy.ops.mesh.primitive_plane_add(size=0.8, location=(x, 0.0, z), rotation=(math.pi / 2, 0, 0))
                plane = bpy.context.active_object
                plane.data.materials.append(material)
                for polygon in plane.data.polygons:
                    polygon.use_smooth = smooth
                if x > 0 and mirroring == "uv":
                    for loop in plane.data.uv_layers.active.data:
                        loop.uv = (1.0 - loop.uv[0], loop.uv[1])
                elif x > 0:
                    plane.scale = (-1.0, 1.0, 1.0)
        sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (math.radians(90), 0.0, math.radians(-70))
        bpy.context.scene.collection.objects.link(sun)
        bpy.context.view_layer.update()

    def halves_brightness(self, img):
        """Mean RGB of the drawn pixels in the left and the right half of the frame."""
        def mean(half):
            drawn = half[:, :, 3] > 0
            self.assertGreater(drawn.sum(), 20, "the planes are not in the frame")
            return half[:, :, :3][drawn].mean()
        return mean(img[:, : SIZE // 2]), mean(img[:, SIZE // 2:])

    def check_mirrored_chunk(self, mirroring, smooth=False):
        """Cycles flips a normal map's X with the UVs: a +x map on a mirrored island tilts light as a -x
        map does on one as it is. Holds inside one merged chunk, where mirrored and plain islands share
        one surface and only each vertex's tangent handedness tells them apart."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")

        def merged(mirror):
            self.assertEqual(sorted(len(chunk.members) for chunk in mirror.chunks), [16], "not merged into one chunk")

        brightness = {}
        for label, rgba in (("+x", (0.85, 0.5, 0.85, 1.0)), ("-x", (0.15, 0.5, 0.85, 1.0))):
            self.mirrored_grid(rgba, mirroring, smooth)
            brightness[label] = self.halves_brightness(self.render(merged))
        (plus_left, plus_right), (minus_left, minus_right) = brightness["+x"], brightness["-x"]
        self.assertGreater(plus_right, plus_left + 30, brightness)  # mirrored +x lit like plain -x
        self.assertGreater(minus_left, minus_right + 30, brightness)
        self.assertAlmostEqual(plus_right, minus_left, delta=8, msg=brightness)

    def test_mirrored_uv_islands_in_a_merged_chunk_tilt_light_as_cycles_does(self):
        self.check_mirrored_chunk("uv")

    def test_negatively_scaled_objects_in_a_merged_chunk_tilt_light_as_cycles_does(self):
        self.check_mirrored_chunk("scale")

    def test_negatively_scaled_smooth_objects_in_a_merged_chunk_tilt_light_as_cycles_does(self):
        self.check_mirrored_chunk("scale", smooth=True)

    def test_gltf_packed_orm_and_normal_map_reach_the_device(self):
        """tests/gltf/orm_normal.glb through Blender's importer: the ORM image's halves (rough and
        dielectric | glossy metal) render apart, and its +X normal map darkens the plane as a +x map
        does in check_normal_map (sun from +X)."""
        if self.support.subtype != "physicallyBased":
            self.skipTest(f"{BACKEND} has no physically based material")
        gltf = Path(__file__).resolve().parent / "gltf" / "orm_normal.glb"

        def imported(keep_normal_map):
            bpy.ops.wm.read_factory_settings(use_empty=True)
            bpy.ops.import_scene.gltf(filepath=str(gltf))
            tree = bpy.data.materials["OrmNormal"].node_tree
            if not keep_normal_map:
                tree.links.remove(next(link for link in tree.links if link.to_socket.name == "Normal"))
            sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
            sun.data.energy = 3.0
            sun.rotation_euler = (math.radians(90), 0.0, math.radians(-70))
            bpy.context.scene.collection.objects.link(sun)
            bpy.context.view_layer.update()
            return self.render()

        bumped, flat = imported(True), imported(False)
        rough, metal = self.left(flat)[:, :, :3].mean(), self.right(flat)[:, :, :3].mean()
        self.assertGreater(abs(rough - metal), 10.0, "the ORM halves render alike")
        self.assertGreater(self.centre(flat), self.centre(bumped) + 20, "the +X normal map does not darken")

    def test_negatively_scaled_smooth_standalone_objects_light_as_plain_ones(self):
        """Not merged: the mirroring transform reaches the backend as the instance's, not baked."""
        if BACKEND == "visgl":
            self.skipTest("VisGL treats a mirroring instance's triangles as back faces and lights them from behind")

        def standalone(mirror):
            self.assertFalse(mirror.chunks, "merged into a chunk")

        with mock.patch.object(sync, "BATCH_MIN_OBJECTS", 1000):
            self.mirrored_grid((0.5, 0.5, 1.0, 1.0), "scale", smooth=True)  # a flat normal map
            left, right = self.halves_brightness(self.render(standalone))
        self.assertGreater(left, 100.0, "the plain planes are not lit")
        self.assertAlmostEqual(right, left, delta=8)


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
