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

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from qaros_anari import anari, sync  # noqa: E402

FOLDER = os.getcwd()
SIZE = 64
BACKEND = os.environ.get("QAR_TEST_BACKEND") or os.environ.get("QAR_ANARI_BACKEND", "")


def uniform(name, rgba):
    img = bpy.data.images.new(name, 8, 8, alpha=True)
    img.colorspace_settings.name = "Non-Color"  # before the pixels: a change resets them
    img.pixels.foreach_set(np.tile(np.array(rgba, dtype=np.float32), 64))
    return img


def halves(name, left, right):
    img = bpy.data.images.new(name, 8, 8, alpha=True)
    pixels = np.empty((8, 8, 4), dtype=np.float32)
    pixels[:, :4] = left
    pixels[:, 4:] = right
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
        cls.support = cls.device.material_support()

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

    def render(self):
        device = self.device
        # The backend qaros chose, as the add-on passes it: an older VisGL leaves normal maps out.
        mirror = sync.SceneMirror(device, device.property_string("qar.backend"))
        mirror.configure_renderer(0.05, (0.0, 0.0, 0.0, 0.0))
        capture = sync.SceneCapture(material_support=mirror.material_support)
        mirror.apply(capture.capture(bpy.context.evaluated_depsgraph_get(), (), True))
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


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
