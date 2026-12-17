# SPDX-License-Identifier: MIT
"""Material inputs a sampler cannot follow: evaluated per texel (texel_graph.py) or baked with
Cycles (baking.py). The per-texel results are checked against a Cycles Emit bake of the same graph,
so each node's formula is Blender's own. Needs no ANARI device:

    blender -b --factory-startup --python-exit-code 1 --python test_blender_texel_graph.py"""
from pathlib import Path
import sys
import unittest

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from qaros_anari import baking, blender_support, materials, sync, texel_graph, textures  # noqa: E402

# One capture reads every image: these tests check what is read, not when (the read budget has
# its own tests, DeferredReadTests in test_blender_textures.py).
sync.IMAGE_READ_SECONDS = float("inf")
from qaros_anari.texture_graph import SOCKETS  # noqa: E402

SIZE = 32
# The add-on registers this on Material; these tests import its modules without registering it.
bpy.types.Material.qaros_bake_inputs = baking.bake_inputs_property()


def gradient_image(name, size=SIZE, srgb_bytes=False):
    """Smooth, distinct channels: R rises along u, G along v, B a soft bump; all within (0, 1)."""
    u = (np.arange(size) + 0.5) / size
    v = (np.arange(size) + 0.5) / size
    uu, vv = np.meshgrid(u, v)
    pixels = np.empty((size, size, 4), dtype=np.float32)
    pixels[..., 0] = 0.05 + 0.9 * uu
    pixels[..., 1] = 0.1 + 0.8 * vv
    pixels[..., 2] = 0.2 + 0.6 * np.sin(np.pi * uu) * np.sin(np.pi * vv)
    pixels[..., 3] = 1.0
    image = bpy.data.images.new(name, size, size, alpha=True, float_buffer=not srgb_bytes)
    if not srgb_bytes:
        image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.ravel())
    return image


def material_with(name):
    material = bpy.data.materials.new(name)
    blender_support.enable_nodes(material)
    return material


def image_node(material, image):
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    return node


def principled(material):
    return material.node_tree.nodes["Principled BSDF"]


def link(material, output, socket):
    material.node_tree.links.new(output, socket)


def plane(material, name="Plane"):
    bpy.ops.mesh.primitive_plane_add()
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(material)
    return obj


def evaluated(reference):
    """A derived reference's program over its images' linear texels, as the capture evaluates it."""
    images = {}
    for source, _interpolation in reference.source[2]:
        images[source] = textures.read_texels(bpy.data.images[source[1]]).decoded(textures.MAX_TEXTURE_SIZE)
    return texel_graph.evaluate(reference.source[1], images)


def baked(material, key):
    socket = principled(material).inputs[SOCKETS[key]]
    source = ("baked", material.name, key, baking.graph_fingerprint(socket), False, ())
    bpy.context.view_layer.update()
    pixels, _obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), source,
                                             size=SIZE, samples=16)
    if pixels is None:
        raise AssertionError(reason)
    return pixels


class CyclesAgreement(unittest.TestCase):
    """Each node evaluated per texel gives what Cycles gives for the same graph."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.image = gradient_image("Gradient")
        self.material = material_with("M")
        self.texture = image_node(self.material, self.image)
        plane(self.material)

    def agree(self, output, key="base_color", socket="Base Color", tolerance=0.02, share=1.0):
        link(self.material, output, principled(self.material).inputs[socket])
        description = materials.material_description(self.material)
        reference = description.texture(key)
        self.assertIsNotNone(reference, description.warnings)
        self.assertEqual(reference.source[0], "derived", reference)
        ours = evaluated(reference)
        theirs = baked(self.material, key)
        theirs = theirs[..., :3] if ours.ndim == 3 else theirs[..., 0]
        inner = (slice(2, -2), slice(2, -2))  # the border wraps to the other side in a bake
        # Relative above 1: Divide gives values far above 1, where the bake's jitter scales too.
        error = np.abs(ours[inner] - theirs[inner]) / np.maximum(1.0, np.abs(theirs[inner]))
        error = error.max(axis=-1) if error.ndim == 3 else error
        agreeing = float((error <= tolerance).mean())
        self.assertGreaterEqual(agreeing, share, f"max error {error.max():.4f}, {agreeing:.0%} within {tolerance}")
        return description

    def node(self, kind):
        return self.material.node_tree.nodes.new(kind)

    def test_color_ramp(self):
        ramp = self.node("ShaderNodeValToRGB")
        elements = ramp.color_ramp.elements
        elements[0].color = (0.1, 0.0, 0.4, 1.0)
        elements[1].color = (1.0, 0.9, 0.1, 1.0)
        middle = elements.new(0.45)
        middle.color = (0.0, 0.8, 0.3, 1.0)
        link(self.material, self.texture.outputs["Color"], ramp.inputs["Fac"])
        self.agree(ramp.outputs["Color"])

    def test_color_ramp_constant_and_ease(self):
        for interpolation, share in (("CONSTANT", 0.9), ("EASE", 1.0), ("B_SPLINE", 1.0)):
            with self.subTest(interpolation):
                self.setUp()
                ramp = self.node("ShaderNodeValToRGB")
                ramp.color_ramp.interpolation = interpolation
                ramp.color_ramp.elements.new(0.5).color = (1.0, 0.0, 0.0, 1.0)
                separate = self.node("ShaderNodeSeparateColor")
                link(self.material, self.texture.outputs["Color"], separate.inputs["Color"])
                link(self.material, separate.outputs["Red"], ramp.inputs["Fac"])
                # A constant ramp steps between texels: the jittered bake blurs the steps.
                self.agree(ramp.outputs["Color"], share=share)

    def test_ramp_alpha_into_roughness(self):
        ramp = self.node("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 0.2)
        link(self.material, self.texture.outputs["Color"], ramp.inputs["Fac"])
        self.agree(ramp.outputs["Alpha"], "roughness", "Roughness")

    def test_hue_saturation(self):
        hsv = self.node("ShaderNodeHueSaturation")
        hsv.inputs["Hue"].default_value = 0.3
        hsv.inputs["Saturation"].default_value = 1.4
        hsv.inputs["Value"].default_value = 0.8
        hsv.inputs["Fac"].default_value = 0.9
        link(self.material, self.texture.outputs["Color"], hsv.inputs["Color"])
        self.agree(hsv.outputs["Color"])

    def test_gamma(self):
        gamma = self.node("ShaderNodeGamma")
        gamma.inputs["Gamma"].default_value = 2.2
        link(self.material, self.texture.outputs["Color"], gamma.inputs["Color"])
        self.agree(gamma.outputs["Color"])

    def test_rgb_curves(self):
        curves = self.node("ShaderNodeRGBCurve")
        combined = curves.mapping.curves[3]
        combined.points.new(0.3, 0.6)
        curves.mapping.curves[0].points.new(0.5, 0.2)
        curves.mapping.update()
        link(self.material, self.texture.outputs["Color"], curves.inputs["Color"])
        self.agree(curves.outputs["Color"])

    def test_float_curve(self):
        curve = self.node("ShaderNodeFloatCurve")
        curve.mapping.curves[0].points.new(0.4, 0.8)
        curve.mapping.update()
        separate = self.node("ShaderNodeSeparateColor")
        link(self.material, self.texture.outputs["Color"], separate.inputs["Color"])
        link(self.material, separate.outputs["Green"], curve.inputs["Value"])
        self.agree(curve.outputs["Value"], "roughness", "Roughness")

    def test_math_operations(self):
        cases = {"POWER": 2.5, "SQRT": None, "MULTIPLY": 3.0, "SNAP": 0.25, "SINE": None, "FRACT": None,
                 "LOGARITHM": 2.0, "MAXIMUM": 0.5, "PINGPONG": 0.3, "WRAP": 0.7}
        for operation, second in cases.items():
            with self.subTest(operation):
                self.setUp()
                separate = self.node("ShaderNodeSeparateColor")
                link(self.material, self.texture.outputs["Color"], separate.inputs["Color"])
                math = self.node("ShaderNodeMath")
                math.operation = operation
                math.use_clamp = True
                link(self.material, separate.outputs["Red"], math.inputs[0])
                if second is not None:
                    math.inputs[1].default_value = second
                math.inputs[2].default_value = 0.1
                share = 0.9 if operation in ("SNAP", "FRACT", "PINGPONG", "WRAP") else 1.0  # steps
                self.agree(math.outputs["Value"], "roughness", "Roughness", share=share)

    def test_two_images_mixed_in_every_mode(self):
        other = image_node(self.material, gradient_image("Other"))
        flip = self.node("ShaderNodeMapping")
        flip.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
        for blend in texel_graph.BLENDS:
            with self.subTest(blend):
                mix = self.node("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = blend
                mix.clamp_result = blend in ("ADD", "DODGE")
                ids = {s.identifier: s for s in mix.inputs}
                separate = self.node("ShaderNodeSeparateColor")
                link(self.material, other.outputs["Color"], separate.inputs["Color"])
                link(self.material, separate.outputs["Blue"], ids["Factor_Float"])
                link(self.material, self.texture.outputs["Color"], ids["A_Color"])
                invert = self.node("ShaderNodeInvert")
                link(self.material, other.outputs["Color"], invert.inputs["Color"])
                link(self.material, invert.outputs["Color"], ids["B_Color"])
                # a / b over b near 0: the bake's jittered b moves the quotient steeply there.
                self.agree(mix.outputs["Result"], share=0.97 if blend == "DIVIDE" else 1.0)

    def test_map_range_clamp_and_hsv_channels(self):
        separate = self.node("ShaderNodeSeparateColor")
        separate.mode = "HSV"
        link(self.material, self.texture.outputs["Color"], separate.inputs["Color"])
        map_range = self.node("ShaderNodeMapRange")
        map_range.interpolation_type = "SMOOTHSTEP"
        map_range.inputs["From Min"].default_value = 0.2
        map_range.inputs["From Max"].default_value = 0.7
        link(self.material, separate.outputs[1], map_range.inputs["Value"])
        combine = self.node("ShaderNodeCombineColor")
        combine.mode = "HSL"
        link(self.material, separate.outputs[0], combine.inputs[0])
        link(self.material, map_range.outputs["Result"], combine.inputs[1])
        clamp = self.node("ShaderNodeClamp")
        clamp.inputs["Min"].default_value = 0.3
        clamp.inputs["Max"].default_value = 0.6
        link(self.material, separate.outputs[2], clamp.inputs["Value"])
        link(self.material, clamp.outputs["Result"], combine.inputs[2])
        self.agree(combine.outputs["Color"], tolerance=0.03)  # HSL of a jittered hue

    def test_clipping_bright_contrast_and_a_linked_invert_factor(self):
        bc = self.node("ShaderNodeBrightContrast")
        bc.inputs["Bright"].default_value = -0.2
        bc.inputs["Contrast"].default_value = 0.8
        link(self.material, self.texture.outputs["Color"], bc.inputs["Color"])
        invert = self.node("ShaderNodeInvert")
        link(self.material, bc.outputs["Color"], invert.inputs["Color"])
        link(self.material, self.texture.outputs["Alpha"], invert.inputs["Fac"])
        self.texture.image.pixels[3] = 0.5  # alpha varies somewhere
        self.agree(invert.outputs["Color"])

    def test_a_node_group(self):
        group = bpy.data.node_groups.new("Tint", "ShaderNodeTree")
        group.interface.new_socket("Color", in_out="INPUT", socket_type="NodeSocketColor")
        group.interface.new_socket("Amount", in_out="INPUT", socket_type="NodeSocketFloat")
        group.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
        inside_in = group.nodes.new("NodeGroupInput")
        inside_out = group.nodes.new("NodeGroupOutput")
        hsv = group.nodes.new("ShaderNodeHueSaturation")
        group.links.new(inside_in.outputs[0], hsv.inputs["Color"])
        group.links.new(inside_in.outputs[1], hsv.inputs["Saturation"])
        group.links.new(hsv.outputs["Color"], inside_out.inputs[0])
        node = self.node("ShaderNodeGroup")
        node.node_tree = group
        node.inputs[1].default_value = 1.7
        link(self.material, self.texture.outputs["Color"], node.inputs[0])
        self.agree(node.outputs[0])

    def test_an_8_bit_srgb_image_is_decoded_as_cycles_decodes_it(self):
        self.texture.image = gradient_image("Bytes", srgb_bytes=True)
        gamma = self.node("ShaderNodeGamma")
        gamma.inputs["Gamma"].default_value = 0.5
        link(self.material, self.texture.outputs["Color"], gamma.inputs["Color"])
        self.agree(gamma.outputs["Color"], tolerance=0.03)


class Descriptions(unittest.TestCase):
    """Which inputs become derived, baked or constant, and what Diagnostics says."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.image = gradient_image("Gradient")
        self.material = material_with("M")
        self.texture = image_node(self.material, self.image)

    def node(self, kind):
        return self.material.node_tree.nodes.new(kind)

    def into_base_color(self, output):
        link(self.material, output, principled(self.material).inputs["Base Color"])
        return materials.material_description(self.material)

    def test_a_ramp_streams_as_a_derived_texture_without_warnings(self):
        ramp = self.node("ShaderNodeValToRGB")
        link(self.material, self.texture.outputs["Color"], ramp.inputs["Fac"])
        description = self.into_base_color(ramp.outputs["Color"])
        texture = description.base_color_texture
        self.assertEqual(texture.source[0], "derived")
        self.assertEqual(texel_graph.program_images(texture.source[1]), {texture.source[2][0][0]})
        self.assertEqual(texture.encoding, "srgb")
        self.assertFalse(description.warnings)

    def test_an_affine_chain_still_goes_as_the_image_itself(self):
        invert = self.node("ShaderNodeInvert")
        link(self.material, self.texture.outputs["Color"], invert.inputs["Color"])
        self.assertEqual(self.into_base_color(invert.outputs["Color"]).base_color_texture.source[0], "image")

    def test_mapping_and_uv_map_carry_over(self):
        uv = self.node("ShaderNodeUVMap")
        uv.uv_map = "Second"
        mapping = self.node("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (2.0, 2.0, 1.0)
        link(self.material, uv.outputs["UV"], mapping.inputs["Vector"])
        link(self.material, mapping.outputs["Vector"], self.texture.inputs["Vector"])
        gamma = self.node("ShaderNodeGamma")
        link(self.material, self.texture.outputs["Color"], gamma.inputs["Color"])
        texture = self.into_base_color(gamma.outputs["Color"]).base_color_texture
        self.assertEqual((texture.source[0], texture.uv_map), ("derived", "Second"))
        self.assertAlmostEqual(texture.in_transform[0], 2.0)

    def test_images_on_different_mappings_keep_the_constant(self):
        other = image_node(self.material, gradient_image("Other"))
        mapping = self.node("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (3.0, 3.0, 1.0)
        link(self.material, mapping.outputs["Vector"], other.inputs["Vector"])
        mix = self.node("ShaderNodeMixRGB")
        link(self.material, self.texture.outputs["Color"], mix.inputs["Color1"])
        link(self.material, other.outputs["Color"], mix.inputs["Color2"])
        description = self.into_base_color(mix.outputs["Color"])
        self.assertIsNone(description.base_color_texture)
        self.assertIn("different UV maps, Mappings or extensions", description.warnings[0])

    def test_a_normal_map_behind_curves_is_derived(self):
        curves = self.node("ShaderNodeRGBCurve")
        normal_map = self.node("ShaderNodeNormalMap")
        normal_map.inputs["Strength"].default_value = 0.5
        link(self.material, self.texture.outputs["Color"], curves.inputs["Color"])
        link(self.material, curves.outputs["Color"], normal_map.inputs["Color"])
        link(self.material, normal_map.outputs["Normal"], principled(self.material).inputs["Normal"])
        texture = materials.material_description(self.material).texture("normal")
        self.assertEqual((texture.source[0], texture.encoding), ("derived", "linear"))
        self.assertIsNotNone(texture.out_transform)  # the strength

    def test_a_procedural_texture_names_the_bake_option(self):
        noise = self.node("ShaderNodeTexNoise")
        description = self.into_base_color(noise.outputs["Color"])
        self.assertIsNone(description.base_color_texture)
        self.assertIn("Bake Unsupported Inputs", description.warnings[0])

    def test_opted_in_a_procedural_texture_is_baked(self):
        self.material.qaros_bake_inputs = True
        noise = self.node("ShaderNodeTexNoise")
        texture = self.into_base_color(noise.outputs["Color"]).base_color_texture
        self.assertEqual(texture.source[0], "baked")
        self.assertTrue(texture.source[4], "a noise on Generated coordinates depends on the object")
        noise.inputs["Scale"].default_value = 9.0
        again = materials.material_description(self.material).base_color_texture
        self.assertNotEqual(texture.source[3], again.source[3], "an edit changes the fingerprint")

    def test_a_view_dependent_node_is_never_baked(self):
        self.material.qaros_bake_inputs = True
        fresnel = self.node("ShaderNodeFresnel")
        description = self.into_base_color(fresnel.outputs["Fac"])
        self.assertIsNone(description.base_color_texture)
        self.assertIn("cannot be baked", description.warnings[0])

    def test_a_constant_graph_offers_no_bake(self):
        value = self.node("ShaderNodeValue")
        ramp = self.node("ShaderNodeValToRGB")
        link(self.material, value.outputs[0], ramp.inputs["Fac"])
        description = self.into_base_color(ramp.outputs["Color"])
        self.assertNotIn("Bake", description.warnings[0])


class Capture(unittest.TestCase):
    """Derived texels are evaluated by the capture; bakes wait for the queue."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.material = material_with("M")
        self.texture = image_node(self.material, gradient_image("Gradient"))
        self.obj = plane(self.material)
        self.capture = sync.SceneCapture()

    def snapshot(self):
        bpy.context.view_layer.update()
        return self.capture.capture(bpy.context.evaluated_depsgraph_get(), (), False,
                                    materials.material_descriptions(bpy.data.materials))

    def test_ticking_bake_inputs_reaches_the_evaluated_material(self):
        """A full capture (start, resync) describes the evaluated material: ticking the option after
        the scene was evaluated must reach it, so the property tags the material."""
        bpy.context.view_layer.update()
        self.material.qaros_bake_inputs = True
        bpy.context.view_layer.update()
        evaluated = self.obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        self.assertTrue(evaluated.material_slots[0].material.qaros_bake_inputs)

    def test_a_derived_texture_is_sent_and_an_edit_replaces_it(self):
        gamma = self.material.node_tree.nodes.new("ShaderNodeGamma")
        link(self.material, self.texture.outputs["Color"], gamma.inputs["Color"])
        link(self.material, gamma.outputs["Color"], principled(self.material).inputs["Base Color"])
        first = self.snapshot()
        ((identity, pixels),) = first.textures.items()
        self.assertEqual((identity[0][0], pixels.resolve().width, pixels.resolve().height), ("derived", SIZE, SIZE))
        gamma.inputs["Gamma"].default_value = 3.0
        second = self.snapshot()
        (newer,) = second.textures
        self.assertNotEqual(identity, newer)
        self.assertNotIn(identity, self.capture.texture_pixels, "the old program's texels are dropped")

    def test_a_repainted_image_evaluates_its_derived_texture_again(self):
        gamma = self.material.node_tree.nodes.new("ShaderNodeGamma")
        link(self.material, self.texture.outputs["Color"], gamma.inputs["Color"])
        link(self.material, gamma.outputs["Color"], principled(self.material).inputs["Base Color"])
        self.snapshot()
        self.capture.invalidate_images({"Gradient"})
        self.assertEqual(len(self.snapshot().textures), 1)

    def test_a_bake_is_queued_then_sent_once_done(self):
        self.material.qaros_bake_inputs = True
        noise = self.material.node_tree.nodes.new("ShaderNodeTexNoise")
        link(self.material, noise.outputs["Fac"], principled(self.material).inputs["Roughness"])
        first = self.snapshot()
        self.assertFalse(first.textures)
        self.assertTrue(any("being baked" in w for w in first.materials["M"].warnings))
        self.assertEqual(len(self.capture.bakes.pending), 1)
        identity, source = self.capture.bakes.take()
        pixels, obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), source, size=64)
        self.assertIsNone(reason)
        self.assertEqual(obj, "Plane")
        self.assertTrue(self.capture.store_bake(identity, pixels, obj, reason))
        second = self.snapshot()
        self.assertIn(identity, second.textures)
        self.assertEqual(second.textures[identity].width, 64)
        self.assertIsNotNone(second.materials["M"].texture("roughness"))
        self.assertFalse(any("bake" in w for w in second.materials["M"].warnings))
        self.assertEqual({d.name for d in bpy.data.objects}, {"Plane"}, "the bake left nothing behind")
        self.assertFalse([s for s in bpy.data.scenes if baking.is_bake_datablock(s.name)])
        self.assertEqual({m.name for m in bpy.data.materials}, {"M"})

    def test_a_shared_material_that_depends_on_the_object_is_not_baked(self):
        self.material.qaros_bake_inputs = True
        plane(self.material, "Second")
        noise = self.material.node_tree.nodes.new("ShaderNodeTexNoise")
        link(self.material, noise.outputs["Fac"], principled(self.material).inputs["Roughness"])
        self.snapshot()
        identity, source = self.capture.bakes.take()
        pixels, _obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), source)
        self.assertIsNone(pixels)
        self.assertIn("on 2 objects", reason)
        self.assertTrue(self.capture.store_bake(identity, pixels, None, reason))
        warnings = self.snapshot().materials["M"].warnings
        self.assertTrue(any("could not be baked" in w and "on 2 objects" in w for w in warnings), warnings)
        self.assertFalse(self.capture.bakes.pending, "a failed bake is not asked for again")

    def test_a_shared_material_on_uvs_only_is_baked_once(self):
        self.material.qaros_bake_inputs = True
        plane(self.material, "Second")
        uv = self.material.node_tree.nodes.new("ShaderNodeTexCoord")
        noise = self.material.node_tree.nodes.new("ShaderNodeTexNoise")
        link(self.material, uv.outputs["UV"], noise.inputs["Vector"])
        link(self.material, noise.outputs["Fac"], principled(self.material).inputs["Roughness"])
        self.snapshot()
        _identity, source = self.capture.bakes.take()
        self.assertFalse(source[4])
        pixels, obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), source, size=32)
        self.assertIsNone(reason)
        self.assertEqual(obj, "Plane")

    def test_a_geometry_change_bakes_an_object_dependent_graph_again(self):
        self.material.qaros_bake_inputs = True
        noise = self.material.node_tree.nodes.new("ShaderNodeTexNoise")
        link(self.material, noise.outputs["Fac"], principled(self.material).inputs["Roughness"])
        self.snapshot()
        identity, source = self.capture.bakes.take()
        pixels, obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(), source, size=32)
        self.capture.store_bake(identity, pixels, obj, reason)
        self.snapshot()
        self.capture.capture(bpy.context.evaluated_depsgraph_get(), {"Plane"}, False)
        self.assertIn(identity, self.capture.bakes.pending)


class Mirror(unittest.TestCase):
    """The worker draws a derived texture with a sampler and frees it once an edit replaces it."""

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_blender_textures import TextureDevice

        self.device = TextureDevice()
        self.material = material_with("M")
        texture = image_node(self.material, gradient_image("Gradient"))
        self.gamma = self.material.node_tree.nodes.new("ShaderNodeGamma")
        link(self.material, texture.outputs["Color"], self.gamma.inputs["Color"])
        link(self.material, self.gamma.outputs["Color"], principled(self.material).inputs["Base Color"])
        plane(self.material)
        self.capture = sync.SceneCapture()
        self.mirror = sync.SceneMirror(self.device, "visgl")

    def step(self, full=False):
        bpy.context.view_layer.update()
        self.mirror.apply(self.capture.capture(bpy.context.evaluated_depsgraph_get(), (), full,
                                               materials.material_descriptions(bpy.data.materials)))

    def counts(self):
        return len(self.device.of_kind("Sampler")), len(self.device.of_kind("Array2D"))

    def test_an_edit_releases_the_previous_derived_array_and_sampler(self):
        self.step(full=True)
        self.assertEqual(self.counts(), (1, 1))
        for gamma in (1.5, 2.5, 3.5):
            self.gamma.inputs["Gamma"].default_value = gamma
            self.step()
        self.assertEqual(self.counts(), (1, 1))


class StreamerBakes(unittest.TestCase):
    """The add-on's bake timer: one due bake per tick, then the material is captured again."""

    class Worker:
        def __init__(self):
            self.snapshots = []

        def submit(self, snapshot):
            self.snapshots.append(snapshot)

    def setUp(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        import qaros_anari

        self.material = material_with("M")
        self.material.qaros_bake_inputs = True
        noise = self.material.node_tree.nodes.new("ShaderNodeTexNoise")
        link(self.material, noise.outputs["Fac"], principled(self.material).inputs["Roughness"])
        plane(self.material)
        streamer = qaros_anari.Streamer()
        streamer.device = object()  # running
        streamer.capture = sync.SceneCapture()
        streamer.capture.bake_size = 64
        streamer.worker = self.Worker()
        streamer.scene_name = bpy.context.scene.name
        self.streamer = streamer

    def test_a_due_bake_runs_and_its_texture_is_sent(self):
        bpy.context.view_layer.update()
        self.streamer.capture_materials()
        bakes = self.streamer.capture.bakes
        self.assertEqual(len(bakes.pending), 1)
        self.assertEqual(self.streamer.run_bakes(), baking.BAKE_SECONDS, "not due yet: waits")
        bakes.changed_at = 0.0
        self.assertIsNone(self.streamer.run_bakes(), "nothing left to bake")
        last = self.streamer.worker.snapshots[-1]
        ((identity, pixels),) = last.textures.items()
        self.assertEqual((identity[0][0], pixels.width), ("baked", 64))
        self.assertIsNotNone(last.materials["M"].texture("roughness"))
        self.assertFalse(baking.ACTIVE)

    def test_bake_updates_are_not_taken_for_edits(self):
        baking.ACTIVE = True
        try:
            self.streamer.sync(bpy.context.scene, bpy.context.evaluated_depsgraph_get())
        finally:
            baking.ACTIVE = False
        self.assertFalse(self.streamer.worker.snapshots)


class Evaluation(unittest.TestCase):
    """The evaluator alone, on plain arrays."""

    def test_resampling_puts_a_smaller_image_onto_the_larger_grid(self):
        small = np.zeros((2, 2, 4), dtype=np.float32)
        small[:, 1] = 1.0
        out = textures.resampled(small, (4, 4), "clampToEdge")
        np.testing.assert_allclose(out[0, :, 0], [0.0, 0.25, 0.75, 1.0])
        nearest = textures.resampled(small, (4, 4), "repeat", nearest=True)
        np.testing.assert_allclose(nearest[0, :, 0], [0.0, 0.0, 1.0, 1.0])

    def test_a_value_program_fills_every_channel(self):
        texels = {("image", "A"): np.full((2, 2, 4), 0.25, dtype=np.float32)}
        program = ("math", "POWER", False, (("img", ("image", "A"), "a"), ("k", 0.5)))
        out = textures.as_rgba(texel_graph.evaluate(program, texels))
        np.testing.assert_allclose(out, 0.5)

    def test_table_lookup_is_linear_between_entries_and_truncates_when_constant(self):
        rng = np.random.default_rng(3)
        table = rng.random((256, 3), dtype=np.float32)
        f = np.concatenate([rng.random(1000, dtype=np.float32), [-0.5, 0.0, 1.0, 1.5]])
        grid = np.linspace(0.0, 1.0, 256)
        expected = np.stack([np.interp(np.clip(f, 0.0, 1.0), grid, table[:, c]) for c in range(3)], axis=-1)
        np.testing.assert_allclose(texel_graph.table_lookup(np, table, f, False), expected, atol=1e-5)
        truncated = table[(np.clip(f, 0.0, 1.0) * 255).astype(np.int64)]
        np.testing.assert_array_equal(texel_graph.table_lookup(np, table, f, True), truncated)

    def test_bands_on_several_threads_give_the_one_pass_result(self):
        """Decoded, evaluated and encoded band by band (300 rows: bands of 128, the last short), on
        one thread or four, with a second image of another size resampled onto the first band by
        band (smaller, bilinear or nearest; or larger than the texture size, averaged down first):
        the same bytes as decoding and resampling whole images at once."""
        rng = np.random.default_rng(4)
        large = textures.RawTexels(rng.random((300, 200, 4), dtype=np.float32), srgb=True)
        a, b = ("image", "A"), ("image", "B")
        table = tuple(tuple(row) for row in rng.random((256, 4)).tolist())
        ramp = ("ramp", table, False, ("lum", ("img", a, "c")), "c")
        program = ("mix", "MULTIPLY", True, False, "c", ("img", b, "a"), ramp, ("img", b, "c"))
        cases = (((150, 100, 3), "linear", "repeat", 4096),
                 ((150, 100, 4), "nearest", "mirrorRepeat", 4096),
                 ((700, 500, 4), "linear", "clampToEdge", 300))  # 700 rows averaged 3 by 3 to 233
        for other_shape, interpolation, extension, max_size in cases:
            other = textures.RawTexels(rng.random(other_shape, dtype=np.float32), srgb=False)
            texels = {a: (large, "linear"), b: (other, interpolation)}
            shape = large.shape(max_size)
            decoded = {s: (raw.decoded(max_size), i) for s, (raw, i) in texels.items()}
            expected = textures.from_linear(textures.evaluated(program, decoded, shape, extension), "srgb")
            for threads in (1, 4):
                with self.subTest(other=other_shape, interpolation=interpolation, threads=threads):
                    out = textures.resolved_pixels(program, texels, shape, extension, "srgb", max_size, False,
                                                   threads)
                    self.assertEqual((out.width, out.height, out.clipped), (200, 300, expected.clipped))
                    self.assertEqual(out.data, expected.data)
                    np.testing.assert_allclose(out.mean, expected.mean)


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
