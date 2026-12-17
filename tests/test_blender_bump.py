# SPDX-License-Identifier: MIT
"""Bump nodes and material displacement streamed as tangent-space normal maps (texel_graph.py
bump_program). Checked against Cycles' tangent-space Normal bake of the same material, so the slope,
its scale per unit of length and the Normal Map under a bump are Blender's own. Needs no ANARI
device:

    blender -b --factory-startup --python-exit-code 1 --python test_blender_bump.py"""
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

SIZE = 64
INNER = (slice(3, -3), slice(3, -3))  # a bake's border pixels see the other side of the plane
bpy.types.Material.qaros_bake_inputs = baking.bake_inputs_property()


def height_image(name="Height"):
    """A smooth, tiling height: one period of a sine product across each UV axis."""
    u = (np.arange(SIZE) + 0.5) / SIZE
    uu, vv = np.meshgrid(u, u)
    pixels = np.ones((SIZE, SIZE, 4), dtype=np.float32)
    pixels[..., :3] = (0.5 + 0.25 * np.sin(2 * np.pi * uu) * np.cos(2 * np.pi * vv))[..., None]
    return float_image(name, pixels)


def normal_image(name="Normals"):
    """A unit tangent-space normal map tilting gently along u and v."""
    u = (np.arange(SIZE) + 0.5) / SIZE
    uu, vv = np.meshgrid(u, u)
    n = np.stack([0.3 * np.cos(2 * np.pi * uu), 0.2 * np.sin(2 * np.pi * vv), np.ones_like(uu)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    pixels = np.ones((SIZE, SIZE, 4), dtype=np.float32)
    pixels[..., :3] = n * 0.5 + 0.5
    return float_image(name, pixels)


def float_image(name, pixels):
    image = bpy.data.images.new(name, SIZE, SIZE, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image.pixels.foreach_set(pixels.ravel())
    return image


def cycles_normals(obj, material):
    """Cycles' tangent-space Normal bake of `obj` (RGB, n * 0.5 + 0.5)."""
    target = bpy.data.images.new("Bake", SIZE, SIZE, alpha=False, float_buffer=True)
    target.colorspace_settings.name = "Non-Color"
    node = material.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = target
    material.node_tree.nodes.active = node
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.device = "CPU"
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=0)
    pixels = np.empty(SIZE * SIZE * 4, dtype=np.float32)
    target.pixels.foreach_get(pixels)
    material.node_tree.nodes.remove(node)
    bpy.data.images.remove(target)
    return pixels.reshape(SIZE, SIZE, 4)[..., :3]


def capture():
    capture = sync.SceneCapture()
    bpy.context.view_layer.update()
    names = {obj.name for obj in bpy.data.objects}
    snapshot = capture.capture(bpy.context.evaluated_depsgraph_get(), names, True,
                               materials.material_descriptions(bpy.data.materials))
    return capture, snapshot


def evaluated(reference):
    """A derived reference's program over its images, as the capture evaluates it (whole image)."""
    images = {}
    for source, _interpolation in reference.source[2]:
        images[source] = textures.read_texels(bpy.data.images[source[1]]).decoded(textures.MAX_TEXTURE_SIZE)
    return texel_graph.evaluate(reference.source[1], images)


def sampled_through(pixels, in_transform):
    """`pixels` (an image over UV') read at each mesh texel centre u through the Mapping (u' = M u),
    bilinear and repeating, as the device's sampler reads them."""
    m = texel_graph.uv_jacobian(in_transform)
    centres = (np.arange(SIZE) + 0.5) / SIZE
    uu, vv = np.meshgrid(centres, centres)
    u, v = m[0] * uu + m[1] * vv + in_transform[12], m[2] * uu + m[3] * vv + in_transform[13]
    x, y = u * SIZE - 0.5, v * SIZE - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]

    def at(r, c):
        return pixels[np.mod(r, SIZE), np.mod(c, SIZE)]

    top = at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx
    bottom = at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx
    return top * (1 - fy) + bottom * fy


class Scene:
    """One plane (2 x 2 m, UVs over [0, 1]) with a material reading the height image."""

    def __init__(self):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.height = height_image()
        self.material = bpy.data.materials.new("M")
        blender_support.enable_nodes(self.material)
        self.tree = self.material.node_tree
        self.texture = self.node("ShaderNodeTexImage")
        self.texture.image = self.height
        bpy.ops.mesh.primitive_plane_add()
        self.obj = bpy.context.active_object
        self.obj.data.materials.append(self.material)

    def node(self, kind):
        return self.tree.nodes.new(kind)

    def link(self, output, socket):
        self.tree.links.new(output, socket)

    @property
    def principled(self):
        return self.tree.nodes["Principled BSDF"]

    def bump(self, distance=0.1, strength=1.0, invert=False):
        bump = self.node("ShaderNodeBump")
        bump.inputs["Distance"].default_value = distance
        bump.inputs["Strength"].default_value = strength
        bump.invert = invert
        self.link(self.texture.outputs["Color"], bump.inputs["Height"])
        self.link(bump.outputs["Normal"], self.principled.inputs["Normal"])
        return bump

    def normal_map(self, strength=1.0):
        image = self.node("ShaderNodeTexImage")
        image.image = normal_image()
        node = self.node("ShaderNodeNormalMap")
        node.inputs["Strength"].default_value = strength
        self.link(image.outputs["Color"], node.inputs["Color"])
        return node

    def displacement(self, scale=0.1, space="OBJECT"):
        node = self.node("ShaderNodeDisplacement")
        node.inputs["Scale"].default_value = scale
        node.space = space
        self.link(self.texture.outputs["Color"], node.inputs["Height"])
        self.link(node.outputs["Displacement"], self.tree.nodes["Material Output"].inputs["Displacement"])
        return node


class CyclesAgreement(unittest.TestCase):
    """The streamed normal map is Cycles' tangent-space Normal bake of the same material."""

    tolerance = 0.006  # the bake differentiates at a shading point, we between texel centres

    def agree(self, scene, tolerance=None):
        capturer, _snapshot = capture()
        description = capturer.materials["M"]
        reference = description.texture("normal")
        self.assertIsNotNone(reference, description.warnings)
        self.assertEqual(reference.source[0], "derived")
        self.assertTrue(texel_graph.is_bump(reference.source[1]), reference.source[1][0])
        ours = evaluated(reference)
        if reference.in_transform is not None:
            ours = sampled_through(ours, reference.in_transform)
        theirs = cycles_normals(scene.obj, scene.material)
        error = np.abs(ours[INNER] - theirs[INNER]).max()
        self.assertLessEqual(error, tolerance or self.tolerance, f"max error {error:.4f}")
        self.assertGreater(np.abs(theirs[INNER][..., :2] - 0.5).max(), 0.02, "the bake shows a bump")
        return description

    def test_bump(self):
        scene = Scene()
        scene.bump()
        self.agree(scene)

    def test_strength_and_invert(self):
        scene = Scene()
        scene.bump(distance=0.2, strength=0.4, invert=True)
        self.agree(scene)

    def test_object_scale_weakens_the_slope(self):
        """Distance is a length: on a plane three times larger the same slope bends a third."""
        scene = Scene()
        scene.bump(distance=0.3)
        scene.obj.scale = (3.0, 3.0, 3.0)
        self.agree(scene)

    def test_mapping_scales_and_rotates_the_slope(self):
        scene = Scene()
        scene.bump()
        mapping = scene.node("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (2.0, 1.0, 1.0)
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.5)
        coordinates = scene.node("ShaderNodeTexCoord")
        scene.link(coordinates.outputs["UV"], mapping.inputs["Vector"])
        scene.link(mapping.outputs["Vector"], scene.texture.inputs["Vector"])
        # The sampler interpolates the derived normals where Cycles differentiates the height itself.
        self.agree(scene, tolerance=0.02)

    def test_bump_on_a_normal_map(self):
        scene = Scene()
        bump = scene.bump(distance=0.1, strength=0.8)
        normal_map = scene.normal_map(strength=0.7)
        scene.link(normal_map.outputs["Normal"], bump.inputs["Normal"])
        self.agree(scene, tolerance=0.012)

    def test_displacement_bump_only_in_object_space(self):
        """Object-space displacement grows with the object: its slope does not change with scale."""
        scene = Scene()
        scene.displacement(scale=0.15, space="OBJECT")
        scene.obj.scale = (3.0, 3.0, 3.0)
        description = self.agree(scene)
        self.assertFalse([w for w in description.warnings if "Displacement" in w], description.warnings)

    def test_displacement_in_world_space(self):
        scene = Scene()
        scene.displacement(scale=0.3, space="WORLD")
        scene.obj.scale = (3.0, 3.0, 3.0)
        self.agree(scene)

    def test_normal_map_hides_displacement(self):
        """Cycles builds a Normal Map's normal from the mesh's own: the displacement does not show,
        and the Normal Map streams alone."""
        scene = Scene()
        scene.displacement(scale=0.1)
        normal_map = scene.normal_map()
        scene.link(normal_map.outputs["Normal"], scene.principled.inputs["Normal"])
        description = materials.material_description(scene.material)
        self.assertEqual(description.texture("normal").source[0], "image")
        self.assertEqual(description.warnings, ())
        with_displacement = cycles_normals(scene.obj, scene.material)
        scene.tree.links.remove(scene.tree.nodes["Material Output"].inputs["Displacement"].links[0])
        np.testing.assert_array_equal(cycles_normals(scene.obj, scene.material), with_displacement)


class Descriptions(unittest.TestCase):
    """What the material description takes from Bump and Displacement, and what it reports."""

    def test_flat_bump_passes_its_normal_map_through(self):
        scene = Scene()
        bump = scene.node("ShaderNodeBump")  # no Height
        normal_map = scene.normal_map()
        scene.link(normal_map.outputs["Normal"], bump.inputs["Normal"])
        scene.link(bump.outputs["Normal"], scene.principled.inputs["Normal"])
        description = materials.material_description(scene.material)
        reference = description.texture("normal")
        self.assertIsNotNone(reference, description.warnings)
        self.assertEqual(reference.source[0], "image", "the Normal Map streams as an image")
        self.assertEqual(description.warnings, ())

    def test_procedural_height_is_reported(self):
        scene = Scene()
        bump = scene.bump()
        noise = scene.node("ShaderNodeTexNoise")
        scene.link(noise.outputs["Fac"], bump.inputs["Height"])
        description = materials.material_description(scene.material)
        self.assertIsNone(description.texture("normal"))
        self.assertTrue(any("Normal is linked" in w and "Noise" in w for w in description.warnings),
                        description.warnings)

    def test_linked_distance_is_reported(self):
        scene = Scene()
        bump = scene.bump()
        value = scene.node("ShaderNodeValue")
        scene.link(value.outputs["Value"], bump.inputs["Distance"])
        description = materials.material_description(scene.material)
        self.assertIsNone(description.texture("normal"))
        self.assertTrue(any("linked Distance" in w for w in description.warnings), description.warnings)

    def test_normal_map_on_another_uv_map_is_reported(self):
        scene = Scene()
        scene.obj.data.uv_layers.new(name="Second")
        bump = scene.bump()
        normal_map = scene.normal_map()
        uv = scene.node("ShaderNodeUVMap")
        uv.uv_map = "Second"
        scene.link(uv.outputs["UV"], normal_map.inputs["Color"].links[0].from_node.inputs["Vector"])
        scene.link(normal_map.outputs["Normal"], bump.inputs["Normal"])
        description = materials.material_description(scene.material)
        self.assertIsNone(description.texture("normal"))
        self.assertTrue(any("different UV maps" in w for w in description.warnings), description.warnings)

    def test_displacement_method_displacement_is_noted(self):
        scene = Scene()
        scene.displacement()
        scene.material.displacement_method = "DISPLACEMENT"
        description = materials.material_description(scene.material)
        self.assertIsNotNone(description.texture("normal"))
        self.assertTrue(any("geometry is not displaced" in w for w in description.warnings), description.warnings)

    def test_displacement_under_a_bump_is_reported(self):
        scene = Scene()
        scene.bump()
        scene.displacement()
        description = materials.material_description(scene.material)
        self.assertTrue(texel_graph.is_bump(description.texture("normal").source[1]), "the Bump streams")
        self.assertTrue(any("not combined with the Bump" in w for w in description.warnings), description.warnings)

    def test_vector_displacement_is_reported(self):
        scene = Scene()
        vector = scene.node("ShaderNodeVectorDisplacement")
        scene.link(scene.texture.outputs["Color"], vector.inputs["Vector"])
        scene.link(vector.outputs["Displacement"], scene.tree.nodes["Material Output"].inputs["Displacement"])
        description = materials.material_description(scene.material)
        self.assertIsNone(description.texture("normal"))
        self.assertTrue(any("Vector Displacement into Displacement" in w for w in description.warnings),
                        description.warnings)


class NormalBakes(unittest.TestCase):
    """What neither a sampler nor a derived bump follows, baked with Cycles' tangent-space Normal
    pass when the material opts in (Bake Unsupported Inputs)."""

    def object_space_map(self, scene, space="OBJECT", rgba=None):
        n = np.array((0.3, -0.2, 0.93))
        n /= np.linalg.norm(n)
        rgba = rgba or tuple(n * 0.5 + 0.5) + (1.0,)
        image = float_image("Object normals", np.tile(np.array(rgba, dtype=np.float32), (SIZE, SIZE, 1)))
        texture = scene.node("ShaderNodeTexImage")
        texture.image = image
        node = scene.node("ShaderNodeNormalMap")
        node.space = space
        scene.link(texture.outputs["Color"], node.inputs["Color"])
        scene.link(node.outputs["Normal"], scene.principled.inputs["Normal"])
        return n

    def description(self, scene, bake):
        scene.material.qaros_bake_inputs = bake
        return materials.material_description(scene.material)

    def baked_pixels(self, scene, reference):
        bpy.context.view_layer.update()
        pixels, obj, reason = baking.bake_input(bpy.context.scene, bpy.context.evaluated_depsgraph_get(),
                                                reference.source, size=SIZE, samples=4)
        self.assertIsNotNone(pixels, reason)
        self.assertEqual(obj, scene.obj.name)
        return pixels

    def test_object_space_normal_map_is_baked_into_tangent_space(self):
        """On a plane lying in XY, object space is its tangent space: the bake gives the map's normal."""
        scene = Scene()
        n = self.object_space_map(scene)
        description = self.description(scene, False)
        self.assertIsNone(description.texture("normal"))
        self.assertTrue(any("Bake Unsupported Inputs" in w for w in description.warnings), description.warnings)
        reference = self.description(scene, True).texture("normal")
        self.assertEqual(reference.source[:3], ("baked", "M", "normal"))
        self.assertTrue(reference.source[4], "a Normal bake depends on the object")
        pixels = self.baked_pixels(scene, reference)
        np.testing.assert_allclose(pixels[INNER][..., :3], np.broadcast_to(n * 0.5 + 0.5, pixels[INNER][..., :3].shape),
                                   atol=0.01)

    def test_world_space_normal_map_is_not_baked(self):
        scene = Scene()
        self.object_space_map(scene, space="WORLD")
        description = self.description(scene, True)
        self.assertIsNone(description.texture("normal"))
        self.assertTrue(any("World space changes as the object turns" in w for w in description.warnings),
                        description.warnings)

    def test_procedural_bump_is_baked_as_cycles_bakes_it(self):
        scene = Scene()
        bump = scene.bump(distance=0.2)
        noise = scene.node("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 3.0
        coordinates = scene.node("ShaderNodeTexCoord")
        scene.link(coordinates.outputs["UV"], noise.inputs["Vector"])
        scene.link(noise.outputs["Fac"], bump.inputs["Height"])
        reference = self.description(scene, True).texture("normal")
        self.assertEqual(reference.source[0], "baked")
        pixels = self.baked_pixels(scene, reference)
        theirs = cycles_normals(scene.obj, scene.material)
        self.assertGreater(np.abs(theirs[INNER] - 0.5)[..., :2].max(), 0.02, "the noise bends the normal")
        np.testing.assert_allclose(pixels[INNER][..., :3], theirs[INNER], atol=0.03)

    def test_procedural_displacement_is_baked(self):
        scene = Scene()
        node = scene.displacement()
        noise = scene.node("ShaderNodeTexNoise")
        scene.link(noise.outputs["Fac"], node.inputs["Height"])
        description = self.description(scene, True)
        reference = description.texture("normal")
        self.assertIsNotNone(reference, description.warnings)
        self.assertEqual(reference.source[:3], ("baked", "M", "normal"))
        self.assertFalse([w for w in description.warnings if "Displacement is linked" in w], description.warnings)
        without = self.description(scene, False)
        self.assertTrue(any("Displacement is linked" in w and "Bake Unsupported Inputs" in w for w in without.warnings),
                        without.warnings)

    def test_displacement_under_a_bump_is_baked_together(self):
        scene = Scene()
        scene.bump()
        scene.displacement()
        reference = self.description(scene, True).texture("normal")
        self.assertEqual(reference.source[0], "baked")
        before = reference.source[3]
        scene.tree.nodes["Displacement"].inputs["Scale"].default_value = 0.5
        self.assertNotEqual(self.description(scene, True).texture("normal").source[3], before,
                            "a displacement edit bakes again")


class UvScale(unittest.TestCase):
    """The capture gives each bumped material the world length of one UV unit on its meshes."""

    def test_scaling_an_object_draws_the_bump_again(self):
        scene = Scene()
        scene.bump()
        capturer, snapshot = capture()
        first = snapshot.materials["M"].texture("normal")
        self.assertAlmostEqual(first.source[1][1][5], 2.0, places=5)
        scene.obj.scale = (4.0, 4.0, 4.0)
        bpy.context.view_layer.update()
        snapshot = capturer.capture(bpy.context.evaluated_depsgraph_get(), (), False)
        self.assertIn("M", snapshot.materials, "a scaled object's bumped material is described again")
        second = snapshot.materials["M"].texture("normal")
        self.assertAlmostEqual(second.source[1][1][5], 8.0, places=5)
        snapshot = capturer.capture(bpy.context.evaluated_depsgraph_get(), (), False)
        self.assertNotIn("M", snapshot.materials, "an unchanged scale sends nothing again")

    def test_meshes_of_other_densities_are_noted(self):
        scene = Scene()
        scene.bump()
        bpy.ops.mesh.primitive_plane_add(location=(4.0, 0.0, 0.0))
        other = bpy.context.active_object
        other.data.materials.append(scene.material)
        other.scale = (3.0, 3.0, 3.0)
        capturer, _snapshot = capture()
        self.assertIn(sync.UV_SPREAD_NOTE, capturer.materials["M"].warnings)


class Evaluation(unittest.TestCase):
    """The worker evaluates a bump band by band; that is the whole-image evaluation."""

    def test_bands_match_one_pass(self):
        rows, columns = 300, 200  # more than two bands, not square
        rng = np.random.default_rng(3)
        heights = rng.random((rows, columns), dtype=np.float32)
        for extension in ("repeat", "mirrorRepeat", "clampToEdge"):
            with self.subTest(extension):
                params = (0.05, 0.7, (1.5, 0.2, -0.1, 0.9), extension, False, 1.7)
                whole = texel_graph.bump_colours(np, heights, None, None, params)
                source = ("image", "H", 0)
                program = ("bump", params, ("img", source, "a"), None)
                rgba = np.ones((rows, columns, 4), dtype=np.float32)
                rgba[..., 3] = heights
                raw = textures.RawTexels(rgba, False)
                for threads in (1, 4):
                    readers = {source: textures.band_reader(raw, "linear", (rows, columns), extension, 4096)}
                    banded = textures.bump_pixels(program, readers, (rows, columns), extension, threads)
                    np.testing.assert_allclose(banded[..., :3], whole, atol=1e-6)


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
