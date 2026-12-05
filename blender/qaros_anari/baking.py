# SPDX-License-Identifier: MIT
"""Material inputs neither a sampler nor a per-texel program (texel_graph.py) can follow, baked
with Cycles into an image over the object's UV map, when the material opts in (Material > QAROS >
Bake Unsupported Inputs).

| Graph | Baked |
|---|---|
| Procedural textures, texture coordinates other than UV, geometry, attributes | yes, Emit pass |
| Depends on the view or the lights (Fresnel, Layer Weight, Light Path, ...) | never: a bake would freeze one view |
| Normal input and the Material Output's Displacement (Bump, Object-space Normal Map, procedural heights) | yes, tangent-space Normal pass, always on the object |
| A Normal Map in World space | never: the result changes as the object turns |

- **Where:** a copy of the object (its evaluated mesh, only the faces of the material) and of the
  material, in a temporary scene, the input wired into an Emission shader. The user's scene,
  selection, materials and undo history are not touched.
- **When:** on Blender's UI thread from a timer, one bake per tick, BAKE_SECONDS after the last
  change: a bake blocks Blender (about a second at 1024 x 1024 on a CPU). CPU only: a GPU bake
  would compete with the streaming renderer.
- **Who:** the material's only streamed mesh object. A material on several objects is baked on the
  first of them when the graph reads only UVs (the result is then the same for all), and not at
  all when it reads the object (Generated, Position, attributes): one image cannot hold several
  objects' results.
- **Again:** the graph's fingerprint is part of the texture's identity, so an edit bakes again; a
  geometry change bakes an object-dependent graph again."""
import hashlib
import time

from .texture_graph import SOCKETS, Unsupported, upstream

# A bake waits this long after the last change that asked for it: a slider drag asks many times.
BAKE_SECONDS = 1.0
# Bake size preference choices (square images) and the default.
BAKE_SIZES = (512, 1024, 2048)
DEFAULT_BAKE_SIZE = 1024
BAKE_SAMPLES = 16
# Names of everything a bake creates: depsgraph handlers ignore their updates.
PREFIX = ".qaros_bake"

# Nodes whose output depends on the view or the lights: never baked.
VIEW_NODES = {"FRESNEL", "LAYER_WEIGHT", "LIGHT_PATH", "CAMERA", "LIGHT_FALLOFF", "SHADER_TO_RGB",
              "PARTICLE_INFO", "HAIR_INFO", "POINT_INFO", "VOLUME_INFO", "SCRIPT"}
VIEW_OUTPUTS = {("TEX_COORD", "Camera"), ("TEX_COORD", "Window"), ("TEX_COORD", "Reflection"),
                ("NEW_GEOMETRY", "Incoming"), ("NEW_GEOMETRY", "Backfacing")}
# Nodes whose output depends on the object (its geometry, attributes or coordinates).
OBJECT_NODES = {"NEW_GEOMETRY", "ATTRIBUTE", "VERTEX_COLOR", "AMBIENT_OCCLUSION", "BEVEL", "WIREFRAME",
                "OBJECT_INFO", "TANGENT"}
OBJECT_OUTPUTS = {("TEX_COORD", "Generated"), ("TEX_COORD", "Normal"), ("TEX_COORD", "Object")}
# Nodes that vary over a surface: a graph with none of them is a constant, and a bake adds nothing.
VARYING_NODES = OBJECT_NODES | {"TEX_COORD", "UVMAP"}

ACTIVE = False  # a bake is running: depsgraph updates it causes are not the user's


def bake_inputs_changed(material, _context):
    """Tags the material: a property the add-on registers is no node input, so setting it tags
    nothing. Untagged, the depsgraph handler never hears of the change, and the evaluated material
    that a full capture reads keeps the old value."""
    material.update_tag()


def bake_inputs_property():
    """Material.qaros_bake_inputs, Material > QAROS > Bake Unsupported Inputs, saved with the .blend:
    inputs neither a sampler nor a per-texel program can follow are baked with Cycles."""
    import bpy

    return bpy.props.BoolProperty(
        name="Bake Unsupported Inputs",
        description=(
            "Bake inputs the stream cannot follow (procedural textures, coordinates other than UV maps, "
            "geometry and attributes, Object-space normal maps, procedural bump and displacement) into "
            "images with Cycles. Blender waits for each bake, which runs "
            "again after the material's nodes change. Needs a UV map; a material on several objects is "
            "baked only when its nodes do not depend on the object"
        ),
        default=False,
        update=bake_inputs_changed,
    )


def is_bake_datablock(name):
    return name.startswith(PREFIX)


class BakeClass:
    """What a bake can do for a graph: `bakeable`, `object_dependent`, and `reason` it cannot."""

    def __init__(self, bakeable, object_dependent=False, reason=None):
        self.bakeable = bakeable
        self.object_dependent = object_dependent
        self.reason = reason


def graph_nodes(socket):
    """(tree, node, output names linked from it) for every node upstream of `socket`, node groups
    included (their whole trees)."""
    found = {}
    order = []
    stack = [socket]
    trees = []
    while stack:
        current = stack.pop()
        for link in current.links if current.is_linked else ():
            if link.is_muted:
                continue
            node = link.from_node
            key = node.as_pointer()
            if key not in found:
                found[key] = (node, set())
                order.append(key)
                stack.extend(s for s in node.inputs if s.is_linked)
                if node.type == "GROUP" and node.node_tree is not None and node.node_tree not in trees:
                    trees.append(node.node_tree)
                    for inner in node.node_tree.nodes:
                        if inner.type == "GROUP_OUTPUT":
                            stack.extend(s for s in inner.inputs if s.is_linked)
            found[key][1].add(link.from_socket.name)
    return [found[key] for key in order]


def bake_class(socket):
    """Whether the graph feeding `socket` can be baked, and whether its result depends on the
    object it is baked on."""
    object_dependent = False
    varying = False
    for node, outputs in graph_nodes(socket):
        kind = node.type
        if kind in VIEW_NODES or any((kind, output) in VIEW_OUTPUTS for output in outputs):
            return BakeClass(False, reason=f"{node.bl_label} depends on the view or the lights; it cannot be baked")
        if kind in OBJECT_NODES or any((kind, output) in OBJECT_OUTPUTS for output in outputs):
            object_dependent = True
        if kind == "UVMAP" and node.uv_map:
            object_dependent = True  # read against the map the bake writes: the object's own layout
        if kind.startswith("TEX_") and kind != "TEX_COORD":
            varying = True
            vector = node.inputs.get("Vector")
            if vector is not None and not vector.is_linked and kind != "TEX_IMAGE":
                object_dependent = True  # a procedural texture reads Generated coordinates by default
        if kind in VARYING_NODES:
            varying = True
    if not varying:
        return BakeClass(False)
    return BakeClass(True, object_dependent)


UI_PROPERTIES = {"name", "label", "location", "width", "height", "dimensions", "select", "show_options",
                 "show_preview", "show_texture", "hide", "mute", "color", "use_custom_color", "parent",
                 "width_hidden", "bl_width_default", "bl_width_min", "bl_width_max", "bl_height_default",
                 "bl_height_min", "bl_height_max", "location_absolute", "warning_propagation", "color_tag"}


def node_state(node):
    """Everything about `node` that can change what it gives, as plain values."""
    values = [node.bl_idname]
    for prop in node.bl_rna.properties:
        identifier = prop.identifier
        if identifier in UI_PROPERTIES or identifier.startswith("bl_"):
            continue
        if prop.type in ("BOOLEAN", "INT", "FLOAT", "ENUM", "STRING"):
            value = getattr(node, identifier, None)
            if prop.type == "ENUM" and getattr(prop, "is_enum_flag", False):
                value = tuple(sorted(value))
            elif hasattr(value, "__len__") and not isinstance(value, str):
                value = tuple(value)
            values.append((identifier, value))
        elif prop.type == "POINTER":
            value = getattr(node, identifier, None)
            if value is None:
                continue
            if identifier == "image":
                values.append(("image", value.name, tuple(value.size)))
            elif identifier == "node_tree":
                values.append(("node_tree", value.name))
            elif identifier == "color_ramp":
                values.append(("ramp", value.interpolation, value.color_mode,
                               tuple((e.position, tuple(e.color)) for e in value.elements)))
            elif identifier == "mapping":
                values.append(("curves", tuple(tuple(tuple(p.location) + (p.handle_type,) for p in c.points)
                                              for c in value.curves),
                               tuple(value.black_level), tuple(value.white_level), value.extend))
    for socket in node.inputs:
        if socket.is_linked:
            links = tuple((link.from_node.name, link.from_socket.identifier) for link in socket.links
                          if not link.is_muted)
            values.append((socket.identifier, "linked", links))
        elif hasattr(socket, "default_value"):
            value = socket.default_value
            values.append((socket.identifier, tuple(value) if hasattr(value, "__len__") else value))
    return values


def graph_fingerprint(socket):
    """A short hash of the graph feeding `socket`: changes with any value or link that can change
    what a bake gives."""
    state = [(node.id_data.name, node.name, node_state(node), sorted(outputs)) for node, outputs in graph_nodes(socket)]
    return hashlib.sha1(repr(state).encode("utf-8")).hexdigest()[:16]


WORLD_SPACES = {"WORLD", "BLENDER_WORLD"}


def normal_sockets(shader):
    """What a Normal bake bakes for the Principled `shader`: its Normal input, and the Material
    Output's Displacement when linked (Cycles bends the normal by it in Bump Only)."""
    from .texture_graph import material_output

    sockets = [shader.inputs["Normal"]]
    output = material_output(shader.id_data)
    displacement = None if output is None else output.inputs.get("Displacement")
    if displacement is not None and displacement.is_linked:
        sockets.append(displacement)
    return sockets


def normal_bake_class(sockets):
    """Whether the normal the `sockets` (normal_sockets) give can be baked: in tangent space it
    always depends on the object (its UV layout and size), and never for a World-space Normal Map."""
    if not any(socket.is_linked for socket in sockets):
        return BakeClass(False)
    for socket in sockets:
        cls = bake_class(socket)
        if cls.reason is not None:
            return cls
        for node, _outputs in graph_nodes(socket):
            if node.type == "NORMAL_MAP" and node.space in WORLD_SPACES:
                return BakeClass(False, reason="a Normal Map in World space changes as the object turns; "
                                               "it cannot be baked")
    return BakeClass(True, object_dependent=True)


def bake_sockets(key, socket):
    """The sockets a bake of input `key` (fed through `socket`) depends on."""
    return normal_sockets(socket.node) if key == "normal" else [socket]


def sockets_fingerprint(sockets):
    return graph_fingerprint(sockets[0]) if len(sockets) == 1 else hashlib.sha1(
        "".join(graph_fingerprint(socket) for socket in sockets).encode("utf-8")).hexdigest()[:16]


def input_bake_class(key, socket):
    return normal_bake_class(bake_sockets(key, socket)) if key == "normal" else bake_class(socket)


def baked_source(material_name, key, socket):
    """The TextureReference source of a baked input: ("baked", material, input key, fingerprint,
    object dependent, names of the images it reads); Unsupported with the reason it cannot be."""
    sockets = bake_sockets(key, socket)
    if not any(upstream(s) is not None for s in sockets):
        raise Unsupported("nothing to bake")
    cls = input_bake_class(key, socket)
    if not cls.bakeable:
        raise Unsupported(cls.reason or "its nodes give a constant")
    images = tuple(sorted({node.image.name for s in sockets for node, _outputs in graph_nodes(s)
                           if node.type == "TEX_IMAGE" and node.image is not None}))
    return ("baked", material_name, key, sockets_fingerprint(sockets), cls.object_dependent, images)


def source_images(source):
    """Names of the images a TextureReference source reads: an image's own, a derived program's, a
    bake's."""
    if source[0] == "image":
        return {source[1]}
    if source[0] == "derived":
        return {image[1] for image, _interpolation in source[2]}
    if source[0] == "baked":
        return set(source[5])
    return set()


def source_label(source):
    """How warnings name a texture's pixels."""
    if source[0] == "image":
        return f"Image '{source[1]}'"
    if source[0] == "derived":
        names = sorted(source_images(source))
        return "The nodes over " + ", ".join(f"'{name}'" for name in names)
    return f"The bake of {SOCKETS.get(source[2], source[2])}"


class BakeQueue:
    """Bakes asked for and not yet done, oldest first, and why the failed ones failed. `objects`:
    identity -> the object each bake was made on (a change of its geometry bakes it again when
    the graph depends on it)."""

    def __init__(self):
        self.pending = {}  # identity -> source
        self.failed = {}  # identity -> reason
        self.objects = {}  # identity -> object name
        self.changed_at = 0.0

    def request(self, identity):
        """Queues `identity` (a baked TextureReference.pixels_key) unless it failed before: None,
        or the failure's reason."""
        if identity in self.failed:
            return self.failed[identity]
        if identity not in self.pending:
            source = identity[0]
            for other in [i for i in self.pending if i[0][1:3] == source[1:3]]:
                del self.pending[other]  # an older version of the same input's graph
            self.pending[identity] = source
            self.changed_at = time.monotonic()
        return None

    def due(self, now=None):
        """Whether a bake should run now: one is pending and nothing asked for one lately."""
        now = time.monotonic() if now is None else now
        return bool(self.pending) and now - self.changed_at >= BAKE_SECONDS

    def take(self):
        identity = next(iter(self.pending))
        return identity, self.pending.pop(identity)

    def objects_changed(self, names):
        """Queues again the object-dependent bakes made on the objects `names`."""
        for identity, name in list(self.objects.items()):
            if name in names and identity[0][4]:
                self.request(identity)

    def forget(self, keep=lambda identity: False):
        self.pending = {i: s for i, s in self.pending.items() if keep(i)}
        self.failed = {i: r for i, r in self.failed.items() if keep(i)}
        self.objects = {i: o for i, o in self.objects.items() if keep(i)}


def mesh_users(scene, material):
    """The scene's visible, streamed mesh objects with `material` in a slot, by name."""
    from .sync import streams

    return sorted(
        (obj for obj in scene.objects
         if obj.type == "MESH" and streams(obj) and obj.visible_get()
         and any(slot.material == material for slot in obj.material_slots)),
        key=lambda obj: obj.name,
    )


def bake_input(scene, depsgraph, source, size=DEFAULT_BAKE_SIZE, samples=BAKE_SAMPLES):
    """Bakes the input `source` names (baked_source). (linear RGBA float pixels, object name,
    None) or (None, None, the reason it could not)."""
    import bpy

    material_name, key, fingerprint, object_dependent = source[1:5]
    material = bpy.data.materials.get(material_name)
    if material is None or material.node_tree is None:
        return None, None, "its material is gone"
    from .materials import principled_shader

    shader, reason = principled_shader(material.node_tree)
    if shader is None:
        return None, None, reason
    socket = shader.inputs.get(SOCKETS[key])
    if socket is None or not any(s.is_linked for s in bake_sockets(key, socket)):
        return None, None, "the input is no longer linked"
    if sockets_fingerprint(bake_sockets(key, socket)) != fingerprint:
        return None, None, "superseded"
    users = mesh_users(scene, material)
    if not users:
        return None, None, "no streamed mesh object uses the material"
    if len(users) > 1 and object_dependent:
        return None, None, (f"the material is on {len(users)} objects and its nodes depend on the object; "
                            "a bake needs it on one object")
    return BakeRun(material, socket, users[0], size, samples, normal=key == "normal").run(depsgraph)


class BakeRun:
    """One bake in a temporary scene; everything it creates is removed again."""

    def __init__(self, material, socket, obj, size, samples, normal=False):
        self.material = material
        self.socket_name = socket.name
        self.normal = normal  # a tangent-space Normal bake of the material as it is, not an Emit bake
        self.obj = obj
        self.size = size
        self.samples = samples
        self.created = []  # (collection name, datablock), removed in reverse

    def new(self, collection, datablock):
        self.created.append((collection, datablock))
        return datablock

    def run(self, depsgraph):
        global ACTIVE
        import bpy

        ACTIVE = True
        try:
            return self.bake(bpy, depsgraph)
        except (RuntimeError, ValueError, KeyError) as error:
            return None, None, f"Cycles could not bake it ({error})"
        finally:
            self.cleanup(bpy)
            ACTIVE = False

    def mesh(self, bpy, depsgraph):
        """The object's evaluated mesh with only the faces of the material, on its render UV map."""
        import bmesh

        mesh = self.new("meshes", bpy.data.meshes.new_from_object(
            self.obj.evaluated_get(depsgraph), preserve_all_data_layers=True, depsgraph=depsgraph))
        mesh.name = PREFIX
        render = next((layer for layer in mesh.uv_layers if layer.active_render), None)
        if render is None:
            return None
        mesh.uv_layers.active = render
        slots = {i for i, slot in enumerate(self.obj.material_slots) if slot.material == self.material}
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            other = [face for face in bm.faces if face.material_index not in slots]
            if other:
                bmesh.ops.delete(bm, geom=other, context="FACES")
            for face in bm.faces:
                face.material_index = 0
            bm.to_mesh(mesh)
        finally:
            bm.free()
        return mesh if mesh.polygons else None

    def bake(self, bpy, depsgraph):
        import numpy as np
        from .materials import principled_shader

        mesh = self.mesh(bpy, depsgraph)
        if mesh is None:
            return None, None, f"object {self.obj.name} has no UV map or no faces with the material"
        scene = self.new("scenes", bpy.data.scenes.new(PREFIX))
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = self.samples
        material = self.new("materials", self.material.copy())
        material.name = PREFIX
        mesh.materials.clear()
        mesh.materials.append(material)
        copy = self.new("objects", bpy.data.objects.new(PREFIX, mesh))
        copy.matrix_world = self.obj.matrix_world
        scene.collection.objects.link(copy)

        tree = material.node_tree
        shader, reason = principled_shader(tree)
        if shader is None:
            return None, None, reason
        if not self.normal:
            link = next(link for link in shader.inputs[self.socket_name].links if not link.is_muted)
            output = next(n for n in tree.nodes
                          if n.type == "OUTPUT_MATERIAL" and n.is_active_output and n.target == "ALL")
            emission = tree.nodes.new("ShaderNodeEmission")
            emission.inputs["Strength"].default_value = 1.0
            tree.links.new(link.from_socket, emission.inputs["Color"])
            tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
        image = self.new("images", bpy.data.images.new(PREFIX, self.size, self.size, alpha=False, float_buffer=True))
        image.colorspace_settings.name = "Non-Color"
        target = tree.nodes.new("ShaderNodeTexImage")
        target.image = image
        tree.nodes.active = target

        layer = scene.view_layers[0]
        copy.select_set(True, view_layer=layer)
        layer.objects.active = copy
        margin = max(2, self.size // 128)
        with bpy.context.temp_override(scene=scene, view_layer=layer, active_object=copy, object=copy,
                                       selected_objects=[copy], selected_editable_objects=[copy]):
            # The Normal pass in tangent space: the frame the stream's normal maps are drawn in.
            kind = {"type": "NORMAL", "normal_space": "TANGENT"} if self.normal else {"type": "EMIT"}
            result = bpy.ops.object.bake(**kind, margin=margin, margin_type="EXTEND", use_clear=True,
                                         target="IMAGE_TEXTURES", save_mode="INTERNAL")
        if "FINISHED" not in result:
            return None, None, "Cycles did not finish the bake"
        values = np.empty(self.size * self.size * 4, dtype=np.float32)
        image.pixels.foreach_get(values)
        pixels = values.reshape(self.size, self.size, 4)
        pixels[:, :, 3] = 1.0
        return pixels, self.obj.name, None

    def cleanup(self, bpy):
        for collection, datablock in reversed(self.created):
            try:
                getattr(bpy.data, collection).remove(datablock)
            except (ReferenceError, RuntimeError):
                pass
        self.created = []
