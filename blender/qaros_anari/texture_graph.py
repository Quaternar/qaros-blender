# SPDX-License-Identifier: MIT
"""Image textures feeding a Principled BSDF's inputs, read from the node tree on Blender's UI
thread into plain TextureReferences: which image, through which UV map, and what the nodes between
the image and the input do to it, as far as an ANARI `image2D` sampler can repeat it.

A sampler computes `outTransform @ texel(inTransform @ uv + inOffset) + outOffset`. The nodes this
reads are the ones that fit that form exactly:

| Between the image and the input | Sampler |
|---|---|
| UV Map node, Texture Coordinate's UV | which UV map the mesh sends |
| Mapping (Point, Texture, Vector) on the image's Vector | `inTransform` |
| Separate Color (RGB) / Separate RGB output | `outTransform` row picking the channel |
| Image Color into a value input | `outTransform` row of Blender's luminance weights |
| Image Alpha output | `outTransform` row picking alpha |
| Mix (Color, Mix or Multiply) with a constant factor and a constant other colour | `outTransform` scale, `outOffset` |
| Normal Map (Tangent space) into Normal | the image as a tangent-space normal map |

Texture Coordinate Generated or Object, and Image Texture projection Sphere, Tube or Box, are not
an affine step on a UV map: the mesh computes them per vertex (Coordinates, sync.corner_coordinates)
and the sampler reads them as they are. A vertex carries two coordinate channels
(vertex.attribute0, vertex.attribute1): images reading a third are drawn through the first.

Anything else is not repeated by the sampler. The input then streams a texture of its own:
the graph evaluated per texel when it reads only UV-mapped images (texel_graph.py), else, when the
material opts in, a Cycles bake (baking.py); failing both it keeps its constant fallback and the
reason is reported.

A Bump into Normal, and the Material Output's Displacement, stream as a derived normal map: the
height graph evaluated per texel and differentiated (texel_graph.bump_program). Its slope is per
unit of length, so the capture completes it with the length one UV unit covers on the material's
meshes (sync.with_uv_scales)."""
from dataclasses import dataclass
import math

# mathutils is imported where it is used: the plain values here are also read outside Blender
# (shading.py's unit tests import materials, which imports this module).

# Blender converts a colour into a value with these weights (linear Rec. 709 luminance).
LUMINANCE = (0.2126, 0.7152, 0.0722)
# ANARI has no clamp-to-border wrap: Clip is "clip", drawn by SceneMirror as clampToEdge over the
# image padded with one transparent black texel, UVs mapped onto the inner texels (clip_in_transform).
EXTENSIONS = {"REPEAT": "repeat", "EXTEND": "clampToEdge", "MIRROR": "mirrorRepeat", "CLIP": "clip"}

# Principled inputs that can take an image: (input key, socket name, pixel encoding, kind).
# Colours are sent as sRGB bytes, data (values, normals) as linear bytes.
INPUTS = (
    ("base_color", "Base Color", "srgb", "colour"),
    ("metallic", "Metallic", "linear", "value"),
    ("roughness", "Roughness", "linear", "value"),
    ("opacity", "Alpha", "linear", "value"),
    ("emission", "Emission Color", "srgb", "colour"),
    ("normal", "Normal", "linear", "normal"),
    ("coat_weight", "Coat Weight", "linear", "value"),
    ("coat_roughness", "Coat Roughness", "linear", "value"),
    ("sheen_tint", "Sheen Tint", "srgb", "colour"),
    ("sheen_roughness", "Sheen Roughness", "linear", "value"),
    ("transmission_weight", "Transmission Weight", "linear", "value"),
)
SOCKETS = {key: socket for key, socket, _encoding, _kind in INPUTS}


@dataclass(frozen=True, slots=True)
class TextureReference:
    """One input's image in plain values. `source` identifies the image's pixels (world.image_source);
    `encoding` how they are sent (`srgb` colour, `linear` data, `hdr` emission from a float image). `uv_map` is the UV map it reads
    ("": the mesh's active render UV map). Transforms are column-major FLOAT32_MAT4 tuples, None
    when the identity."""

    source: tuple
    uv_map: str = ""
    interpolation: str = "linear"  # ANARI image2D filter: linear or nearest
    extension: str = "repeat"  # ANARI wrap mode: repeat, clampToEdge or mirrorRepeat; or clip (EXTENSIONS)
    encoding: str = "srgb"
    in_transform: tuple | None = None
    out_transform: tuple | None = None
    out_offset: tuple | None = None
    # Coordinates the mesh computes per vertex (Coordinates), None: the UV map `uv_map` as it is,
    # through `in_transform`. Set for Generated or Object coordinates and Sphere, Tube or Box
    # projection; the Mapping is then part of them and `in_transform` is None.
    coordinates: "Coordinates | None" = None

    @property
    def clip(self):
        return self.extension == "clip"

    @property
    def channel(self):
        """The per-vertex values this image reads: one vertex attribute per distinct channel."""
        return self.coordinates if self.coordinates is not None else ("uv", self.uv_map)

    @property
    def pixels_key(self):
        """Which texels the sampler reads: the image's, per encoding, and padded for Clip."""
        return self.source, self.encoding, self.clip

    def apply(self, texel):
        """The sampler's output for `texel` (linear RGBA): what the input sees for that texel."""
        matrix = rows(self.out_transform) if self.out_transform else IDENTITY
        offset = self.out_offset or (0.0, 0.0, 0.0, 0.0)
        return tuple(sum(matrix[r][c] * texel[c] for c in range(4)) + offset[r] for r in range(4))


@dataclass(frozen=True, slots=True)
class Coordinates:
    """Texture coordinates the add-on computes per vertex, Blender's Image Texture lookup up to the
    image read: `source` uv (the UV map `target`, "" the active render map), generated (the mesh's
    texture space) or object (the object `target`'s space, "" the mesh's own), then `mapping` (a
    Mapping's column-major matrix, None the identity), then `projection` (FLAT, SPHERE, TUBE, BOX)."""

    source: str = "uv"
    target: str = ""
    mapping: tuple | None = None
    projection: str = "FLAT"


# A vertex carries at most this many coordinate channels: vertex.attribute0 and vertex.attribute1.
MAX_CHANNELS = 2


def coordinate_channels(textures):
    """The distinct channels of `textures` ((input key, TextureReference) pairs) in attribute order:
    plain UV maps first, so a material whose images all read UV maps sends them as it always did,
    then computed coordinates. Only the first MAX_CHANNELS are sent."""
    channels = []
    for _key, texture in textures:
        if texture.channel not in channels:
            channels.append(texture.channel)
    return tuple(sorted(channels, key=lambda channel: isinstance(channel, Coordinates)))


def channel_slot(textures, texture):
    """The vertex attribute (0 or 1) `texture` reads among `textures`; past MAX_CHANNELS, the first."""
    channels = coordinate_channels(textures)
    slot = channels.index(texture.channel) if texture.channel in channels else 0
    return slot if slot < MAX_CHANNELS else 0


IDENTITY = tuple(tuple(1.0 if r == c else 0.0 for c in range(4)) for r in range(4))


def rows(column_major):
    return tuple(tuple(column_major[c * 4 + r] for c in range(4)) for r in range(4))


def column_major(matrix_rows):
    return tuple(float(matrix_rows[r][c]) for c in range(4) for r in range(4))


def clip_in_transform(in_transform, size):
    """A Clip texture's inTransform: `in_transform` (its Mapping, column-major or None), then UV
    [0, 1] onto the inner texels of its image padded with one border texel a side (`size`: the padded
    width and height). Outside [0, 1] then reads the transparent border, as Blender's Clip does."""
    width, height = size
    pad = ((1.0 - 2.0 / width, 0.0, 0.0, 1.0 / width), (0.0, 1.0 - 2.0 / height, 0.0, 1.0 / height),
           (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    inner = rows(in_transform) if in_transform else IDENTITY
    return column_major(tuple(
        tuple(sum(pad[r][k] * inner[k][c] for k in range(4)) for c in range(4)) for r in range(4)
    ))


class Affine:
    """out = matrix @ texel + offset, on RGBA."""

    def __init__(self, matrix=IDENTITY, offset=(0.0, 0.0, 0.0, 0.0)):
        self.matrix = tuple(tuple(float(v) for v in row) for row in matrix)
        self.offset = tuple(float(v) for v in offset)

    def after(self, inner):
        """self ∘ inner: inner applied first."""
        matrix = tuple(
            tuple(sum(self.matrix[r][k] * inner.matrix[k][c] for k in range(4)) for c in range(4)) for r in range(4)
        )
        offset = tuple(sum(self.matrix[r][k] * inner.offset[k] for k in range(4)) + self.offset[r] for r in range(4))
        return Affine(matrix, offset)

    @property
    def identity(self):
        return self.matrix == IDENTITY and not any(self.offset)


def diagonal(values):
    return tuple(tuple(values[r] if r == c else 0.0 for c in range(4)) for r in range(4))


def row_affine(weights):
    """Every output channel the weighted sum `weights` of the texel: a value input reads channel x."""
    return Affine(tuple(tuple(weights) for _ in range(4)))


class Unsupported(Exception):
    """A node the sampler cannot repeat; its message is the warning."""


class UnreadableImage(Unsupported):
    """The image itself cannot stream (none set, an image sequence): no evaluation or bake helps."""


def upstream(socket):
    """(node, output socket) feeding `socket` through reroutes, or None when unlinked."""
    seen = set()
    while socket is not None and socket.is_linked:
        links = [link for link in socket.links if not link.is_muted]
        if len(links) != 1:
            raise Unsupported(f"{socket.name} has several or muted links")
        link = links[0]
        node = link.from_node
        if node.as_pointer() in seen:
            raise Unsupported(f"{socket.name} is fed by a cycle")
        seen.add(node.as_pointer())
        if node.mute:
            raise Unsupported(f"{node.bl_label} feeding {socket.name} is muted")
        if node.type != "REROUTE":
            return node, link.from_socket
        socket = node.inputs[0] if node.inputs else None
    return None


def constant_colour(socket):
    if socket.is_linked:
        raise Unsupported("a Mix whose other colour is linked")
    return tuple(socket.default_value)[:3]


def mix_affine(node, from_image_is_a, other):
    """The Mix of the image (A or B) with the constant colour `other` by the node's constant factor."""
    factor_socket = node.inputs.get("Factor_Float") or node.inputs.get("Fac")
    if factor_socket is None:
        factor_socket = next(s for s in node.inputs if s.name in ("Factor", "Fac"))
    if factor_socket.is_linked:
        raise Unsupported("a Mix with a linked factor")
    f = min(1.0, max(0.0, float(factor_socket.default_value)))
    c = other
    if node.blend_type == "MIX":
        if from_image_is_a:
            return Affine(diagonal((1 - f, 1 - f, 1 - f, 1.0)), (f * c[0], f * c[1], f * c[2], 0.0))
        return Affine(diagonal((f, f, f, 1.0)), ((1 - f) * c[0], (1 - f) * c[1], (1 - f) * c[2], 0.0))
    if node.blend_type == "MULTIPLY":
        if from_image_is_a:
            return Affine(diagonal((1 - f + f * c[0], 1 - f + f * c[1], 1 - f + f * c[2], 1.0)))
        return Affine(diagonal((f * c[0], f * c[1], f * c[2], 1.0)), ((1 - f) * c[0], (1 - f) * c[1], (1 - f) * c[2], 0.0))
    # Blender: Add a + f b, Subtract a - f b, Screen 1 - (1 - f + f (1 - b)) (1 - a).
    if node.blend_type == "ADD":
        if from_image_is_a:
            return Affine(IDENTITY, (f * c[0], f * c[1], f * c[2], 0.0))
        return Affine(diagonal((f, f, f, 1.0)), (c[0], c[1], c[2], 0.0))
    if node.blend_type == "SUBTRACT":
        if from_image_is_a:
            return Affine(IDENTITY, (-f * c[0], -f * c[1], -f * c[2], 0.0))
        return Affine(diagonal((-f, -f, -f, 1.0)), (c[0], c[1], c[2], 0.0))
    if node.blend_type == "SCREEN":
        if from_image_is_a:  # f b + (1 - f b) a
            return Affine(diagonal((1 - f * c[0], 1 - f * c[1], 1 - f * c[2], 1.0)), (f * c[0], f * c[1], f * c[2], 0.0))
        return Affine(diagonal((f * (1 - c[0]), f * (1 - c[1]), f * (1 - c[2]), 1.0)), (c[0], c[1], c[2], 0.0))  # a + f (1 - a) b
    raise Unsupported(f"a Mix in {node.blend_type.title()} mode")


def clamps_result(node):
    """Whether a Mix (Clamp Result) or legacy MixRGB (Clamp) clips its result to [0, 1]."""
    return bool(getattr(node, "clamp_result", False) or getattr(node, "use_clamp", False))


def value_range(affine, row=0):
    """(lowest, highest) of `affine`'s `row` over texels in [0, 1]: where an 8-bit image can take it."""
    weights = affine.matrix[row]
    return (affine.offset[row] + sum(min(0.0, w) for w in weights),
            affine.offset[row] + sum(max(0.0, w) for w in weights))


def within(affine, low, high, rows=(0, 1, 2)):
    """Whether every texel in [0, 1] stays in [low, high] on `rows`: a clip there changes nothing."""
    epsilon = 1e-6
    return all(low - epsilon <= value_range(affine, r)[0] and value_range(affine, r)[1] <= high + epsilon
               for r in rows)


def unclipped(affine, node, low=0.0, high=1.0, rows=(0, 1, 2)):
    """`affine`, unless `node` clips it somewhere an image can reach: that is not affine."""
    if not within(affine, low, high, rows):
        raise Unsupported(f"a {node.bl_label} that clips the image's values")
    return affine


def constant_value(socket, node):
    if socket.is_linked:
        raise Unsupported(f"a {node.bl_label} with a linked {socket.name}")
    return float(socket.default_value)


def invert_affine(node):
    """Blender's Invert: mix(c, 1 - c, Fac) on RGB, alpha kept."""
    f = constant_value(node.inputs["Fac"], node)
    return Affine(diagonal((1 - 2 * f, 1 - 2 * f, 1 - 2 * f, 1.0)), (f, f, f, 0.0))


def bright_contrast_affine(node):
    """Blender's Bright/Contrast: max(0, (1 + contrast) c + bright - contrast / 2) on RGB."""
    bright = constant_value(node.inputs["Bright"], node)
    contrast = constant_value(node.inputs["Contrast"], node)
    a = 1.0 + contrast
    return Affine(diagonal((a, a, a, 1.0)), (bright - contrast * 0.5,) * 3 + (0.0,))


def scalar(k, c=0.0):
    """x -> k x + c on every channel: a value chain keeps all its rows alike (row_affine)."""
    return Affine(diagonal((k, k, k, k)), (c, c, c, c))


def math_affine(node, index):
    """The Math node as x -> k x + c, x its input `index` (the one linked); the others constants."""
    values = [constant_value(socket, node) if i != index else None for i, socket in enumerate(node.inputs)]
    operation = node.operation
    a, b, c = (values + [None, None, None])[:3]
    if operation == "ADD":
        return scalar(1.0, b if index == 0 else a)
    if operation == "SUBTRACT":
        return scalar(1.0, -b) if index == 0 else scalar(-1.0, a)
    if operation == "MULTIPLY":
        return scalar(b if index == 0 else a)
    if operation == "DIVIDE" and index == 0:
        return scalar(0.0 if b == 0.0 else 1.0 / b)  # Blender divides by 0 as 0
    if operation == "MULTIPLY_ADD":  # a b + c
        if index == 2:
            return scalar(1.0, a * b)
        return scalar(b if index == 0 else a, c)
    raise Unsupported(f"a Math {operation.replace('_', ' ').title()}")


def linked_index(node, count):
    """Index of the one linked input among the first `count`, else Unsupported."""
    linked = [i for i, socket in enumerate(node.inputs[:count]) if socket.is_linked]
    if len(linked) != 1:
        raise Unsupported(f"a {node.bl_label} with {'no' if not linked else 'several'} linked inputs")
    return linked[0]


MATH_INPUTS = {"MULTIPLY_ADD": 3}


def grey(value):
    """A value chain's Affine as a colour, as Blender turns a value into one: (v, v, v, 1)."""
    row = value.matrix[0]
    return Affine((row, row, row, (0.0, 0.0, 0.0, 0.0)), (value.offset[0],) * 3 + (1.0,))


def mix_inputs(node):
    """(A socket, B socket) of a Mix (Color) or a legacy MixRGB node, or None."""
    if node.type == "MIX" and getattr(node, "data_type", "") == "RGBA":
        by_id = {s.identifier: s for s in node.inputs}
        return by_id.get("A_Color"), by_id.get("B_Color")
    if node.type == "MIX_RGB":
        return node.inputs.get("Color1"), node.inputs.get("Color2")
    return None


def colour_chain(socket):
    """(Image Texture node, its output socket, Affine) feeding the colour `socket`, or None."""
    found = upstream(socket)
    if found is None:
        return None
    node, output = found
    if node.type == "TEX_IMAGE":
        if output.name == "Alpha":
            return node, output, Affine(tuple((0.0, 0.0, 0.0, 1.0) if r < 3 else (0.0, 0.0, 0.0, 1.0) for r in range(4)))
        return node, output, Affine()
    pair = mix_inputs(node)
    if pair is not None:
        a, b = pair
        if a is not None and a.is_linked and not (b is not None and b.is_linked):
            inner = colour_chain(a)
            outer = None if inner is None else mix_affine(node, True, constant_colour(b))
        elif b is not None and b.is_linked and not (a is not None and a.is_linked):
            inner = colour_chain(b)
            outer = None if inner is None else mix_affine(node, False, constant_colour(a))
        elif (a is not None and a.is_linked) and (b is not None and b.is_linked):
            raise Unsupported("a Mix of two linked colours")
        else:
            raise Unsupported("a Mix with no image")
        if inner is None:
            return None
        affine = outer.after(inner[2])
        return inner[0], inner[1], unclipped(affine, node) if clamps_result(node) else affine
    if node.type in ("INVERT", "BRIGHTCONTRAST"):
        inner = colour_chain(node.inputs["Color"])
        if inner is None:
            return None
        if node.type == "INVERT":
            return inner[0], inner[1], invert_affine(node).after(inner[2])
        # Blender clips Bright/Contrast at 0: followed only where no image value reaches below it.
        return inner[0], inner[1], unclipped(bright_contrast_affine(node).after(inner[2]), node, high=math.inf)
    if node.type in VALUE_NODES:
        inner = value_chain(socket)
        return None if inner is None else (inner[0], inner[1], grey(inner[2]))
    raise Unsupported(f"{node.bl_label} is not evaluated")


CHANNELS = {"Red": 0, "R": 0, "Green": 1, "G": 1, "Blue": 2, "B": 2}


def value_chain(socket):
    """(Image Texture node, output socket, Affine whose x is the value) feeding a value `socket`."""
    found = upstream(socket)
    if found is None:
        return None
    node, output = found
    if node.type in ("SEPARATE_COLOR", "SEPRGB"):
        if node.type == "SEPARATE_COLOR" and node.mode != "RGB":
            raise Unsupported(f"Separate Color in {node.mode} mode")
        channel = CHANNELS.get(output.name)
        if channel is None:
            raise Unsupported(f"Separate Color output {output.name}")
        inner = colour_chain(node.inputs[0])
        if inner is None:
            return None
        pick = tuple(1.0 if c == channel else 0.0 for c in range(4))
        return inner[0], inner[1], row_affine(pick).after(inner[2])
    if node.type == "TEX_IMAGE":
        weights = (0.0, 0.0, 0.0, 1.0) if output.name == "Alpha" else (*LUMINANCE, 0.0)
        return node, output, row_affine(weights)
    if node.type == "MATH":
        index = linked_index(node, MATH_INPUTS.get(node.operation, 2))
        inner = value_chain(node.inputs[index])
        if inner is None:
            return None
        affine = math_affine(node, index).after(inner[2])
        return inner[0], inner[1], unclipped(affine, node, rows=(0,)) if node.use_clamp else affine
    if node.type == "CLAMP":
        if node.inputs["Min"].is_linked or node.inputs["Max"].is_linked or not node.inputs["Value"].is_linked:
            raise Unsupported("a Clamp with a linked Min or Max")
        inner = value_chain(node.inputs["Value"])
        if inner is None:
            return None
        low, high = node.inputs["Min"].default_value, node.inputs["Max"].default_value
        if node.clamp_type == "RANGE" and low > high:
            low, high = high, low
        return inner[0], inner[1], unclipped(inner[2], node, low, high, rows=(0,))
    if mix_inputs(node) is not None or node.type in ("INVERT", "BRIGHTCONTRAST"):
        inner = colour_chain(socket)
        return None if inner is None else (inner[0], inner[1], row_affine((*LUMINANCE, 0.0)).after(inner[2]))
    raise Unsupported(f"{node.bl_label} is not evaluated")


# Nodes that give a value: in a colour chain, their value becomes grey.
VALUE_NODES = ("MATH", "CLAMP", "SEPARATE_COLOR", "SEPRGB")


def normal_chain(socket, warnings):
    found = upstream(socket)
    if found is None:
        return None, ""
    node, _output = found
    if node.type == "BUMP":
        raise Unsupported("a Bump is evaluated per texel")  # derived_reference follows it
    if node.type != "NORMAL_MAP":
        raise Unsupported(f"{node.bl_label} into Normal is not evaluated; only a Normal Map or a Bump node is")
    if node.space != "TANGENT":
        raise Unsupported(f"a Normal Map in {node.space.title()} space; only Tangent space is streamed")
    strength = node.inputs.get("Strength")
    value = 1.0
    if strength is not None and strength.is_linked:
        warnings.append("Normal Map Strength is linked; drawn at 1.")
    elif strength is not None:
        value = max(0.0, float(strength.default_value))  # Blender clamps it at 0
    inner = colour_chain(node.inputs.get("Color"))
    if inner is None or abs(value - 1.0) <= 1e-6:
        return inner, node.uv_map
    texture, output, affine = inner
    return (texture, output, normal_strength(value).after(affine)), node.uv_map


def normal_strength(strength):
    """The Normal Map node's Strength as an Affine on the texel colour c (tangent normal n = 2c - 1).

    Blender bends the shading normal N towards the map's unit normal n by `strength`, then normalises:
    normalize(N + (n - N) * strength). In tangent space N is (0, 0, 1), so before normalising that is
    (s nx, s ny, 1 + s (nz - 1)): affine in n, hence in c. The device normalises what the sampler
    gives, so this is exact for unit-length texels (any normal map baked as one)."""
    s = strength
    return Affine(diagonal((s, s, s, 1.0)), (0.5 - 0.5 * s, 0.5 - 0.5 * s, 1.0 - s, 0.0))


def coordinate_source(node, output):
    """(source, target) of a Vector chain's first node: Coordinates.source and .target."""
    if node.type == "UVMAP":
        return "uv", node.uv_map
    if node.type == "TEX_COORD" and output.name == "UV":
        return "uv", ""
    if node.type == "TEX_COORD" and output.name == "Generated":
        return "generated", ""
    if node.type == "TEX_COORD" and output.name == "Object":
        if getattr(node, "from_instancer", False):
            raise Unsupported("Object texture coordinates From Instancer")
        return "object", node.object.name if node.object is not None else ""
    raise Unsupported(
        f"texture coordinates from {node.bl_label} ({output.name}); UV maps, Generated and Object are streamed"
    )


def vector_chain(texture):
    """(source, target, inTransform column-major or None) of the Image Texture's Vector input: see
    Coordinates. An unlinked Vector reads the active render UV map, as Blender's does on a mesh."""
    from mathutils import Matrix

    socket = texture.inputs.get("Vector")
    transform = Matrix.Identity(4)
    source, target = "uv", ""
    while socket is not None:
        found = upstream(socket)
        if found is None:
            break
        node, output = found
        if node.type == "MAPPING":
            transform = transform @ mapping_matrix(node)
            socket = node.inputs.get("Vector")
            continue
        source, target = coordinate_source(node, output)
        break
    if transform == Matrix.Identity(4):
        return source, target, None
    return source, target, column_major(transform)


def image_coordinates(texture, uv_override, warnings, socket_name):
    """(uv_map, in_transform, Coordinates or None) of an Image Texture: a UV map through Flat
    projection stays a UV map the sampler transforms; anything else is computed per vertex."""
    source, target, in_transform = vector_chain(texture)
    if source == "uv" and texture.projection == "FLAT":
        return target or uv_override, in_transform, None
    if texture.projection == "BOX" and texture.projection_blend > 0.0:
        warnings.append(f"{socket_name}: Box projection Blend is drawn as 0 (one side per face).")
    if source == "uv":
        target = target or uv_override
    return "", None, Coordinates(source, target, in_transform, texture.projection)


def mapping_matrix(node):
    from mathutils import Euler, Matrix, Vector

    def value(name, default):
        socket = node.inputs.get(name)
        if socket is None or not socket.enabled:
            return Vector(default)
        if socket.is_linked:
            raise Unsupported(f"a Mapping whose {name} is linked")
        return Vector(socket.default_value)

    location = value("Location", (0.0, 0.0, 0.0))
    rotation = Euler(value("Rotation", (0.0, 0.0, 0.0)), "XYZ")
    scale = value("Scale", (1.0, 1.0, 1.0))
    if node.vector_type == "POINT":
        return Matrix.LocRotScale(location, rotation, scale)
    if node.vector_type == "VECTOR":
        return Matrix.LocRotScale(None, rotation, scale)
    if node.vector_type == "TEXTURE":
        return Matrix.LocRotScale(location, rotation, scale).inverted_safe()
    raise Unsupported(f"a Mapping of type {node.vector_type.title()}")


def derived_reference(key, socket, kind, encoding):
    """A TextureReference whose pixels are the graph feeding `socket` evaluated per texel
    (texel_graph), or Unsupported. A Normal input takes the program behind its Normal Map's Color."""
    from .texel_graph import texel_program

    strength = None
    uv_override = ""
    if kind == "normal":
        found = upstream(socket)
        if found is not None and found[0].type == "BUMP":
            return bump_node_reference(found[0])
        if found is None or found[0].type != "NORMAL_MAP" or found[0].space != "TANGENT":
            raise Unsupported("only a tangent-space Normal Map into Normal is evaluated")
        node = found[0]
        uv_override = node.uv_map
        value = node.inputs.get("Strength")
        if value is not None and not value.is_linked and abs(float(value.default_value) - 1.0) > 1e-6:
            strength = normal_strength(max(0.0, float(value.default_value)))
        socket, kind = node.inputs["Color"], "colour"
    program, leaf = texel_program(socket, kind)
    uv_map, in_transform, extension = leaf.read
    return TextureReference(
        source=("derived", program, tuple(sorted(leaf.images.items()))),
        uv_map=uv_map or uv_override,
        interpolation="linear" if "linear" in leaf.images.values() else "nearest",
        extension=extension,
        encoding="hdr" if key == "emission" else encoding,
        in_transform=in_transform,
        out_transform=None if strength is None else column_major(strength.matrix),
        out_offset=None if strength is None else strength.offset,
    )


def constant_input_value(node, name):
    socket = node.inputs.get(name)
    if socket is None:
        raise Unsupported(f"{node.bl_label} has no {name}")
    if socket.is_linked:
        raise Unsupported(f"a {node.bl_label} with a linked {name}")
    value = float(socket.default_value)
    if not math.isfinite(value):
        raise Unsupported(f"a {node.bl_label} whose {name} is not finite")
    return value


def mapped_normal(socket):
    """(Normal Map Color socket, Strength, its UV map) feeding the vector `socket` a bump bends, or
    None when it is unlinked (the surface normal)."""
    found = upstream(socket)
    if found is None:
        return None
    node = found[0]
    if node.type == "BUMP":
        raise Unsupported("a Bump on a Bump is not followed")
    if node.type != "NORMAL_MAP" or node.space != "TANGENT":
        raise Unsupported(f"a Bump on {node.bl_label}; only a Normal Map in Tangent space under it is followed")
    return node.inputs["Color"], max(0.0, constant_input_value(node, "Strength")), node.uv_map


def bump_reference(height, distance, strength, normal, object_space=False):
    """A derived TextureReference for a Normal input: the `height` socket's slopes bending the
    normal map feeding `normal` (a vector socket, unlinked: the surface normal). Unsupported when
    the height reads no image, or the two read through different UV maps or Mappings."""
    from .texel_graph import bump_program

    mapped = mapped_normal(normal) if normal is not None else None
    program, leaf = bump_program(height, None if mapped is None else mapped[:2],
                                 (distance, max(0.0, strength), object_space))
    uv_map, in_transform, extension = leaf.read
    return TextureReference(
        source=("derived", program, tuple(sorted(leaf.images.items()))),
        uv_map=uv_map or ("" if mapped is None else mapped[2]),
        interpolation="linear" if "linear" in leaf.images.values() else "nearest",
        extension=extension,
        encoding="linear",
        in_transform=in_transform,
    )


def bump_node_reference(node):
    """A Bump node into Normal. Cycles bends by Distance, negated when Invert is on (Filter Width
    only sets its screen-space step, which the per-texel slope does not take)."""
    distance = constant_input_value(node, "Distance") * (-1.0 if node.invert else 1.0)
    return bump_reference(node.inputs["Height"], distance, constant_input_value(node, "Strength"),
                          node.inputs.get("Normal"))


def is_flat_bump(node):
    """A Bump that bends nothing: no Height, or Strength or Distance 0 while unlinked."""
    if node.type != "BUMP":
        return False
    if not node.inputs["Height"].is_linked:
        return True
    return any(not node.inputs[name].is_linked and float(node.inputs[name].default_value) == 0.0
               for name in ("Strength", "Distance"))


def through_flat_bumps(socket):
    """`socket`, or the Normal under every Bump feeding it that bends nothing: those are what they
    are given."""
    seen = 0
    while socket is not None and seen < 32:
        found = upstream(socket)
        if found is None or not is_flat_bump(found[0]):
            return socket
        socket = found[0].inputs.get("Normal")
        seen += 1
    return socket


def material_output(tree):
    """The one active Material Output for All, or None."""
    outputs = [node for node in tree.nodes
               if node.type == "OUTPUT_MATERIAL" and node.is_active_output and node.target == "ALL"]
    return outputs[0] if len(outputs) == 1 else None


def displacement_method(material):
    method = getattr(material, "displacement_method", None)
    if method is None:  # before Blender 4.1 it was a Cycles setting
        method = getattr(getattr(material, "cycles", None), "displacement_method", "BUMP")
    return method


def displacement_reference(material, shader):
    """(TextureReference for Normal or None, warning or None): the Material Output's Displacement
    drawn as Cycles draws it in Bump Only, a bump of its Height by its Scale, when nothing feeds the
    Principled Normal (a Normal Map there hides it in Cycles too). Displacement and Both move the
    geometry too, which the stream does not. Unsupported when it cannot be drawn so (a Normal bake
    can still draw it)."""
    output = material_output(material.node_tree)
    socket = None if output is None else output.inputs.get("Displacement")
    if socket is None or not socket.is_linked:
        return None, None
    found = upstream(socket)
    if found is None:
        return None, None
    node = found[0]
    if node.type != "DISPLACEMENT":
        raise Unsupported(f"{node.bl_label} into Displacement is not streamed; only a Displacement node is")
    if node.inputs["Normal"].is_linked:
        raise Unsupported("a Displacement with a linked Normal")
    if not node.inputs["Height"].is_linked:
        return None, None  # a constant height moves the surface, it does not bend its normal
    normal = through_flat_bumps(shader.inputs.get("Normal"))
    if normal is not None and normal.is_linked:
        found = upstream(normal)
        if found is not None and found[0].type == "NORMAL_MAP":
            # Cycles builds a Normal Map's normal from the mesh's own, not the displaced one: the
            # displacement does not show where a Normal Map feeds Normal.
            return None, None
        raise Unsupported(f"it is not combined with the {found[0].bl_label} feeding Normal")
    reference = bump_reference(node.inputs["Height"], constant_input_value(node, "Scale"), 1.0, None,
                               object_space=node.space == "OBJECT")
    if displacement_method(material) != "BUMP":
        return reference, ("Displacement is drawn as a bump only (Bump Only); the geometry is not displaced. "
                           "A Displace modifier displaces it.")
    return reference, None


def baked_reference(key, socket, encoding, material_name):
    """A TextureReference whose pixels a Cycles bake gives (baking.py), or Unsupported."""
    from .baking import baked_source

    return TextureReference(
        source=baked_source(material_name, key, socket),
        encoding="hdr" if key == "emission" else encoding,
    )


def fallback_texture(key, socket, kind, encoding, reason, bake, shader_socket=None):
    """(TextureReference or None, why not) for an input the sampler alone cannot follow
    (`reason`): evaluated per texel, else baked when the material opts in (`bake`: its name).
    `shader_socket` is the Principled input itself when `socket` is further up (under flat Bumps):
    a Normal bake bakes the whole material's normal."""
    if isinstance(reason, UnreadableImage):
        return None, str(reason)
    try:
        return derived_reference(key, socket, kind, encoding), None
    except Unsupported as derived:
        if "read no image" not in str(derived) and "only a tangent-space" not in str(derived):
            reason = derived
    if isinstance(reason, UnreadableImage):
        return None, str(reason)
    return baked_fallback(key, shader_socket or socket, encoding, reason, bake)


def baked_fallback(key, socket, encoding, reason, bake):
    """(baked TextureReference or None, why not) for the Principled input `socket` nothing else
    follows (`reason`), when the material opts in (`bake`: its name)."""
    from .baking import input_bake_class

    try:
        if bake is not None:
            return baked_reference(key, socket, encoding, bake), None
    except Unsupported as unbaked:
        return None, f"{reason} ({unbaked})" if "cannot be baked" in str(unbaked) else str(reason)
    if input_bake_class(key, socket).bakeable:
        return None, f"{reason}; Bake Unsupported Inputs (Material > QAROS) bakes it"
    return None, str(reason)


def principled_textures(shader, warnings, bake=None):
    """((input key, TextureReference), ...) for every Principled input an image feeds, and the input
    keys whose link was reported here (their constant fallback needs no second warning). Inputs a
    sampler cannot follow are evaluated per texel (texel_graph) or, with `bake` (the material's
    name, when it opts in), baked with Cycles (baking.py)."""
    from .textures import image_kind  # imports numpy, which plain-Python readers of this module lack
    from .world import image_source  # world holds the image helpers; imported late, it is heavy

    found = []
    reported = set()
    for key, socket_name, encoding, kind in INPUTS:
        socket = shader.inputs.get(socket_name)
        if kind == "normal":
            socket = through_flat_bumps(socket)
        if socket is None or not socket.is_linked:
            continue
        uv_override = ""
        try:
            if kind == "colour":
                chain = colour_chain(socket)
            elif kind == "value":
                chain = value_chain(socket)
            else:
                chain, uv_override = normal_chain(socket, warnings)
            if chain is None:
                continue
            texture, _output, affine = chain
            image = texture.image
            if image is None:
                raise UnreadableImage("its Image Texture has no image")
            streamed, note = image_kind(image)
            if not streamed:
                raise UnreadableImage(note)
            uv_map, in_transform, coordinates = image_coordinates(texture, uv_override, warnings, socket_name)
        except Unsupported as reason:
            reported.add(key)
            reference, why = fallback_texture(key, socket, kind, encoding, reason, bake, shader.inputs.get(socket_name))
            if reference is None:
                warnings.append(f"{socket_name} is linked; {why}; using its constant value.")
            else:
                found.append((key, reference))
            continue
        if note:
            warnings.append(f"{socket_name}: {note}.")
        found.append((key, TextureReference(
            source=image_source(image),
            uv_map=uv_map,
            # ANARI filters only nearest and linear: Cubic and Smart are drawn Linear (a deliberate limit).
            interpolation="nearest" if texture.interpolation == "Closest" else "linear",
            extension=EXTENSIONS.get(texture.extension, "repeat"),
            # Emission alone can glow above 1: a float image's values are kept there (textures.py).
            encoding="hdr" if key == "emission" and image.is_float else encoding,
            in_transform=in_transform,
            out_transform=None if affine.identity else column_major(affine.matrix),
            out_offset=None if affine.identity or not any(affine.offset) else affine.offset,
            coordinates=coordinates,
        )))
        reported.add(key)
    return tuple(found), reported
