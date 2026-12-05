# SPDX-License-Identifier: MIT
"""Node graphs an `image2D` sampler cannot repeat, evaluated texel by texel into an image of their
own (a "derived" texture), when every value in them comes from images read through one UV map.

texture_graph.py streams an image through the nodes that stay affine on its texels. A Color Ramp,
Hue/Saturation, Gamma, Curves, a clipping Math or two images mixed are functions of the texels too,
just not affine ones: evaluated per texel they give an image that streams like any other.

- **UI thread** (`texel_program`): the graph becomes a plain, hashable program: nested tuples with
  the images as leaves, Color Ramps and Curves sampled into tables as Cycles samples them. Node
  groups are followed into. Anything that depends on more than the UV-mapped texels (procedural
  textures, other texture coordinates, geometry, view) raises Unsupported: that is what a Cycles
  bake (baking.py) is for.
- **Evaluation** (`evaluate`): numpy over linear float texels, with Cycles' formulas for each node.

The program is evaluated on the image's texels before the device filters them, where Blender
evaluates it after filtering, per shading sample: a hard edge in the result (a Constant ramp, a
Math Round) shows the sampler's interpolation between texels when magnified."""
import math

from .texture_graph import (
    EXTENSIONS,
    LUMINANCE,
    UnreadableImage,
    Unsupported,
    column_major,
    mapping_matrix,
    upstream,
)

# Cycles samples Color Ramps and Curves into tables of this many entries (RAMP_TABLE_SIZE).
TABLE_SIZE = 256
# Group nesting followed at most: deeper is a group feeding itself.
MAX_DEPTH = 32


class Leaf:
    """How the program's images are read: one UV map, one Mapping, one extension for all of them
    (each image is resampled onto the largest one's texels, so they must agree on where a UV
    lands). `images` maps image source -> its interpolation."""

    def __init__(self):
        self.read = None  # (uv_map, in_transform, extension)
        self.images = {}

    def add(self, source, read, interpolation):
        if self.read is None:
            self.read = read
        elif self.read != read:
            raise Unsupported("images read through different UV maps, Mappings or extensions")
        self.images.setdefault(source, interpolation)
        if interpolation == "linear":
            self.images[source] = "linear"


def resolve(socket, stack, depth=0):
    """What feeds `socket`, following reroutes and node groups: ("node", node, output, stack) or
    ("constant", socket) for an unlinked socket (inside a group: the group node's own input)."""
    while True:
        if depth > MAX_DEPTH:
            raise Unsupported("node groups nested too deep")
        found = upstream(socket)
        if found is None:
            return "constant", socket
        node, output = found
        if node.type == "GROUP":
            tree = node.node_tree
            if tree is None:
                raise Unsupported("a node group without a tree")
            outputs = [n for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output]
            if not outputs:
                raise Unsupported(f"node group {tree.name} has no Group Output")
            inner = next((s for s in outputs[0].inputs if s.identifier == output.identifier), None)
            if inner is None:
                raise Unsupported(f"node group {tree.name} output {output.name} is not connected")
            stack = stack + (node,)
            socket = inner
            depth += 1
            continue
        if node.type == "GROUP_INPUT":
            if not stack:
                raise Unsupported("a Group Input outside a group")
            outer = stack[-1]
            stack = stack[:-1]
            socket = next((s for s in outer.inputs if s.identifier == output.identifier), None)
            if socket is None:
                raise Unsupported(f"group input {output.name} is not connected")
            continue
        return "node", node, output, stack


def constant(socket):
    """An unlinked socket's value: ("value", v) or ("colour", (r, g, b))."""
    value = getattr(socket, "default_value", None)
    if value is None:
        raise Unsupported(f"{socket.name} has no value")
    if isinstance(value, (int, float, bool)):
        return ("k", float(value)), "v"
    values = tuple(float(v) for v in value)
    if socket.type == "RGBA" or len(values) == 4:
        return ("k", values[:3]), "c"
    raise Unsupported(f"a {socket.type.title()} socket {socket.name}")


def converted(expr, kind, want):
    """`expr` as the socket type `want`: a colour into a value is its luminance, a value into a
    colour grey, as Blender converts them."""
    if kind == want:
        return expr
    if want == "v":
        return ("lum", expr)
    return ("grey", expr)


class Builder:
    def __init__(self):
        self.leaf = Leaf()

    def socket(self, socket, want, stack=()):
        found = resolve(socket, stack)
        if found[0] == "constant":
            expr, kind = constant(found[1])
        else:
            expr, kind = self.output(*found[1:])
        return converted(expr, kind, want)

    def input(self, node, name, want, stack):
        socket = node.inputs.get(name) if isinstance(name, str) else node.inputs[name]
        if socket is None:
            raise Unsupported(f"{node.bl_label} has no input {name}")
        return self.socket(socket, want, stack)

    def output(self, node, output, stack):
        """(expression, "c" or "v") of `node`'s `output`."""
        kind = node.type
        handler = NODES.get(kind)
        if handler is None:
            raise Unsupported(f"{node.bl_label} is not evaluated")
        return handler(self, node, output, stack)

    # --- leaves -------------------------------------------------------------------------------

    def image(self, node, output, stack):
        from .textures import image_kind
        from .world import image_source

        image = node.image
        if image is None:
            raise UnreadableImage("its Image Texture has no image")
        streamed, note = image_kind(image)
        if not streamed:
            raise UnreadableImage(note)
        if node.projection != "FLAT":
            raise Unsupported(f"Image Texture projection {node.projection.title()}")
        uv_map, in_transform = uv_chain(node.inputs.get("Vector"), stack)
        extension = EXTENSIONS.get(node.extension, "repeat")
        interpolation = "nearest" if node.interpolation == "Closest" else "linear"
        source = image_source(image)
        self.leaf.add(source, (uv_map, in_transform, extension), interpolation)
        if output.name == "Alpha":
            return ("img", source, "a"), "v"
        return ("img", source, "c"), "c"


def uv_chain(socket, stack):
    """(UV map, inTransform or None) of an Image Texture's Vector, through Mappings and groups."""
    from mathutils import Matrix

    transform = Matrix.Identity(4)
    uv_map = ""
    while socket is not None:
        found = resolve(socket, stack)
        if found[0] == "constant":
            if socket.is_linked or found[1] is not socket:
                raise Unsupported("an image read at a constant coordinate")
            break  # unlinked Vector: the default UV map
        _tag, node, output, stack = found
        if node.type == "MAPPING":
            transform = transform @ mapping_matrix(node)
            socket = node.inputs.get("Vector")
            continue
        if node.type == "UVMAP":
            uv_map = node.uv_map
        elif not (node.type == "TEX_COORD" and output.name == "UV"):
            raise Unsupported(f"texture coordinates from {node.bl_label} ({output.name})")
        break
    if transform == Matrix.Identity(4):
        return uv_map, None
    return uv_map, column_major(transform)


# --- nodes ------------------------------------------------------------------------------------


def node_constant(builder, node, output, stack):
    if node.type == "VALUE":
        return ("k", float(output.default_value)), "v"
    return ("k", tuple(float(v) for v in output.default_value)[:3]), "c"


def mix_node(builder, node, output, stack):
    if node.type == "MIX":
        data_type = node.data_type
        if data_type not in ("RGBA", "FLOAT"):
            raise Unsupported(f"a Mix of {data_type.title()}")
        ids = {s.identifier: s for s in node.inputs}
        suffix = "Color" if data_type == "RGBA" else "Float"
        want = "c" if data_type == "RGBA" else "v"
        fac_socket = ids["Factor_Float"]
        a, b = ids[f"A_{suffix}"], ids[f"B_{suffix}"]
        blend = node.blend_type if data_type == "RGBA" else "MIX"
        clamp_factor = bool(node.clamp_factor)
        clamp_result = bool(node.clamp_result) and data_type == "RGBA"
    else:  # legacy MixRGB: factor always clamped
        fac_socket, a, b = node.inputs["Fac"], node.inputs["Color1"], node.inputs["Color2"]
        want, blend, clamp_factor, clamp_result = "c", node.blend_type, True, bool(node.use_clamp)
    if blend not in BLENDS:
        raise Unsupported(f"a Mix in {blend.replace('_', ' ').title()} mode")
    fac = builder.socket(fac_socket, "v", stack)
    expr = ("mix", blend, clamp_factor, clamp_result, want, fac, builder.socket(a, want, stack),
            builder.socket(b, want, stack))
    return expr, want


def invert_node(builder, node, output, stack):
    return ("invert", builder.input(node, "Fac", "v", stack), builder.input(node, "Color", "c", stack)), "c"


def bright_contrast_node(builder, node, output, stack):
    return ("bc", builder.input(node, "Color", "c", stack), builder.input(node, "Bright", "v", stack),
            builder.input(node, "Contrast", "v", stack)), "c"


def gamma_node(builder, node, output, stack):
    return ("gamma", builder.input(node, "Color", "c", stack), builder.input(node, "Gamma", "v", stack)), "c"


def hue_saturation_node(builder, node, output, stack):
    return ("hsv", builder.input(node, "Hue", "v", stack), builder.input(node, "Saturation", "v", stack),
            builder.input(node, "Value", "v", stack), builder.input(node, "Fac", "v", stack),
            builder.input(node, "Color", "c", stack)), "c"


def ramp_table(ramp):
    """The Color Ramp as Cycles reads it: TABLE_SIZE RGBA entries at i / (TABLE_SIZE - 1)."""
    return tuple(tuple(float(v) for v in ramp.evaluate(i / (TABLE_SIZE - 1))) for i in range(TABLE_SIZE))


def ramp_node(builder, node, output, stack):
    ramp = node.color_ramp
    table = ramp_table(ramp)
    constant_steps = ramp.interpolation == "CONSTANT"
    fac = builder.input(node, "Fac", "v", stack)
    if output.name == "Alpha":
        return ("ramp", table, constant_steps, fac, "a"), "v"
    return ("ramp", table, constant_steps, fac, "c"), "c"


def curve_table(mapping, curve, low, high):
    return tuple(float(mapping.evaluate(curve, low + (high - low) * i / (TABLE_SIZE - 1))) for i in range(TABLE_SIZE))


def curve_range(mapping):
    """(low, high) of the x the curves' tables span: the unit range, widened to every point."""
    xs = [point.location[0] for curve in mapping.curves for point in curve.points]
    return min([0.0] + xs), max([1.0] + xs)


def rgb_curves_node(builder, node, output, stack):
    mapping = node.mapping
    mapping.initialize()
    low, high = curve_range(mapping)
    tables = tuple(curve_table(mapping, mapping.curves[i], low, high) for i in range(4))
    black = tuple(float(v) for v in mapping.black_level)
    white = tuple(float(v) for v in mapping.white_level)
    return ("curves", tables, low, high, black, white, builder.input(node, "Fac", "v", stack),
            builder.input(node, "Color", "c", stack)), "c"


def float_curve_node(builder, node, output, stack):
    mapping = node.mapping
    mapping.initialize()
    low, high = curve_range(mapping)
    table = curve_table(mapping, mapping.curves[0], low, high)
    return ("fcurve", table, low, high, builder.input(node, "Factor", "v", stack),
            builder.input(node, "Value", "v", stack)), "v"


MATH_ARITY = {
    "ADD": 2, "SUBTRACT": 2, "MULTIPLY": 2, "DIVIDE": 2, "MULTIPLY_ADD": 3, "POWER": 2, "LOGARITHM": 2,
    "SQRT": 1, "INVERSE_SQRT": 1, "ABSOLUTE": 1, "EXPONENT": 1, "MINIMUM": 2, "MAXIMUM": 2,
    "LESS_THAN": 2, "GREATER_THAN": 2, "SIGN": 1, "COMPARE": 3, "ROUND": 1, "FLOOR": 1, "CEIL": 1,
    "TRUNC": 1, "FRACT": 1, "MODULO": 2, "FLOORED_MODULO": 2, "WRAP": 3, "SNAP": 2, "PINGPONG": 2,
    "SINE": 1, "COSINE": 1, "TANGENT": 1, "ARCSINE": 1, "ARCCOSINE": 1, "ARCTANGENT": 1,
    "ARCTAN2": 2, "SINH": 1, "COSH": 1, "TANH": 1, "RADIANS": 1, "DEGREES": 1,
}


def math_node(builder, node, output, stack):
    arity = MATH_ARITY.get(node.operation)
    if arity is None:
        raise Unsupported(f"a Math {node.operation.replace('_', ' ').title()}")
    args = tuple(builder.socket(node.inputs[i], "v", stack) for i in range(arity))
    return ("math", node.operation, bool(node.use_clamp), args), "v"


def clamp_node(builder, node, output, stack):
    return ("clamp", node.clamp_type, builder.input(node, "Value", "v", stack),
            builder.input(node, "Min", "v", stack), builder.input(node, "Max", "v", stack)), "v"


def map_range_node(builder, node, output, stack):
    if node.data_type != "FLOAT":
        raise Unsupported(f"a Map Range of {node.data_type.title()}")
    ids = {s.identifier: s for s in node.inputs}
    names = ("Value", "From Min", "From Max", "To Min", "To Max", "Steps")
    keys = ("Value", "From_Min", "From_Max", "To_Min", "To_Max", "Steps")
    args = tuple(builder.socket(ids[k] if k in ids else node.inputs[n], "v", stack) for k, n in zip(keys, names))
    return ("maprange", node.interpolation_type, bool(node.clamp), args), "v"


SEPARATE_CHANNELS = {"Red": 0, "R": 0, "Green": 1, "G": 1, "Blue": 2, "B": 2,
                     "Hue": 0, "H": 0, "Saturation": 1, "S": 1, "Value": 2, "V": 2, "Lightness": 2, "L": 2}


def separate_node(builder, node, output, stack):
    mode = getattr(node, "mode", "HSV" if node.type == "SEPHSV" else "RGB")
    channel = SEPARATE_CHANNELS.get(output.name)
    if channel is None:
        raise Unsupported(f"{node.bl_label} output {output.name}")
    if output.name == "Alpha":
        raise Unsupported(f"{node.bl_label} output Alpha")
    return ("sep", mode, channel, builder.socket(node.inputs[0], "c", stack)), "v"


def combine_node(builder, node, output, stack):
    mode = getattr(node, "mode", "HSV" if node.type == "COMBHSV" else "RGB")
    args = tuple(builder.socket(node.inputs[i], "v", stack) for i in range(3))
    return ("comb", mode, args), "c"


def rgb_to_bw_node(builder, node, output, stack):
    return ("lum", builder.input(node, "Color", "c", stack)), "v"


NODES = {
    "TEX_IMAGE": Builder.image,
    "VALUE": node_constant,
    "RGB": node_constant,
    "MIX": mix_node,
    "MIX_RGB": mix_node,
    "INVERT": invert_node,
    "BRIGHTCONTRAST": bright_contrast_node,
    "GAMMA": gamma_node,
    "HUE_SAT": hue_saturation_node,
    "VALTORGB": ramp_node,
    "CURVE_RGB": rgb_curves_node,
    "CURVE_FLOAT": float_curve_node,
    "MATH": math_node,
    "CLAMP": clamp_node,
    "MAP_RANGE": map_range_node,
    "SEPARATE_COLOR": separate_node,
    "SEPRGB": separate_node,
    "SEPHSV": separate_node,
    "COMBINE_COLOR": combine_node,
    "COMBRGB": combine_node,
    "COMBHSV": combine_node,
    "RGBTOBW": rgb_to_bw_node,
}

BLENDS = ("MIX", "ADD", "MULTIPLY", "SUBTRACT", "SCREEN", "DIVIDE", "DIFFERENCE", "EXCLUSION", "DARKEN",
          "LIGHTEN", "OVERLAY", "DODGE", "BURN", "SOFT_LIGHT", "LINEAR_LIGHT")


def texel_program(socket, kind):
    """(program, Leaf) for the Principled input `socket` (kind `colour` or `value`): the graph as
    a plain value the worker can evaluate, or Unsupported when it is not a function of UV-mapped
    texels alone, or reads no image."""
    builder = Builder()
    want = "c" if kind == "colour" else "v"
    program = builder.socket(socket, want)
    if not builder.leaf.images:
        raise Unsupported("its nodes read no image")
    return program, builder.leaf


def bump_program(height, mapped_colour, params):
    """(program, Leaf) of a Bump (or a material's displacement drawn as one) for a Normal input:
    the `height` socket's graph, differentiated per texel into a tangent-space normal map. With
    `mapped_colour` ((Normal Map Color socket, its Strength) or None) the bump bends that normal map
    instead of the surface normal; both must read through one UV map and Mapping. `params`
    (distance, strength, object_space) are completed with the Mapping and the extension here and
    with the world length of one UV unit by the capture (with_world_per_uv)."""
    builder = Builder()
    height_program = builder.socket(height, "v")
    mapped = None
    if mapped_colour is not None:
        socket, strength = mapped_colour
        mapped = (builder.socket(socket, "c"), strength)
    if not builder.leaf.images:
        raise Unsupported("its Height reads no image")
    _uv_map, in_transform, extension = builder.leaf.read
    distance, strength, object_space = params
    jacobian = None if in_transform is None else uv_jacobian(in_transform)
    return ("bump", (distance, strength, jacobian, extension, object_space, None), height_program, mapped), builder.leaf


def uv_jacobian(in_transform):
    """(a, b, c, d) of the Mapping's UV part: the image is read at (a u + b v, c u + d v) + offset."""
    m = in_transform  # column-major 4x4
    return (m[0], m[4], m[1], m[5])


def is_bump(program):
    return isinstance(program, tuple) and bool(program) and program[0] == "bump"


def with_world_per_uv(program, length):
    """A bump program drawn on surfaces where one UV unit spans `length` (world or object units, as
    its object_space says): its slope per texel becomes a slope per unit of length."""
    distance, strength, jacobian, extension, object_space, _length = program[1]
    return ("bump", (distance, strength, jacobian, extension, object_space, length)) + program[2:]


def program_images(program):
    """Every image source a program reads."""
    found = set()
    stack = [program]
    while stack:
        item = stack.pop()
        if not isinstance(item, tuple):
            continue
        if len(item) == 3 and item[0] == "img" and isinstance(item[1], tuple):
            found.add(item[1])
            continue
        stack.extend(item)
    return found


# --- evaluation (numpy, no Blender) ----------------------------------------------------------


def evaluate(program, texels):
    """The program over `texels` (image source -> linear float RGBA, all the same size): RGB
    (rows, columns, 3) for a colour program, (rows, columns) for a value one."""
    import numpy as np

    shape = next(iter(texels.values())).shape[:2]
    result = np.asarray(Evaluator(np, texels).run(program), dtype=np.float32)
    target = shape + (3,) if result.ndim in (1, 3) else shape
    return np.ascontiguousarray(np.broadcast_to(result, target), dtype=np.float32)


def lerp(a, b, t):
    return a + (b - a) * t


class Evaluator:
    def __init__(self, np, texels):
        self.np = np
        self.texels = texels

    def run(self, expr):
        return getattr(self, "op_" + expr[0])(*expr[1:])

    def value(self, expr):
        """A value operand, broadcastable against a colour (trailing axis of 1)."""
        out = self.run(expr)
        return out[..., None] if self.np.ndim(out) == 2 else out

    def op_k(self, value):
        return self.np.asarray(value, dtype=self.np.float32)

    def op_img(self, source, channel):
        texels = self.texels[source]
        return texels[:, :, 3] if channel == "a" else texels[:, :, :3]

    def op_lum(self, colour):
        return self.run(colour) @ self.np.asarray(LUMINANCE, dtype=self.np.float32)

    def op_grey(self, value):
        out = self.run(value)
        return self.np.repeat(self.np.asarray(out)[..., None], 3, axis=-1)

    def op_mix(self, blend, clamp_factor, clamp_result, kind, fac, a, b):
        np = self.np
        t = self.value(fac) if kind == "c" else self.run(fac)  # a value Mix keeps the factor 2D
        if clamp_factor:
            t = np.clip(t, 0.0, 1.0)
        out = BLEND_FUNCTIONS[blend](np, self.run(a), self.run(b), t)
        return np.clip(out, 0.0, 1.0) if clamp_result else out

    def op_invert(self, fac, colour):
        c = self.run(colour)
        return lerp(c, 1.0 - c, self.value(fac))

    def op_bc(self, colour, bright, contrast):
        c, bright, contrast = self.run(colour), self.value(bright), self.value(contrast)
        return self.np.maximum((1.0 + contrast) * c + bright - contrast * 0.5, 0.0)

    def op_gamma(self, colour, gamma):
        np = self.np
        c, g = self.run(colour), self.value(gamma)
        with np.errstate(all="ignore"):
            powered = np.power(np.maximum(c, 0.0), g)
        return np.where(c > 0.0, powered, c)

    def op_hsv(self, hue, saturation, value, fac, colour):
        np = self.np
        c = self.run(colour)
        h, s, v = rgb_to_hsv(np, c)
        h = np.mod(h + self.run(hue) + 0.5, 1.0)  # Cycles: fract(h + hue + 0.5)
        s = np.clip(s * self.run(saturation), 0.0, 1.0)
        v = v * self.run(value)
        out = lerp(c, hsv_to_rgb(np, h, s, v), self.value(fac))
        return np.maximum(out, 0.0)

    def op_ramp(self, table, constant_steps, fac, channel):
        np = self.np
        table = np.asarray(table, dtype=np.float32)
        if channel == "a":
            return table_lookup(np, table[:, 3:4], self.run(fac), constant_steps)[..., 0]
        return table_lookup(np, table[:, :3], self.run(fac), constant_steps)

    def op_curves(self, tables, low, high, black, white, fac, colour):
        np = self.np
        c = self.run(colour)
        black, white = np.asarray(black, dtype=np.float32), np.asarray(white, dtype=np.float32)
        scale = np.where(white != black, 1.0 / np.where(white != black, white - black, 1.0), 1.0)
        x = (c - black) * scale
        combined = curve_lookup(np, np.asarray(tables[3], dtype=np.float32), x, low, high)
        out = np.stack([curve_lookup(np, np.asarray(tables[i], dtype=np.float32), combined[..., i], low, high)
                        for i in range(3)], axis=-1)
        return lerp(c, out, self.value(fac))

    def op_fcurve(self, table, low, high, fac, value):
        np = self.np
        v = self.run(value)
        out = curve_lookup(np, np.asarray(table, dtype=np.float32), v, low, high)
        return lerp(v, out, self.run(fac))

    def op_math(self, operation, clamp, args):
        np = self.np
        values = [self.run(a) for a in args]
        with np.errstate(all="ignore"):
            out = MATH_FUNCTIONS[operation](np, *values)
        out = np.nan_to_num(np.asarray(out, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(out, 0.0, 1.0) if clamp else out

    def op_clamp(self, mode, value, low, high):
        np = self.np
        v, lo, hi = self.run(value), self.run(low), self.run(high)
        if mode == "RANGE":
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
        return np.minimum(np.maximum(v, lo), hi)

    def op_maprange(self, interpolation, clamp, args):
        np = self.np
        value, from_min, from_max, to_min, to_max, steps = (self.run(a) for a in args)
        span = from_max - from_min
        with np.errstate(all="ignore"):
            factor = np.where(span != 0.0, (value - from_min) / np.where(span != 0.0, span, 1.0), 0.0)
        if interpolation == "STEPPED":
            factor = np.where(steps > 0.0, np.floor(factor * (steps + 1.0)) / np.where(steps > 0.0, steps, 1.0), 0.0)
        elif interpolation in ("SMOOTHSTEP", "SMOOTHERSTEP"):
            low, high = np.minimum(from_min, from_max), np.maximum(from_min, from_max)
            width = np.where(high > low, high - low, 1.0)
            t = np.clip((value - low) / width, 0.0, 1.0)
            t = np.where(value >= high, 1.0, np.where(value < low, 0.0, t))
            t = t * t * (3.0 - 2.0 * t) if interpolation == "SMOOTHSTEP" else t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
            factor = np.where(from_min > from_max, 1.0 - t, t)
        elif interpolation != "LINEAR":
            raise ValueError(interpolation)
        out = to_min + factor * (to_max - to_min)
        if clamp and interpolation in ("LINEAR", "STEPPED"):
            out = np.clip(out, np.minimum(to_min, to_max), np.maximum(to_min, to_max))
        return out

    def op_sep(self, mode, channel, colour):
        c = self.run(colour)
        if mode == "RGB":
            return c[..., channel]
        if mode == "HSV":
            return rgb_to_hsv(self.np, c)[channel]
        return rgb_to_hsl(self.np, c)[channel]

    def op_bump(self, params, height, mapped):
        np = self.np
        shape = next(iter(self.texels.values())).shape[:2]
        heights = np.broadcast_to(np.asarray(self.run(height), dtype=np.float32), shape)
        colour = None
        if mapped is not None:
            colour = np.broadcast_to(np.asarray(self.run(mapped[0]), dtype=np.float32), shape + (3,))
        return bump_colours(np, heights, colour, None if mapped is None else mapped[1], params)

    def op_comb(self, mode, args):
        np = self.np
        a, b, c = (self.run(x) for x in args)
        a, b, c = np.broadcast_arrays(a, b, c)
        if mode == "RGB":
            return np.stack([a, b, c], axis=-1)
        if mode == "HSV":
            return hsv_to_rgb(np, a, np.clip(b, 0.0, 1.0), c)
        return hsl_to_rgb(np, a, b, c)


# np.pad mode giving the texels past an image's edge as the sampler's extension reads them.
PAD_MODES = {"repeat": "wrap", "mirrorRepeat": "symmetric"}


def bump_colours(np, heights, mapped, mapped_strength, params):
    """A tangent-space normal map (RGB, n * 0.5 + 0.5) from `heights` (rows, columns) over the UV
    square, as Cycles' Bump node bends the normal: normalize(N - distance * grad h), grad h the
    height's slope along the surface, then mixed back towards N by `strength`. N is the surface
    normal, or the normal map `mapped` (RGB colours, its Normal Map `mapped_strength`) it bumps.

    The slope is taken per texel (central differences, past the edges as the extension reads), per
    UV unit (times the texel count), through the Mapping's UV part (`jacobian`), then per unit of
    length: divided by the world length of one UV unit (None: 1). Cycles takes it from screen-space
    derivatives instead, which come to the same on a surface whose UVs are not stretched."""
    extension = params[3]
    window = np.pad(np.asarray(heights, dtype=np.float32), ((1, 1), (0, 0)), mode=PAD_MODES.get(extension, "edge"))
    du, dv = height_slopes(np, window, heights.shape[0], extension)
    return slopes_to_colours(np, du, dv, mapped, mapped_strength, params)


def height_slopes(np, window, rows, extension):
    """(du, dv): the height's slope per UV unit at the middle rows of `window`, rows of a height
    image `rows` texels high with one more row above and one below the result's (as the extension
    reads them past the edges)."""
    columns = window.shape[1]
    padded = np.pad(window, ((0, 0), (1, 1)), mode=PAD_MODES.get(extension, "edge"))
    du = (padded[1:-1, 2:] - padded[1:-1, :-2]) * np.float32(0.5 * columns)
    dv = (window[2:] - window[:-2]) * np.float32(0.5 * rows)  # row 0 is v = 0
    return du, dv


def slopes_to_colours(np, du, dv, mapped, mapped_strength, params):
    """bump_colours from the height's slopes per UV unit (height_slopes)."""
    distance, strength, jacobian, _extension, _object_space, length = params
    if jacobian is not None:
        a, b, c, d = jacobian  # the image is read at (a u + b v, c u + d v): chain rule back to u, v
        du, dv = a * du + c * dv, b * du + d * dv
    k = np.float32(distance / (length if length else 1.0))
    if mapped is None:
        base = np.zeros(du.shape + (3,), dtype=np.float32)
        base[..., 2] = 1.0
    else:
        base = normalized(np, np.asarray(mapped, dtype=np.float32) * 2.0 - 1.0)
        if mapped_strength is not None and mapped_strength != 1.0:  # Normal Map Strength, as normal_strength
            flat = np.zeros_like(base)
            flat[..., 2] = 1.0
            base = normalized(np, flat + (base - flat) * np.float32(mapped_strength))
    bumped = base.copy()
    bumped[..., 0] -= k * du
    bumped[..., 1] -= k * dv
    bumped = normalized(np, bumped)
    if strength != 1.0:
        bumped = normalized(np, bumped * np.float32(strength) + base * np.float32(1.0 - strength))
    return bumped * 0.5 + 0.5


def normalized(np, vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    flat = np.zeros_like(vectors)
    flat[..., 2] = 1.0
    return np.where(length > 1e-12, vectors / np.maximum(length, 1e-12), flat)


def table_lookup(np, table, f, constant_steps):
    """Cycles' rgb_ramp_lookup without extrapolation: `f` clamped to [0, 1], linear between
    entries (or the lower entry for a Constant ramp)."""
    size = table.shape[0]
    f = np.clip(np.asarray(f, dtype=np.float32), 0.0, 1.0)
    if size == 1:
        return np.broadcast_to(table[0], f.shape + table.shape[1:]).astype(np.float32)
    position = f * np.float32(size - 1)
    if constant_steps:
        return np.take(table, position.astype(np.int32), axis=0)  # truncated, as Cycles does
    # Linear between entries at i / (size - 1): the lower entry plus a share of the step to the next.
    # Two takes of all channels at once; np.interp, a channel at a time, took four times as long.
    index = np.minimum(position.astype(np.int32), size - 2)
    t = (position - index)[..., None]
    return np.take(table, index, axis=0) + np.take(np.diff(table, axis=0), index, axis=0) * t


def curve_lookup(np, table, x, low, high):
    """Cycles' curve lookup: linear in the table over [low, high], extrapolated past its ends
    along the end segments."""
    size = table.shape[0]
    span = high - low if high > low else 1.0
    f = (np.asarray(x, dtype=np.float32) - low) / span
    inside = table_lookup(np, table[:, None], f, False)[..., 0]
    below = table[0] + (table[0] - table[1]) * (-f) * (size - 1)
    above = table[-1] + (table[-1] - table[-2]) * (f - 1.0) * (size - 1)
    return np.where(f < 0.0, below, np.where(f > 1.0, above, inside))


def rgb_to_hsv(np, c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    with np.errstate(all="ignore"):
        s = np.where(cmax != 0.0, delta / np.where(cmax != 0.0, cmax, 1.0), 0.0)
        safe = np.where(delta != 0.0, delta, 1.0)
        cr, cg, cb = (cmax - r) / safe, (cmax - g) / safe, (cmax - b) / safe
    h = np.where(r == cmax, cb - cg, np.where(g == cmax, 2.0 + cr - cb, 4.0 + cg - cr)) / 6.0
    h = np.where(h < 0.0, h + 1.0, h)
    h = np.where(s != 0.0, h, 0.0)
    return h, s, cmax


def hsv_to_rgb(np, h, s, v):
    """Cycles' hsv_to_rgb (its six sectors), written per channel without branches: channel n is
    v - v s clamp(min(k, 4 - k), 0, 1), k = (n + 6 h) mod 6, for n = 5, 3, 1."""
    h, s, v = np.broadcast_arrays(np.asarray(h, dtype=np.float32), np.asarray(s, dtype=np.float32),
                                  np.asarray(v, dtype=np.float32))
    h6 = np.mod(h, 1.0) * 6.0
    vs = v * s

    def channel(n):
        k = np.mod(n + h6, 6.0)
        return v - vs * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)

    return np.stack([channel(5.0), channel(3.0), channel(1.0)], axis=-1)


def rgb_to_hsl(np, c):
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    lightness = (cmax + cmin) * 0.5
    d = cmax - cmin
    safe = np.where(d != 0.0, d, 1.0)
    with np.errstate(all="ignore"):
        s = np.where(lightness > 0.5, d / np.where(2.0 - cmax - cmin != 0.0, 2.0 - cmax - cmin, 1.0),
                     d / np.where(cmax + cmin != 0.0, cmax + cmin, 1.0))
    h = np.where(cmax == r, (g - b) / safe + np.where(g < b, 6.0, 0.0),
                 np.where(cmax == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0)) / 6.0
    flat = d == 0.0
    return np.where(flat, 0.0, h), np.where(flat, 0.0, s), lightness


def hsl_to_rgb(np, h, s, lightness):
    h, s, lightness = np.broadcast_arrays(np.asarray(h, dtype=np.float32), np.asarray(s, dtype=np.float32),
                                          np.asarray(lightness, dtype=np.float32))
    nr = np.clip(np.abs(h * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    ng = np.clip(2.0 - np.abs(h * 6.0 - 2.0), 0.0, 1.0)
    nb = np.clip(2.0 - np.abs(h * 6.0 - 4.0), 0.0, 1.0)
    chroma = (1.0 - np.abs(2.0 * lightness - 1.0)) * s
    return np.stack([(n - 0.5) * chroma + lightness for n in (nr, ng, nb)], axis=-1)


def _dodge(np, a, b, t):
    tmp = 1.0 - t * b
    with np.errstate(all="ignore"):
        ratio = a / np.where(tmp > 0.0, tmp, 1.0)
    return np.where(a != 0.0, np.where(tmp <= 0.0, 1.0, np.minimum(ratio, 1.0)), a)


def _burn(np, a, b, t):
    tmp = (1.0 - t) + t * b
    with np.errstate(all="ignore"):
        value = 1.0 - (1.0 - a) / np.where(tmp > 0.0, tmp, 1.0)
    return np.where(tmp <= 0.0, 0.0, np.clip(value, 0.0, 1.0))


def _divide(np, a, b, t):
    with np.errstate(all="ignore"):
        quotient = a / np.where(b != 0.0, b, 1.0)
    return np.where(b != 0.0, (1.0 - t) * a + t * quotient, a)


def _soft_light(np, a, b, t):
    screen = 1.0 - (1.0 - b) * (1.0 - a)
    return (1.0 - t) * a + t * ((1.0 - a) * b * a + a * screen)


# Cycles' svm_mix_* per blend mode: a, b the colours, t the (clamped) factor.
BLEND_FUNCTIONS = {
    "MIX": lambda np, a, b, t: lerp(a, b, t),
    "ADD": lambda np, a, b, t: a + t * b,
    "MULTIPLY": lambda np, a, b, t: a * (1.0 - t + t * b),
    "SUBTRACT": lambda np, a, b, t: a - t * b,
    "SCREEN": lambda np, a, b, t: 1.0 - (1.0 - t + t * (1.0 - b)) * (1.0 - a),
    "DIVIDE": _divide,
    "DIFFERENCE": lambda np, a, b, t: lerp(a, np.abs(a - b), t),
    "EXCLUSION": lambda np, a, b, t: np.maximum(lerp(a, a + b - 2.0 * a * b, t), 0.0),
    "DARKEN": lambda np, a, b, t: lerp(a, np.minimum(a, b), t),
    "LIGHTEN": lambda np, a, b, t: lerp(a, np.maximum(a, b), t),
    "OVERLAY": lambda np, a, b, t: np.where(a < 0.5, a * (1.0 - t + 2.0 * t * b),
                                            1.0 - (1.0 - t + 2.0 * t * (1.0 - b)) * (1.0 - a)),
    "DODGE": _dodge,
    "BURN": _burn,
    "SOFT_LIGHT": _soft_light,
    "LINEAR_LIGHT": lambda np, a, b, t: a + t * (2.0 * b - 1.0),
}


def _safe_div(np, a, b):
    return np.where(b != 0.0, a / np.where(b != 0.0, b, 1.0), 0.0)


def _power(np, a, b):
    """safe_powf: 0 for a negative base with a fractional exponent."""
    return np.where((a < 0.0) & (np.floor(b) != b), 0.0, np.power(a, b))


def _log(np, a, b):
    """safe_logf: 0 where a or b is not positive, and for base 1."""
    ok = (a > 0.0) & (b > 0.0)
    return np.where(ok, _safe_div(np, np.log(np.where(ok, a, 1.0)), np.log(np.where(ok, b, 1.0))), 0.0)


def _wrap(np, value, high, low):
    span = high - low
    return np.where(span != 0.0, value - span * np.floor((value - low) / np.where(span != 0.0, span, 1.0)), low)


def _pingpong(np, a, b):
    safe = np.where(b != 0.0, b, 1.0)
    x = (a - safe) / (safe * 2.0)
    return np.where(b != 0.0, np.abs((x - np.floor(x)) * safe * 2.0 - safe), 0.0)


# Cycles' svm_math per operation (its safe_* variants: no NaN, 0 where undefined).
MATH_FUNCTIONS = {
    "ADD": lambda np, a, b: a + b,
    "SUBTRACT": lambda np, a, b: a - b,
    "MULTIPLY": lambda np, a, b: a * b,
    "DIVIDE": _safe_div,
    "MULTIPLY_ADD": lambda np, a, b, c: a * b + c,
    "POWER": _power,
    "LOGARITHM": _log,
    "SQRT": lambda np, a: np.where(a > 0.0, np.sqrt(np.maximum(a, 0.0)), 0.0),
    "INVERSE_SQRT": lambda np, a: np.where(a > 0.0, 1.0 / np.sqrt(np.where(a > 0.0, a, 1.0)), 0.0),
    "ABSOLUTE": lambda np, a: np.abs(a),
    "EXPONENT": lambda np, a: np.exp(a),
    "MINIMUM": lambda np, a, b: np.minimum(a, b),
    "MAXIMUM": lambda np, a, b: np.maximum(a, b),
    "LESS_THAN": lambda np, a, b: np.where(a < b, 1.0, 0.0),
    "GREATER_THAN": lambda np, a, b: np.where(a > b, 1.0, 0.0),
    "SIGN": lambda np, a: np.sign(a),
    "COMPARE": lambda np, a, b, c: np.where(np.abs(a - b) <= np.maximum(c, 1e-5), 1.0, 0.0),
    "ROUND": lambda np, a: np.floor(a + 0.5),
    "FLOOR": lambda np, a: np.floor(a),
    "CEIL": lambda np, a: np.ceil(a),
    "TRUNC": lambda np, a: np.trunc(a),
    "FRACT": lambda np, a: a - np.floor(a),
    "MODULO": lambda np, a, b: np.where(b != 0.0, np.fmod(a, np.where(b != 0.0, b, 1.0)), 0.0),
    "FLOORED_MODULO": lambda np, a, b: np.where(b != 0.0, a - np.floor(a / np.where(b != 0.0, b, 1.0)) * b, 0.0),
    "WRAP": _wrap,
    "SNAP": lambda np, a, b: np.where(b != 0.0, np.floor(a / np.where(b != 0.0, b, 1.0)) * b, 0.0),
    "PINGPONG": _pingpong,
    "SINE": lambda np, a: np.sin(a),
    "COSINE": lambda np, a: np.cos(a),
    "TANGENT": lambda np, a: np.tan(a),
    "ARCSINE": lambda np, a: np.arcsin(np.clip(a, -1.0, 1.0)),
    "ARCCOSINE": lambda np, a: np.arccos(np.clip(a, -1.0, 1.0)),
    "ARCTANGENT": lambda np, a: np.arctan(a),
    "ARCTAN2": lambda np, a, b: np.arctan2(a, b),
    "SINH": lambda np, a: np.sinh(a),
    "COSH": lambda np, a: np.cosh(a),
    "TANH": lambda np, a: np.tanh(a),
    "RADIANS": lambda np, a: a * (math.pi / 180.0),
    "DEGREES": lambda np, a: a * (180.0 / math.pi),
}
