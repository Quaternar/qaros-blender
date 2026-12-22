# SPDX-License-Identifier: MIT
"""Plain material values copied on Blender's UI thread, with no Blender references in snapshots."""
from dataclasses import dataclass, replace
import math

from . import anari, blender_support
from .texture_graph import (  # noqa: F401
    MAX_CHANNELS, SOCKETS, Affine, TextureReference, column_major, coordinate_channels, diagonal, rows,
)


@dataclass(frozen=True, slots=True)
class MaterialDescription:
    base_color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    opacity: float = 1.0
    metallic: float = 0.0
    roughness: float = 0.5
    emission_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    emission_strength: float = 1.0
    is_principled: bool = False
    warnings: tuple[str, ...] = ()
    # Material > Viewport Display > Color: what Blender's Solid shading draws (shading.py).
    viewport_color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    # Images feeding inputs: ((input key, TextureReference), ...), keys from texture_graph.INPUTS.
    # Each textured input's constant then holds what the image gives on average, once its pixels
    # are read (SceneCapture): what a backend without image samplers draws.
    textures: tuple = ()
    # How non-metals reflect: Principled IOR, Specular IOR Level and Specular Tint (reflection_ior).
    ior: float = 1.5
    specular_level: float = 0.5
    specular_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    # Principled Coat Weight and Coat Roughness (ANARI clearcoat), Sheen Weight, Sheen Tint and Sheen
    # Roughness (ANARI sheenColor = weight x tint, sheenRoughness). A textured Sheen Tint carries the
    # weight in its sampler, and sheen_weight is then 1.
    coat_weight: float = 0.0
    coat_roughness: float = 0.03
    sheen_weight: float = 0.0
    sheen_tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    sheen_roughness: float = 0.5
    # Principled Transmission Weight (ANARI transmission, tinted by the base colour), Thin Film
    # Thickness in nanometres and Thin Film IOR (ANARI iridescence 1, iridescenceThickness and
    # iridescenceIor; thickness 0 is no film).
    transmission_weight: float = 0.0
    thin_film_thickness: float = 0.0
    thin_film_ior: float = 1.33

    @property
    def sheen_color(self):
        return tuple(component * self.sheen_weight for component in self.sheen_tint)

    @property
    def emissive(self):
        return tuple(component * self.emission_strength for component in self.emission_color)

    def texture(self, key):
        return next((texture for name, texture in self.textures if name == key), None)

    @property
    def base_color_texture(self):
        return self.texture("base_color")


FALLBACK_MATERIAL = MaterialDescription()


def material_key(material):
    return material.name if material is not None else ""


# Key of a material made from a colour attribute (sync.py): this prefix and the colour.
# No Blender material name starts with a control character, so it never meets a real one.
COLOR_KEY_PREFIX = "\x1fcolour "


def material_label(key):
    """How a material key is named to the user."""
    if key.startswith(COLOR_KEY_PREFIX):
        return f"colour attribute #{key[len(COLOR_KEY_PREFIX):]}"
    return key


def constant_input(node, name, fallback, warnings, fallback_label):
    socket = node.inputs.get(name)
    if socket is None:
        return fallback
    if socket.is_linked:
        warnings.append(f"{name} is linked; using {fallback_label}.")
        return fallback
    return socket.default_value


def scalar_input(node, name, fallback, warnings, fallback_label, maximum=None):
    value = float(constant_input(node, name, fallback, warnings, fallback_label))
    if not math.isfinite(value):
        warnings.append(f"{name} is not finite; using {fallback_label}.")
        return fallback
    return max(0.0, value) if maximum is None else max(0.0, min(maximum, value))


def reflection_ior(ior, level):
    """The IOR that reflects as Blender's Principled shader does at normal incidence: F0 of `ior`,
    scaled by 2 x Specular IOR Level (`level`; 0.5 leaves it, 0 removes the reflection), turned back
    into an IOR as Cycles does. The level goes into the IOR, not into `specular`: ANARI's `specular`
    also scales the reflection at grazing angles, which Blender's level leaves."""
    f0 = ((ior - 1.0) / (ior + 1.0)) ** 2 * 2.0 * level
    root = math.sqrt(min(max(f0, 0.0), 0.99))
    return (1.0 + root) / (1.0 - root)


def specular_tint(node, warnings):
    """Specular Tint, a colour from Blender 4.0 on (a value before, which has no ANARI counterpart)."""
    socket = node.inputs.get("Specular Tint")
    if socket is None or socket.type != "RGBA":
        return (1.0, 1.0, 1.0)
    return tuple(max(0.0, float(v)) for v in constant_input(node, "Specular Tint", (1.0, 1.0, 1.0, 1.0), warnings,
                                                             "white"))[:3]


def colour_input(node, name, fallback, warnings, fallback_label):
    """An RGBA input's colour, negative channels clamped to 0."""
    return tuple(max(0.0, float(v)) for v in constant_input(node, name, fallback + (1.0,), warnings,
                                                             fallback_label))[:3]


def coat_note(node):
    """The warning for a coat ANARI cannot draw as set (its clearcoat is clear, at IOR 1.5), or None."""
    ior, tint = node.inputs.get("Coat IOR"), node.inputs.get("Coat Tint")
    tinted = tint is not None and (tint.is_linked or tuple(tint.default_value)[:3] != (1.0, 1.0, 1.0))
    other_ior = ior is not None and (ior.is_linked or abs(ior.default_value - 1.5) > 1e-6)
    if tinted or other_ior:
        return "Coat Tint and Coat IOR have no ANARI counterpart; the coat is drawn clear at IOR 1.5."
    return None


def principled_shader(tree):
    """A directly connected Principled shader, allowing reroutes but no graph evaluation."""
    outputs = [
        node for node in tree.nodes
        if node.type == "OUTPUT_MATERIAL" and node.is_active_output and node.target == "ALL"
    ]
    if len(outputs) != 1:
        return None, "No unique active Material Output for All; using viewport colour."
    socket = outputs[0].inputs.get("Surface")
    visited = set()
    while socket is not None:
        links = [link for link in socket.links if not link.is_muted]
        if len(links) != 1:
            return None, "Surface shader path is unconnected or ambiguous; using viewport colour."
        node = links[0].from_node
        identity = node.as_pointer()
        if identity in visited:
            return None, "Surface shader path contains a cycle; using viewport colour."
        visited.add(identity)
        if node.mute:
            return None, "Surface shader path contains a muted node; using viewport colour."
        if node.type == "BSDF_PRINCIPLED":
            return node, None
        if node.type != "REROUTE":
            return None, f"Unsupported surface shader {node.bl_label}; using viewport colour."
        socket = node.inputs[0] if node.inputs else None
    return None, "Surface shader path has no input; using viewport colour."


def scaled(texture, factor):
    """`texture` with its RGB output multiplied by `factor` (Emission Strength)."""
    if factor == 1.0:
        return texture
    inner = Affine(rows(texture.out_transform) if texture.out_transform else Affine().matrix,
                   texture.out_offset or (0.0, 0.0, 0.0, 0.0))
    outer = Affine(diagonal((factor, factor, factor, 1.0))).after(inner)
    return replace(texture, out_transform=column_major(outer.matrix),
                   out_offset=outer.offset if any(outer.offset) else None)


def displacement(material, shader, bake):
    """(TextureReference for Normal or None, warning or None) for the Material Output's
    Displacement: a derived bump, else (`bake`: the material opts in) a Normal bake of the whole
    material."""
    from .texture_graph import Unsupported, baked_fallback, displacement_reference

    try:
        return displacement_reference(material, shader)
    except Unsupported as reason:
        reference, why = baked_fallback("normal", shader.inputs["Normal"], "linear", reason, bake)
    if reference is not None:
        return reference, None
    return None, f"Displacement is linked; {why}; the surface is drawn without it."


def material_description(material):
    """Copy the connected shader's constants, without retaining Blender data or evaluating links."""
    if material is None:
        return FALLBACK_MATERIAL
    viewport = tuple(material.diffuse_color)
    if not blender_support.uses_nodes(material):
        return MaterialDescription(
            base_color=viewport[:3], opacity=max(0.0, min(1.0, viewport[3])), viewport_color=viewport[:3]
        )
    if material.node_tree is None:
        node, reason = None, "Node material has no node tree; using viewport colour."
    else:
        node, reason = principled_shader(material.node_tree)
    if node is None:
        return MaterialDescription(
            base_color=viewport[:3], opacity=max(0.0, min(1.0, viewport[3])), warnings=(reason,),
            viewport_color=viewport[:3],
        )
    warnings = []
    from .texture_graph import principled_textures  # needs mathutils: Blender only

    # Material > QAROS > Bake Unsupported Inputs: inputs nothing else can follow are baked (baking.py).
    bake = material.name if getattr(material, "qaros_bake_inputs", False) else None
    textures, reported = principled_textures(node, warnings, bake)
    textures = dict(textures)
    # Material Output > Displacement, drawn as a bump (a Normal bake already holds it).
    normal = textures.get("normal")
    if normal is None or normal.source[0] != "baked":
        displaced, note = displacement(material, node, bake)
        if displaced is not None:
            textures["normal"] = displaced
        if note is not None:
            warnings.append(note)

    def sink(key):
        """Where a linked input's "is linked" warning goes: nowhere when it was reported already."""
        return [] if key in reported else warnings

    # A textured input's constant is a placeholder until the image's pixels are read (SceneCapture).
    base_color = tuple(constant_input(node, "Base Color", viewport, sink("base_color"), "viewport colour"))[:3]
    if "base_color" in textures:
        base_color = viewport[:3]
    opacity = scalar_input(node, "Alpha", 1.0, sink("opacity"), "full opacity", 1.0)
    metallic = scalar_input(node, "Metallic", 0.0, sink("metallic"), "non-metallic", 1.0)
    roughness = scalar_input(node, "Roughness", 0.5, sink("roughness"), "roughness 0.5", 1.0)
    ior = max(1.0, scalar_input(node, "IOR", 1.5, warnings, "IOR 1.5"))
    specular_level = scalar_input(node, "Specular IOR Level", 0.5, warnings, "level 0.5")
    tint = specular_tint(node, warnings)
    emission_color = tuple(constant_input(
        node, "Emission Color", (0.0, 0.0, 0.0), sink("emission"), "no emission"
    ))[:3]
    emission_strength = scalar_input(node, "Emission Strength", 1.0, warnings, "no emission")
    strength_socket = node.inputs.get("Emission Strength")
    if strength_socket is not None and strength_socket.is_linked:
        emission_color, emission_strength = (0.0, 0.0, 0.0), 0.0
        textures.pop("emission", None)
    elif "emission" in textures:
        # The strength goes into the image's sampler; the constant stays a placeholder.
        textures["emission"] = scaled(textures["emission"], emission_strength)
        emission_color, emission_strength = (0.0, 0.0, 0.0), 1.0
    else:
        socket = node.inputs.get("Emission Color")
        if socket is not None and socket.is_linked:
            emission_color, emission_strength = (0.0, 0.0, 0.0), 0.0
    coat_weight = scalar_input(node, "Coat Weight", 0.0, sink("coat_weight"), "no coat", 1.0)
    coat_roughness = scalar_input(node, "Coat Roughness", 0.03, sink("coat_roughness"), "roughness 0.03", 1.0)
    if coat_weight == 0.0 and "coat_weight" not in textures:
        textures.pop("coat_roughness", None)  # no coat: its roughness image would draw nothing
    elif note := coat_note(node):
        warnings.append(note)
    sheen_weight = scalar_input(node, "Sheen Weight", 0.0, warnings, "no sheen")
    sheen_tint = colour_input(node, "Sheen Tint", (1.0, 1.0, 1.0), sink("sheen_tint"), "white")
    sheen_roughness = scalar_input(node, "Sheen Roughness", 0.5, sink("sheen_roughness"), "roughness 0.5", 1.0)
    if sheen_weight == 0.0:
        textures.pop("sheen_tint", None)  # no sheen: its images would draw nothing
        textures.pop("sheen_roughness", None)
    elif "sheen_tint" in textures:
        # The weight goes into the tint image's sampler, as Emission Strength does.
        textures["sheen_tint"] = scaled(textures["sheen_tint"], sheen_weight)
        sheen_weight = 1.0
    transmission_weight = scalar_input(
        node, "Transmission Weight", 0.0, sink("transmission_weight"), "no transmission", 1.0
    )
    thin_film_thickness = scalar_input(node, "Thin Film Thickness", 0.0, warnings, "no thin film")
    thin_film_ior = max(1.0, scalar_input(node, "Thin Film IOR", 1.33, warnings, "IOR 1.33"))
    # A vertex carries two coordinate channels (texture_graph.coordinate_channels). "" is the mesh's
    # active render UV map, unknown here: it counts as a channel of its own beside a named map.
    channels = coordinate_channels(tuple(textures.items()))
    if len(channels) > MAX_CHANNELS:
        warnings.append(f"Images read {len(channels)} different texture coordinates; "
                        f"those past the first {MAX_CHANNELS} are drawn through the first.")
    return MaterialDescription(
        base_color, opacity, metallic, roughness, emission_color, emission_strength,
        is_principled=True, warnings=tuple(warnings), viewport_color=viewport[:3],
        textures=tuple(textures.items()), ior=ior, specular_level=specular_level, specular_tint=tint,
        coat_weight=coat_weight, coat_roughness=coat_roughness, sheen_weight=sheen_weight,
        sheen_tint=sheen_tint, sheen_roughness=sheen_roughness, transmission_weight=transmission_weight,
        thin_film_thickness=thin_film_thickness, thin_film_ior=thin_film_ior,
    )


def material_descriptions(materials):
    descriptions = {material_key(material): material_description(material) for material in materials}
    descriptions[""] = FALLBACK_MATERIAL
    return descriptions


def material_export(description, preferred):
    """Choose a cached model and its typed parameters without making any ANARI calls."""
    support = preferred.matte if not description.is_principled and preferred.matte is not None else preferred
    warnings = []

    def sampled(key, name):
        """The input's image when this model can sample it into `name`, else None (with the reason)."""
        texture = description.texture(key)
        if texture is None:
            return None
        if key == "normal" and getattr(support, "normal_map_reason", None):
            warnings.append(f"{support.normal_map_reason}; {SOCKETS[key]} drawn flat.")
            return None
        if support.image_samplers and support.supports(name, anari.SAMPLER):
            return texture
        if not support.image_samplers:
            reason = "Backend cannot draw image textures"
        else:
            reason = f"Backend cannot draw an image on {name}"
        what = "drawn flat" if key == "normal" else "using the image's average"
        warnings.append(f"{reason}; {SOCKETS[key]} {what}.")
        return None

    # A TextureReference value stands for its sampler: SceneMirror swaps the sampler in.
    texture = sampled("base_color", support.color_parameter)
    if texture is not None:
        parameters = [(support.color_parameter, anari.SAMPLER, texture)]
    else:
        parameters = [(support.color_parameter, anari.FLOAT32_VEC3, description.base_color)]
    opacity_texture = sampled("opacity", "opacity") if support.supports_blend else None
    if description.texture("opacity") is not None and not support.supports_blend:
        warnings.append("Backend cannot represent alpha blending; Alpha's image is drawn opaque.")
    opacity = description.opacity
    if opacity < 1.0 and not support.supports_blend:
        opacity = 1.0
        warnings.append("Backend cannot represent alpha blending; using an opaque approximation.")
    if opacity_texture is not None:
        parameters.append(("opacity", anari.SAMPLER, opacity_texture))
    elif support.supports("opacity", anari.FLOAT32):
        parameters.append(("opacity", anari.FLOAT32, opacity))
    if support.supports("alphaMode", anari.STRING):
        if opacity_texture is None and opacity == 1.0 and "opaque" in support.alpha_modes:
            parameters.append(("alphaMode", anari.STRING, "opaque"))
        elif support.supports_blend:
            parameters.append(("alphaMode", anari.STRING, "blend"))
    if support.subtype == "physicallyBased":
        for key, name, data_type, value in (
            ("metallic", "metallic", anari.FLOAT32, description.metallic),
            ("roughness", "roughness", anari.FLOAT32, description.roughness),
            ("emission", "emissive", anari.FLOAT32_VEC3, description.emissive),
        ):
            texture = sampled(key, name)
            if texture is not None:
                parameters.append((name, anari.SAMPLER, texture))
            elif support.supports(name, data_type):
                parameters.append((name, data_type, value))
            else:
                warnings.append(f"Backend cannot set {name}; using its renderer default.")
        texture = sampled("normal", "normal")
        if texture is not None:
            parameters.append(("normal", anari.SAMPLER, texture))
        # Non-metals reflect by IOR and Specular IOR Level. ANARI's specular defaults to 0 (no
        # dielectric reflection at all), so it goes as 1 and Specular Tint as specularColor.
        for name, data_type, value in (
            ("ior", anari.FLOAT32, reflection_ior(description.ior, description.specular_level)),
            ("specular", anari.FLOAT32, 1.0),
            ("specularColor", anari.FLOAT32_VEC3, description.specular_tint),
        ):
            if support.supports(name, data_type):
                parameters.append((name, data_type, value))
        # Coat and sheen, always sent so that turning one off reaches the backend too.
        coated = description.coat_weight > 0.0 or description.texture("coat_weight") is not None
        sheened = any(description.sheen_color)
        reason = getattr(support, "pbr_lobes_reason", None)
        lobes = [lobe for lobe, used in (("Coat", coated), ("Sheen", sheened)) if used]
        if reason and lobes:
            warnings.append(f"{reason}; {' and '.join(lobes)} {'is' if len(lobes) == 1 else 'are'} not drawn.")
        for key, name, data_type, value in (
            ("coat_weight", "clearcoat", anari.FLOAT32, description.coat_weight),
            ("coat_roughness", "clearcoatRoughness", anari.FLOAT32, description.coat_roughness),
            ("sheen_tint", "sheenColor", anari.FLOAT32_VEC3, description.sheen_color),
            ("sheen_roughness", "sheenRoughness", anari.FLOAT32, description.sheen_roughness),
        ):
            texture = None if reason else sampled(key, name)
            if texture is not None:
                parameters.append((name, anari.SAMPLER, texture))
            elif support.supports(name, data_type):
                parameters.append((name, data_type, value))
        # Transmission and thin film, always sent so that turning one off reaches the backend too.
        transmissive = description.transmission_weight > 0.0 or description.texture("transmission_weight") is not None
        filmed = description.thin_film_thickness > 0.0
        transmission_reason = getattr(support, "pbr_transmission_reason", None)
        for used, what, why in (
            (transmissive, "Transmission", transmission_reason),
            (filmed, "Thin Film", getattr(support, "pbr_iridescence_reason", None)),
        ):
            if used and why:
                warnings.append(f"{why}; {what} is not drawn.")
        texture = None if transmission_reason else sampled("transmission_weight", "transmission")
        if texture is not None:
            parameters.append(("transmission", anari.SAMPLER, texture))
        elif support.supports("transmission", anari.FLOAT32):
            parameters.append(("transmission", anari.FLOAT32, description.transmission_weight))
        for name, value in (
            ("iridescence", 1.0 if filmed else 0.0),
            ("iridescenceThickness", description.thin_film_thickness),
            ("iridescenceIor", description.thin_film_ior),
        ):
            if support.supports(name, anari.FLOAT32):
                parameters.append((name, anari.FLOAT32, value))
    elif description.is_principled:
        for requested, name in (
            (description.metallic != 0.0 or description.texture("metallic"), "metallic"),
            (description.roughness != 0.5 or description.texture("roughness"), "roughness"),
            (any(description.emissive) or description.texture("emission"), "emission"),
            (description.texture("normal"), "the normal map"),
            (description.coat_weight > 0.0 or description.texture("coat_weight"), "the coat"),
            (any(description.sheen_color), "the sheen"),
            (description.transmission_weight > 0.0 or description.texture("transmission_weight"), "transmission"),
            (description.thin_film_thickness > 0.0, "the thin film"),
        ):
            if requested:
                warnings.append(f"Backend uses matte materials; {name} is approximated by diffuse colour.")
    return support, tuple(parameters), tuple(warnings)


class MaterialDiagnostics:
    """UI-thread status for used materials; log a reason once per material per stream session."""

    def __init__(self, on_warning=None):
        self.on_warning = on_warning
        self.active = {}
        self.reported = set()

    def update(self, descriptions, used_keys, preferred=None):
        self.active = {}
        for key in used_keys:
            if key not in descriptions:
                continue
            description = descriptions[key]
            warnings = description.warnings
            if preferred is not None and key:
                warnings += material_export(description, preferred)[2]
            if warnings:
                self.active[key] = warnings
        for key, warnings in self.active.items():
            for reason in warnings:
                identity = (key, reason)
                if identity not in self.reported:
                    self.reported.add(identity)
                    if self.on_warning is not None:
                        self.on_warning(f"Material '{material_label(key)}': {reason}")

    @property
    def summary(self):
        count = len(self.active)
        return f"{count} material{'s use approximations' if count != 1 else ' uses an approximation'}"
