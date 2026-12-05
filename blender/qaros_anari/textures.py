# SPDX-License-Identifier: MIT
"""Image textures in plain values: the pixels of an image a material draws, read once on Blender's
UI thread and sent to the sync worker, which makes an ANARI `image2D` sampler of them (sync.py).

Pixels go as 8-bit sRGB RGBA (ANARI UFIXED8_RGBA_SRGB), row 0 at the bottom: Blender's order, and
the one an ANARI 2D array is read in, with UV (0, 0) at its first texel. Four bytes a texel instead
of sixteen as floats, and every backend filters it in linear light.

The exception is an emission image with values above 1 (an EXR or HDR glow map, encoding `hdr`):
8-bit texels would cut its bright parts to 1, so it goes as linear 32-bit floats (ANARI
FLOAT32_VEC4, sixteen bytes a texel) at most MAX_HDR_TEXTURE_SIZE a side. FLOAT16_VEC4 would
halve that, but VisGL draws a half-float image black (VisRTX reads it)."""
from dataclasses import dataclass, field
import math

import numpy as np

from .world import srgb_to_linear

# Larger images are averaged down to this many texels on their longer side: a photogrammetry tile
# streams a few thousand of them, and a viewer at arm's length does not see more.
MAX_TEXTURE_SIZE = 4096
# Float texels cost four times as much: a 2048 x 2048 emission image holds 64 MB on the host and in
# the backend, as much as a 4096 x 4096 8-bit one.
MAX_HDR_TEXTURE_SIZE = 2048
# A float texel's ceiling (the largest half float): infinities in an EXR become this.
HDR_LIMIT = 65504.0


@dataclass(frozen=True)
class TexturePixels:
    """One image's texels: `data` is width x height x 4 bytes of RGBA, row 0 at the bottom, sRGB
    or linear by `encoding`. `mean` is the image's mean texel, linear RGBA: what a backend without
    samplers draws (through the input's TextureReference.apply)."""
    width: int
    height: int
    data: bytes = field(repr=False)
    mean: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    encoding: str = "srgb"
    clipped: bool = False  # a float image held colour values above 1: they are sent as 1
    float_texels: bool = False  # `data` is linear float32 RGBA, values above 1 kept (encoding hdr)

    @property
    def anari_type(self):
        from . import anari

        if self.float_texels:
            return anari.FLOAT32_VEC4
        return anari.UFIXED8_RGBA_SRGB if self.encoding == "srgb" else anari.UFIXED8_VEC4

    @property
    def item_bytes(self):
        return 16 if self.float_texels else 4


def linear_to_srgb(values):
    values = np.clip(values, 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * np.power(values, 1.0 / 2.4) - 0.055)


def box_downsample(pixels, max_size):
    """`pixels` averaged over whole blocks of factor x factor, so neither side exceeds `max_size`."""
    rows, columns = pixels.shape[:2]
    factor = math.ceil(max(rows, columns) / max_size)
    if factor <= 1:
        return pixels
    rows, columns = rows // factor * factor, columns // factor * factor
    blocks = pixels[:rows, :columns].reshape(rows // factor, factor, columns // factor, factor, -1)
    return blocks.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)


def rgba(values, channels):
    """(rows, columns, channels) float pixels as (rows, columns, 4): grey and grey-alpha spread over
    RGB, a missing alpha opaque."""
    if channels >= 4:
        return values[:, :, :4]
    if channels == 3:
        return np.concatenate([values, np.ones(values.shape[:2] + (1,), dtype=np.float32)], axis=2)
    grey = np.repeat(values[:, :, :1], 3, axis=2)
    alpha = values[:, :, 1:2] if channels == 2 else np.ones(values.shape[:2] + (1,), dtype=np.float32)
    return np.concatenate([grey, alpha], axis=2)


def image_kind(image):
    """(streamed, note) for an image by its source; `note` says what the stream leaves out, or None.

    | Source | Pixels Blender gives | Stream |
    |---|---|---|
    | File, packed or not, 8/16-bit, EXR; Generated | the image | all of it (16-bit and EXR as linear floats) |
    | UDIM tiles | the first tile only | that tile; the others are left out |
    | Movie | its first frame | that frame, still |
    | Image sequence | none until a frame is shown | nothing: the input's constant |"""
    source = getattr(image, "source", "FILE")
    name = image.name
    if source == "TILED":
        tiles = [tile.number for tile in image.tiles]
        first = tiles[0] if tiles else 1001
        return True, f"UDIM image '{name}' streams its tile {first} only; the other tiles are left out"
    if source == "MOVIE":
        return True, f"movie '{name}' streams its first frame as a still image"
    if source == "SEQUENCE":
        return False, f"image sequence '{name}' is not streamed (Blender holds no pixels for it here)"
    return True, None


def bordered(pixels, border):
    """`pixels` with one transparent black texel around them when `border` (a Clip texture)."""
    return np.pad(pixels, ((1, 1), (1, 1), (0, 0))) if border else pixels


def float_pixels(pixels, max_size, border=False):
    """Linear float RGBA `pixels` as float32 TexturePixels: colour kept above 1, alpha in [0, 1]."""
    pixels = np.concatenate([np.clip(pixels[:, :, :3], 0.0, HDR_LIMIT), np.clip(pixels[:, :, 3:], 0.0, 1.0)], axis=2)
    pixels = box_downsample(pixels, max_size)
    step = max(1, max(pixels.shape[:2]) // 256)
    mean = tuple(float(c) for c in pixels[::step, ::step].astype(np.float64).mean(axis=(0, 1)))
    pixels = bordered(pixels, border)
    data = np.ascontiguousarray(pixels, dtype=np.float32)
    return TexturePixels(pixels.shape[1], pixels.shape[0], data.tobytes(), mean, "linear", float_texels=True)


def texture_pixels(image, max_size=MAX_TEXTURE_SIZE, encoding="srgb", border=False):
    """The image's texels as TexturePixels, or None when it has none (a missing file).
    `encoding` `srgb` sends display values for colour inputs (ANARI UFIXED8_RGBA_SRGB); `linear`
    sends the values Blender shades with, for data inputs (UFIXED8_VEC4: roughness, normals); `hdr`
    (emission from a float image) sends linear floats when the image holds values above 1, else as
    `srgb`. `border` (Clip) surrounds the texels with one transparent black texel; `mean` is the
    image's own."""
    columns, rows = image.size
    channels = image.channels
    if not columns or not rows or not channels:
        return None
    values = np.empty(columns * rows * channels, dtype=np.float32)
    image.pixels.foreach_get(values)
    pixels = rgba(np.nan_to_num(values.reshape(rows, columns, channels), nan=0.0, posinf=HDR_LIMIT, neginf=0.0), channels)
    # An 8-bit image cannot exceed 1; a float one (EXR, HDR) can, and 8-bit texels cannot carry it.
    # Above half an 8-bit step only: Blender's sRGB-to-linear on a 16-bit PNG turns 1 into 1.0000001.
    clipped = bool(image.is_float) and bool((pixels[:, :, :3] > 1.0 + 0.5 / 255.0).any())
    if encoding == "hdr":
        if clipped:
            return float_pixels(pixels, min(max_size, MAX_HDR_TEXTURE_SIZE), border)
        encoding = "srgb"  # nothing above 1: 8-bit texels carry it, at a quarter of the memory
    # 8-bit sRGB images hold display values; float images (.exr) and non-colour data hold the
    # linear values Blender shades with.
    display = not image.is_float and image.colorspace_settings.name == "sRGB"
    if encoding == "srgb" and not display:
        pixels = np.concatenate([linear_to_srgb(pixels[:, :, :3]), pixels[:, :, 3:]], axis=2)
    elif encoding == "linear" and display:
        pixels = np.concatenate([srgb_to_linear(np.clip(pixels[:, :, :3], 0.0, 1.0)), pixels[:, :, 3:]], axis=2)
    pixels = box_downsample(np.clip(pixels, 0.0, 1.0), max_size)
    step = max(1, max(pixels.shape[:2]) // 256)
    sample = pixels[::step, ::step].astype(np.float64)
    rgb = srgb_to_linear(sample[:, :, :3]) if encoding == "srgb" else sample[:, :, :3]
    mean = tuple(float(c) for c in rgb.mean(axis=(0, 1))) + (float(sample[:, :, 3].mean()),)
    pixels = bordered(pixels, border)
    data = np.ascontiguousarray(np.round(pixels * 255.0).astype(np.uint8))
    return TexturePixels(pixels.shape[1], pixels.shape[0], data.tobytes(), mean, encoding, clipped)


def linear_texels(image, max_size=MAX_TEXTURE_SIZE):
    """The values Blender shades with for `image`: linear float RGBA, row 0 at the bottom, averaged
    down to at most `max_size` a side; None without pixels. 8-bit sRGB images are decoded as Cycles
    decodes them; other colour spaces are taken as linear (as texture_pixels does)."""
    columns, rows = image.size
    channels = image.channels
    if not columns or not rows or not channels:
        return None
    values = np.empty(columns * rows * channels, dtype=np.float32)
    image.pixels.foreach_get(values)
    pixels = rgba(np.nan_to_num(values.reshape(rows, columns, channels), nan=0.0, posinf=HDR_LIMIT, neginf=0.0), channels)
    if not image.is_float and image.colorspace_settings.name == "sRGB":
        pixels = np.concatenate([srgb_to_linear(np.clip(pixels[:, :, :3], 0.0, 1.0)), pixels[:, :, 3:]], axis=2)
    return box_downsample(np.ascontiguousarray(pixels, dtype=np.float32), max_size)


def resampled(pixels, shape, extension, nearest=False):
    """`pixels` (rows, columns, 4) read at the texel centres of an image of `shape` over the same
    UV square: bilinear (or nearest), wrapping as the sampler's `extension` would."""
    if pixels.shape[:2] == tuple(shape):
        return pixels
    rows, columns = pixels.shape[:2]
    v = (np.arange(shape[0], dtype=np.float64) + 0.5) / shape[0] * rows - 0.5
    u = (np.arange(shape[1], dtype=np.float64) + 0.5) / shape[1] * columns - 0.5
    if nearest:
        rows_at = wrapped(np.floor(v + 0.5).astype(np.int64), rows, extension)
        columns_at = wrapped(np.floor(u + 0.5).astype(np.int64), columns, extension)
        return pixels[rows_at][:, columns_at]
    v0, u0 = np.floor(v).astype(np.int64), np.floor(u).astype(np.int64)
    fv, fu = (v - v0)[:, None, None], (u - u0)[None, :, None]
    r0, r1 = wrapped(v0, rows, extension), wrapped(v0 + 1, rows, extension)
    c0, c1 = wrapped(u0, columns, extension), wrapped(u0 + 1, columns, extension)
    top = pixels[r0][:, c0] * (1 - fu) + pixels[r0][:, c1] * fu
    bottom = pixels[r1][:, c0] * (1 - fu) + pixels[r1][:, c1] * fu
    return (top * (1 - fv) + bottom * fv).astype(np.float32)


def wrapped(index, size, extension):
    if extension == "repeat":
        return np.mod(index, size)
    if extension == "mirrorRepeat":
        period = np.mod(index, 2 * size)
        return np.where(period < size, period, 2 * size - 1 - period)
    return np.clip(index, 0, size - 1)  # clampToEdge, and Clip inside its border


def from_linear(pixels, encoding, max_size=MAX_TEXTURE_SIZE, border=False):
    """Linear float RGBA `pixels` (a derived or baked texture) as TexturePixels in `encoding`:
    `srgb` and `linear` as 8-bit (values above 1 clipped, `clipped` set), `hdr` as float texels
    when any colour exceeds 1, else as `srgb`."""
    pixels = np.nan_to_num(pixels, nan=0.0, posinf=HDR_LIMIT, neginf=0.0)
    clipped = bool((pixels[:, :, :3] > 1.0 + 0.5 / 255.0).any())
    if encoding == "hdr":
        if clipped:
            return float_pixels(pixels, min(max_size, MAX_HDR_TEXTURE_SIZE), border)
        encoding = "srgb"
    pixels = box_downsample(np.clip(pixels, 0.0, 1.0), max_size)
    step = max(1, max(pixels.shape[:2]) // 256)
    sample = pixels[::step, ::step].astype(np.float64)
    mean = tuple(float(c) for c in sample.mean(axis=(0, 1)))
    if encoding == "srgb":
        pixels = np.concatenate([linear_to_srgb(pixels[:, :, :3]), pixels[:, :, 3:]], axis=2)
    pixels = bordered(pixels, border)
    data = np.ascontiguousarray(np.round(pixels * 255.0).astype(np.uint8))
    return TexturePixels(pixels.shape[1], pixels.shape[0], data.tobytes(), mean, encoding, clipped)


def as_rgba(result):
    """A program's result as RGBA: a colour opaque, a value in every channel (a value sampler
    reads x, the alpha row reads w)."""
    if result.ndim == 3:
        return np.concatenate([result, np.ones(result.shape[:2] + (1,), dtype=np.float32)], axis=2)
    return np.repeat(result[:, :, None], 4, axis=2)


# A derived texture's average is taken from its program evaluated at most this many texels a side.
PREVIEW_SIZE = 64


def evaluated(program, texels, shape, extension):
    """`program` (texel_graph) over `texels` (source -> (linear RGBA, interpolation)), each image
    resampled onto `shape`, as linear RGBA."""
    from . import texel_graph

    grid = {source: resampled(read, shape, extension, interpolation == "nearest")
            for source, (read, interpolation) in texels.items()}
    return as_rgba(texel_graph.evaluate(program, grid))


class DerivedPixels:
    """A derived texture's texels, evaluated on the sync worker (`resolve`, before the mirror makes
    an array of them): a large image through a few nodes takes seconds of numpy, which must not
    stop Blender. The UI thread only reads the images (as it reads any image) and evaluates a
    PREVIEW_SIZE preview for `mean`, the input's constant on a backend without samplers."""

    def __init__(self, program, texels, encoding, max_size, border, extension):
        self.program = program
        self.texels = texels  # source -> (linear RGBA, interpolation); dropped once resolved
        self.encoding = encoding
        self.max_size = max_size
        self.border = border
        self.extension = extension
        self.shape = max((read.shape[:2] for read, _i in texels.values()), key=lambda s: s[0] * s[1])
        preview = (min(self.shape[0], PREVIEW_SIZE), min(self.shape[1], PREVIEW_SIZE))
        sample = evaluated(program, texels, preview, extension).astype(np.float64)
        self.clipped = bool((sample[:, :, :3] > 1.0 + 0.5 / 255.0).any())
        self.mean = tuple(float(c) for c in np.clip(sample, 0.0, None if encoding == "hdr" else 1.0).mean(axis=(0, 1)))
        self.float_texels = False  # decided when resolved (an HDR emission above 1)
        self.resolved = None

    def resolve(self):
        """The TexturePixels, evaluated once (any thread)."""
        if self.resolved is None:
            result = evaluated(self.program, self.texels, self.shape, self.extension)
            self.resolved = from_linear(result, self.encoding, self.max_size, self.border)
            self.texels = None
        return self.resolved


def derived_pixels(texture, images, max_size=MAX_TEXTURE_SIZE):
    """A derived TextureReference's DerivedPixels: its images read now (UI thread), its program
    evaluated over them later. `images` maps image name -> bpy image. (None, image name) when an
    image has no pixels."""
    _kind, program, interpolations = texture.source
    texels = {}
    for source, interpolation in interpolations:
        image = images.get(source[1])
        read = None if image is None else linear_texels(image, max_size)
        if read is None:
            return None, source[1]
        texels[source] = (read, interpolation)
    extension = "clampToEdge" if texture.clip else texture.extension
    return DerivedPixels(program, texels, texture.encoding, max_size, texture.clip, extension), None
