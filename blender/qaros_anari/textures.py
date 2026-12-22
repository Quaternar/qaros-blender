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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import os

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
    """One image's texels: `data` is a buffer of width x height RGBA texels (4 bytes, or 16 for
    float texels), row 0 at the bottom, sRGB or linear by `encoding`: a byte view of the array they
    were encoded in (texel_buffer), not a copy of it. `mean` is the image's mean texel, linear RGBA:
    what a backend without samplers draws (through the input's TextureReference.apply)."""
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


@dataclass(frozen=True)
class SentPixels:
    """What a capture still reads of an image the worker has had (SceneCapture.texture_pixels): its
    mean and how it is encoded. The texels are not kept: the backend has its own copy, and an
    invalidated image is read again."""
    mean: tuple[float, float, float, float]
    encoding: str
    clipped: bool
    float_texels: bool

    @classmethod
    def of(cls, pixels):
        """The summary of `pixels` (TexturePixels, ImagePixels or DerivedPixels)."""
        return cls(pixels.mean, pixels.encoding, pixels.clipped, pixels.float_texels)


def texel_buffer(pixels):
    """`pixels` (an array) as TexturePixels.data: a writable flat byte view of a C-contiguous copy
    only when they are not one already. Writable, so the device array is filled from it without a
    temporary copy (anari.Device._fill)."""
    return memoryview(np.ascontiguousarray(pixels)).cast("B")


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
    data = texel_buffer(pixels.astype(np.float32, copy=False))
    return TexturePixels(pixels.shape[1], pixels.shape[0], data, mean, "linear", float_texels=True)


def texture_pixels(image, max_size=MAX_TEXTURE_SIZE, encoding="srgb", border=False):
    """The image's texels as TexturePixels, or None when it has none (a missing file): image_pixels
    and its decoding at once, on the calling thread."""
    pixels = image_pixels(image, max_size, encoding, border)
    return None if pixels is None else pixels.resolve()


def image_pixels(image, max_size=MAX_TEXTURE_SIZE, encoding="srgb", border=False):
    """The image's ImagePixels, or None when it has none (a missing file): its pixels copied out now,
    the UI thread's part of reading it, decoded on the sync worker (ImagePixels.resolve).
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
    values = values.reshape(rows, columns, channels)
    if image.is_float:
        return ImagePixels(values, True, False, encoding, max_size, border)
    # 8-bit sRGB images hold display values; float images (.exr) and non-colour data hold the
    # linear values Blender shades with.
    display = image.colorspace_settings.name == "sRGB"
    return ImagePixels(as_bytes(values), False, display, encoding, max_size, border)


def as_bytes(values):
    """The pixels of an 8-bit image, which Blender hands out as floats (byte / 255), as those bytes
    again: lossless, and a quarter of the memory while they wait for the worker. Overwrites
    `values`; runs in row bands on threads (numpy releases the GIL)."""
    out = np.empty(values.shape, dtype=np.uint8)

    def pack_band(start, stop):
        band = values[start:stop]
        np.multiply(band, 255.0, out=band)
        np.add(band, 0.5, out=band)
        out[start:stop] = band  # truncates: round half up of whole bytes

    in_bands(values.shape[0], pack_band, evaluation_threads())
    return out


def rgba_bytes(values):
    """(rows, columns, channels) bytes as (rows, columns, 4), as `rgba` spreads floats."""
    channels = values.shape[2]
    if channels >= 4:
        return values[:, :, :4]
    opaque = np.full(values.shape[:2] + (1,), 255, dtype=np.uint8)
    if channels == 3:
        return np.concatenate([values, opaque], axis=2)
    alpha = values[:, :, 1:2] if channels == 2 else opaque
    return np.concatenate([np.repeat(values[:, :, :1], 3, axis=2), alpha], axis=2)


def box_downsample_bytes(pixels, max_size):
    """box_downsample for bytes, rounded to whole bytes: integer sums, no float copy of the image.
    The sums add one strided view per texel of a block, in row bands on threads: summing over
    the block axes of a reshaped view is twenty times slower."""
    rows, columns = pixels.shape[:2]
    factor = math.ceil(max(rows, columns) / max_size)
    if factor <= 1:
        return pixels
    rows, columns = rows // factor, columns // factor
    count = factor * factor
    total = np.uint16 if count * 255 <= np.iinfo(np.uint16).max else np.uint32
    out = np.empty((rows, columns, pixels.shape[2]), dtype=np.uint8)

    def downsample_band(start, stop):
        source = pixels[start * factor:stop * factor, :columns * factor]
        sums = np.zeros((stop - start, columns, pixels.shape[2]), dtype=total)
        for row in range(factor):
            for column in range(factor):
                sums += source[row::factor, column::factor]
        out[start:stop] = (sums.astype(np.uint32) * 2 + count) // (2 * count)

    in_bands(rows, downsample_band, evaluation_threads())
    return out


def colour_channels(values):
    """The channels of (rows, columns, channels) pixels that `rgba` spreads over RGB."""
    return values[:, :, :3] if values.shape[2] >= 3 else values[:, :, :1]


# An image's mean (its input's constant on a backend without samplers) is taken from about this many
# texels a side.
MEAN_SAMPLE_SIZE = 256
def sample_indices(size):
    """At most MEAN_SAMPLE_SIZE indices spread evenly over `size`, each the centre of its share."""
    count = min(size, MEAN_SAMPLE_SIZE)
    return ((np.arange(count) + 0.5) * size / count).astype(np.int64)


# A float colour above this is clipped by 8-bit texels: above half an 8-bit step only, as Blender's
# sRGB-to-linear on a 16-bit PNG turns 1 into 1.0000001.
CLIP_LIMIT = 1.0 + 0.5 / 255.0


class ImagePixels:
    """An image texture's texels on their way from Blender's UI thread to the sync worker: copied out
    of the image on the UI thread (`image_pixels`), decoded and encoded on the worker (`resolve`,
    before the mirror makes an array of them), which takes most of a second for a 4096 x 4096 image.
    `mean`, `clipped`, `encoding` and `float_texels` are known at once: the capture puts them in the
    material."""

    def __init__(self, values, is_float, display, encoding, max_size, border):
        # (rows, columns, channels), row 0 at the bottom: float32 for a float image, else its bytes.
        # Dropped once resolved.
        self.values = values
        self.is_float = is_float
        self.display = display
        self.max_size = max_size
        self.border = border
        # An 8-bit image cannot exceed 1; a float one (EXR, HDR) can, and 8-bit texels cannot carry it.
        self.clipped = is_float and bool((colour_channels(values) > CLIP_LIMIT).any())
        self.float_texels = encoding == "hdr" and self.clipped
        if self.float_texels:
            self.encoding = "linear"
        elif encoding == "hdr":
            self.encoding = "srgb"  # nothing above 1: 8-bit texels carry it, at a quarter of the memory
        else:
            self.encoding = encoding
        rows, columns = (sample_indices(size) for size in values.shape[:2])
        self.mean = self.sample_mean(self.decoded(values[rows][:, columns]))
        self.resolved = None

    def decoded(self, values):
        """Some of the image's `values` as float RGBA in the values sent: display values for `srgb`,
        linear otherwise; in [0, 1], but for float texels' colours (up to HDR_LIMIT)."""
        if self.is_float:
            pixels = rgba(np.nan_to_num(values, nan=0.0, posinf=HDR_LIMIT, neginf=0.0), values.shape[2])
        else:
            pixels = rgba(values.astype(np.float32) * np.float32(1.0 / 255.0), values.shape[2])
        if self.float_texels:
            return np.concatenate([np.clip(pixels[:, :, :3], 0.0, HDR_LIMIT), np.clip(pixels[:, :, 3:], 0.0, 1.0)], axis=2)
        if self.encoding == "srgb" and not self.display:
            pixels = np.concatenate([linear_to_srgb(pixels[:, :, :3]), pixels[:, :, 3:]], axis=2)
        elif self.encoding == "linear" and self.display:
            pixels = np.concatenate([srgb_to_linear(np.clip(pixels[:, :, :3], 0.0, 1.0)), pixels[:, :, 3:]], axis=2)
        return np.clip(pixels, 0.0, 1.0)

    def sample_mean(self, sample):
        """The linear RGBA mean of `sample` (decoded): of the texels in linear light, as a backend
        filters them, not of a copy averaged down in display values."""
        sample = sample.astype(np.float64)
        if self.float_texels:
            return tuple(float(c) for c in sample.mean(axis=(0, 1)))
        rgb = srgb_to_linear(sample[:, :, :3]) if self.encoding == "srgb" else sample[:, :, :3]
        return tuple(float(c) for c in rgb.mean(axis=(0, 1))) + (float(sample[:, :, 3].mean()),)

    def resolve(self):
        """The TexturePixels, decoded once (any thread)."""
        if self.resolved is None:
            self.resolved = self.encoded()
            self.values = None
        return self.resolved

    def encoded(self):
        values = self.values
        if self.float_texels:
            pixels = bordered(box_downsample(self.decoded(values), min(self.max_size, MAX_HDR_TEXTURE_SIZE)), self.border)
            data = texel_buffer(pixels.astype(np.float32, copy=False))
            return TexturePixels(pixels.shape[1], pixels.shape[0], data, self.mean, "linear", float_texels=True)
        if not self.is_float and self.display == (self.encoding == "srgb"):
            # The bytes are already the values sent: no decoding at all.
            pixels = box_downsample_bytes(rgba_bytes(values), self.max_size)
        else:
            decoded = np.empty(values.shape[:2] + (4,), dtype=np.float32)

            def decode_band(start, stop):
                decoded[start:stop] = self.decoded(values[start:stop])

            in_bands(values.shape[0], decode_band, evaluation_threads())
            pixels = np.round(box_downsample(decoded, self.max_size) * 255.0).astype(np.uint8)
        pixels = bordered(pixels, self.border)
        return TexturePixels(pixels.shape[1], pixels.shape[0], texel_buffer(pixels), self.mean, self.encoding, self.clipped)


@dataclass(frozen=True, eq=False)
class RawTexels:
    """An image's pixels as Blender hands them out (`read_texels`, UI thread), to be decoded into
    the values Blender shades with on any thread (`decoded`): copying them out is fast, decoding
    a 4096 x 4096 image takes most of a second."""

    values: np.ndarray  # (rows, columns, channels) float32, row 0 at the bottom
    srgb: bool  # 8-bit sRGB, decoded as Cycles decodes it; anything else is taken as linear

    def factor(self, max_size):
        """Each decoded texel averages factor x factor of these (box_downsample's factor)."""
        rows, columns = self.values.shape[:2]
        return max(1, math.ceil(max(rows, columns) / max_size))

    def shape(self, max_size):
        """The decoded image's (rows, columns): averaged down to at most `max_size` a side."""
        rows, columns = self.values.shape[:2]
        factor = self.factor(max_size)
        return (rows // factor, columns // factor)

    def band(self, start, stop, step=1):
        """Rows `start` to `stop` (every `step`th row and column) as linear float RGBA."""
        return self.linear(self.values[start:stop:step, ::step])

    def linear(self, values):
        """`values` (some of this image's rows) as linear float RGBA, a copy of their own."""
        pixels = rgba(np.nan_to_num(values, nan=0.0, posinf=HDR_LIMIT, neginf=0.0), values.shape[2])
        pixels = np.array(pixels, dtype=np.float32)  # a copy of its own, whatever rgba returned
        if self.srgb:
            pixels[:, :, :3] = srgb_to_linear(np.clip(pixels[:, :, :3], 0.0, 1.0))
        return pixels

    def rows(self, indices, max_size):
        """The decoded image's rows `indices` (at shape(max_size)), as `decoded` has them: only the
        rows of these that they average are decoded."""
        factor = self.factor(max_size)
        if factor == 1:
            return self.linear(self.values[indices])
        _rows, columns = self.shape(max_size)
        source = (np.asarray(indices)[:, None] * factor + np.arange(factor)).ravel()
        pixels = self.linear(self.values[source, :columns * factor])
        blocks = pixels.reshape(len(indices), factor, columns, factor, 4)
        return blocks.mean(axis=(1, 3), dtype=np.float64).astype(np.float32)

    def decoded(self, max_size, threads=1):
        """The whole image as linear float RGBA, at most `max_size` a side."""
        rows = self.values.shape[0]
        pixels = np.empty(self.values.shape[:2] + (4,), dtype=np.float32)

        def decode_band(start, stop):
            pixels[start:stop] = self.band(start, stop)

        in_bands(rows, decode_band, threads)
        return box_downsample(pixels, max_size)


def read_texels(image):
    """`image`'s pixels as RawTexels (the UI thread's part of reading it); None without pixels."""
    columns, rows = image.size
    channels = image.channels
    if not columns or not rows or not channels:
        return None
    values = np.empty(columns * rows * channels, dtype=np.float32)
    image.pixels.foreach_get(values)
    srgb = not image.is_float and image.colorspace_settings.name == "sRGB"
    return RawTexels(values.reshape(rows, columns, channels), srgb)


def resampled(pixels, shape, extension, nearest=False):
    """`pixels` (rows, columns, 4) read at the texel centres of an image of `shape` over the same
    UV square: bilinear (or nearest), wrapping as the sampler's `extension` would."""
    if pixels.shape[:2] == tuple(shape):
        return pixels
    return resampled_rows(pixels.__getitem__, pixels.shape[:2], shape, 0, shape[0], extension, nearest)


def resampled_rows(read_rows, source_shape, shape, start, stop, extension, nearest=False):
    """Rows `start` to `stop` of `resampled` for an image of `source_shape` whose rows
    `read_rows(indices)` gives (sorted, unique indices): only the rows those need are read."""
    rows, columns = source_shape
    v = (np.arange(start, stop, dtype=np.float64) + 0.5) / shape[0] * rows - 0.5
    u = (np.arange(shape[1], dtype=np.float64) + 0.5) / shape[1] * columns - 0.5
    if nearest:
        rows_at = wrapped(np.floor(v + 0.5).astype(np.int64), rows, extension)
        needed, rows_at = np.unique(rows_at, return_inverse=True)
        columns_at = wrapped(np.floor(u + 0.5).astype(np.int64), columns, extension)
        return read_rows(needed)[rows_at][:, columns_at]
    v0, u0 = np.floor(v).astype(np.int64), np.floor(u).astype(np.int64)
    fv, fu = (v - v0)[:, None, None], (u - u0)[None, :, None]
    r0, r1 = wrapped(v0, rows, extension), wrapped(v0 + 1, rows, extension)
    needed, at = np.unique(np.concatenate([r0, r1]), return_inverse=True)
    r0, r1 = at[:len(r0)], at[len(r0):]
    pixels = read_rows(needed)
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
    return encoded_linear(pixels, above_one(pixels), encoding, max_size, border)


def above_one(pixels):
    """Whether a colour in linear RGBA `pixels` exceeds 1 by more than an 8-bit step."""
    return bool((pixels[:, :, :3] > 1.0 + 0.5 / 255.0).any())


def encoded_linear(pixels, clipped, encoding, max_size, border, threads=1):
    """from_linear for finite `pixels` whose `clipped` is known; the 8-bit encode runs in row bands
    on `threads` threads."""
    if encoding == "hdr":
        if clipped:
            return float_pixels(pixels, min(max_size, MAX_HDR_TEXTURE_SIZE), border)
        encoding = "srgb"
    if max(pixels.shape[:2]) > max_size:
        pixels = box_downsample(np.clip(pixels, 0.0, 1.0), max_size)
    step = max(1, max(pixels.shape[:2]) // 256)
    sample = np.clip(pixels[::step, ::step].astype(np.float64), 0.0, 1.0)
    mean = tuple(float(c) for c in sample.mean(axis=(0, 1)))
    data = np.empty(pixels.shape, dtype=np.uint8)

    def encode_band(start, stop):
        band = np.clip(pixels[start:stop], 0.0, 1.0)
        if encoding == "srgb":
            band[:, :, :3] = linear_to_srgb(band[:, :, :3])
        data[start:stop] = np.rint(band * 255.0)

    in_bands(pixels.shape[0], encode_band, threads)
    data = bordered(data, border)
    return TexturePixels(data.shape[1], data.shape[0], texel_buffer(data), mean, encoding, clipped)


# Derived textures are evaluated in bands of this many rows: each band's temporaries stay small, and
# bands run on several threads (numpy releases the GIL inside its loops).
BAND_ROWS = 128


def evaluation_threads():
    """Threads for one derived texture: half the cores, at most 8, leaving the rest to Blender and
    the renderer."""
    return max(1, min(8, (os.cpu_count() or 2) // 2))


def in_bands(rows, work, threads):
    """`work(start, stop)` over bands of BAND_ROWS of `rows` rows, on up to `threads` threads; the
    results in band order."""
    bands = [(start, min(start + BAND_ROWS, rows)) for start in range(0, rows, BAND_ROWS)]
    if threads <= 1 or len(bands) <= 1:
        return [work(start, stop) for start, stop in bands]
    with ThreadPoolExecutor(min(threads, len(bands)), thread_name_prefix="qaros-texels") as pool:
        return list(pool.map(lambda band: work(*band), bands))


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
    """A derived texture's texels, decoded and evaluated on the sync worker (`resolve`, before the
    mirror makes an array of them): a large image through a few nodes takes seconds of numpy, which
    must not stop Blender. The UI thread only copies the images' pixels out (RawTexels) and
    evaluates a PREVIEW_SIZE preview for `mean`, the input's constant on a backend without
    samplers."""

    def __init__(self, program, texels, encoding, max_size, border, extension):
        self.program = program
        self.texels = texels  # source -> (RawTexels, interpolation); dropped once resolved
        self.encoding = encoding
        self.max_size = max_size
        self.border = border
        self.extension = extension
        self.shape = max((raw.shape(max_size) for raw, _i in texels.values()), key=lambda s: s[0] * s[1])
        preview = (min(self.shape[0], PREVIEW_SIZE), min(self.shape[1], PREVIEW_SIZE))
        sample = evaluated(program, preview_texels(texels), preview, extension).astype(np.float64)
        self.clipped = bool((sample[:, :, :3] > 1.0 + 0.5 / 255.0).any())
        self.mean = tuple(float(c) for c in np.clip(sample, 0.0, None if encoding == "hdr" else 1.0).mean(axis=(0, 1)))
        self.float_texels = False  # decided when resolved (an HDR emission above 1)
        self.resolved = None

    def resolve(self):
        """The TexturePixels, evaluated once (any thread)."""
        if self.resolved is None:
            self.resolved = resolved_pixels(self.program, self.texels, self.shape, self.extension,
                                            self.encoding, self.max_size, self.border, evaluation_threads())
            self.texels = None
        return self.resolved


def preview_texels(texels):
    """`texels` (source -> (RawTexels, interpolation)) decoded at about PREVIEW_SIZE a side, from
    every so many rows and columns: enough for an average, cheap on the UI thread."""
    preview = {}
    for source, (raw, interpolation) in texels.items():
        step = max(1, max(raw.values.shape[:2]) // PREVIEW_SIZE)
        preview[source] = (raw.band(0, None, step), interpolation)
    return preview


def band_reader(raw, interpolation, shape, extension, max_size):
    """(start, stop) -> those rows of `raw` decoded at `shape`, band by band: the rows of an image
    of that size, else resampled from the rows of the decoded image the band needs (averaged down
    first when the image is larger than `max_size`)."""
    if raw.values.shape[:2] == tuple(shape):
        return raw.band
    nearest = interpolation == "nearest"

    def read_rows(indices):
        return raw.rows(indices, max_size)

    def read_band(start, stop):
        return resampled_rows(read_rows, raw.shape(max_size), shape, start, stop, extension, nearest)

    return read_band


def resolved_pixels(program, texels, shape, extension, encoding, max_size, border, threads):
    """`program` over `texels` (source -> (RawTexels, interpolation)) at `shape`, encoded: decoded,
    evaluated and encoded in row bands on `threads` threads (a texel depends only on the texels at
    the same place)."""
    from . import texel_graph

    readers = {source: band_reader(raw, interpolation, shape, extension, max_size)
               for source, (raw, interpolation) in texels.items()}
    if texel_graph.is_bump(program):
        linear = bump_pixels(program, readers, shape, extension, threads)
        return encoded_linear(linear, False, encoding, max_size, border, threads)
    linear = np.empty(tuple(shape) + (4,), dtype=np.float32)

    def evaluate_band(start, stop):
        band = {source: read(start, stop) for source, read in readers.items()}
        result = as_rgba(texel_graph.evaluate(program, band))
        linear[start:stop] = np.nan_to_num(result, nan=0.0, posinf=HDR_LIMIT, neginf=0.0)
        return above_one(linear[start:stop])

    clipped = any(in_bands(shape[0], evaluate_band, threads))
    return encoded_linear(linear, clipped, encoding, max_size, border, threads)


def banded(program, readers, shape, threads):
    """A per-texel `program` over the images `readers` give (band_reader), band by band: (rows,
    columns) for a value, (rows, columns, 3) for a colour."""
    from . import texel_graph

    bands = {}

    def evaluate_band(start, stop):
        band = {source: read(start, stop) for source, read in readers.items()}
        bands[start] = np.nan_to_num(texel_graph.evaluate(program, band), nan=0.0, posinf=HDR_LIMIT, neginf=0.0)

    in_bands(shape[0], evaluate_band, threads)
    return np.concatenate([bands[start] for start in sorted(bands)], axis=0)


def bump_pixels(program, readers, shape, extension, threads):
    """A bump program's normal map (linear RGBA): its height, and the normal map it bends, evaluated
    band by band; then each band's slopes from its rows and one row either side."""
    from . import texel_graph

    _tag, params, height, mapped = program
    heights = banded(height, readers, shape, threads)
    colours = None if mapped is None else banded(mapped[0], readers, shape, threads)
    rows = shape[0]
    linear = np.empty(tuple(shape) + (4,), dtype=np.float32)
    linear[..., 3] = 1.0

    def bump_band(start, stop):
        window = heights[wrapped(np.arange(start - 1, stop + 1), rows, extension)]
        du, dv = texel_graph.height_slopes(np, window, rows, extension)
        mapped_band = None if colours is None else colours[start:stop]
        linear[start:stop, :, :3] = texel_graph.slopes_to_colours(
            np, du, dv, mapped_band, None if mapped is None else mapped[1], params)

    in_bands(rows, bump_band, threads)
    return linear


def derived_pixels(texture, images, max_size=MAX_TEXTURE_SIZE):
    """A derived TextureReference's DerivedPixels: its images' pixels copied now (UI thread), decoded
    and its program evaluated over them later. `images` maps image name -> bpy image. (None, image
    name) when an image has no pixels."""
    _kind, program, interpolations = texture.source
    texels = {}
    for source, interpolation in interpolations:
        image = images.get(source[1])
        read = None if image is None else read_texels(image)
        if read is None:
            return None, source[1]
        texels[source] = (read, interpolation)
    extension = "clampToEdge" if texture.clip else texture.extension
    return DerivedPixels(program, texels, texture.encoding, max_size, texture.clip, extension), None
