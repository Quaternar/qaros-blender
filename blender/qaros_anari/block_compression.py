# SPDX-License-Identifier: MIT
"""Block-compressed image textures: BC7 for 8-bit colour and data, BC6H for HDR emission, each one
byte a texel. That is a quarter of 8-bit RGBA and a sixteenth of float RGBA, on the host and in the
backend's GPU memory. Sent through ANARI_EXT_SAMPLER_COMPRESSED_IMAGE2D where the device lists it
with ANARI_EXT_SAMPLER_COMPRESSED_FORMAT_BC67 (supported_formats).

Pure numpy, so the add-on needs no native wheel per Blender Python. Each format uses one mode only:

| Format | Mode | Block | Endpoints |
|---|---|---|---|
| BC7 | 6: one subset, RGBA | 4 x 4 texels, 16 bytes | 7 bits a channel plus one shared bit each |
| BC6H (UF16) | 11: one region, RGB, no deltas | 4 x 4 texels, 16 bytes | 10 bits a channel |

Both take 4-bit indices (16 shades along a line through the block's colours). Endpoints lie on the
block's principal axis, so a block of two colours with something between them encodes well, and a
block of three unrelated colours (one-subset modes) gets an average. The encoder is fast and of
moderate quality, about 40 dB on photographs: worth it for big textures, where memory decides
what a scene can hold.

Blocks are read row by row from the image's row 0, the same order as an uncompressed ANARI image,
so UV (0, 0) is the first block's first texel. Both sides must be multiples of 4 (compressible)."""
from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np

EXTENSION = "ANARI_EXT_SAMPLER_COMPRESSED_IMAGE2D"
BC67 = "ANARI_EXT_SAMPLER_COMPRESSED_FORMAT_BC67"
# VisGL listed the two above before it drew a new image committed to a compressed sampler (it kept
# the first one); the QAROS build that draws it lists this as well.
VISGL_IMAGE_UPDATE = "ANARI_VISGL_COMPRESSED_IMAGE_UPDATE"
# Blocks encoded per numpy pass: bounds the temporary arrays (a few MB each) on large images.
CHUNK_BLOCKS = 1 << 14
# Leaves a core for Blender's UI thread and one for the stream.
ENCODE_THREADS = max(1, min(8, (os.cpu_count() or 2) - 2))
# BC7 and BC6H interpolation weights for 4-bit indices (out of 64), symmetric: w[15 - i] = 64 - w[i].
WEIGHTS = np.array([0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64], dtype=np.float32)
# Midpoints between neighbouring weights: a texel's fraction along the line picks the nearest one.
_EDGES = (WEIGHTS[1:] + WEIGHTS[:-1]) / 2.0
# For index i: the edge below it (none for 0) and above it (none for 15).
_LOWER = np.concatenate([[-np.inf], _EDGES]).astype(np.float32)
_UPPER = np.concatenate([_EDGES, [np.inf]]).astype(np.float32)
# Largest finite half float (0x7BFF): BC6H UF16 holds no infinities.
HALF_MAX = 65504.0


def supported(extensions, backend=None):
    """True when a device listing `extensions` takes BC7 and BC6H blocks, and on VisGL (`backend`)
    also draws a repainted one."""
    names = set(extensions)
    if backend == "visgl" and VISGL_IMAGE_UPDATE not in names:
        return False
    return EXTENSION in names and BC67 in names


def compressible(width, height):
    return width > 0 and height > 0 and width % 4 == 0 and height % 4 == 0


def _blocks(pixels):
    """(rows, columns, channels) texels as (blocks, 16, channels), blocks and texels row by row."""
    rows, columns, channels = pixels.shape
    blocks = pixels.reshape(rows // 4, 4, columns // 4, 4, channels).transpose(0, 2, 1, 3, 4)
    return blocks.reshape(-1, 16, channels)


def _principal_axis(texels):
    """Each block's direction of greatest spread (blocks, channels), unit length: power iteration
    from the texel farthest from the mean (the bounding box's diagonal can be orthogonal to it: red
    against blue); a flat block gets the grey diagonal."""
    centred = texels - texels.mean(axis=1, keepdims=True)
    covariance = np.matmul(centred.transpose(0, 2, 1), centred)
    farthest = (centred * centred).sum(axis=2).argmax(axis=1)
    axis = centred[np.arange(len(texels)), farthest][:, :, None]
    for _ in range(4):
        axis = np.matmul(covariance, axis)
        axis /= np.maximum(np.sqrt((axis * axis).sum(axis=1, keepdims=True)), 1e-12)
    axis = axis[:, :, 0]
    flat = (axis * axis).sum(axis=1) < 0.5
    axis[flat] = 1.0 / np.sqrt(texels.shape[2])
    return axis


def _project(texels, direction):
    """Each texel's dot product with its block's `direction` (blocks, 16)."""
    return np.matmul(texels, direction[:, :, None])[:, :, 0]


def _line_endpoints(texels):
    """Two endpoints per block (blocks, channels) spanning its texels' projections on the axis."""
    mean = texels.mean(axis=1)
    axis = _principal_axis(texels)
    projection = _project(texels - mean[:, None, :], axis)
    low = mean + projection.min(axis=1)[:, None] * axis
    high = mean + projection.max(axis=1)[:, None] * axis
    return low, high


def _indices(texels, low, high):
    """The 4-bit index of each texel (blocks, 16): the weight nearest its fraction along low-high."""
    span = high - low
    length = (span * span).sum(axis=1)
    fraction = (_project(texels, span) - (low * span).sum(axis=1)[:, None]) / np.maximum(length, 1e-12)[:, None]
    scaled = np.where(length[:, None] > 1e-12, np.clip(fraction, 0.0, 1.0), 0.0) * 64.0
    # The weights are nearly evenly spaced: start from the even guess and step to the nearer side.
    index = np.clip(np.rint(scaled * (15.0 / 64.0)), 0, 15).astype(np.intp)
    index -= (index > 0) & (scaled < _LOWER[index])
    index += (index < 15) & (scaled > _UPPER[index])
    return index


def _refined(texels, indices, low, high):
    """Endpoints with the least squared error for the chosen indices (blocks, channels): the
    two-unknown normal equations of sum |(1 - w) low + w high - texel|^2 per block. A block whose
    indices are all equal keeps its endpoints."""
    w = WEIGHTS[indices] / 64.0
    v = 1.0 - w
    aa, ab, bb = (v * v).sum(axis=1), (v * w).sum(axis=1), (w * w).sum(axis=1)
    ax = np.matmul(v[:, None, :], texels)[:, 0, :]
    bx = np.matmul(w[:, None, :], texels)[:, 0, :]
    determinant = aa * bb - ab * ab
    solvable = np.abs(determinant) > 1e-6
    safe = np.where(solvable, determinant, 1.0)[:, None]
    new_low = (bb[:, None] * ax - ab[:, None] * bx) / safe
    new_high = (aa[:, None] * bx - ab[:, None] * ax) / safe
    return np.where(solvable[:, None], new_low, low), np.where(solvable[:, None], new_high, high)


def _anchor(indices, low, high):
    """Swap the endpoints of every block whose first index has its top bit set: the format stores
    that index in 3 bits."""
    swap = indices[:, 0] >= 8
    low, high = np.where(swap[:, None], high, low), np.where(swap[:, None], low, high)
    indices = np.where(swap[:, None], 15 - indices, indices)
    return indices, low, high, swap


class _Bits:
    """128-bit blocks as two uint64 words, filled field by field from bit 0."""

    def __init__(self, count):
        self.words = np.zeros((count, 2), dtype=np.uint64)
        self.at = 0

    def put(self, values, width):
        values = np.asarray(values, dtype=np.uint64) & np.uint64((1 << width) - 1)
        word, shift = divmod(self.at, 64)
        self.words[:, word] |= values << np.uint64(shift)
        if shift + width > 64:
            self.words[:, word + 1] |= values >> np.uint64(64 - shift)
        self.at += width

    def put_indices(self, indices):
        self.put(indices[:, 0], 3)
        for texel in range(1, 16):
            self.put(indices[:, texel], 4)
        assert self.at == 128

    def tobytes(self):
        return self.words.astype("<u8").tobytes()


def _bc7_endpoint(values):
    """8-bit endpoints (blocks, 4) as 7-bit channels and the shared bit with the smaller error."""
    best = None
    for p in (0, 1):
        quantized = np.clip(np.round((values - p) / 2.0), 0, 127)
        error = ((quantized * 2 + p - values) ** 2).sum(axis=1)
        if best is None:
            best = (quantized, np.zeros(len(values), dtype=np.float32), error)
        else:
            better = error < best[2]
            best = (np.where(better[:, None], quantized, best[0]), np.where(better, 1, best[1]), np.minimum(error, best[2]))
    return best[0], best[1]


def _bc7_quantized(texels, low, high):
    """Quantized endpoints (7-bit channels and shared bits) and indices against what they decode to."""
    low_q, low_p = _bc7_endpoint(np.clip(low, 0.0, 255.0))
    high_q, high_p = _bc7_endpoint(np.clip(high, 0.0, 255.0))
    indices = _indices(texels, low_q * 2 + low_p[:, None], high_q * 2 + high_p[:, None])
    return low_q, low_p, high_q, high_p, indices


def _bc7_error(texels, low_q, low_p, high_q, high_p, indices):
    w = WEIGHTS[indices][:, :, None]
    low = (low_q * 2 + low_p[:, None])[:, None, :]
    high = (high_q * 2 + high_p[:, None])[:, None, :]
    decoded = np.floor(((64.0 - w) * low + w * high + 32.0) / 64.0)
    return ((decoded - texels) ** 2).sum(axis=(1, 2))


def _bc7_chunk(texels):
    low, high = _line_endpoints(texels)
    first = _bc7_quantized(texels, low, high)
    # One least-squares pass on the first indices; each block keeps whichever decodes closer.
    second = _bc7_quantized(texels, *_refined(texels, first[4], low, high))
    better = _bc7_error(texels, *second) < _bc7_error(texels, *first)
    low_q, low_p, high_q, high_p, indices = (
        np.where(better.reshape((-1,) + (1,) * (a.ndim - 1)), b, a) for a, b in zip(first, second)
    )
    indices, low_q, high_q, swap = _anchor(indices, low_q, high_q)
    low_p, high_p = np.where(swap, high_p, low_p), np.where(swap, low_p, high_p)
    bits = _Bits(len(texels))
    bits.put(np.full(len(texels), 1 << 6), 7)  # mode 6
    for channel in range(4):
        bits.put(low_q[:, channel], 7)
        bits.put(high_q[:, channel], 7)
    bits.put(low_p, 1)
    bits.put(high_p, 1)
    bits.put_indices(indices)
    return bits.tobytes()


def _encode_chunks(texels, encode):
    """`encode` over CHUNK_BLOCKS blocks at a time, on up to ENCODE_THREADS threads (numpy releases
    the GIL in its loops, so the chunks run side by side and Blender's UI thread keeps running)."""
    chunks = [texels[start:start + CHUNK_BLOCKS] for start in range(0, len(texels), CHUNK_BLOCKS)]
    if len(chunks) == 1:
        return encode(chunks[0])
    with ThreadPoolExecutor(min(len(chunks), ENCODE_THREADS)) as pool:
        return b"".join(pool.map(encode, chunks))


def encode_bc7(pixels):
    """(rows, columns, 4) uint8 RGBA texels as BC7 blocks (bytes, rows * columns of them)."""
    texels = _blocks(np.asarray(pixels, dtype=np.uint8))
    return _encode_chunks(texels, lambda chunk: _bc7_chunk(chunk.astype(np.float32)))


def _unquantized(values):
    """BC6H UF16 10-bit endpoint values as the decoder widens them to 16 bits."""
    return np.where(values == 0, 0.0, np.where(values == 1023, 65535.0, values * 64.0 + 32.0))


def _bc6h_quantized(widened, low, high):
    low_q = np.clip(np.round((low - 32.0) / 64.0), 0, 1023)
    high_q = np.clip(np.round((high - 32.0) / 64.0), 0, 1023)
    return low_q, high_q, _indices(widened, _unquantized(low_q), _unquantized(high_q))


def _bc6h_error(widened, low_q, high_q, indices):
    w = WEIGHTS[indices][:, :, None]
    decoded = ((64.0 - w) * _unquantized(low_q)[:, None, :] + w * _unquantized(high_q)[:, None, :]) / 64.0
    return ((decoded - widened) ** 2).sum(axis=(1, 2))


def _bc6h_chunk(texels):
    # The decoder interpolates in its widened endpoint domain and returns (value * 31) >> 6 as the
    # half float's bits, so lines are fitted on half float bits times 64 / 31.
    widened = texels.astype(np.float16).view(np.uint16).astype(np.float32) * (64.0 / 31.0)
    low, high = _line_endpoints(widened)
    first = _bc6h_quantized(widened, low, high)
    second = _bc6h_quantized(widened, *_refined(widened, first[2], low, high))
    better = _bc6h_error(widened, *second) < _bc6h_error(widened, *first)
    low_q, high_q, indices = (
        np.where(better.reshape((-1,) + (1,) * (a.ndim - 1)), b, a) for a, b in zip(first, second)
    )
    indices, low_q, high_q, _swap = _anchor(indices, low_q, high_q)
    bits = _Bits(len(texels))
    bits.put(np.full(len(texels), 0b00011), 5)  # mode 11
    for endpoint in (low_q, high_q):
        for channel in range(3):
            bits.put(endpoint[:, channel], 10)
    bits.put_indices(indices)
    return bits.tobytes()


def encode_bc6h(pixels):
    """(rows, columns, 3 or 4) linear float texels as BC6H UF16 blocks; alpha is dropped, values
    are clamped to [0, HALF_MAX]."""
    rgb = np.clip(np.nan_to_num(np.asarray(pixels, dtype=np.float32)[:, :, :3], nan=0.0, posinf=HALF_MAX), 0.0, HALF_MAX)
    return _encode_chunks(_blocks(rgb), _bc6h_chunk)
