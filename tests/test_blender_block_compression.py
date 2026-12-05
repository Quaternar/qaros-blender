# SPDX-License-Identifier: MIT
"""BC7 and BC6H blocks from qaros_anari/block_compression.py, decoded here by reference decoders of
the two modes it writes (BC7 mode 6, BC6H mode 11), as a GPU samples them. Needs Blender only for
its numpy:

    blender -b --factory-startup --python-exit-code 1 --python test_blender_block_compression.py"""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender"))
from qaros_anari import block_compression as bc  # noqa: E402

WEIGHTS = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64]


def fields(block, layout):
    value = int.from_bytes(block, "little")
    out, at = [], 0
    for width in layout:
        out.append((value >> at) & ((1 << width) - 1))
        at += width
    return out


INDEX_LAYOUT = [3] + [4] * 15


def decode_bc7_mode6(data, width, height):
    out = np.zeros((height, width, 4), dtype=np.uint8)
    blocks_wide = width // 4
    for b in range(len(data) // 16):
        values = fields(data[b * 16:b * 16 + 16], [7] + [7] * 8 + [1, 1] + INDEX_LAYOUT)
        assert values[0] == 1 << 6, "mode 6"
        channels, p0, p1, indices = values[1:9], values[9], values[10], values[11:]
        low = [channels[2 * c] * 2 + p0 for c in range(4)]
        high = [channels[2 * c + 1] * 2 + p1 for c in range(4)]
        y0, x0 = (b // blocks_wide) * 4, (b % blocks_wide) * 4
        for t, index in enumerate(indices):
            w = WEIGHTS[index]
            out[y0 + t // 4, x0 + t % 4] = [((64 - w) * low[c] + w * high[c] + 32) >> 6 for c in range(4)]
    return out


def unquantize(x):
    return 0 if x == 0 else 0xFFFF if x == 1023 else ((x << 16) + 0x8000) >> 10


def decode_bc6h_mode11(data, width, height):
    out = np.zeros((height, width, 3), dtype=np.float32)
    blocks_wide = width // 4
    for b in range(len(data) // 16):
        values = fields(data[b * 16:b * 16 + 16], [5] + [10] * 6 + INDEX_LAYOUT)
        assert values[0] == 0b00011, "mode 11"
        low = [unquantize(v) for v in values[1:4]]
        high = [unquantize(v) for v in values[4:7]]
        y0, x0 = (b // blocks_wide) * 4, (b % blocks_wide) * 4
        for t, index in enumerate(values[7:]):
            w = WEIGHTS[index]
            half = [(((64 - w) * low[c] + w * high[c] + 32) >> 6) * 31 >> 6 for c in range(3)]
            out[y0 + t // 4, x0 + t % 4] = np.array(half, dtype=np.uint16).view(np.float16).astype(np.float32)
    return out


def psnr(a, b):
    error = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return math.inf if error == 0 else 10 * math.log10(255.0 ** 2 / error)


def line_fit(pixels):
    """Each 4 x 4 block projected onto its principal line, unquantized: the best a one-subset
    mode can do."""
    rows, columns, channels = pixels.shape
    blocks = pixels.astype(np.float64).reshape(rows // 4, 4, columns // 4, 4, channels).transpose(0, 2, 1, 3, 4)
    blocks = blocks.reshape(-1, 16, channels)
    mean = blocks.mean(axis=1, keepdims=True)
    _u, _s, vt = np.linalg.svd(blocks - mean)
    axis = vt[:, 0, :][:, None, :]
    fitted = mean + ((blocks - mean) * axis).sum(axis=2, keepdims=True) * axis
    fitted = fitted.reshape(rows // 4, columns // 4, 4, 4, channels).transpose(0, 2, 1, 3, 4)
    return fitted.reshape(rows, columns, channels)


def photo_like(size, seed=7, noise=0.02):
    """Smooth gradients, edges and noise: what an albedo map holds."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    rgb = np.stack([0.5 + 0.4 * np.sin(6 * x + 2 * y), 0.4 + 0.3 * np.cos(5 * y), 0.3 + 0.3 * (x > 0.6)], axis=2)
    rgb += rng.normal(0.0, noise, rgb.shape)
    alpha = np.where((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.1, 1.0, 0.5)[:, :, None]
    return np.round(np.clip(np.concatenate([rgb, alpha], axis=2), 0, 1) * 255).astype(np.uint8)


class BlockCompressionTest(unittest.TestCase):
    def test_extensions(self):
        self.assertTrue(bc.supported([bc.EXTENSION, bc.BC67, "ANARI_KHR_X"]))
        self.assertFalse(bc.supported([bc.EXTENSION]))
        self.assertFalse(bc.supported([bc.BC67]))
        self.assertFalse(bc.supported([bc.EXTENSION, bc.BC67], "visgl"), "a VisGL that keeps its first image")
        self.assertTrue(bc.supported([bc.EXTENSION, bc.BC67, bc.VISGL_IMAGE_UPDATE], "visgl"))
        self.assertTrue(bc.supported([bc.EXTENSION, bc.BC67], "visrtx"))
        self.assertTrue(bc.compressible(8, 4))
        self.assertFalse(bc.compressible(6, 4))

    def test_bc7_one_byte_a_texel(self):
        self.assertEqual(len(bc.encode_bc7(np.zeros((8, 12, 4), dtype=np.uint8))), 8 * 12)

    def test_bc7_flat_colours_exact(self):
        pixels = np.zeros((8, 8, 4), dtype=np.uint8)
        pixels[:, :4] = (255, 1, 1, 255)  # BC7 mode 6 shares the lowest bit of the four channels
        pixels[:, 4:] = (10, 200, 40, 128)
        decoded = decode_bc7_mode6(bc.encode_bc7(pixels), 8, 8)
        self.assertTrue(np.array_equal(decoded[:, :4], pixels[:, :4]), decoded[0, 0])
        self.assertLessEqual(int(np.abs(decoded[:, 4:].astype(int) - pixels[:, 4:]).max()), 1)

    def test_bc7_two_colour_block(self):
        # A hard edge inside one block: both colours survive (endpoints on the principal axis).
        pixels = np.zeros((4, 4, 4), dtype=np.uint8)
        pixels[:, :2] = (250, 20, 20, 255)
        pixels[:, 2:] = (20, 20, 250, 255)
        decoded = decode_bc7_mode6(bc.encode_bc7(pixels), 4, 4)
        self.assertLessEqual(int(np.abs(decoded.astype(int) - pixels).max()), 2)

    def test_bc7_quality(self):
        pixels = photo_like(64)
        decoded = decode_bc7_mode6(bc.encode_bc7(pixels), 64, 64)
        value = psnr(decoded, pixels)
        # One-subset modes hold a line through colour space per block; the per-channel noise off
        # that line bounds any of them. Within 1 dB of the best unquantized line fit.
        bound = psnr(np.clip(np.round(line_fit(pixels)), 0, 255), pixels)
        print(f"BC7 mode 6 on a photo-like image: {value:.1f} dB (line fit {bound:.1f} dB)")
        self.assertGreater(value, bound - 1.0, f"{value:.1f} dB")
        smooth = photo_like(64, noise=0.0)
        value = psnr(decode_bc7_mode6(bc.encode_bc7(smooth), 64, 64), smooth)
        bound = psnr(np.clip(np.round(line_fit(smooth)), 0, 255), smooth)
        print(f"BC7 mode 6 without noise: {value:.1f} dB (line fit {bound:.1f} dB)")
        self.assertGreater(value, min(bound - 1.5, 40.0), f"{value:.1f} dB")

    def test_bc7_rows_in_image_order(self):
        # Block 0 is the image's first four rows and columns (row 0 first, as ANARI reads arrays).
        pixels = np.zeros((8, 4, 4), dtype=np.uint8)
        pixels[:4] = (255, 255, 255, 255)
        decoded = decode_bc7_mode6(bc.encode_bc7(pixels), 4, 8)
        self.assertEqual(tuple(decoded[0, 0]), (255, 255, 255, 255))
        self.assertEqual(tuple(decoded[7, 0]), (0, 0, 0, 0))

    def test_bc6h_values(self):
        pixels = np.zeros((4, 8, 4), dtype=np.float32)
        pixels[:, :4] = (0.0, 1.0, 0.0, 1.0)
        pixels[:, 4:] = (40.0, 2.5, 0.25, 1.0)
        decoded = decode_bc6h_mode11(bc.encode_bc6h(pixels), 8, 4)
        relative = np.abs(decoded - pixels[:, :, :3]) / np.maximum(pixels[:, :, :3], 1e-3)
        # 10-bit endpoints on half float bits: steps of about 1% of the value.
        self.assertLess(float(relative[pixels[:, :, :3] > 0].max()), 0.02, decoded[0])
        self.assertEqual(float(decoded[0, 0, 0]), 0.0)

    def test_bc6h_glow(self):
        # An HDR glow map: one hue whose intensity falls from 20 to 0 (one-region blocks hold a
        # line through colour space; a glow is one). Relative error small where it is bright.
        y, x = np.mgrid[0:32, 0:32]
        intensity = 20.0 * np.exp(-((x - 12.0) ** 2 + (y - 18.0) ** 2) / 60.0)
        pixels = (intensity[:, :, None] * np.array([1.0, 0.45, 0.1])).astype(np.float32)
        decoded = decode_bc6h_mode11(bc.encode_bc6h(pixels), 32, 32)
        bright = pixels > 1.0
        relative = np.abs(decoded - pixels)[bright] / pixels[bright]
        print(f"BC6H glow: relative error mean {relative.mean():.4f}, max {relative.max():.4f}")
        self.assertLess(float(relative.mean()), 0.02)
        self.assertLess(float(relative.max()), 0.1)

    def test_bc6h_clamps(self):
        pixels = np.full((4, 4, 3), np.inf, dtype=np.float32)
        pixels[0, 0] = (-1.0, np.nan, 1e9)
        decoded = decode_bc6h_mode11(bc.encode_bc6h(pixels), 4, 4)
        self.assertTrue(np.isfinite(decoded).all())
        self.assertGreaterEqual(float(decoded.min()), 0.0)


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], exit=False).result
    sys.exit(0 if result.wasSuccessful() else 1)
