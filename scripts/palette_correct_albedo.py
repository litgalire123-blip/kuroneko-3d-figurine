"""Palette correction of the body albedo toward the reference figure photos.

Soft RBF colour LUT: each anchor maps a measured albedo cluster to the
reference-photo palette (navy cloth, indigo hair, slate tights, lavender
panels, cool white blouse). Per-pixel multiplicative ratios are blended
with Gaussian weights in sqrt-sRGB space, so the painted shading inside
each region is preserved while the hue/value shifts.
"""
import sys
import numpy as np
from PIL import Image

src, dst = sys.argv[1], sys.argv[2]
strength = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0

A = np.array([
    # source albedo cluster      -> target (reference palette)
    [[3, 3, 5],       [4, 4, 8]],          # near black
    [[8, 9, 14],      [13, 12, 23]],       # hair shadow -> indigo black
    [[18, 17, 23],    [24, 22, 38]],       # hair mid -> dark indigo
    [[10, 15, 33],    [16, 21, 50]],       # deep navy cloth
    [[16, 22, 43],    [25, 31, 66]],       # navy cloth (skirt, bow, straps)
    [[28, 28, 44],    [33, 32, 55]],       # tights / dark slate
    [[41, 40, 58],    [47, 45, 68]],       # tights lit
    [[58, 54, 75],    [70, 62, 98]],       # lavender shadow
    [[87, 77, 107],   [104, 91, 136]],     # lavender panel
    [[87, 10, 16],    [92, 9, 17]],        # crimson
    [[210, 186, 168], [210, 186, 168]],    # skin (match Mat_Face median)
    [[212, 208, 207], [229, 227, 232]],    # blouse / lace white
    [[255, 255, 255], [255, 255, 255]],
], np.float32)
S, T = A[:, 0], A[:, 1]
ratio = 1.0 + strength * (T / np.maximum(S, 1.0) - 1.0)
Ssq = np.sqrt(S)
SIG = 0.85

im = np.asarray(Image.open(src).convert("RGB")).astype(np.float32)
h, w, _ = im.shape
out = np.empty_like(im)
for y0 in range(0, h, 256):
    blk = im[y0:y0 + 256].reshape(-1, 3)
    d2 = ((np.sqrt(blk)[:, None, :] - Ssq[None]) ** 2).sum(-1)
    wgt = np.exp(-d2 / (2 * SIG * SIG))
    wid = 1e-4  # identity weight for colours far from every anchor
    r = (wgt[:, :, None] * ratio[None]).sum(1) + wid
    r /= (wgt.sum(1)[:, None] + wid)
    out[y0:y0 + 256] = (blk * r).reshape(-1, w, 3)
out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
Image.fromarray(out).save(dst, quality=95, subsampling=0, optimize=True)
print("saved", dst)
