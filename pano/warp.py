"""Warping a frame onto the canvas (lecture 7, slides 30-35).

inverse_warp: every canvas pixel looks up its source position through H^-1 (no holes).
forward_warp: every source pixel is sent through H; 'nearest' rounds to one pixel,
              'bilinear' splats into the four neighbours with bilinear weights.
Both return a Layer: a bounding-box crop of the canvas with its own mask.
"""
from dataclasses import dataclass
import numpy as np

from .filters import bilinear, nearest
from .chain import orient, footprint


@dataclass
class Layer:
    img: np.ndarray        # (h, w, C) float32, values in the bbox
    mask: np.ndarray       # (h, w) bool, pixel has a value
    inside: np.ndarray     # (h, w) bool, pixel lies inside the frame's footprint
    x0: int
    y0: int

    @property
    def holes(self):
        return int((self.inside & ~self.mask).sum())


def _bbox(H, w, h, canvas_wh):
    W, Hh = canvas_wh
    c = footprint(H, w, h)
    if np.isnan(c).any():                       # reaches the horizon: may cover the whole canvas
        return 0, 0, W, Hh
    x0 = int(max(0, np.floor(np.nanmin(c[:, 0]))))
    y0 = int(max(0, np.floor(np.nanmin(c[:, 1]))))
    x1 = int(min(W, np.ceil(np.nanmax(c[:, 0])) + 1))
    y1 = int(min(Hh, np.ceil(np.nanmax(c[:, 1])) + 1))
    return x0, y0, max(x0, x1), max(y0, y1)


def _inverse_coords(H, w, h, box):
    """Source coordinates of every canvas pixel in `box`, and whether it is inside the frame."""
    x0, y0, x1, y1 = box
    X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float64), np.arange(y0, y1, dtype=np.float64))
    Hi = np.linalg.inv(orient(H, w, h))
    q = np.stack([X, Y, np.ones_like(X)], -1) @ Hi.T
    wv = q[..., 2]
    ok = wv > 1e-12                              # the inverse of an oriented H keeps w > 0
    sx = np.where(ok, q[..., 0] / np.where(ok, wv, 1), -1e9)
    sy = np.where(ok, q[..., 1] / np.where(ok, wv, 1), -1e9)
    inside = ok & (sx >= -0.5) & (sx <= w - 0.5) & (sy >= -0.5) & (sy <= h - 0.5)
    return sx, sy, inside


def inverse_warp(img, H, canvas_wh, interp="bilinear"):
    """img (h, w, C) float -> Layer on the canvas. H maps frame pixels to canvas pixels."""
    h, w = img.shape[:2]
    box = _bbox(H, w, h, canvas_wh)
    sx, sy, inside = _inverse_coords(H, w, h, box)
    # half-pixel border: clamp positions in [-0.5, 0] and [w-1, w-0.5] onto the last pixel
    cx = np.clip(sx, 0, w - 1)
    cy = np.clip(sy, 0, h - 1)
    sample = bilinear if interp == "bilinear" else nearest
    v = sample(img, cx, cy)
    v = np.where(inside[..., None], v, 0).astype(np.float32)
    return Layer(v, inside.copy(), inside, box[0], box[1])


def forward_warp(img, H, canvas_wh, interp="nearest"):
    """Send every source pixel to the canvas. Overlapping hits are averaged (nearest) or
    weight-normalised (bilinear splatting); canvas pixels that receive nothing are holes."""
    h, w = img.shape[:2]
    C = img.shape[2]
    Ho = orient(H, w, h)
    box = _bbox(Ho, w, h, canvas_wh)
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    _, _, inside = _inverse_coords(Ho, w, h, box)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    q = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)], 1) @ Ho.T
    ok = q[:, 2] > 1e-12
    tx = q[ok, 0] / q[ok, 2] - x0
    ty = q[ok, 1] / q[ok, 2] - y0
    vals = img.reshape(-1, C)[ok]
    acc = np.zeros((bh * bw, C))
    wsum = np.zeros(bh * bw)
    if interp == "nearest":
        ix, iy = np.round(tx).astype(np.int64), np.round(ty).astype(np.int64)
        m = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh)
        lin = iy[m] * bw + ix[m]
        np.add.at(wsum, lin, 1.0)
        for c in range(C):
            np.add.at(acc[:, c], lin, vals[m, c])
    else:
        fx0, fy0 = np.floor(tx).astype(np.int64), np.floor(ty).astype(np.int64)
        ax, ay = tx - fx0, ty - fy0
        for dx in (0, 1):
            for dy in (0, 1):
                wgt = (ax if dx else 1 - ax) * (ay if dy else 1 - ay)
                ix, iy = fx0 + dx, fy0 + dy
                m = (ix >= 0) & (ix < bw) & (iy >= 0) & (iy < bh) & (wgt > 0)
                lin = iy[m] * bw + ix[m]
                np.add.at(wsum, lin, wgt[m])
                for c in range(C):
                    np.add.at(acc[:, c], lin, wgt[m] * vals[m, c])
    got = wsum > 1e-9
    out = np.zeros_like(acc)
    out[got] = acc[got] / wsum[got, None]
    mask = got.reshape(bh, bw) & inside
    out = out.reshape(bh, bw, C) * mask[..., None]
    return Layer(out.astype(np.float32), mask, inside, x0, y0)


def warp(img, H, canvas_wh, method="inverse", interp="bilinear"):
    if method == "inverse":
        return inverse_warp(img, H, canvas_wh, interp)
    return forward_warp(img, H, canvas_wh, interp)
