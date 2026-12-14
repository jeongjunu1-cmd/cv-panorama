"""Chaining pairwise homographies into one reference frame, and the canvas that holds them.

pair_H[i] maps frame i to frame i+1 (same convention as the check points "i-(i+1)").
"""
import numpy as np

from .homography import apply


def chain(pair_H, ref):
    """H_i mapping frame i into the reference frame, for every frame (len(pair_H) + 1 frames).

        i < ref:  H_i = H_{ref-1} ... H_{i+1} H_i
        i > ref:  H_i = H_{ref}^-1 ... H_{i-1}^-1
    """
    n = len(pair_H) + 1
    Hs = [None] * n
    Hs[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):
        Hs[i] = Hs[i + 1] @ pair_H[i]
    for i in range(ref + 1, n):
        Hs[i] = Hs[i - 1] @ np.linalg.inv(pair_H[i - 1])
    return [h / h[2, 2] if abs(h[2, 2]) > 1e-12 else h for h in Hs]


def orient(H, w, h):
    """Flip the sign of H so the frame centre maps with positive w (in front of the camera)."""
    c = H @ np.array([(w - 1) / 2.0, (h - 1) / 2.0, 1.0])
    return H if c[2] > 0 else -H


def corners(w, h):
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def footprint(H, w, h):
    """Corners of frame (w, h) under H, NaN rows for corners behind the camera."""
    return apply(orient(H, w, h), corners(w, h))


def area_stretch(H, w, h):
    """Area of the warped frame divided by its original area (inf if it reaches the horizon)."""
    c = footprint(H, w, h)
    if np.isnan(c).any():
        return float("inf")
    x, y = c[:, 0], c[:, 1]
    a = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return float(a / (w * h))


def canvas(Hs, sizes, max_side=12000, center=None):
    """Bounding box of every warped frame. Returns (T, (W, H), clipped).

    T translates reference coordinates into canvas pixels. A frame whose corners go behind the
    camera (possible when the reference is far from it) has no finite box; the canvas is then cut
    at `max_side` pixels around the reference frame and `clipped` is True.
    """
    xs, ys, clipped = [], [], False
    for H, (w, h) in zip(Hs, sizes):
        # sample the frame border densely: when part of the frame is behind the camera, the
        # visible part still runs off towards the horizon and the samples follow it
        t = np.linspace(0, 1, 400)
        border = np.concatenate([np.c_[t * w - 0.5, np.full_like(t, -0.5)],
                                 np.c_[np.full_like(t, w - 0.5), t * h - 0.5],
                                 np.c_[t * w - 0.5, np.full_like(t, h - 0.5)],
                                 np.c_[np.full_like(t, -0.5), t * h - 0.5]])
        c = apply(orient(H, w, h), border)
        if np.isnan(c).any():
            clipped = True
            c = c[~np.isnan(c).any(1)]
        xs += list(c[:, 0]); ys += list(c[:, 1])
    w0, h0 = sizes[0]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    cx, cy = center if center is not None else (w0 / 2, h0 / 2)
    half = max_side / 2
    if x0 < cx - half or x1 > cx + half or y0 < cy - half or y1 > cy + half:
        clipped = True
    x0, x1 = max(x0, cx - half), min(x1, cx + half)
    y0, y1 = max(y0, cy - half), min(y1, cy + half)
    T = np.array([[1, 0, -np.floor(x0)], [0, 1, -np.floor(y0)], [0, 0, 1.0]])
    W = int(np.ceil(x1) - np.floor(x0)) + 1
    Hh = int(np.ceil(y1) - np.floor(y0)) + 1
    return T, (W, Hh), clipped


def intrinsics(w, h, hfov_deg=70.0):
    """Pinhole K with the principal point at the centre and focal length from the field of view."""
    f = (w / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
    return np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1.0]])


def nearest_rotation_homography(H, K):
    """For a camera that only rotates, H = K R K^-1. Returns (K R* K^-1, R*, deviation) where R* is
    the rotation closest to K^-1 H K (scaled to det 1) and deviation = |M - R*|_F."""
    M = np.linalg.inv(K) @ H @ K
    d = np.linalg.det(M)
    M = M / np.cbrt(d)
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return K @ R @ np.linalg.inv(K), R, float(np.linalg.norm(M - R))


def rotation_angles(R):
    """Yaw (about y), pitch (about x), roll (about z) in degrees, for reporting."""
    yaw = np.degrees(np.arctan2(R[0, 2], R[2, 2]))
    pitch = np.degrees(np.arcsin(-np.clip(R[1, 2], -1, 1)))
    roll = np.degrees(np.arctan2(R[1, 0], R[1, 1]))
    return yaw, pitch, roll
