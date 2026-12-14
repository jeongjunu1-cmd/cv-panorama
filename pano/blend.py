"""Blending warped frames with an alpha map (lecture 7, slide 36): out = a*I1 + (1-a)*I2.

Frames are added one by one. I1 is the mosaic built so far, I2 the new frame. In the overlap,
for each row (or column, if the frames follow each other vertically) the centre m of the overlap
is found, and alpha falls linearly from 1 to 0 across a band of width `band` centred at m:

    band = 0        hard seam: pixels before m from I1, after m from I2
    band = b > 0    alpha = clip(0.5 - (t - m) / b, 0, 1), t = position along the sweep
    band = 'full'   alpha falls across the whole overlap of that row ("as in class")
"""
import numpy as np


def _alpha(t, a, b, band):
    """t: positions (rows, cols); a, b: start/end of the overlap per row (rows, 1)."""
    m = 0.5 * (a + b)
    if band == "full":
        width = np.maximum(b - a, 1e-6)
        return np.clip((b - t) / width, 0, 1)
    if band == 0:
        return (t <= m).astype(np.float64)
    return np.clip(0.5 - (t - m) / float(band), 0, 1)


def add_layer(canvas, cmask, layer, band="full", stats=None):
    """Blend `layer` (warp.Layer) into canvas (H, W, C) / cmask (H, W) in place."""
    y0, x0 = layer.y0, layer.x0
    h, w = layer.mask.shape
    C1 = canvas[y0:y0 + h, x0:x0 + w]
    M1 = cmask[y0:y0 + h, x0:x0 + w]
    M2 = layer.mask
    I2 = layer.img
    ov = M1 & M2
    only2 = M2 & ~M1
    C1[only2] = I2[only2]
    if ov.any():
        # direction of the sweep: from the mosaic's centroid (inside this box) to the new frame's
        yy, xx = np.nonzero(M1)
        y2, x2 = np.nonzero(M2)
        d = np.array([x2.mean() - xx.mean(), y2.mean() - yy.mean()])
        horizontal = abs(d[0]) >= abs(d[1])
        if horizontal:
            pos = np.broadcast_to(np.arange(w, dtype=np.float64)[None, :], (h, w))
        else:
            pos = np.broadcast_to(np.arange(h, dtype=np.float64)[:, None], (h, w))
        sign = 1.0 if (d[0] if horizontal else d[1]) >= 0 else -1.0
        t = pos * sign                               # t grows from I1 towards I2
        if horizontal:
            a = np.where(ov, t, np.inf).min(1, keepdims=True)
            b = np.where(ov, t, -np.inf).max(1, keepdims=True)
        else:
            a = np.where(ov, t, np.inf).min(0, keepdims=True)
            b = np.where(ov, t, -np.inf).max(0, keepdims=True)
        a = np.where(np.isfinite(a), a, 0)
        b = np.where(np.isfinite(b), b, 0)
        alpha = _alpha(t, a, b, band)
        I1 = C1.copy()
        al = alpha[..., None]
        C1[ov] = (al * I1 + (1 - al) * I2)[ov]
        if stats is not None:
            st = _seam_stats(I1, I2, C1, ov, alpha, t, a, b, horizontal)
            oy, ox = np.nonzero(ov)
            st.update(cx=float(ox.mean() + x0), cy=float(oy.mean() + y0), horizontal=bool(horizontal))
            stats.append(st)
    M1 |= M2


def _gray(img):
    return img.mean(-1) if img.ndim == 3 else img


def _seam_stats(I1, I2, C, ov, alpha, t, a, b, horizontal):
    """Ghosting and seam visibility in one overlap.

    ghost_px      pixels where both frames contribute (0.05 < alpha < 0.95) but disagree by more
                  than 25 grey levels (of 0-255): there a misaligned structure appears twice
    mean_absdiff  mean |I1 - I2| over the overlap (misalignment + exposure difference)
    seam_jump     mean |C(m+1) - C(m-1)| across the centre line m, divided by the same quantity
                  for I1 and I2 there: about 1 means no visible step, above 1 a visible seam
                  (a proxy for seam visibility, measured two pixels across the centre line)
    """
    g1, g2, gc = _gray(I1), _gray(I2), _gray(C)
    diff = np.abs(g1 - g2)
    mix = ov & (alpha > 0.05) & (alpha < 0.95)
    ghost = int((mix & (diff > 25.0)).sum())
    if not horizontal:
        g1, g2, gc, ov2 = g1.T, g2.T, gc.T, ov.T
        tt, aa, bb = t.T, a.T, b.T
    else:
        ov2, tt, aa, bb = ov, t, a, b
    rows = np.nonzero(ov2.any(1))[0]
    jumps, base = [], []
    for r in rows:
        cols = np.nonzero(ov2[r])[0]
        if len(cols) < 3:
            continue
        m = 0.5 * (aa[r, 0] + bb[r, 0])
        k = cols[np.argmin(np.abs(tt[r, cols] - m))]
        if k - 1 < cols.min() or k + 1 > cols.max():
            continue
        jumps.append(abs(gc[r, k + 1] - gc[r, k - 1]))
        base.append(0.5 * (abs(g1[r, k + 1] - g1[r, k - 1]) + abs(g2[r, k + 1] - g2[r, k - 1])))
    sj = float(np.mean(jumps) / max(np.mean(base), 1e-6)) if jumps else float("nan")
    return {"overlap_px": int(ov.sum()), "ghost_px": ghost,
            "mean_absdiff": float(diff[ov].mean()), "seam_jump": sj}


def composite(layers, canvas_wh, band="full", order=None, channels=3):
    """Blend all layers. Returns (image float32 (H, W, C), mask, per-seam stats)."""
    W, H = canvas_wh
    canvas = np.zeros((H, W, channels), np.float32)
    cmask = np.zeros((H, W), bool)
    stats = []
    for i in (order if order is not None else range(len(layers))):
        add_layer(canvas, cmask, layers[i], band, stats)
    return canvas, cmask, stats
