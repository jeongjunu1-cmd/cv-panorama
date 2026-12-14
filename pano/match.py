"""Nearest-neighbour matching with Lowe's ratio test (lecture 6, slide 95)."""
import numpy as np


def _two_nearest(da, db, chunk=2048):
    """For each row of da: indices and Euclidean distances of its two nearest rows of db."""
    da = da.astype(np.float64)
    db = db.astype(np.float64)
    nb = (db ** 2).sum(1)
    idx = np.zeros((len(da), 2), int)
    dist = np.full((len(da), 2), np.inf)
    for s in range(0, len(da), chunk):
        a = da[s:s + chunk]
        d2 = (a ** 2).sum(1)[:, None] + nb[None] - 2 * a @ db.T     # |a - b|^2
        d2 = np.maximum(d2, 0)
        if db.shape[0] >= 2:
            part = np.argpartition(d2, 1, axis=1)[:, :2]
            pd = np.take_along_axis(d2, part, 1)
            order = np.argsort(pd, 1)
            idx[s:s + chunk] = np.take_along_axis(part, order, 1)
            dist[s:s + chunk] = np.sqrt(np.take_along_axis(pd, order, 1))
        elif db.shape[0] == 1:
            idx[s:s + chunk, 0] = 0
            dist[s:s + chunk, 0] = np.sqrt(d2[:, 0])
    return idx, dist


def match(da, db, ratio=0.75):
    """Match descriptors of image A to image B.

    ratio=None (or 0) turns the ratio test off: every A key-point keeps its nearest neighbour.
    Returns (K, 2) int array of (index in A, index in B) and the (K,) ratio values d1/d2.
    """
    if len(da) == 0 or len(db) == 0:
        return np.zeros((0, 2), int), np.zeros(0)
    idx, dist = _two_nearest(da, db)
    r = dist[:, 0] / np.maximum(dist[:, 1], 1e-12)
    keep = np.ones(len(da), bool) if not ratio else (r < ratio)
    a = np.nonzero(keep)[0]
    return np.stack([a, idx[keep, 0]], 1), r[keep]
