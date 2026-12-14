"""Homography by the DLT (A h = 0) inside RANSAC (lecture 7, slides 38-63).

Conventions: H maps points of the first image p = (x, y) to the second, q ~ H p.
"""
import numpy as np


def apply(H, p):
    """Apply H to (N, 2) points. Points that land at w <= 0 (behind the camera) get NaN."""
    p = np.asarray(p, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ H.T
    w = q[:, 2:3]
    out = q[:, :2] / np.where(np.abs(w) < 1e-15, 1e-15, w)
    out[w[:, 0] <= 0] = np.nan
    return out


def normalizing_transform(p):
    """Similarity T with T p centred at the origin, mean distance sqrt(2) (Hartley 1997)."""
    c = p.mean(0)
    d = np.sqrt(((p - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])


def build_A(p, q):
    """The 2n x 9 matrix of lecture 7, slide 41: two rows per correspondence."""
    x, y = p[:, 0], p[:, 1]
    u, v = q[:, 0], q[:, 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([x, y, o, z, z, z, -u * x, -u * y, -u], 1)
    r2 = np.stack([z, z, z, x, y, o, -v * x, -v * y, -v], 1)
    return np.concatenate([r1, r2], 0)


def dlt(p, q, normalize=True, solver="svd"):
    """H from n >= 4 correspondences.

    solver='eig': h = eigenvector of A^T A with the smallest eigenvalue (as on the slide).
    solver='svd': h = last right singular vector of A (same vector, without squaring the
                  condition number of A).
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if normalize:
        Tp, Tq = normalizing_transform(p), normalizing_transform(q)
        pn = (np.c_[p, np.ones(len(p))] @ Tp.T)[:, :2]
        qn = (np.c_[q, np.ones(len(q))] @ Tq.T)[:, :2]
    else:
        pn, qn = p, q
    A = build_A(pn, qn)
    if solver == "eig":
        w, V = np.linalg.eigh(A.T @ A)
        h = V[:, 0]
    else:
        _, _, Vt = np.linalg.svd(A)
        h = Vt[-1]
    H = h.reshape(3, 3)
    if normalize:
        H = np.linalg.inv(Tq) @ H @ Tp
    return fix_scale(H)


def fix_scale(H):
    """Scale H so that H[2, 2] = 1 when possible (otherwise unit Frobenius norm)."""
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    return H / np.linalg.norm(H)


def transfer_error(H, p, q):
    """|H p - q| per correspondence (forward transfer distance in pixels of the second image)."""
    e = np.linalg.norm(apply(H, p) - q, axis=1)
    return np.where(np.isnan(e), np.inf, e)


def _degenerate(p):
    """True if any three of the four sample points are (nearly) collinear."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b = p[j] - p[i], p[k] - p[i]
        if abs(a[0] * b[1] - a[1] * b[0]) < 1e-6 * (np.dot(a, a) + np.dot(b, b) + 1e-12):
            return True
    return False


def iterations_needed(inlier_ratio, s=4, p=0.99):
    """N = log(1 - p) / log(1 - w^s): iterations so that one all-inlier sample appears w.p. p."""
    w = float(inlier_ratio)
    if w >= 1:
        return 1
    if w <= 0:
        return float("inf")
    return float(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def ransac(p, q, n_iter=1000, tau=3.0, refit=True, normalize=True, solver="svd", rng=None,
           refit_rounds=3):
    """RANSAC for H (lecture 7, slide 52): sample 4, fit by DLT, count |Hp - q| < tau.

    refit=True re-estimates H by the DLT on all inliers of the best sample (and repeats with the
    new inlier set a few times), because the best 4-point sample is not the best homography.
    Returns dict(H, inliers, H_sample, n_inliers, best_iter, first_good_iter).
      best_iter        iteration at which the final best sample was drawn
      first_good_iter  first iteration whose inlier count reached 95% of the final maximum
    """
    rng = np.random.default_rng(rng)
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    n = len(p)
    res = {"H": None, "H_sample": None, "inliers": np.zeros(n, bool), "n_inliers": 0,
           "best_iter": -1, "first_good_iter": -1, "counts": []}
    if n < 4:
        return res
    best, best_H, best_it = -1, None, -1
    counts = np.zeros(n_iter, int)
    for it in range(n_iter):
        s = rng.choice(n, 4, replace=False)
        if _degenerate(p[s]) or _degenerate(q[s]):
            counts[it] = counts[it - 1] if it else 0
            continue
        try:
            H = dlt(p[s], q[s], normalize=normalize, solver=solver)
        except np.linalg.LinAlgError:
            continue
        inl = transfer_error(H, p, q) < tau
        c = int(inl.sum())
        counts[it] = c
        if c > best:
            best, best_H, best_it = c, H, it
    if best_H is None:
        return res
    inl = transfer_error(best_H, p, q) < tau
    H = best_H
    if refit and inl.sum() >= 4:
        for _ in range(refit_rounds):
            H_new = dlt(p[inl], q[inl], normalize=normalize, solver=solver)
            inl_new = transfer_error(H_new, p, q) < tau
            if inl_new.sum() < 4:
                break
            H, same = H_new, np.array_equal(inl_new, inl)
            inl = inl_new
            if same:
                break
    running = np.maximum.accumulate(counts)
    good = np.nonzero(running >= 0.95 * best)[0]
    res.update(H=H, H_sample=best_H, inliers=inl, n_inliers=int(inl.sum()), best_iter=best_it,
               first_good_iter=int(good[0]) + 1 if len(good) else -1, counts=counts)
    return res


def reprojection_error(H, pts):
    """Mean |H (x, y) - (x', y')| over check points given as rows [x, y, x', y']."""
    pts = np.asarray(pts, np.float64)
    e = transfer_error(H, pts[:, :2], pts[:, 2:])
    return float(e.mean())
