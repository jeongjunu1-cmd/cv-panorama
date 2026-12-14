"""Key-point detection (Harris, SIFT/DoG) and the SIFT descriptor, written in NumPy.

`SiftConfig()` with every switch off is the version described in Lecture 6 (slides 76-91):
  * Gaussian scale space, octaves made by halving, DoG, 26-neighbour extrema, contrast threshold
  * dominant orientation = peak of a 36-bin (10 deg) gradient-magnitude histogram in a 16x16 window
  * 16x16 window turned to that orientation, 4x4 cells x 8 bins (45 deg), hard binning
  * the 128-vector normalised to unit length
Each switch adds one improvement for experiment E1b; IMPROVEMENTS lists them with sources.

Key-points are kept as a dict of equal-length arrays:
  x, y    position in the input image (pixel centres at integers)
  oct     octave index in the pyramid (octave 0 is the doubled image when upsample=True)
  u, v    position in that octave's pixel grid
  layer   (fractional) level inside the octave, sig = sigma0 * 2**(layer / n_scales)
  sig     blur in octave pixels; scale = blur in input pixels
  resp    detector response;  ang = orientation in radians (image axes: x right, y down)
"""
from dataclasses import dataclass, asdict, replace
import numpy as np

from .filters import gaussian_blur, central_diff, sobel, downsample2, upsample2, bilinear


# ------------------------------------------------------------------------------------------------
# configuration
# ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SiftConfig:
    n_scales: int = 3            # s: intervals per octave (s + 3 Gaussian images per octave)
    sigma0: float = 1.6          # blur of the first level of every octave
    in_blur: float = 0.5         # blur assumed to be in the camera image already
    n_octaves: int = 0           # 0 = as many as fit (smallest side >= 16 px)
    contrast: float = 0.015      # |DoG| threshold, image in [0, 1]
    border: int = 5              # extrema closer than this to the border are ignored
    # --- detector improvements -----------------------------------------------------------------
    upsample: bool = False       # double the image before the first octave (Lowe 2004, 3.3)
    subpixel: bool = False       # quadratic fit of DoG in (x, y, sigma) (Lowe 2004, 4; Brown & Lowe 2002)
    edge: bool = False           # reject edge responses, tr(H)^2/det(H) < (r+1)^2/r (Lowe 2004, 4.1)
    edge_r: float = 10.0
    # --- orientation improvements ---------------------------------------------------------------
    ori_gauss: bool = False      # window radius 3*1.5*sigma, Gaussian weight 1.5*sigma (Lowe 2004, 5)
    ori_interp: bool = False     # smooth the histogram, parabola through the peak (Lowe 2004, 5)
    multi_ori: bool = False      # extra key-point for every peak >= 80% of the max (Lowe 2004, 5)
    # --- descriptor improvements ----------------------------------------------------------------
    desc_scale: bool = False     # window width 12*sigma instead of 16 octave pixels (Lowe 2004, 6.1)
    desc_gauss: bool = False     # Gaussian weight, sigma = half the window width (Lowe 2004, 6.1)
    desc_trilinear: bool = False # soft binning in x, y and orientation (Lowe 2004, 6.1)
    desc_clip: bool = False      # clip at 0.2 and renormalise (Lowe 2004, 6.1)
    rootsift: bool = False       # L1-normalise, square root (Arandjelovic & Zisserman, CVPR 2012)
    # --- Harris ---------------------------------------------------------------------------------
    harris_sigma_d: float = 1.0  # derivative scale (blur before Sobel)
    harris_sigma_i: float = 2.0  # integration scale (Gaussian window w in M)
    harris_k: float = 0.05       # R = det M - k tr(M)^2, lecture: 0.04-0.06
    harris_thr: float = 0.001    # keep R > thr * max R
    harris_nms: int = 3          # non-maximum suppression radius in pixels
    max_kp: int = 0              # 0 = keep all; otherwise strongest max_kp key-points

    def key(self):
        return tuple(sorted(asdict(self).items()))


# The improvements of E1b, in the default order they are added. name -> (fields, short label, source)
IMPROVEMENTS = [
    ("desc_scale", ("desc_scale",), "window width follows the key-point scale",
     "Lowe 2004, Sec. 6.1"),
    ("ori_interp", ("ori_gauss", "ori_interp"), "Gaussian-weighted orientation histogram, smoothed, parabolic peak",
     "Lowe 2004, Sec. 5"),
    ("multi_ori", ("multi_ori",), "extra key-point per secondary orientation peak (>=80%)",
     "Lowe 2004, Sec. 5"),
    ("desc_gauss", ("desc_gauss",), "Gaussian weighting inside the descriptor window",
     "Lowe 2004, Sec. 6.1"),
    ("trilinear", ("desc_trilinear",), "trilinear (soft) binning in x, y, orientation",
     "Lowe 2004, Sec. 6.1"),
    ("clip", ("desc_clip",), "clip descriptor entries at 0.2 and renormalise",
     "Lowe 2004, Sec. 6.1"),
    ("subpixel", ("subpixel",), "sub-pixel / sub-scale localisation by a quadratic fit",
     "Lowe 2004, Sec. 4; Brown & Lowe 2002"),
    ("edge", ("edge",), "reject edge-like DoG extrema (Hessian ratio, r = 10)",
     "Lowe 2004, Sec. 4.1"),
    ("upsample", ("upsample",), "double the image before the first octave",
     "Lowe 2004, Sec. 3.3"),
    ("rootsift", ("rootsift",), "RootSIFT (Hellinger kernel)",
     "Arandjelovic & Zisserman, CVPR 2012"),
]
IMPROVEMENT_NAMES = [n for n, *_ in IMPROVEMENTS]


def with_improvements(names, base=None):
    """SiftConfig with the improvements `names` switched on (others as in `base`)."""
    cfg = base or SiftConfig()
    table = {n: f for n, f, *_ in IMPROVEMENTS}
    upd = {}
    for n in names:
        for f in table[n]:
            upd[f] = True
    return replace(cfg, **upd)


def without_improvement(cfg, name):
    table = {n: f for n, f, *_ in IMPROVEMENTS}
    return replace(cfg, **{f: False for f in table[name]})


LECTURE = SiftConfig()
# FINAL is what the pipeline uses by default (E1a, E2-E9, panorama) and the starting point of the
# E1b ablation. Project decision (2026-12-14), from the E1b table: keep the improvements that raised
# the number of correct matches on the six test copies (1.5/2/3x down-scaling, 15/30/90 deg rotation).
# Left out: desc_gauss (-49) and clip (-9), changes within noise; subpixel (-1152) and edge (-1360),
# which raise precision but cost many correct matches. The deltas depend on the order of addition,
# so the leave-one-out ablation from this set is the evidence for keeping each one.
FINAL_IMPROVEMENTS = ["desc_scale", "ori_interp", "multi_ori", "trilinear", "upsample", "rootsift"]
FINAL = with_improvements(FINAL_IMPROVEMENTS)
PRESETS = {"lecture": LECTURE, "final": FINAL}


# ------------------------------------------------------------------------------------------------
# scale space
# ------------------------------------------------------------------------------------------------
class ScaleSpace:
    """Gaussian pyramid and DoG for one image (gray, float in [0, 1])."""

    def __init__(self, gray, cfg):
        self.cfg = cfg
        s = cfg.n_scales
        self.k = 2.0 ** (1.0 / s)
        img = gray.astype(np.float32)              # float32 halves the cost of the blurs
        in_blur = cfg.in_blur
        self.up = 1 if cfg.upsample else 0
        if cfg.upsample:
            img = upsample2(img).astype(np.float32)
            in_blur *= 2.0
        n_oct = cfg.n_octaves or max(2, int(np.log2(min(img.shape))) - 3)
        base = gaussian_blur(img, np.sqrt(max(cfg.sigma0 ** 2 - in_blur ** 2, 0.01)))
        # total blur of level i (octave pixels): sigma0 * k^i; increments between levels:
        sig = [cfg.sigma0 * self.k ** i for i in range(s + 3)]
        inc = [0.0] + [np.sqrt(sig[i] ** 2 - sig[i - 1] ** 2) for i in range(1, s + 3)]
        self.gauss, self.dog = [], []
        for o in range(n_oct):
            levels = [base]
            for i in range(1, s + 3):
                levels.append(gaussian_blur(levels[-1], inc[i]))
            g = np.stack(levels)
            self.gauss.append(g)
            self.dog.append(g[1:] - g[:-1])
            base = downsample2(g[s])
            if min(base.shape) < 16:
                break
        self._grad = {}

    def octave_factor(self, o):
        """Input-image pixels per octave pixel."""
        return 2.0 ** (o - self.up)

    def grad(self, o, lvl):
        key = (o, lvl)
        if key not in self._grad:
            self._grad[key] = central_diff(self.gauss[o][lvl])
        return self._grad[key]


# ------------------------------------------------------------------------------------------------
# detectors
# ------------------------------------------------------------------------------------------------
def _shift(a, dz, dy, dx):
    """View of a 3-D array shifted by (dz, dy, dx), interior only (caller crops)."""
    Z, H, W = a.shape
    return a[1 + dz:Z - 1 + dz, 1 + dy:H - 1 + dy, 1 + dx:W - 1 + dx]


def _extrema(D, thr):
    """26-neighbour strict extrema of D (L, H, W) with |D| > thr. Returns (l, y, x) indices."""
    c = D[1:-1, 1:-1, 1:-1]
    mx = np.full(c.shape, -np.inf)
    mn = np.full(c.shape, np.inf)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                v = _shift(D, dz, dy, dx)
                np.maximum(mx, v, out=mx)
                np.minimum(mn, v, out=mn)
    is_ext = ((c > mx) | (c < mn)) & (np.abs(c) > thr)
    l, y, x = np.nonzero(is_ext)
    return l + 1, y + 1, x + 1


def _derivs(D, l, y, x):
    """Gradient (3,) and Hessian (3, 3) of D at integer (l, y, x) for many points, order (x, y, s)."""
    v = D[l, y, x]
    dx = 0.5 * (D[l, y, x + 1] - D[l, y, x - 1])
    dy = 0.5 * (D[l, y + 1, x] - D[l, y - 1, x])
    ds = 0.5 * (D[l + 1, y, x] - D[l - 1, y, x])
    dxx = D[l, y, x + 1] + D[l, y, x - 1] - 2 * v
    dyy = D[l, y + 1, x] + D[l, y - 1, x] - 2 * v
    dss = D[l + 1, y, x] + D[l - 1, y, x] - 2 * v
    dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1] - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
    dxs = 0.25 * (D[l + 1, y, x + 1] - D[l + 1, y, x - 1] - D[l - 1, y, x + 1] + D[l - 1, y, x - 1])
    dys = 0.25 * (D[l + 1, y + 1, x] - D[l + 1, y - 1, x] - D[l - 1, y + 1, x] + D[l - 1, y - 1, x])
    g = np.stack([dx, dy, ds], 1)
    H = np.stack([np.stack([dxx, dxy, dxs], 1),
                  np.stack([dxy, dyy, dys], 1),
                  np.stack([dxs, dys, dss], 1)], 1)
    return v, g, H


def _refine(D, l, y, x, cfg, n_iter=5):
    """Quadratic (Taylor) refinement of extrema. Returns kept points and their offsets/values."""
    L, Hh, Ww = D.shape
    b = cfg.border
    l, y, x = l.copy(), y.copy(), x.copy()
    alive = np.ones(len(l), bool)
    done = np.zeros(len(l), bool)
    off = np.zeros((len(l), 3))
    val = D[l, y, x].copy()
    for _ in range(n_iter):
        idx = np.nonzero(alive & ~done)[0]
        if len(idx) == 0:
            break
        v, g, H = _derivs(D, l[idx], y[idx], x[idx])
        det = np.linalg.det(H)
        ok = np.abs(det) > 1e-12
        o = np.zeros((len(idx), 3))
        o[ok] = -np.linalg.solve(H[ok], g[ok][..., None])[..., 0]
        alive[idx[~ok]] = False
        small = np.all(np.abs(o) < 0.5, 1) & ok
        sel = idx[small]
        off[sel] = o[small]
        val[sel] = v[small] + 0.5 * np.sum(g[small] * o[small], 1)
        done[sel] = True
        mv = idx[~small & ok]
        if len(mv):
            step = np.round(o[~small & ok]).astype(int)
            x[mv] += step[:, 0]
            y[mv] += step[:, 1]
            l[mv] += step[:, 2]
            out = (l[mv] < 1) | (l[mv] > L - 2) | (y[mv] < b) | (y[mv] >= Hh - b) | (x[mv] < b) | (x[mv] >= Ww - b)
            alive[mv[out]] = False
    keep = alive & done
    return l[keep], y[keep], x[keep], off[keep], val[keep]


def _edge_ok(D, l, y, x, r):
    v = D[l, y, x]
    dxx = D[l, y, x + 1] + D[l, y, x - 1] - 2 * v
    dyy = D[l, y + 1, x] + D[l, y - 1, x] - 2 * v
    dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1] - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
    tr, det = dxx + dyy, dxx * dyy - dxy ** 2
    return (det > 0) & (tr ** 2 * r < (r + 1) ** 2 * det)


def detect_sift(ss):
    """DoG extrema over all octaves. Returns a key-point dict."""
    cfg = ss.cfg
    out = {k: [] for k in ("x", "y", "oct", "u", "v", "layer", "sig", "scale", "resp")}
    for o, D in enumerate(ss.dog):
        thr = 0.5 * cfg.contrast if cfg.subpixel else cfg.contrast
        l, y, x = _extrema(D, thr)
        b = cfg.border
        inside = (y >= b) & (y < D.shape[1] - b) & (x >= b) & (x < D.shape[2] - b)
        l, y, x = l[inside], y[inside], x[inside]
        if cfg.subpixel:
            l, y, x, off, val = _refine(D, l, y, x, cfg)
            keep = np.abs(val) >= cfg.contrast
            l, y, x, off, val = l[keep], y[keep], x[keep], off[keep], val[keep]
        else:
            off = np.zeros((len(l), 3))
            val = D[l, y, x]
        if cfg.edge:
            keep = _edge_ok(D, l, y, x, cfg.edge_r)
            l, y, x, off, val = l[keep], y[keep], x[keep], off[keep], val[keep]
        u = x + off[:, 0]
        v = y + off[:, 1]
        layer = l + off[:, 2]
        sig = cfg.sigma0 * 2.0 ** (layer / cfg.n_scales)
        f = ss.octave_factor(o)
        out["x"].append(u * f); out["y"].append(v * f)
        out["oct"].append(np.full(len(u), o)); out["u"].append(u); out["v"].append(v)
        out["layer"].append(layer); out["sig"].append(sig); out["scale"].append(sig * f)
        out["resp"].append(np.abs(val))
    kp = {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}
    kp["oct"] = kp["oct"].astype(int)
    return _limit(kp, cfg.max_kp)


def harris_response(gray, cfg):
    """R = det M - k tr(M)^2 with Sobel derivatives and a Gaussian window (lecture 6, slide 53)."""
    g = gaussian_blur(gray.astype(np.float64), cfg.harris_sigma_d)
    ix, iy = sobel(g)
    sxx = gaussian_blur(ix * ix, cfg.harris_sigma_i)
    syy = gaussian_blur(iy * iy, cfg.harris_sigma_i)
    sxy = gaussian_blur(ix * iy, cfg.harris_sigma_i)
    return sxx * syy - sxy ** 2 - cfg.harris_k * (sxx + syy) ** 2


def detect_harris(gray, ss):
    """Harris corners at one fixed scale, placed in the pyramid at the input resolution, level 0."""
    cfg = ss.cfg
    R = harris_response(gray, cfg)
    r = cfg.harris_nms
    p = np.pad(R, r, mode="constant", constant_values=-np.inf)
    mx = np.full(R.shape, -np.inf)
    H, W = R.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == dx == 0:
                continue
            np.maximum(mx, p[r + dy:r + dy + H, r + dx:r + dx + W], out=mx)
    b = max(cfg.border, 8)
    mask = (R > mx) & (R > cfg.harris_thr * R.max())
    mask[:b] = mask[-b:] = False
    mask[:, :b] = mask[:, -b:] = False
    y, x = np.nonzero(mask)
    o = ss.up                                   # octave whose grid is the input grid
    n = len(x)
    kp = {"x": x.astype(float), "y": y.astype(float), "oct": np.full(n, o), "u": x.astype(float),
          "v": y.astype(float), "layer": np.zeros(n), "sig": np.full(n, cfg.sigma0),
          "scale": np.full(n, cfg.sigma0), "resp": R[y, x]}
    return _limit(kp, cfg.max_kp)


def _limit(kp, max_kp):
    if max_kp and len(kp["x"]) > max_kp:
        idx = np.argsort(-kp["resp"])[:max_kp]
        kp = {k: v[idx] for k, v in kp.items()}
    return kp


def _take(kp, idx):
    return {k: v[idx] for k, v in kp.items()}


# ------------------------------------------------------------------------------------------------
# orientation
# ------------------------------------------------------------------------------------------------
def _groups(kp, ss):
    """Indices of key-points grouped by the Gaussian level they are described at."""
    lvl = np.clip(np.round(kp["layer"]).astype(int), 0, ss.cfg.n_scales + 2)
    keys = kp["oct"] * 100 + lvl
    for key in np.unique(keys):
        yield int(key // 100), int(key % 100), np.nonzero(keys == key)[0]


def assign_orientations(ss, kp):
    """Add `ang`; with multi_ori, key-points with several peaks are duplicated."""
    cfg = ss.cfg
    nb = 36
    new_idx, new_ang = [], []
    for o, lvl, idx in _groups(kp, ss):
        gx, gy = ss.grad(o, lvl)
        H, W = gx.shape
        u, v, sig = kp["u"][idx], kp["v"][idx], kp["sig"][idx]
        if cfg.ori_gauss:
            rad = np.round(3 * 1.5 * sig).astype(int)
            R = int(rad.max())
            off = np.arange(-R, R + 1)
        else:                                       # lecture: a 16x16 window, uniform weights
            rad = np.full(len(idx), 8)
            R = 8
            off = np.arange(-8, 8)
        ox, oy = np.meshgrid(off, off)
        ox, oy = ox.ravel(), oy.ravel()
        cx = np.round(u).astype(int)[:, None] + ox[None]
        cy = np.round(v).astype(int)[:, None] + oy[None]
        inb = (cx >= 0) & (cx < W) & (cy >= 0) & (cy < H)
        inb &= (np.abs(ox)[None] <= rad[:, None]) & (np.abs(oy)[None] <= rad[:, None])
        cxc, cyc = np.clip(cx, 0, W - 1), np.clip(cy, 0, H - 1)
        dx, dy = gx[cyc, cxc], gy[cyc, cxc]
        mag = np.hypot(dx, dy) * inb
        if cfg.ori_gauss:
            sw = 1.5 * sig[:, None]
            mag = mag * np.exp(-((cx - u[:, None]) ** 2 + (cy - v[:, None]) ** 2) / (2 * sw ** 2))
        ang = np.mod(np.arctan2(dy, dx), 2 * np.pi)
        b = np.minimum((ang * nb / (2 * np.pi)).astype(int), nb - 1)
        hist = np.zeros((len(idx), nb))
        np.add.at(hist, (np.repeat(np.arange(len(idx)), b.shape[1]), b.ravel()), mag.ravel())
        if cfg.ori_interp:                          # smooth with [1 4 6 4 1]/16, circularly
            k = np.array([1, 4, 6, 4, 1]) / 16.0
            hist = sum(w * np.roll(hist, s, 1) for w, s in zip(k, (-2, -1, 0, 1, 2)))
        left, right = np.roll(hist, 1, 1), np.roll(hist, -1, 1)
        hmax = hist.max(1, keepdims=True)
        if cfg.multi_ori:
            peaks = (hist > left) & (hist > right) & (hist >= 0.8 * hmax)
        else:
            peaks = np.zeros_like(hist, bool)
            peaks[np.arange(len(idx)), hist.argmax(1)] = True
        r_, c_ = np.nonzero(peaks)
        if cfg.ori_interp:
            l_, m_, rr = left[r_, c_], hist[r_, c_], right[r_, c_]
            den = l_ - 2 * m_ + rr
            d = np.where(np.abs(den) > 1e-12, 0.5 * (l_ - rr) / den, 0.0)
        else:
            d = np.zeros(len(c_))
        theta = (c_ + 0.5 + d) * 2 * np.pi / nb      # bin centre (+ parabola offset)
        new_idx.append(idx[r_])
        new_ang.append(np.mod(theta, 2 * np.pi))
    if not new_idx:
        out = dict(kp); out["ang"] = np.zeros(0); return out
    idx = np.concatenate(new_idx)
    out = _take(kp, idx)
    out["ang"] = np.concatenate(new_ang)
    return out


# ------------------------------------------------------------------------------------------------
# descriptor
# ------------------------------------------------------------------------------------------------
def describe(ss, kp):
    """128-D SIFT descriptors for key-points that already have `ang`. Returns float32 (N, 128)."""
    cfg = ss.cfg
    N = len(kp["x"])
    desc = np.zeros((N, 4, 4, 8))
    i = np.arange(16)
    si, sj = np.meshgrid(i, i)                      # si: column (x), sj: row (y) of the 16x16 grid
    si, sj = si.ravel(), sj.ravel()
    for o, lvl, idx in _groups(kp, ss):
        gx, gy = ss.grad(o, lvl)
        u, v, th, sig = kp["u"][idx], kp["v"][idx], kp["ang"][idx], kp["sig"][idx]
        spacing = 0.75 * sig if cfg.desc_scale else np.ones(len(idx))   # 16 samples cover 12 sigma
        ox = (si - 7.5)[None] * spacing[:, None]
        oy = (sj - 7.5)[None] * spacing[:, None]
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        px = u[:, None] + c * ox - s * oy
        py = v[:, None] + s * ox + c * oy
        dx, ok = bilinear(gx, px, py, return_mask=True)
        dy = bilinear(gy, px, py)
        mag = np.hypot(dx, dy) * ok
        if cfg.desc_gauss:
            sw = 8.0 * spacing[:, None]             # half the window width
            mag = mag * np.exp(-(ox ** 2 + oy ** 2) / (2 * sw ** 2))
        rel = np.mod(np.arctan2(dy, dx) - th[:, None], 2 * np.pi)
        n = len(idx)
        rows = np.repeat(np.arange(n), 256)
        if cfg.desc_trilinear:
            cx = np.broadcast_to((si + 0.5) / 4.0 - 0.5, (n, 256))
            cy = np.broadcast_to((sj + 0.5) / 4.0 - 0.5, (n, 256))
            ob = rel * 8 / (2 * np.pi) - 0.5
            x0, y0, b0 = np.floor(cx).astype(int), np.floor(cy).astype(int), np.floor(ob).astype(int)
            fx, fy, fb = cx - x0, cy - y0, ob - b0
            sub = np.zeros((n, 4, 4, 8))
            for ddx in (0, 1):
                wx = fx if ddx else 1 - fx
                xx = x0 + ddx
                for ddy in (0, 1):
                    wy = fy if ddy else 1 - fy
                    yy = y0 + ddy
                    okc = (xx >= 0) & (xx < 4) & (yy >= 0) & (yy < 4)
                    for ddb in (0, 1):
                        wb = fb if ddb else 1 - fb
                        bb = np.mod(b0 + ddb, 8)
                        w = (mag * wx * wy * wb * okc).ravel()
                        np.add.at(sub, (rows, np.clip(yy, 0, 3).ravel(), np.clip(xx, 0, 3).ravel(), bb.ravel()), w)
            desc[idx] = sub
        else:                                       # lecture: hard binning
            cxi = np.broadcast_to(si // 4, (n, 256)).ravel()
            cyi = np.broadcast_to(sj // 4, (n, 256)).ravel()
            b = np.minimum((rel * 8 / (2 * np.pi)).astype(int), 7).ravel()
            sub = np.zeros((n, 4, 4, 8))
            np.add.at(sub, (rows, cyi, cxi, b), mag.ravel())
            desc[idx] = sub
    d = desc.reshape(N, 128)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    if cfg.desc_clip:
        d = np.minimum(d, 0.2)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    if cfg.rootsift:
        d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-12))
    return d.astype(np.float32)


# ------------------------------------------------------------------------------------------------
# entry point
# ------------------------------------------------------------------------------------------------
def to_gray01(img):
    """uint8 gray or BGR image -> float gray in [0, 1]."""
    if img.ndim == 3:
        import cv2                                   # colour conversion is allowed
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float64)
    return img / 255.0 if img.max() > 1.5 else img


def extract(img, cfg=FINAL, detector="sift"):
    """Detect, orient and describe. Returns dict(xy=(N, 2), desc=(N, 128), kp=key-point dict)."""
    gray = to_gray01(img)
    ss = ScaleSpace(gray, cfg)
    kp = detect_sift(ss) if detector == "sift" else detect_harris(gray, ss)
    kp = assign_orientations(ss, kp)
    desc = describe(ss, kp) if len(kp["x"]) else np.zeros((0, 128), np.float32)
    return {"xy": np.stack([kp["x"], kp["y"]], 1) if len(kp["x"]) else np.zeros((0, 2)),
            "desc": desc, "kp": kp}
