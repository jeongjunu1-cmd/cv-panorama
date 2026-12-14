"""The whole pipeline, one function per step, plus file I/O and a feature cache.

    detect + describe   features.extract           (Harris / SIFT detector, SIFT descriptor)
    match               match.match                (nearest neighbour + ratio test)
    homography          homography.ransac / dlt    (DLT inside RANSAC)
    chain               chain.chain                (pairwise H -> reference frame)
    warp                warp.warp                  (inverse / forward, bilinear / nearest)
    blend               blend.composite            (alpha map over the overlap)
"""
import glob, hashlib, json, os, pickle
import numpy as np
import cv2

from . import features as F
from .match import match
from .homography import ransac
from .chain import chain, canvas, orient
from .warp import warp
from .blend import composite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")


# ------------------------------------------------------------------------------------------------
# I/O (cv2.imread/imwrite cannot open non-ASCII Windows paths, so go through numpy buffers)
# ------------------------------------------------------------------------------------------------
def imread(path, gray=False):
    buf = np.fromfile(path, np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return img


def imwrite(path, img):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, np.clip(img, 0, 255).astype(np.uint8))
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(path)


def list_frames(folder):
    files = sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))
    if not files:
        raise FileNotFoundError(f"no frame_*.jpg/png in {folder} (run extract_frames.py first)")
    return files


def load_checkpoints(path):
    """{"0-1": [[x, y, x', y'], ...], ...} -> {(0, 1): (5, 4) array}"""
    if not path or not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    for k, v in d.items():
        i, j = (int(s) for s in k.split("-"))
        if len(v):
            out[(i, j)] = np.asarray(v, np.float64)
    return out


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, float) and not np.isfinite(o):
            return None
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, tuple):
            return list(o)
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=conv, ensure_ascii=False)


# ------------------------------------------------------------------------------------------------
# step 1-2: detection and description (cached on disk, keyed by file, settings and detector)
# ------------------------------------------------------------------------------------------------
def features(path_or_img, cfg=F.FINAL, detector="sift", use_cache=True, tag=None):
    if isinstance(path_or_img, str):
        st = os.stat(path_or_img)
        ident = f"{os.path.abspath(path_or_img)}|{st.st_mtime_ns}|{st.st_size}"
        img = None
    else:
        img = path_or_img
        ident = f"array|{tag}|{hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()}"
    key = hashlib.sha1(f"{ident}|{detector}|{cfg.key()}".encode()).hexdigest()
    fn = os.path.join(CACHE, key + ".pkl")
    if use_cache and os.path.exists(fn):
        with open(fn, "rb") as f:
            return pickle.load(f)
    if img is None:
        img = imread(path_or_img, gray=True)
    out = F.extract(img, cfg, detector)
    if use_cache:
        os.makedirs(CACHE, exist_ok=True)
        with open(fn, "wb") as f:
            pickle.dump(out, f)
    return out


# ------------------------------------------------------------------------------------------------
# step 3-4: matching and homography for each adjacent pair
# ------------------------------------------------------------------------------------------------
def estimate_pair(fa, fb, ratio=0.75, n_iter=1000, tau=3.0, refit=True, normalize=True,
                  solver="svd", seed=0):
    m, r = match(fa["desc"], fb["desc"], ratio)
    p, q = fa["xy"][m[:, 0]], fb["xy"][m[:, 1]]
    res = ransac(p, q, n_iter=n_iter, tau=tau, refit=refit, normalize=normalize, solver=solver, rng=seed)
    res.update(matches=m, ratios=r, p=p, q=q, n_matches=len(m),
               inlier_ratio=res["n_inliers"] / max(len(m), 1))
    return res


def estimate_all(feats, **kw):
    pairs = []
    for i in range(len(feats) - 1):
        pr = estimate_pair(feats[i], feats[i + 1], **kw)
        if pr["H"] is None:
            raise RuntimeError(f"pair {i}-{i + 1}: no homography (only {pr['n_matches']} matches)")
        pairs.append(pr)
    return pairs


# ------------------------------------------------------------------------------------------------
# step 5-7: chaining, warping, blending
# ------------------------------------------------------------------------------------------------
def render(imgs, pair_H, ref, method="inverse", interp="bilinear", band="full", scale=1.0,
           max_side=12000):
    """Warp every frame into the reference frame and blend. Returns a dict with the panorama."""
    sizes = [(im.shape[1], im.shape[0]) for im in imgs]
    Hs = [orient(h, *s) for h, s in zip(chain(pair_H, ref), sizes)]
    S = np.diag([scale, scale, 1.0])
    Hs_s = [S @ h for h in Hs]
    w0, h0 = sizes[ref]
    T, wh, clipped = canvas(Hs_s, sizes, max_side, center=(scale * w0 / 2, scale * h0 / 2))
    Hc = [T @ h for h in Hs_s]
    layers = []
    for im, h in zip(imgs, Hc):
        src = im.astype(np.float32)
        if scale < 1:                            # avoid aliasing when rendering a small preview
            from .filters import gaussian_blur
            sig = 0.5 / scale
            src = np.stack([gaussian_blur(src[..., c], sig) for c in range(src.shape[2])], -1)
        layers.append(warp(src, h, wh, method, interp))
    # add frames outward from the reference, so the reference frame is the first layer
    order = sorted(range(len(imgs)), key=lambda i: (abs(i - ref), i))
    pano, mask, seams = composite(layers, wh, band, order=order, channels=imgs[0].shape[2])
    return {"pano": pano, "mask": mask, "seams": seams, "layers": layers, "H_canvas": Hc,
            "H_ref": Hs, "canvas_wh": wh, "clipped": clipped, "order": order}


def crop_to_mask(img, mask, pad=2):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return img
    return img[max(0, ys.min() - pad):ys.max() + pad + 1, max(0, xs.min() - pad):xs.max() + pad + 1]
