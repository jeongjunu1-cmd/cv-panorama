"""Low-level image operations written in NumPy: Gaussian blur, derivatives, resampling.

Only array arithmetic is used here (no cv2 filtering), because the assignment allows libraries
for I/O, colour conversion, drawing and numpy.linalg only.

Coordinate convention used everywhere in this project: pixel (row r, column c) has its centre at
(x, y) = (c, r). Images are float64 arrays.
"""
import numpy as np


def gaussian_kernel(sigma, truncate=3.0):
    """1-D normalised Gaussian, radius ceil(truncate * sigma)."""
    if sigma <= 0:
        return np.array([1.0])
    r = max(1, int(np.ceil(truncate * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _conv1d(img, k, axis):
    """Correlate `img` with 1-D kernel `k` along `axis`, edges replicated (same output size)."""
    r = len(k) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="edge")
    n = img.shape[axis]

    def tap(i):
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(i, i + n)
        return p[tuple(sl)]
    dt = img.dtype if img.dtype in (np.float32, np.float64) else np.float64
    k = np.asarray(k, dt)
    if np.allclose(k, k[::-1]):                   # symmetric kernel: pair the taps, half the products
        out = k[r] * tap(r)
        for i in range(r):
            out += k[i] * (tap(i) + tap(2 * r - i))
        return out
    out = np.zeros(img.shape, dt)
    for i, w in enumerate(k):                     # loop over taps, vectorised over pixels
        out += w * tap(i)
    return out


def conv_separable(img, kx, ky=None):
    ky = kx if ky is None else ky
    return _conv1d(_conv1d(img, kx, 1), ky, 0)


def gaussian_blur(img, sigma):
    if sigma <= 1e-6:
        return img.astype(img.dtype if img.dtype == np.float32 else np.float64, copy=True)
    k = gaussian_kernel(sigma)
    return conv_separable(img, k)


def central_diff(img):
    """Gradients by central differences (as in Lowe 2004 for orientation/descriptor)."""
    p = np.pad(img, 1, mode="edge")
    dx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    dy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return dx, dy


def sobel(img):
    """Sobel derivatives (lecture 6, Harris step 1), separable: [1 2 1] x [-1 0 1]."""
    s = np.array([1.0, 2.0, 1.0]) / 4.0
    d = np.array([-1.0, 0.0, 1.0]) / 2.0
    dx = conv_separable(img, d, s)
    dy = conv_separable(img, s, d)
    return dx, dy


def downsample2(img):
    """Keep every second pixel: new pixel u sits at old pixel 2u (blur beforehand)."""
    return img[::2, ::2].copy()


def upsample2(img):
    """Bilinear x2 upsampling: new pixel u samples old position u / 2."""
    h, w = img.shape
    ys = np.arange(2 * h) / 2.0
    xs = np.arange(2 * w) / 2.0
    X, Y = np.meshgrid(xs, ys)
    return bilinear(img, X, Y)


def bilinear(img, x, y, fill=0.0, return_mask=False):
    """Sample `img` (H, W) or (H, W, C) at float positions x, y (any equal shapes).

    Positions outside [0, W-1] x [0, H-1] get `fill`; with return_mask the validity mask is
    returned as well.
    """
    h, w = img.shape[:2]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)
    x0 = np.floor(xc).astype(np.int64)
    y0 = np.floor(yc).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    ax = xc - x0
    ay = yc - y0
    if img.ndim == 3:
        ax = ax[..., None]
        ay = ay[..., None]
    v = ((1 - ax) * (1 - ay) * img[y0, x0] + ax * (1 - ay) * img[y0, x1]
         + (1 - ax) * ay * img[y1, x0] + ax * ay * img[y1, x1])
    m = valid if img.ndim == 2 else valid[..., None]
    v = np.where(m, v, fill)
    return (v, valid) if return_mask else v


def nearest(img, x, y, fill=0.0, return_mask=False):
    h, w = img.shape[:2]
    xi = np.round(x).astype(np.int64)
    yi = np.round(y).astype(np.int64)
    valid = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    v = img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
    m = valid if img.ndim == 2 else valid[..., None]
    v = np.where(m, v, fill)
    return (v, valid) if return_mask else v
