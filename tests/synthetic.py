"""Synthetic test sequence with a known answer: a camera that only rotates (yaw) inside a textured
cylinder. Used only to check the pipeline before real footage exists; cv2 is used here to draw and
resample the test images, never inside the pipeline.

    python tests/synthetic.py            # writes tests/synth_frames/frame_000.png ... + truth.json
"""
import json, os, sys
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pano.pipeline import imwrite                  # noqa: E402


def texture(W=4000, H=1400, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (90, 110, 130)
    for _ in range(900):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        c = tuple(int(v) for v in rng.integers(20, 235, 3))
        k = rng.integers(0, 3)
        if k == 0:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(6, 120)), y + int(rng.integers(6, 120))), c, -1)
        elif k == 1:
            cv2.circle(img, (x, y), int(rng.integers(4, 50)), c, -1)
        else:
            cv2.putText(img, str(int(rng.integers(0, 999))), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        float(rng.uniform(0.5, 2.5)), c, int(rng.integers(1, 4)))
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    noise = rng.normal(0, 2, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def render(tex, yaw_deg, w=960, h=540, hfov=70.0, pitch_deg=0.0):
    Wt, Ht = tex.shape[1], tex.shape[0]
    f = (w / 2) / np.tan(np.radians(hfov) / 2)
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    a, b = np.radians(yaw_deg), np.radians(pitch_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    R = Ry @ Rx                                    # camera-to-world
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    d = np.stack([X, Y, np.ones_like(X)], -1).reshape(-1, 3) @ np.linalg.inv(K).T @ R.T
    phi = np.arctan2(d[:, 0], d[:, 2])
    elev = d[:, 1] / np.hypot(d[:, 0], d[:, 2])
    ft = Wt / (2 * np.pi)
    mu = ((phi + np.pi) * ft).reshape(h, w).astype(np.float32)
    mv = (elev * ft + Ht / 2).reshape(h, w).astype(np.float32)
    img = cv2.remap(tex, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return img, K, R


def main(out=None, yaws=(0, 14, 28, 42, 56, 70)):
    out = out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "synth_frames")
    os.makedirs(out, exist_ok=True)
    tex = texture()
    truth = {"K": None, "pairs": {}}
    Rs = []
    for i, yw in enumerate(yaws):
        img, K, R = render(tex, yw, pitch_deg=0.6 * np.sin(i))
        imwrite(os.path.join(out, f"frame_{i:03d}.png"), img)
        Rs.append(R)
    truth["K"] = K.tolist()
    for i in range(len(yaws) - 1):
        # q = K R_{i+1}^T R_i K^-1 p  maps frame i to frame i+1
        H = K @ Rs[i + 1].T @ Rs[i] @ np.linalg.inv(K)
        truth["pairs"][f"{i}-{i + 1}"] = (H / H[2, 2]).tolist()
    with open(os.path.join(out, "truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    # synthetic "hand" check points: 5 points in the overlap, mapped exactly by the true H
    rng = np.random.default_rng(1)
    cps = {}
    for k, H in truth["pairs"].items():
        H = np.array(H)
        pts = []
        while len(pts) < 5:
            p = np.array([rng.uniform(560, 940), rng.uniform(30, 510)])
            q = H @ np.r_[p, 1]
            q = q[:2] / q[2]
            if 5 < q[0] < 955 and 5 < q[1] < 535:
                pts.append([*p, *q])
        cps[k] = np.round(pts, 2).tolist()
    with open(os.path.join(out, "checkpoints.json"), "w") as f:
        json.dump(cps, f, indent=1)
    print(f"wrote {len(yaws)} frames to {out}")


if __name__ == "__main__":
    main()
