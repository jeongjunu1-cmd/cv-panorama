#!/usr/bin/env python3
"""Run the panorama pipeline and the experiments of the term project.

Every experiment has one flag; results go to results/<experiment>/ (tables, stats.json, figures).

    python run.py --pano                 # final panorama of Set 1
    python run.py --e1a                  # Harris vs SIFT detector
    python run.py --e1b                  # improving SIFT step by step + ablation
    python run.py --e2 / --e3 / ... --e9
    python run.py --all                  # everything
    python run.py --synthetic --all      # dry run on the synthetic sequence in tests/

Default inputs (change with the options below):
    data/set1_frames/, data/set2_frames/            frames from extract_frames.py
    data/checkpoints_set1.json, checkpoints_set2.json  hand-marked check points
    data/set1.mp4                                   video, needed by E7 for --every N extraction
"""
import argparse, os, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from pano import features as F            # noqa: E402
from pano import experiments as E         # noqa: E402


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in E.ALL:
        p.add_argument(f"--{name}", action="store_true", help=f"run {name}")
    p.add_argument("--all", action="store_true", help="run every experiment and the panorama")
    p.add_argument("--synthetic", action="store_true", help="use tests/synth_frames (run tests/synthetic.py first)")
    d = os.path.join(ROOT, "data")
    p.add_argument("--frames", default=os.path.join(d, "set1_frames"))
    p.add_argument("--frames2", default=os.path.join(d, "set2_frames"))
    p.add_argument("--checkpoints", default=os.path.join(d, "checkpoints_set1.json"))
    p.add_argument("--checkpoints2", default=os.path.join(d, "checkpoints_set2.json"))
    p.add_argument("--video", default=os.path.join(d, "set1.mov"), help="Set 1 video (E7)")
    p.add_argument("--ffmpeg", action="store_true", help="pass --ffmpeg to extract_frames.py (E7)")
    p.add_argument("--out", default=os.path.join(ROOT, "results"))
    p.add_argument("--preset", choices=list(F.PRESETS), default="final", help="SIFT version used outside E1b")
    # pipeline settings (defaults = the choices used for the final panorama)
    p.add_argument("--ratio", type=float, default=0.75)
    p.add_argument("--iters", type=int, default=1000, help="RANSAC iterations")
    p.add_argument("--tau", type=float, default=3.0, help="RANSAC inlier threshold (px)")
    p.add_argument("--runs", type=int, default=10, help="repetitions with different seeds (E2, E3)")
    p.add_argument("--solver", choices=["svd", "eig", "both"], default="svd", help="DLT null vector (E3)")
    p.add_argument("--ref", default="best",
                   help="reference frame: first, middle (index), best (lowest worst-case stretch) or an index")
    p.add_argument("--warp", choices=["inverse", "forward"], default="inverse")
    p.add_argument("--interp", choices=["bilinear", "nearest"], default="bilinear")
    p.add_argument("--band", default="full", help="blend band width in px, or 'full'")
    p.add_argument("--hfov", type=float, default=60.0,
                   help="horizontal field of view of the video (E7); 60 = estimated from our homographies (iPhone SE 3, 4K)")
    p.add_argument("--max-side", type=int, default=12000, help="largest canvas side (px)")
    p.add_argument("--preview-scale", type=float, default=0.25, help="scale of the E8 previews")
    p.add_argument("--test-frame", type=int, default=None, help="frame used in E1a/E1b (default: middle)")
    p.add_argument("--e1b-order", default="", help="comma-separated order of improvements in E1b")
    p.add_argument("--e1b-final", default="", help="comma-separated improvements of the final version (E1b ablation)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-cache", action="store_true", help="recompute features instead of using cache/")
    return p.parse_args()


def main():
    a = parse()
    if a.synthetic:
        s = os.path.join(ROOT, "tests", "synth_frames")
        a.frames = a.frames2 = s
        a.checkpoints = a.checkpoints2 = os.path.join(s, "checkpoints.json")
        a.out = os.path.join(ROOT, "results_synthetic")
    a.cfg = F.PRESETS[a.preset]
    todo = [n for n in E.ALL if a.all or getattr(a, n)]
    if a.synthetic and a.all:
        todo = [n for n in todo if n != "e7"]           # no video for the synthetic sequence
    if not todo:
        print("Nothing to do: give an experiment flag such as --pano or --e2 (see --help).")
        return
    for n in todo:
        t = time.time()
        print(f"\n===== {n} =====")
        E.ALL[n](a)
        print(f"===== {n} done in {time.time() - t:.0f}s =====")


if __name__ == "__main__":
    main()
