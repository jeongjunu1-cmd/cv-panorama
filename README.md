# Panorama from a smartphone video — Computer Vision term project (2026-2)

Key-point detection, description, matching, homography (DLT + RANSAC), chaining, warping and
blending, implemented in NumPy. Libraries are used only for image/video I/O, colour conversion,
drawing/plotting and `numpy.linalg`. Inside `pano/`, `cv2` is used only to decode/encode images
(`imdecode`/`imencode`), convert BGR to grey and draw figures; `test_pairs.py` and `tests/` use it to
build test data. No library function replaces a pipeline step.

## Setup

```bash
pip install -r requirements.txt
```

Put the videos in `data/` and extract frames with the provided script:

```bash
python extract_frames.py data/set1.mov --hfov 60 -o data/set1_frames
python extract_frames.py data/set2.mov --set 2 --hfov 60 -o data/set2_frames
```

Mark five check points per adjacent pair (left frame first, then the same spot on the right):

```bash
python mark_points.py --frames data/set1_frames --out data/checkpoints_set1.json
python mark_points.py --frames data/set2_frames --out data/checkpoints_set2.json
```

## Running

One flag per experiment; every number in the report is written to `results/<flag>/`
(`table.md`, `table.csv`, `stats.json`, figures).

| flag | experiment |
|---|---|
| `--pano` | final panorama of Set 1 |
| `--e1a` | Harris (fixed scale) vs SIFT detector, same descriptor; adjacent frames and 1.5x/2x/3x copies |
| `--e1b` | SIFT from the lecture version, improvements added one by one, then removed one by one |
| `--e2` | ratio test off / 0.6 / 0.75 / 0.9 |
| `--e3` | 4-point model vs refit on all inliers, with/without coordinate normalisation (needs check points) |
| `--e4` | RANSAC 20/100/500 iterations x tau 1/3/10 px, 10 runs each |
| `--e5` | forward vs inverse warping, nearest vs bilinear: holes |
| `--e6` | blend band 0 / 10 / 50 / 200 px / whole overlap |
| `--e7` | frame interval 5 / 15 / 30 / 60 (extracts `data/set1_everyN/` from `data/set1.mov` if missing; writes into `data/`) |
| `--e8` | reference frame: first vs middle |
| `--e9` | Set 2 (parallax) |
| `--all` | everything |

```bash
python run.py --pano
python run.py --e2
python run.py --e1a --e2 --e3      # several flags run in order
python run.py --all
python tests/synthetic.py && python run.py --synthetic --all   # dry run on a synthetic rotation
```

Defaults (used for every number in the report): `--ratio 0.75 --iters 1000 --tau 3 --ref best
--warp inverse --interp bilinear --band full --preset final --hfov 60 --seed 0`. The horizontal
field of view of 60 deg was estimated from the data (iPhone SE 3, 4K video; see the report). See `python run.py --help`.
Features are cached in `cache/` (delete it, or pass `--no-cache`, after changing the code).

## Code: one function per step

| step | function |
|---|---|
| Gaussian scale space / DoG | `pano/features.py: ScaleSpace` |
| detection | `features.detect_sift`, `features.detect_harris` |
| orientation + description | `features.assign_orientations`, `features.describe` |
| matching | `pano/match.py: match` (nearest neighbour + ratio test) |
| homography | `pano/homography.py: dlt` (A h = 0), `ransac`, `normalizing_transform` |
| chaining | `pano/chain.py: chain` (+ `canvas`, `area_stretch`) |
| warping | `pano/warp.py: inverse_warp`, `forward_warp` |
| blending | `pano/blend.py: composite` (alpha map over the overlap) |
| filters | `pano/filters.py` (separable Gaussian, Sobel, bilinear sampling) |
| experiments | `pano/experiments.py`, entry point `run.py` |

`features.SiftConfig()` with every switch off is the SIFT of Lecture 6. `features.IMPROVEMENTS`
lists the E1b improvements with their sources; `features.FINAL` (`FINAL_IMPROVEMENTS`) is the
version the pipeline uses, chosen from the E1b results.

## Report

`report/report.pdf` (source: `report/report.html`).

## Data

- `data/set1.mov`, `data/set2.mov` — original videos (iPhone SE 3, 3840x2160, 29.64 fps, HEVC; under 100 MB each)
- `data/set1_frames/`, `data/set2_frames/` — extracted frames + `summary.json`, `manifest.csv`
- `data/checkpoints_set1.json`, `data/checkpoints_set2.json` — hand-marked check points
- `results/` — statistics and figures of every experiment, final panoramas

## References

- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004.
- M. Brown, D. G. Lowe, "Invariant Features from Interest Point Groups", BMVC 2002.
- R. Hartley, "In Defense of the Eight-Point Algorithm", PAMI 1997 (coordinate normalisation).
- R. Hartley, A. Zisserman, *Multiple View Geometry*, 2nd ed., Sec. 4.4 (normalised DLT), 4.7 (RANSAC).
- R. Arandjelovic, A. Zisserman, "Three things everyone should know to improve object retrieval", CVPR 2012 (RootSIFT).
- C. Harris, M. Stephens, "A Combined Corner and Edge Detector", Alvey 1988.
- R. Szeliski, *Computer Vision: Algorithms and Applications*, 2nd ed., Ch. 8 (image stitching).
