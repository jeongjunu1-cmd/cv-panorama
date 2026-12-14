# Predictions (written before seeing the results)

작성: 2026-12-14. 결과를 보기 전에 본인 답변을 바탕으로 정리함.

## E1a — Harris (fixed scale) vs SIFT detector
- **Adjacent frames:** SIFT will give more correct matches than Harris.
- **Downscaled copies (1.5×, 2×, 3×):** Harris will drop sharply as the scale factor grows, while SIFT keeps more of its matches.
- **Why:** Harris looks at corners through one fixed window size, so after downscaling the same corner covers a different number of pixels and is no longer detected at the same place or described the same way. SIFT searches over scales (DoG over octaves) and picks the scale at which each blob responds most, so the same point is found at a scale that grows with the image.

## E1b — Limits of the lecture SIFT
- **Rotated copies:** 90° will match best and 15° worst (30° in between).
- **Why:** A 90° rotation only permutes the pixel grid, so gradients rotate exactly and the dominant orientation moves by exactly nine 10° bins. 30° is a multiple of the 10° bin width, so the peak moves by three bins, but the image has to be resampled. 15° falls in the middle of a bin, so the peak can land in either of two bins and the descriptor window is turned by a different angle in the two images.
- **Downscaling vs rotation:** the lecture version will be weaker on the downscaled copies than on the rotated ones.
- **Why:** the detector finds the right scale, but the lecture descriptor always uses a 16×16-pixel window in the octave image, whatever the key-point's scale inside the octave. When the image shrinks by 1.5× or 3× (not a power of two), the same point falls at a different level of a different octave, and a fixed window then covers a different part of the scene. Rotation is handled by the dominant orientation; scale is only partly handled. The first improvement to try is therefore a window that grows with the key-point scale.

## E2 — Ratio test (off / 0.6 / 0.75 / 0.9)
- **Number of matches:** falls as the test gets stricter (off > 0.9 > 0.75 > 0.6).
- **Inlier ratio:** rises as the test gets stricter (0.6 highest, off lowest).
- **RANSAC iterations needed:** fall as the test gets stricter.
- **Why:** a wrong nearest neighbour usually has a second neighbour almost as close (the descriptor is ambiguous), so its d1/d2 is near 1, while a correct match stands out (small d1/d2). A stricter threshold removes mostly wrong matches, so fewer matches survive but a larger share of them are correct. The iterations needed to draw one all-inlier sample of four, N = log(1 − p) / log(1 − w⁴), fall quickly as the inlier ratio w rises, because w enters to the fourth power.

## E4 — RANSAC iterations (20 / 100 / 500) and threshold τ (1 / 3 / 10 px)
- **Iterations:** 500 iterations will be the most stable over 10 runs (smallest variance of the inlier count); 20 iterations the least.
- **Threshold:** the inlier count will grow with τ (τ = 10 px most, τ = 1 px fewest).
- **Why:** with few iterations, whether an all-inlier sample of four is drawn, and how good the best one is, depends on luck, so repeated runs differ; more iterations make finding a good sample almost certain, so runs agree. A larger τ accepts matches with larger transfer error |Hp − q| as inliers. The cost: with τ too large, wrong matches that happen to land within τ are also counted as inliers and enter the refit, so the homography can get less accurate (larger check-point error) even though the inlier count is higher; with τ too small (1 px), correct matches with ordinary localisation noise are rejected.

## E3 — 4-point model vs refit on all inliers, with / without normalisation
- **Model:** refitting on all inliers will give a smaller check-point error than the best 4-point sample.
- **Normalisation:** without coordinate normalisation the error will be larger.
- **Why:** the four points chosen by RANSAC are only the sample that explained the most matches; each carries its own localisation error, and with only four points H fits them exactly, noise included. A least-squares fit on hundreds of inliers averages that noise out. Without normalisation, the columns of A mix entries of order 1 (the constant terms), order 10³ (x, y) and order 10⁶ (products such as x·x'), so A is badly conditioned and the smallest singular vector is sensitive to rounding and noise. Hartley's normalisation (centroid at the origin, mean distance √2) brings every column to a similar scale.

## E5 — Forward vs inverse warping, nearest vs bilinear
- **Holes:** only forward warping will leave holes; inverse warping will have none.
- **Where:** the end frames (farthest from the reference) will have the most holes.
- **Why:** forward warping sends each source pixel to one place on the canvas; where the warp stretches the image (area stretch > 1), neighbouring source pixels land more than one canvas pixel apart and the pixels in between receive nothing. Inverse warping visits every canvas pixel and looks its value up in the source, so every pixel inside the footprint gets a value. Frames far from the reference are stretched the most on the plane, so they show the most holes; bilinear splatting spreads each pixel over four neighbours and should leave fewer holes than rounding to the nearest pixel.

## E6 — Blend band width (0 / 10 / 50 / 200 px / whole overlap)
- **Seam visibility:** band 0 (hard seam) will show the seam most clearly; it fades as the band widens.
- **Ghosting:** ghosting will grow as the band widens (whole overlap worst).
- **Why:** with a hard seam, any difference in exposure or a small misalignment between the two frames appears as a sudden step along one line. A band spreads that step over its width, so it becomes a gradual change that the eye hardly notices. But inside the band both frames contribute at once, so wherever they are not perfectly aligned the same structure appears twice, faintly offset. The wider the band, the larger the area where this double image can appear, so the trade-off is seam visibility against ghosting.

## E7 — Frame interval (every 5 / 15 / 30 / 60 frames)
- **Inliers per pair:** fall as the interval grows (every 5 most, every 60 fewest).
- **Accumulated error at the last frame:** falls as the interval grows (every 5 worst, every 60 best).
- **Why:** frames farther apart overlap less and see the scene from more different angles, so fewer key-points are shared and fewer matches survive as inliers. But the last frame's homography is the product of every pairwise homography along the chain, and each factor carries its own small error. Every 5 frames needs about 12 times as many factors as every 60 to cover the same sweep, so the small errors pile up more. As long as the wide pairs still have enough inliers to be estimated well, fewer and wider steps should drift less; if the interval is so wide that a pair fails, the error would jump instead.

## E8 — Reference frame: first vs middle
- **End frames:** with the first frame as reference, the last frame will be stretched enormously.
- **Canvas:** the canvas will be much larger than with the middle frame as reference.
- **Why:** a planar panorama projects every frame onto the image plane of the reference. A ray at angle θ from the reference's optical axis lands at x = f·tan θ, which grows without bound as θ approaches 90°. With the middle frame as reference, the farthest edge is about half the sweep plus half the field of view away (≈ 30° + 30° = 60°). With the first frame, the far edge of the last frame is the whole sweep plus half the field of view away (≈ 61° + 30° ≈ 90°), right at the point where tan θ blows up, so that frame could even reach the horizon and the canvas would have no finite size.

## E9 — Parallax (Set 2, walking sideways)
- **Where it breaks:** the near parapet will be misaligned, while the distant buildings will line up.
- **Why:** a single homography can relate two views only if the camera purely rotates, or if the scene is one plane. Walking sideways translates the camera, and a translation t moves a point at depth Z by about f·t / Z pixels in the image. The buildings tens of metres away barely move, while the parapet less than 1 m away moves many times more. RANSAC will fit the homography to the majority, the far buildings, and the parapet's matches will be left as outliers with large residuals, so in the panorama the parapet will appear doubled or torn while the background stays aligned.
