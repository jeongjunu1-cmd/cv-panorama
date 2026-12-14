| improvement | what it changes | source |
|---|---|---|
| desc_scale | window width follows the key-point scale | Lowe 2004, Sec. 6.1 |
| ori_interp | Gaussian-weighted orientation histogram, smoothed, parabolic peak | Lowe 2004, Sec. 5 |
| multi_ori | extra key-point per secondary orientation peak (>=80%) | Lowe 2004, Sec. 5 |
| desc_gauss | Gaussian weighting inside the descriptor window | Lowe 2004, Sec. 6.1 |
| trilinear | trilinear (soft) binning in x, y, orientation | Lowe 2004, Sec. 6.1 |
| clip | clip descriptor entries at 0.2 and renormalise | Lowe 2004, Sec. 6.1 |
| subpixel | sub-pixel / sub-scale localisation by a quadratic fit | Lowe 2004, Sec. 4; Brown & Lowe 2002 |
| edge | reject edge-like DoG extrema (Hessian ratio, r = 10) | Lowe 2004, Sec. 4.1 |
| upsample | double the image before the first octave | Lowe 2004, Sec. 3.3 |
| rootsift | RootSIFT (Hellinger kernel) | Arandjelovic & Zisserman, CVPR 2012 |
