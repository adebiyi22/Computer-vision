---
title: "CSc 8830 Computer Vision — Assignment 7"
subtitle: "Stereo object-size estimation, uncalibrated-stereo theory, and room dimensions from stereo video"
author: "[Your name]"
geometry: margin=2.2cm
fontsize: 11pt
colorlinks: true
---

**GitHub repository:** <https://github.com/adebiyi22/Computer-vision>  
**Public web interface:** <https://computer-vision-m9cyn9vwcajzmakxwrwwmx.streamlit.app/> (tab "Assignment 7")  
**Demo video:** [insert link]  **Handwritten Part-2 derivation:** attached scanned pages.

# 1. Part 1 — Object size with calibrated stereo

**Problem.** Assignment 1 measured an object from one camera and required a known distance $Z$ and a fronto-parallel object. Here $Z$ is *estimated* from stereo first, so the object can be tilted.

**Method.**

1. *Stereo calibration* (`stereo_calibrate.py`): checkerboard pairs $\rightarrow$ $K_1,D_1,K_2,D_2,R,T$ with `cv2.stereoCalibrate`.
2. *Rectification* (`cv2.stereoRectify`): both images are warped so that corresponding points share a row; the pair behaves like two parallel cameras with focal length $f$ and baseline $B=\|T\|$.
3. *Depth first*: for a match with disparity $d=u_L-u_R$, similar triangles give
$$Z=\frac{fB}{d}.$$
4. *Back-projection*: $X=(u-c_x)Z/f,\; Y=(v-c_y)Z/f$.
5. *Size from 3-D points*: rectangle — mean of opposite edges gives width and height; circle — least-squares plane fit (SVD) followed by an algebraic circle fit in the plane, diameter $=2r$; other polygon — the length $\|P_{i+1}-P_i\|$ of every edge.

**Error model.** Differentiating $Z=fB/d$: $\sigma_Z=\dfrac{Z^2}{fB}\sigma_d$. Depth error grows quadratically with distance, so a wider baseline or shorter range improves accuracy.

**Validation on synthetic data (ground truth known exactly).** $f=800$ px, $B=100$ mm, 0.3 px Gaussian click noise, 500 trials each (`python stereo_size.py --selftest`):

| Object | Z (mm) | tilt | bias (mm) | std (mm) | RMS error |
|---|---|---|---|---|---|
| Rectangle 200×120 | 1000 | 0° | +0.24 | 0.58 | 0.31 % |
| Rectangle | 1000 | 25° | +0.09 | 1.76 | 0.88 % |
| Rectangle | 2000 | 25° | +3.18 | 7.35 | 4.00 % |
| Circle, d = 150 | 1000 | 0° | +0.08 | 0.32 | 0.22 % |
| Circle | 1000 | 25° | +0.13 | 1.02 | 0.68 % |
| Circle | 2000 | 25° | +1.97 | 4.24 | 3.12 % |
| Pentagon (edge 117.6) | 1000 | 0° | +0.23 | 0.75 | 0.67 % |
| Pentagon | 2000 | 25° | +3.28 | 9.98 | 8.94 % |

Noise-free, the rectangle is recovered exactly (200.000000 × 120.000000 mm). The positive bias at long range comes from $1/d$ being convex (Jensen's inequality). An end-to-end test with a synthetic stereo calibration (recovered $f=799.4$ px, baseline 100.0 mm, RMS 0.10 px) measured an A4 sheet tilted by 20° at 900 mm as 213.1 × 297.6 mm (true 210 × 297), a 100 mm disc as 100.5 mm.

*These are synthetic results. Real-camera accuracy depends on calibration quality and on how precisely corresponding points are clicked; add your own measured table here after recording real data.*

# 2. Part 2 — Uncalibrated stereo (by-hand derivation)

The derivation is submitted as handwritten pages (typed derivations are not accepted). The chain it follows:
epipolar constraint $x'^TFx=0$ $\rightarrow$ normalized 8-point algorithm $\rightarrow$ epipoles $\rightarrow$ canonical cameras $P=[I|0]$, $P'=[[e']_\times F\,|\,e']$ $\rightarrow$ DLT triangulation (projective reconstruction, ambiguity $H$) $\rightarrow$ self-calibration from the condition that $E=K^TFK$ has equal singular values, written as $2\,\mathrm{tr}[(EE^T)^2]-[\mathrm{tr}(EE^T)]^2=0$ $\rightarrow$ $R,t$ by SVD and cheirality $\rightarrow$ metric structure up to one scale $\rightarrow$ scale fixed with a reference length $\rightarrow$ size $=L_{ref}\|A-B\|/\ell_{ref}$.

*Numeric cross-check (`uncalibrated_check.py`, not required by the assignment):* with noise-free matches the focal length is recovered exactly (900.0) and the rectangle as 200.0 × 120.0 mm. With 0.1 px noise the recovered $f$ ranged 934–1035 and the sizes were off by up to 4 %; with 0.3 px noise, $f$ ranged 754–1046 and sizes by up to 13 %. Self-calibration is therefore ill-conditioned compared with calibrated stereo, which is the main practical reason to calibrate.

# 3. Part 3 — Room dimensions from stereo video

**Method** (`room_dimensions.py`). Per frame: rectify, SGBM disparity, $Z=fB/d$ point cloud; sequential RANSAC extracts planes (inlier threshold 100 mm, refit on inliers); planes are labelled floor/ceiling/left/right/back by their normal's dominant axis and sign; fragments of one wall are merged and refit. Then

$$\text{height}=\mathrm{dist}(\text{floor},\text{ceiling}),\quad \text{width}=\mathrm{dist}(\text{left},\text{right}),\quad \text{depth}=\mathrm{dist}(\text{camera},\text{back wall}).$$

The median over sampled video frames suppresses noise. A room is longer than one field of view, so the operator turns **180° in place** and records a second clip: $\text{length}=\text{depth}_1+\text{depth}_2$.

![Synthetic room: left and right images (ray-cast textured box, f = 350 px, B = 200 mm).](fig_room_pair.png)

![SGBM disparity of the pair.](fig_room_disp.png){ width=60% }

**Validation (synthetic room, true 4500 × 2500 × 7500 mm, 3 noisy frames per view):**

| Dimension | True (mm) | Estimated (mm) | Error |
|---|---|---|---|
| Width | 4500 | 4491.9 | −0.18 % |
| Height | 2500 | 2488.7 | −0.45 % |
| Length | 7500 | 7487.8 | −0.16 % |

**Limitations.** The synthetic room is a perfect box with rich texture. Real rooms need textured surfaces (blank white walls give no disparity matches), furniture adds outlier planes, and a wall squeezed against the image margin may be missed (the left margin of the left image has no match in the right image), so a wider field of view or stepping back helps. The result is only as good as the stereo calibration.

# 4. How to reproduce

`python stereo_size.py --selftest`, `python room_dimensions.py --selftest`, `python uncalibrated_check.py`, `streamlit run assignment7_tab.py`. See `README.md` in the repository.

# References

1. R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge University Press, 2004 (Ch. 9–11, 18–19).
2. S. K. Nayar, *First Principles of Computer Vision* (video lectures: stereo, epipolar geometry, fundamental matrix, structure from motion). <https://www.youtube.com/@firstprinciplesofcomputerv3258/playlists>
3. H. Hirschmüller, "Stereo processing by semiglobal matching and mutual information," *IEEE TPAMI* 30(2), 2008.
4. R. Hartley, "In defense of the eight-point algorithm," *IEEE TPAMI* 19(6), 1997.
5. M. A. Fischler and R. C. Bolles, "Random sample consensus," *Communications of the ACM* 24(6), 1981.
6. D. Nistér, "An efficient solution to the five-point relative pose problem," *IEEE TPAMI* 26(6), 2004.
7. Z. Zhang, "A flexible new technique for camera calibration," *IEEE TPAMI* 22(11), 2000.
8. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal*, 2000; OpenCV documentation: camera calibration and 3D reconstruction.
