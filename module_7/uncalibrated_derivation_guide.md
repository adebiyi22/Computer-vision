# Assignment 7 — Part 2: Object size from UNCALIBRATED stereo (derivation guide to copy BY HAND)

> The assignment says a typed derivation is **not accepted**. This guide is a worked, numerically-checked
> outline for you to **rewrite by hand in your own words** (pen on paper, scan/photo into the PDF).
> Every numbered equation was verified by `uncalibrated_check.py`. Reference: Hartley & Zisserman, *Multiple View Geometry*
> (Ch. 9, 10, 11, 18, 19); First Principles of Computer Vision (Shree Nayar) playlist, "Uncalibrated stereo / fundamental matrix / structure from motion".

## Notation
Left image point x = (u, v, 1)ᵀ, right image point x′ = (u′, v′, 1)ᵀ, 3-D point X̃ = (X, Y, Z, 1)ᵀ. "Uncalibrated" = K, K′, R, t all unknown.

## Step 0 — What is known / unknown and the goal
Given N ≥ 8 matches x_i ↔ x′_i of the scene (object + a reference object of known length L_ref). Find the real size of the object. Without calibration the answer can only be recovered **up to the ambiguity of the reconstruction**, which we remove in Steps 6–8.

## Step 1 — Epipolar constraint
Camera 1 ray through x and camera centre C; the same point must project onto the **epipolar line** l′ = F x in image 2.
Point on a line: x′ᵀ l′ = 0 ⇒ **x′ᵀ F x = 0** (1).  F is 3×3, rank 2, defined up to scale ⇒ 7 degrees of freedom.
Calibrated link: F = K′⁻ᵀ E K⁻¹, E = [t]ₓ R (2).

## Step 2 — Linear equations for F (eight-point algorithm)
Write F = [f₁ … f₉] row by row. Expanding (1) for one match:

u′u f₁ + u′v f₂ + u′ f₃ + v′u f₄ + v′v f₅ + v′ f₆ + u f₇ + v f₈ + f₉ = 0 (3)

N matches ⇒ A f = 0, A is N×9. With N ≥ 8, f = right singular vector of A of the smallest singular value (or eigenvector of AᵀA of smallest eigenvalue), subject to ‖f‖ = 1.
**Normalize first** (translate centroid to 0, scale mean distance to √2: x̂ = T x, x̂′ = T′ x′), solve, then de-normalize F = T′ᵀ F̂ T.
**Enforce rank 2**: F̂ = U diag(σ₁, σ₂, 0) Vᵀ (SVD, set σ₃ = 0).

## Step 3 — Epipoles
F e = 0 (right null vector, epipole in image 1) and Fᵀ e′ = 0 (left null vector, epipole in image 2). Reason: every epipolar line passes through the epipole, so e′ᵀ F x = 0 for all x ⇒ e′ᵀF = 0.

## Step 4 — Canonical (projective) camera pair
Choose world frame = camera 1:  **P = [I | 0]**,  **P′ = [ [e′]ₓ F | e′ ]** (4), with [e′]ₓ the skew matrix of e′.
Check: both cameras give the fundamental matrix F for the images of any X̃. Any P′ = [ [e′]ₓF + e′vᵀ | λe′ ] is also consistent with F ⇒ **4 extra free parameters + scale: the reconstruction is projective**.

### Hand-checkable mini example (rectified pair, pure sideways motion)
F = [e′]ₓ with e′ = (1,0,0): F = [[0,0,0],[0,0,−1],[0,1,0]]. Then [e′]ₓF = [e′]ₓ² = e′e′ᵀ − I = diag(0,−1,−1), so
P′ = [[0,0,0,1],[0,−1,0,0],[0,0,−1,0]].
Take X̃ = (2, 1, 1, −1)ᵀ: P X̃ = (2,1,1) ⇒ (u,v) = (2,1);  P′ X̃ = (−1,−1,−1) ⇒ (u′,v′) = (1,1). So disparity u−u′ = 1 and v = v′ (rows agree, as for a rectified pair). ✔

## Step 5 — Triangulation (DLT) of each match
x × (P X̃) = 0 and x′ × (P′ X̃) = 0. Each gives 2 independent rows (use first two rows of each cross product):

u p₃ᵀ − p₁ᵀ,  v p₃ᵀ − p₂ᵀ,  u′ p′₃ᵀ − p′₁ᵀ,  v′ p′₃ᵀ − p′₂ᵀ  (rows of P, P′)

Stack to 4×4 matrix A X̃ = 0; X̃ = right singular vector of smallest singular value.

## Step 6 — Why distances are wrong at this point
True metric structure X_m and our result are related by an unknown 4×4 homography: X̃ = H X_m. Euclidean distance is not invariant under a general H ⇒ **cannot** read sizes yet. A *metric* reconstruction needs H to be a similarity (rotation + translation + scale), leaving only one unknown **scale s**.

## Step 7 — Metric upgrade by self-calibration
Assume (reasonable for a phone/DSLR): square pixels, zero skew, principal point at the image centre (cx, cy), the SAME focal length f in both views:  K = [[f,0,cx],[0,f,cy],[0,0,1]].
Then E = KᵀFK (5). A valid essential matrix has singular values (σ, σ, 0). For a rank-2 matrix this is equivalent to

**2 tr[(E Eᵀ)²] − [tr(E Eᵀ)]² = 0**  (6)

because (σ₁²+σ₂²)² = 2(σ₁⁴+σ₂⁴) ⇔ (σ₁²−σ₂²)² = 0. Equation (6) is a polynomial in f² ⇒ solve for f (take the positive real root near the plausible range). *Check:* with the true F of my test cameras (f = 900), (6) evaluates to 0.0 at f = 900 and ≠ 0 at 700/1100.
**Caveat (include in your answer):** this is ill-conditioned: with 0.3 px noise the recovered f varied 750–1050 and the sizes by ≈ ±5–13 %; with 0.1 px ≈ ±4 %. More matches, wide baseline and non-planar scene help.

## Step 8 — Pose, structure and scale
SVD: E = U diag(σ,σ,0) Vᵀ. With W = [[0,−1,0],[1,0,0],[0,0,1]]:
R = U W Vᵀ or U Wᵀ Vᵀ, t = ± u₃ (third column of U) — four candidates. Keep the one that puts the triangulated points **in front of both cameras** (cheirality, Z > 0 in both).
Triangulate again with P = K[I|0], P′ = K[R|t] ⇒ metric structure up to one scale s (|t| = 1 was assumed).
**Scale:** a reference segment of known length L_ref in the scene (e.g. a ruler or the 297 mm side of an A4 sheet) has reconstructed length ℓ_ref ⇒ s = L_ref / ℓ_ref.

## Step 9 — Size of the object
For any two reconstructed points A, B of the object (rectangle corners, circle rim points, polygon vertices):

**size = s · ‖A − B‖ = L_ref · ‖A − B‖ / ℓ_ref**.
Rectangle: width = s·(|P₀P₁| + |P₂P₃|)/2, height = s·(|P₁P₂| + |P₃P₀|)/2.
Circle: fit a plane, then a circle to ≥ 3 rim points ⇒ diameter = 2 s r. Polygon: every edge s·|P_i P_{i+1}|.

## Verified numeric result (synthetic, from `python uncalibrated_check.py`)
| pixel noise | recovered f (true 900) | rectangle 200 × 120 mm |
|---|---|---|
| 0.0 px | 900.0 | 200.0 × 120.0 |
| 0.1 px | 934 / 1010 / 1035 (3 seeds) | 201.9×120.9, 207.7×124.2, 208.4×125.0 |
| 0.3 px | 754 / 1046 / 1038 | 173.8×104.1, 210.7×125.5, 209.3×126.3 |

## What to put on your handwritten pages (suggested layout, 3–4 pages)
1. Setup + epipolar geometry (Steps 0–1, draw the two cameras, epipolar plane, e, e′, l′).
2. 8-point algorithm with one row of A expanded; normalization; rank-2 (Steps 2–3).
3. Canonical cameras + triangulation + the mini example above (Steps 4–5).
4. Projective ambiguity → self-calibration equation (6) → R, t → scale from reference → size formulas (Steps 6–9) and the noise caveat.
