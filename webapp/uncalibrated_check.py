"""
==============================================================================
CSc 8830 - Assignment 7, Part 2 : NUMERIC CHECK of the by-hand derivation
(NOT the submission for Part 2 - the assignment says the derivation itself must be
handwritten and no implementation is required. This script only lets you confirm that
every formula in uncalibrated_derivation_guide.md really gives the right answer.)

Pipeline verified:
  1. normalized 8-point algorithm -> F            (x'^T F x = 0)
  2. rank-2 enforcement, epipole e' (F^T e' = 0)
  3. self-calibration of f (square pixels, zero skew, principal point at image centre):
        E = K^T F K must have two EQUAL singular values  -> 1-D search for f
  4. E = U diag(s,s,0) V^T -> R, t (4 solutions, cheirality picks one)
  5. triangulate (DLT) -> metric structure up to ONE unknown scale
  6. scale from one reference length in the scene -> real size of any other object
Run:  python uncalibrated_check.py
==============================================================================
"""
import numpy as np, cv2

def normalize(pts):
    c = pts.mean(0); s = np.sqrt(2) / np.mean(np.linalg.norm(pts - c, axis=1))
    T = np.array([[s, 0, -s*c[0]], [0, s, -s*c[1]], [0, 0, 1]])
    return (np.c_[pts, np.ones(len(pts))] @ T.T), T

def eight_point(x1, x2):
    a, T1 = normalize(x1); b, T2 = normalize(x2)
    A = np.stack([b[:, 0]*a[:, 0], b[:, 0]*a[:, 1], b[:, 0], b[:, 1]*a[:, 0], b[:, 1]*a[:, 1], b[:, 1], a[:, 0], a[:, 1], np.ones(len(a))], 1)
    F = np.linalg.svd(A)[2][-1].reshape(3, 3)
    U, S, Vt = np.linalg.svd(F); F = U @ np.diag([S[0], S[1], 0]) @ Vt   # rank 2
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)

def sv_ratio(f, F, cx, cy):
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    s = np.linalg.svd(K.T @ F @ K, compute_uv=False)
    return abs(s[0] - s[1]) / (s[0] + s[1])

def self_calibrate_f(F, cx, cy, lo=100, hi=5000):
    fs = np.linspace(lo, hi, 4000)
    r = [sv_ratio(f, F, cx, cy) for f in fs]
    i = int(np.argmin(r))
    from scipy.optimize import minimize_scalar
    return minimize_scalar(lambda f: sv_ratio(f, F, cx, cy), bounds=(fs[max(i-1, 0)], fs[min(i+1, len(fs)-1)]), method="bounded").x

def pose_from_E(E, x1n, x2n):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0: U[:, -1] *= -1
    if np.linalg.det(Vt) < 0: Vt[-1] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    best = None
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            P2 = np.c_[R, t]
            X = cv2.triangulatePoints(np.c_[np.eye(3), np.zeros(3)], P2, x1n.T, x2n.T)
            X = (X[:3] / X[3]).T
            good = ((X[:, 2] > 0) & ((X @ R.T + t)[:, 2] > 0)).sum()
            if best is None or good > best[0]: best = (good, R, t, X)
    return best[1:]

def demo(noise=0.3, seed=1):
    rng = np.random.default_rng(seed)
    f0, cx, cy = 900.0, 320.0, 240.0
    K = np.array([[f0, 0, cx], [0, f0, cy], [0, 0, 1]])
    ang = np.deg2rad(12); R0 = cv2.Rodrigues(np.array([0, ang, 0.0]))[0]; t0 = np.array([-250.0, 10, 15])
    X = np.c_[rng.uniform(-600, 600, 60), rng.uniform(-400, 400, 60), rng.uniform(1800, 3000, 60)]
    # a 200 x 120 mm rectangle (object to measure) and a 300 mm reference stick, both in the scene
    rect = np.array([[-100, -60, 2200], [100, -60, 2200], [100, 60, 2200], [-100, 60, 2200.0]])
    ref = np.array([[300, 200, 2500.0], [600, 200, 2500]])
    allX = np.vstack([X, rect, ref])
    p1 = (K @ allX.T).T; p1 = p1[:, :2] / p1[:, 2:] + rng.normal(0, noise, (len(allX), 2))
    X2 = allX @ R0.T + t0; p2 = (K @ X2.T).T; p2 = p2[:, :2] / p2[:, 2:] + rng.normal(0, noise, (len(allX), 2))
    F = eight_point(p1[:60], p2[:60])
    f = self_calibrate_f(F, cx, cy)
    Kh = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    E = Kh.T @ F @ Kh
    n1 = np.linalg.solve(Kh, np.c_[p1, np.ones(len(p1))].T).T[:, :2]
    n2 = np.linalg.solve(Kh, np.c_[p2, np.ones(len(p2))].T).T[:, :2]
    R, t, _ = pose_from_E(E, n1, n2)
    Xm = cv2.triangulatePoints(np.c_[np.eye(3), np.zeros(3)], np.c_[R, t], n1.T, n2.T); Xm = (Xm[:3]/Xm[3]).T
    scale = 300.0 / np.linalg.norm(Xm[-1] - Xm[-2])           # reference stick is 300 mm
    Xm *= scale
    r = Xm[60:64]
    w = (np.linalg.norm(r[0]-r[1]) + np.linalg.norm(r[2]-r[3]))/2; h = (np.linalg.norm(r[1]-r[2]) + np.linalg.norm(r[3]-r[0]))/2
    print(f"true f = {f0:.1f}, self-calibrated f = {f:.1f}")
    print(f"epipolar residual |x'^T F x| mean = {np.mean(np.abs(np.einsum('ni,ij,nj->n', np.c_[p2,np.ones(len(p2))], F, np.c_[p1,np.ones(len(p1))]))):.2e}")
    print(f"rectangle: width {w:.1f} mm (true 200), height {h:.1f} mm (true 120)")
    return w, h

if __name__ == "__main__":
    demo()
