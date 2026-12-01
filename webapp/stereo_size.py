"""
==============================================================================
CSc 8830 - Computer Vision - Assignment 7, Part 1
Object-size estimation with CALIBRATED STEREO (re-implementation of Assignment 1)

HOW TO RUN
    python stereo_size.py --selftest            # synthetic validation, no images
    python stereo_size.py --calib stereo_calib.npz --left L.jpg --right R.jpg \
         --shape rectangle --ptsL "x,y;x,y;x,y;x,y" --ptsR "x,y;x,y;x,y;x,y"

PIPELINE (what the code does, in order)
    1. Stereo calibration (stereo_calibrate.py) -> K1,D1,K2,D2,R,T
    2. Rectify both images so epipolar lines are horizontal (cv2.stereoRectify)
    3. Match corresponding points (clicked, or dense StereoSGBM disparity)
    4. Depth first:   Z = f * B / d,   d = uL - uR   (rectified pair)
    5. Back-project:  X = (u-cx) Z / f,  Y = (v-cy) Z / f
    6. Size from 3-D points:
         rectangle -> width and height (mean of opposite sides)
         circle    -> plane fit + circle fit -> diameter
         polygon   -> every edge length
Because Z is estimated per point, the object need NOT be fronto-parallel
(unlike Assignment 1, which needed a known Z and a perpendicular camera).
==============================================================================
"""
import argparse
import numpy as np
import cv2


# --------------------------------------------------------------------------
# Rectification and depth
# --------------------------------------------------------------------------
def rectify_pair(imgL, imgR, calib):
    """Rectify an image pair with a stereo calibration dict/npz.
    Returns rectL, rectR, Q, f, B, (cx, cy) of the rectified left camera."""
    K1, D1, K2, D2 = calib["K1"], calib["D1"], calib["K2"], calib["D2"]
    R, T = calib["R"], np.asarray(calib["T"]).reshape(3, 1)
    h, w = imgL.shape[:2]
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, (w, h), R, T,
                                                 flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, (w, h), cv2.CV_32FC1)
    m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, (w, h), cv2.CV_32FC1)
    rL = cv2.remap(imgL, *m1, cv2.INTER_LINEAR)
    rR = cv2.remap(imgR, *m2, cv2.INTER_LINEAR)
    f = float(P1[0, 0])
    B = float(-P2[0, 3] / P2[0, 0])          # baseline, same units as T
    return rL, rR, Q, f, B, (float(P1[0, 2]), float(P1[1, 2]))


def rectify_points(pts, calib, size, which="L"):
    """Map RAW pixel coordinates (e.g. clicked on an un-rectified photo) into the rectified image."""
    K1, D1, K2, D2 = calib["K1"], calib["D1"], calib["K2"], calib["D2"]
    R, T = calib["R"], np.asarray(calib["T"]).reshape(3, 1)
    R1, R2, P1, P2, *_ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    K, D, Rr, P = (K1, D1, R1, P1) if which == "L" else (K2, D2, R2, P2)
    return cv2.undistortPoints(np.asarray(pts, np.float64).reshape(-1, 1, 2), K, D, R=Rr, P=P).reshape(-1, 2)


def compute_disparity(rL, rR, num_disp=128, block=5):
    """Dense disparity (pixels, float) with semi-global block matching."""
    g1 = cv2.cvtColor(rL, cv2.COLOR_BGR2GRAY) if rL.ndim == 3 else rL
    g2 = cv2.cvtColor(rR, cv2.COLOR_BGR2GRAY) if rR.ndim == 3 else rR
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                 P1=8 * block * block, P2=32 * block * block,
                                 uniquenessRatio=8, speckleWindowSize=100, speckleRange=2,
                                 disp12MaxDiff=1, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return sgbm.compute(g1, g2).astype(np.float32) / 16.0


def depth_from_disparity(d, f, B):
    """Z = f B / d   (d in pixels, f in pixels, B and Z in the same length unit)."""
    d = np.asarray(d, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, f * B / d, np.nan)


def triangulate_rectified(ptsL, ptsR, f, B, cx, cy, cxR=None):
    """Depth first, then X,Y.  ptsL/ptsR: Nx2 pixel coords in the RECTIFIED images.
    cxR is the right principal point (equal to cx when CALIB_ZERO_DISPARITY)."""
    ptsL = np.asarray(ptsL, float).reshape(-1, 2)
    ptsR = np.asarray(ptsR, float).reshape(-1, 2)
    cxR = cx if cxR is None else cxR
    d = (ptsL[:, 0] - cx) - (ptsR[:, 0] - cxR)
    Z = f * B / d
    X = (ptsL[:, 0] - cx) * Z / f
    Y = (ptsL[:, 1] - cy) * Z / f
    return np.stack([X, Y, Z], axis=1)


def depth_std_from_disparity_noise(Z, f, B, sigma_d=0.5):
    """First-order error propagation: sigma_Z = Z^2 / (f B) * sigma_d."""
    return Z ** 2 / (f * B) * sigma_d


# --------------------------------------------------------------------------
# Shape measurement from 3-D points
# --------------------------------------------------------------------------
def edge_lengths(P):
    """Closed polygon: length of every edge P[i] -> P[i+1]."""
    P = np.asarray(P, float)
    return np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)


def size_rectangle(P4):
    """P4: 4 corners in order. Returns width (edges 0,2 mean), height (edges 1,3 mean)."""
    e = edge_lengths(P4)
    return {"width": float((e[0] + e[2]) / 2), "height": float((e[1] + e[3]) / 2),
            "edges": e.tolist(), "diagonals": [float(np.linalg.norm(P4[0] - P4[2])),
                                               float(np.linalg.norm(P4[1] - P4[3]))]}


def fit_plane(P):
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    return c, Vt[2], Vt[0], Vt[1]          # centroid, normal, in-plane axes


def size_circle(P):
    """P: >=3 3-D points on the circle rim. Plane fit, then algebraic (Kasa) circle fit."""
    P = np.asarray(P, float)
    c, n, u, v = fit_plane(P)
    xy = np.stack([(P - c) @ u, (P - c) @ v], axis=1)
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    r = float(np.sqrt(sol[2] + sol[0] ** 2 + sol[1] ** 2))
    return {"diameter": 2 * r, "radius": r, "centre": (c + sol[0] * u + sol[1] * v).tolist(),
            "normal": n.tolist()}


def size_polygon(P):
    e = edge_lengths(P)
    return {"edges": e.tolist(), "perimeter": float(e.sum())}


def measure_shape(shape, P):
    if shape == "rectangle":
        return size_rectangle(P)
    if shape == "circle":
        return size_circle(P)
    return size_polygon(P)


# --------------------------------------------------------------------------
# Synthetic self-test (ground truth known exactly)
# --------------------------------------------------------------------------
def _project(P, f, cx, cy):
    return np.stack([f * P[:, 0] / P[:, 2] + cx, f * P[:, 1] / P[:, 2] + cy], 1)


def selftest(noise_px=0.3, trials=500, seed=0):
    rng = np.random.default_rng(seed)
    f, cx, cy, B = 800.0, 320.0, 240.0, 100.0     # mm
    W, H, DIAM = 200.0, 120.0, 150.0
    rect = np.array([[-W/2, -H/2, 0], [W/2, -H/2, 0], [W/2, H/2, 0], [-W/2, H/2, 0]])
    th = np.linspace(0, 2*np.pi, 12, endpoint=False)
    circ = np.c_[DIAM/2*np.cos(th), DIAM/2*np.sin(th), np.zeros_like(th)]
    pent = np.array([[100*np.cos(a), 100*np.sin(a), 0] for a in np.linspace(0, 2*np.pi, 5, endpoint=False)])
    def place(P, Z, tilt_deg):                  # tilt about Y so Z varies across the object
        a = np.deg2rad(tilt_deg)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        return P @ R.T + np.array([20.0, -10.0, Z])
    out = {}
    for name, P0, fn in [("rectangle", rect, size_rectangle), ("circle", circ, size_circle),
                         ("pentagon", pent, size_polygon)]:
        for Z, tilt in [(1000, 0), (1000, 25), (2000, 25)]:
            P = place(P0, Z, tilt)
            true = fn(P0)
            errs = []
            for _ in range(trials):
                uL = _project(P, f, cx, cy) + rng.normal(0, noise_px, (len(P), 2))
                uR = _project(P - [B, 0, 0], f, cx, cy) + rng.normal(0, noise_px, (len(P), 2))
                est = fn(triangulate_rectified(uL, uR, f, B, cx, cy))
                if name == "rectangle":
                    errs.append([est["width"] - W, est["height"] - H])
                elif name == "circle":
                    errs.append([est["diameter"] - DIAM])
                else:
                    errs.append(np.array(est["edges"]) - np.array(true["edges"]))
            errs = np.array(errs)
            rel = 100 * np.sqrt((errs ** 2).mean()) / (W if name == "rectangle" else DIAM if name == "circle" else 117.5)
            out[(name, Z, tilt)] = (errs.mean(), errs.std(), rel)
            print(f"{name:9s} Z={Z:5d} mm tilt={tilt:2d}deg  bias={errs.mean():+7.3f} mm  "
                  f"std={errs.std():6.3f} mm  RMS error={rel:5.2f} %")
    # noise-free exactness check
    P = place(rect, 1500, 30)
    est = size_rectangle(triangulate_rectified(_project(P, f, cx, cy), _project(P - [B, 0, 0], f, cx, cy), f, B, cx, cy))
    assert abs(est["width"] - W) < 1e-9 and abs(est["height"] - H) < 1e-9
    print("noise-free rectangle recovered exactly: width=%.9f height=%.9f" % (est["width"], est["height"]))
    return out


def _parse_pts(s):
    return np.array([[float(v) for v in p.split(",")] for p in s.split(";")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calib"); ap.add_argument("--left"); ap.add_argument("--right")
    ap.add_argument("--shape", choices=["rectangle", "circle", "polygon"], default="rectangle")
    ap.add_argument("--ptsL"); ap.add_argument("--ptsR")
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    calib = np.load(a.calib)
    L, R = cv2.imread(a.left), cv2.imread(a.right)
    rL, rR, Q, f, B, (cx, cy) = rectify_pair(L, R, calib)
    P = triangulate_rectified(_parse_pts(a.ptsL), _parse_pts(a.ptsR), f, B, cx, cy)
    print("3-D points (mm):\n", np.round(P, 1))
    print(measure_shape(a.shape, P))


if __name__ == "__main__":
    main()
