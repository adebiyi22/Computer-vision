"""
==============================================================================
CSc 8830 - Computer Vision - Assignment 7, Part 3
Room dimensions (width, height, length) from STEREO video

HOW TO RUN
    python room_dimensions.py --selftest                      # synthetic room, known size
    python room_dimensions.py --calib stereo_calib.npz --video_lr side_by_side.mp4 --frames 15
    python room_dimensions.py --calib stereo_calib.npz --left L.mp4 --right R.mp4 --frames 15
    # length of the room: record a 2nd clip after turning 180 degrees in place and pass
    #   --video_lr2 / --left2 --right2 ; length = Z_back(view 1) + Z_back(view 2)

IDEA
    A room is (approximately) a box. For each frame:
      1. rectify the stereo pair, 2. dense disparity (SGBM), 3. Z = f B / d and
      X = (u-cx)Z/f, Y = (v-cy)Z/f  -> a 3-D point cloud in metres/mm,
      4. sequential RANSAC extracts the dominant planes,
      5. planes are labelled floor / ceiling / left / right / back using their
         normals, 6. dimensions are distances between the opposing planes:
            height = dist(floor, ceiling)    width = dist(left, right)
            depth  = camera -> back wall
    Taking the MEDIAN over many video frames suppresses disparity noise.
    The length (front-to-back) of a room is larger than the field of view, so the
    camera is rotated 180 deg in place and  length = depth_view1 + depth_view2.
==============================================================================
"""
import argparse
import numpy as np
import cv2
from scipy.ndimage import map_coordinates, gaussian_filter
from stereo_size import compute_disparity, rectify_pair


# ---------------------------------------------------------------- point cloud
def disparity_to_points(disp, f, B, cx, cy, step=2, dmin=4.0, zmax=12000.0):
    h, w = disp.shape
    v, u = np.mgrid[0:h:step, 0:w:step]
    d = disp[::step, ::step]
    ok = d > dmin
    Z = np.where(ok, f * B / np.where(ok, d, 1), np.nan)
    ok &= Z < zmax
    X = (u - cx) * Z / f
    Y = (v - cy) * Z / f
    return np.stack([X[ok], Y[ok], Z[ok]], axis=1)


# ------------------------------------------------------------ plane fitting
def fit_plane_lsq(P):
    c = P.mean(0)
    n = np.linalg.svd(P - c, full_matrices=False)[2][2]
    return n, -n @ c                       # n.x + d = 0 , |n| = 1


def ransac_plane(P, thr, iters=400, rng=None):
    rng = rng or np.random.default_rng(0)
    best, best_in = None, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ s[0]
        inl = np.abs(P @ n + d) < thr
        if best is None or inl.sum() > best_in.sum():
            best, best_in = (n, d), inl
    n, d = fit_plane_lsq(P[best_in])       # refit on inliers
    inl = np.abs(P @ n + d) < thr
    n, d = fit_plane_lsq(P[inl])
    return n, d, inl


def extract_planes(P, thr=100.0, max_planes=10, min_frac=0.02, seed=0):
    rng = np.random.default_rng(seed)
    if len(P) > 30000:
        P = P[rng.choice(len(P), 30000, replace=False)]
    remaining, planes, N0 = P.copy(), [], len(P)
    for _ in range(max_planes):
        if len(remaining) < min_frac * N0:
            break
        n, d, inl = ransac_plane(remaining, thr, rng=rng)
        if inl.sum() < min_frac * N0:
            break
        planes.append({"n": n, "d": d, "pts": remaining[inl]})
        remaining = remaining[~inl]
    return planes


def label_planes(planes, merge=250.0):
    """Floor/ceiling (|ny|), left/right (|nx|), back (|nz|). Camera frame: x right, y DOWN, z forward."""
    axes = {"y": np.array([0, 1.0, 0]), "x": np.array([1.0, 0, 0]), "z": np.array([0, 0, 1.0])}
    lab = {}
    for p in planes:
        ax = max(axes, key=lambda k: abs(p["n"] @ axes[k]))
        if abs(p["n"] @ axes[ax]) < 0.85:
            continue
        c = p["pts"].mean(0)
        if ax == "y":
            key = "floor" if c[1] > 0 else "ceiling"
        elif ax == "x":
            key = "right" if c[0] > 0 else "left"
        else:
            key = "back"
        lab.setdefault(key, []).append(p)
    # merge near-duplicate fragments of the same wall (same label, offsets within `merge`) and refit
    out = {}
    for key, ps in lab.items():
        ps.sort(key=lambda q: -len(q["pts"]))
        main = ps[0]
        pts = [main["pts"]]
        for q in ps[1:]:
            if abs(main["n"] @ q["pts"].mean(0) + main["d"]) < merge:
                pts.append(q["pts"])
        P = np.vstack(pts)
        n, d = fit_plane_lsq(P)
        out[key] = {"n": n, "d": d, "pts": P}
    return out


def plane_distance(p, q):
    """Distance from the centroid of plane p's points to plane q (parallel planes)."""
    return float(abs(q["n"] @ p["pts"].mean(0) + q["d"]))


def room_from_cloud(P, thr=100.0):
    lab = label_planes(extract_planes(P, thr))
    out = {"planes_found": sorted(lab)}
    if "floor" in lab and "ceiling" in lab:
        out["height"] = 0.5 * (plane_distance(lab["floor"], lab["ceiling"]) + plane_distance(lab["ceiling"], lab["floor"]))
    if "left" in lab and "right" in lab:
        out["width"] = 0.5 * (plane_distance(lab["left"], lab["right"]) + plane_distance(lab["right"], lab["left"]))
    if "back" in lab:
        c = lab["back"]
        out["depth_to_back_wall"] = float(abs(c["d"]))          # camera at origin
    return out


def process_frame(rL, rR, f, B, cx, cy, num_disp=64):
    disp = compute_disparity(rL, rR, num_disp=num_disp, block=5)
    return room_from_cloud(disparity_to_points(disp, f, B, cx, cy))


def combine_frames(results):
    out = {}
    for k in ("width", "height", "depth_to_back_wall"):
        v = [r[k] for r in results if k in r]
        if v:
            out[k] = float(np.median(v)); out[k + "_std"] = float(np.std(v)); out[k + "_n"] = len(v)
    return out


def room_length(view1, view2):
    """Camera rotated 180 deg IN PLACE: length = back-wall distance of view 1 + of view 2."""
    return view1["depth_to_back_wall"] + view2["depth_to_back_wall"]


# --------------------------------------------------------------- video input
def read_frames(path, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(total - 1, 0), n).astype(int)
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(fr)
    cap.release()
    return frames


def analyse_video(calib, n_frames=15, video_lr=None, left=None, right=None):
    if video_lr:
        fr = read_frames(video_lr, n_frames)
        pairs = [(x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2:]) for x in fr]
    else:
        pairs = list(zip(read_frames(left, n_frames), read_frames(right, n_frames)))
    res = []
    for L, R in pairs:
        rL, rR, Q, f, B, (cx, cy) = rectify_pair(L, R, calib)
        res.append(process_frame(rL, rR, f, B, cx, cy))
    return combine_frames(res)


# ----------------------------------------------------- synthetic ray-cast room
def render_room(room, cam_R, f=700, cx=320, cy=240, w=640, h=480, B=120.0, seed=1):
    """Ray-cast a textured axis-aligned box room. room = (xmin,xmax,ymin,ymax,zmin,zmax) in mm,
    camera centre of the LEFT camera at origin, optical axis = cam_R @ [0,0,1]; right camera is +B along cam_R x."""
    rng = np.random.default_rng(seed)
    x0, x1, y0, y1, z0, z1 = room
    tex = [gaussian_filter(rng.random((600, 600)), 1.2) for _ in range(6)]
    tex = [(t - t.min()) / (t.max() - t.min()) for t in tex]
    planes = [(0, x0), (0, x1), (1, y0), (1, y1), (2, z0), (2, z1)]
    v, u = np.mgrid[0:h, 0:w]
    rays_cam = np.stack([(u - cx) / f, (v - cy) / f, np.ones_like(u, float)], -1)
    rays = rays_cam @ cam_R.T
    imgs = []
    for cam_off in (np.zeros(3), cam_R @ np.array([B, 0, 0])):
        best_t = np.full((h, w), np.inf); best_id = np.full((h, w), -1)
        for k, (ax, val) in enumerate(planes):
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (val - cam_off[ax]) / rays[..., ax]
            ok = (t > 0) & (t < best_t)
            best_t[ok] = t[ok]; best_id[ok] = k
        hit = cam_off + rays * best_t[..., None]
        img = np.zeros((h, w))
        for k, (ax, val) in enumerate(planes):
            m = best_id == k
            others = [a for a in range(3) if a != ax]
            uu = (hit[..., others[0]][m] * 0.35) % 599
            vv = (hit[..., others[1]][m] * 0.35) % 599
            img[m] = map_coordinates(tex[k], [vv, uu], order=1, mode="wrap") * 200 + 30 + 4 * k
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
    return imgs


def selftest():
    W, H, L = 4500.0, 2500.0, 7500.0           # ground truth (mm)
    f, B, cx, cy = 350.0, 200.0, 320.0, 240.0
    # camera is 1200 mm above the floor, 2000 mm from the left wall, 4000 mm from the back wall,
    # and 3500 mm from the wall behind it (L = 4000 + 3500)
    room = (-2000, 2500, -1300, 1200, -3500, 4000)
    views = []
    for ang in (0, 180):
        a = np.deg2rad(ang)
        R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        # right camera lies B along cam x; express room shifted so left camera is at origin (already)
        imgL, imgR = render_room(room, R, f, cx, cy, B=B)
        cv2.imwrite(f"synthetic_room_view{ang}_L.png", imgL); cv2.imwrite(f"synthetic_room_view{ang}_R.png", imgR)
        res = []
        for s in range(3):                               # 3 "video frames": different image noise
            rng = np.random.default_rng(s)
            nL = np.clip(imgL + rng.normal(0, 2.0, imgL.shape), 0, 255).astype(np.uint8)
            nR = np.clip(imgR + rng.normal(0, 2.0, imgR.shape), 0, 255).astype(np.uint8)
            res.append(process_frame(nL, nR, f, B, cx, cy))
        views.append(combine_frames(res))
        print(f"view {ang:3d} deg:", {k: round(v, 1) for k, v in views[-1].items() if not k.endswith('_n')})
    est_L = room_length(*views)
    est_W = np.mean([v["width"] for v in views if "width" in v]); est_H = np.mean([v["height"] for v in views])  # a wall pressed against the image margin may be missed in one view
    print("\n            true    estimated   error")
    for name, t, e in [("width", W, est_W), ("height", H, est_H), ("length", L, est_L)]:
        print(f"{name:8s} {t:8.0f} {e:10.1f} {100*(e-t)/t:+8.2f} %")
    return W, H, L, est_W, est_H, est_L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--calib"); ap.add_argument("--video_lr"); ap.add_argument("--left"); ap.add_argument("--right")
    ap.add_argument("--video_lr2"); ap.add_argument("--left2"); ap.add_argument("--right2")
    ap.add_argument("--frames", type=int, default=15)
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    c = np.load(a.calib)
    v1 = analyse_video(c, a.frames, a.video_lr, a.left, a.right)
    print("view 1:", v1)
    if a.video_lr2 or a.left2:
        v2 = analyse_video(c, a.frames, a.video_lr2, a.left2, a.right2)
        print("view 2:", v2)
        print("room length (mm):", room_length(v1, v2))


if __name__ == "__main__":
    main()
