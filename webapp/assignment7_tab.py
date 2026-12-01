"""
CSc 8830 - Assignment 7 - Streamlit UI (imported by app.py as a tab, or run standalone:
    streamlit run assignment7_tab.py )
Part 1  calibrated-stereo object size (rectangle / circle / polygon)
Part 2  uncalibrated-stereo (derivation is handwritten; numeric cross-check shown here)
Part 3  room dimensions from stereo video
"""
import os, tempfile
import cv2, numpy as np, streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from stereo_size import (rectify_pair, triangulate_rectified, measure_shape, compute_disparity,
                         depth_from_disparity, depth_std_from_disparity_noise, _project)
from room_dimensions import (render_room, process_frame, combine_frames, room_length, analyse_video)

DISP_W = 520

def _manual_calib(f, B, w, h):
    """Calibration dict for an ALREADY-parallel pair when you only know f (pixels) and baseline B."""
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1]], float)
    return dict(K1=K, D1=np.zeros((5, 1)), K2=K.copy(), D2=np.zeros((5, 1)),
                R=np.eye(3), T=np.array([[-float(B)], [0.0], [0.0]]))


def _resolve(calib, w, h):
    """Turn the stored setup into a full calibration dict for images of size w x h."""
    if calib is None:
        return None
    if calib.get("manual"):
        return _manual_calib(calib["f"], calib["B"], w, h)
    return calib


def _video_size(path):
    cap = cv2.VideoCapture(path); w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
    return w, h


def _setup_panel():
    """One place to give the app your camera information (used by Part 1 and Part 2 own-data modes)."""
    with st.expander("Step 1 — Stereo camera setup (needed for YOUR photos / videos)", expanded=False):
        how = st.radio("How do you want to give the camera information?",
                       ["Calibrate here from checkerboard photos (best)",
                        "Upload a stereo_calib.npz file",
                        "Type focal length + baseline (quick, no checkerboard)"], key="a7_how")
        if how.startswith("Calibrate"):
            st.caption("Photograph a printed checkerboard with BOTH cameras at the same time, 15-20 pairs at different tilts/distances. "
                       "Select all LEFT photos and all RIGHT photos; they are paired in file-name order.")
            c1, c2, c3 = st.columns(3)
            cols = c1.number_input("Inner corners across", 3, 30, 9, key="a7_cols")
            rows = c2.number_input("Inner corners down", 3, 30, 6, key="a7_rows")
            sq = c3.number_input("Square size (mm)", 1.0, 200.0, 25.0, key="a7_sq")
            ups_l = st.file_uploader("LEFT checkerboard photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="a7_cl")
            ups_r = st.file_uploader("RIGHT checkerboard photos", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="a7_cr")
            if st.button("Run stereo calibration", key="a7_runcal"):
                if len(ups_l) != len(ups_r) or len(ups_l) < 8:
                    st.error("Upload the same number of left and right photos (at least 8, ideally 15+).")
                else:
                    from stereo_calibrate import stereo_calibrate
                    with tempfile.TemporaryDirectory() as td:
                        dl, dr = os.path.join(td, "l"), os.path.join(td, "r"); os.makedirs(dl); os.makedirs(dr)
                        for i, (a, b) in enumerate(zip(sorted(ups_l, key=lambda x: x.name), sorted(ups_r, key=lambda x: x.name))):
                            open(os.path.join(dl, f"{i:03d}.png"), "wb").write(a.getbuffer())
                            open(os.path.join(dr, f"{i:03d}.png"), "wb").write(b.getbuffer())
                        try:
                            res = stereo_calibrate(dl, dr, int(cols), int(rows), float(sq))
                            st.session_state["a7_calib"] = res
                        except Exception as e:
                            st.error(str(e))
            c = st.session_state.get("a7_calib")
            if c is not None and not c.get("manual") and "rms" in c:
                st.success(f"Calibrated. Stereo reprojection error {float(c['rms']):.3f} px, baseline {float(np.linalg.norm(c['T'])):.1f} mm, "
                           f"focal length {float(c['K1'][0, 0]):.0f} px.")
                import io
                buf = io.BytesIO(); np.savez(buf, **{k: v for k, v in c.items()})
                st.download_button("Download stereo_calib.npz (reuse later)", buf.getvalue(), "stereo_calib.npz")
        elif how.startswith("Upload"):
            up = st.file_uploader("stereo_calib.npz", type=["npz"], key="a7_npz")
            if up is not None:
                st.session_state["a7_calib"] = dict(np.load(up))
                st.success("Calibration loaded.")
        else:
            st.caption("Use this when the two photos were taken with the SAME camera/zoom, moved sideways by a measured distance, "
                       "with no rotation. Focal length in pixels = (focal length in mm / sensor width in mm) x image width in pixels "
                       "(for most phones the main camera is about 0.8 x image width to 1.0 x image width).")
            f = st.number_input("Focal length (pixels)", 100.0, 20000.0, 1200.0, key="a7_mf")
            B = st.number_input("Baseline: distance the camera moved sideways (mm)", 1.0, 5000.0, 100.0, key="a7_mB")
            if st.button("Use these values", key="a7_usem"):
                st.session_state["a7_calib"] = dict(manual=True, f=float(f), B=float(B))
            if st.session_state.get("a7_calib", {}).get("manual"):
                c = st.session_state["a7_calib"]; st.success(f"Using f = {c['f']:.0f} px, baseline = {c['B']:.0f} mm.")
        if "a7_calib" not in st.session_state:
            st.info("No camera setup yet. The synthetic demos below work without it.")


def _clicker(label, img_rgb, key, store):
    """Show an image with the current points; append clicks to st.session_state[store]."""
    h, w = img_rgb.shape[:2]
    s = DISP_W / w
    vis = cv2.resize(img_rgb, (DISP_W, int(h * s)))
    for i, (x, y) in enumerate(st.session_state[store]):
        p = (int(x * s), int(y * s))
        cv2.circle(vis, p, 5, (255, 0, 0), -1)
        cv2.putText(vis, str(i + 1), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
    st.caption(label)
    c = streamlit_image_coordinates(Image.fromarray(vis), key=key)
    if c is not None:
        pt = (c["x"] / s, c["y"] / s)
        pts = st.session_state[store]
        if not pts or abs(pts[-1][0] - pt[0]) + abs(pts[-1][1] - pt[1]) > 1e-6:
            if st.session_state.get(store + "_last") != (c["x"], c["y"], key):
                pts.append(pt)
                st.session_state[store + "_last"] = (c["x"], c["y"], key)
                st.rerun()


def _report(shape, P):
    r = measure_shape(shape, P)
    if shape == "rectangle":
        st.success(f"Width = {r['width']:.1f}   |   Height = {r['height']:.1f}   (units of the baseline, e.g. mm)")
        st.write("Edges:", np.round(r["edges"], 1).tolist(), " Diagonals:", np.round(r["diagonals"], 1).tolist())
    elif shape == "circle":
        st.success(f"Diameter = {r['diameter']:.1f}")
    else:
        st.success("Edge lengths: " + ", ".join(f"{e:.1f}" for e in r["edges"]) + f"   (perimeter {r['perimeter']:.1f})")
    st.write("Recovered 3-D points (X, Y, Z):")
    st.dataframe(np.round(P, 1))


def render():
    st.header("Assignment 7 — Calibrated-stereo size estimation & room dimensions")
    _setup_panel()
    p1, p3 = st.tabs(["1. Calibrated stereo: object size", "2. Room dimensions"])

    # ------------------------------------------------------------------ Part 1
    with p1:
        st.markdown("**Depth first, then size:** `Z = f·B/d`, `X=(u-cx)Z/f`, `Y=(v-cy)Z/f`, then edge lengths / circle fit in 3-D.")
        mode = st.radio("Input", ["Synthetic demo (no files needed)", "My own stereo photos"], horizontal=True)
        shape = st.selectbox("Object shape", ["rectangle", "circle", "polygon"])
        if mode.startswith("Synthetic"):
            f, B, cx, cy = 800.0, 100.0, 320.0, 240.0
            Z = st.slider("Distance Z (mm)", 500, 3000, 1000, 100)
            tilt = st.slider("Tilt of the object (deg)", 0, 45, 20)
            noise = st.slider("Click noise (px, std)", 0.0, 1.0, 0.3, 0.05)
            if shape == "rectangle":
                P0 = np.array([[-100, -60, 0], [100, -60, 0], [100, 60, 0], [-100, 60, 0.]]); truth = "200 × 120"
            elif shape == "circle":
                t = np.linspace(0, 2 * np.pi, 10, endpoint=False); P0 = np.c_[75 * np.cos(t), 75 * np.sin(t), 0 * t]; truth = "diameter 150"
            else:
                P0 = np.array([[100 * np.cos(a), 100 * np.sin(a), 0] for a in np.linspace(0, 2 * np.pi, 5, endpoint=False)]); truth = "5 edges of 117.6"
            a = np.deg2rad(tilt)
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            P = P0 @ R.T + [0, 0, Z]
            rng = np.random.default_rng(1)
            uL = _project(P, f, cx, cy) + rng.normal(0, noise, (len(P), 2))
            uR = _project(P - [B, 0, 0], f, cx, cy) + rng.normal(0, noise, (len(P), 2))
            X = triangulate_rectified(uL, uR, f, B, cx, cy)
            st.write(f"Ground truth: **{truth}** mm. Disparities: {np.round(uL[:,0]-uR[:,0],1).tolist()} px. "
                     f"Expected depth std ≈ {depth_std_from_disparity_noise(Z, f, B, noise*1.41):.1f} mm.")
            _report(shape, X)
        else:
            calib_all = st.session_state.get("a7_calib")
            if calib_all is None:
                st.warning("First open **Step 1 — Stereo camera setup** above and give the camera information.")
            fl = st.file_uploader("Left photo", type=["jpg", "jpeg", "png"], key="s_l")
            fr = st.file_uploader("Right photo", type=["jpg", "jpeg", "png"], key="s_r")
            if calib_all is not None and fl and fr:
                L = cv2.imdecode(np.frombuffer(fl.read(), np.uint8), 1); R_ = cv2.imdecode(np.frombuffer(fr.read(), np.uint8), 1)
                calib = _resolve(calib_all, L.shape[1], L.shape[0])
                rL, rR, Q, f, B, (cx, cy) = rectify_pair(L, R_, calib)
                st.info(f"Rectified. f = {f:.1f} px, baseline B = {B:.2f} (calibration units).")
                for k in ("ptsL", "ptsR"):
                    st.session_state.setdefault(k, [])
                c1, c2 = st.columns(2)
                with c1: _clicker("LEFT (rectified): click the corners / rim points in order", cv2.cvtColor(rL, cv2.COLOR_BGR2RGB), "clkL", "ptsL")
                with c2: _clicker("RIGHT (rectified): click the SAME points in the SAME order", cv2.cvtColor(rR, cv2.COLOR_BGR2RGB), "clkR", "ptsR")
                if st.button("Reset points"):
                    st.session_state["ptsL"], st.session_state["ptsR"] = [], []; st.rerun()
                nl, nr = len(st.session_state["ptsL"]), len(st.session_state["ptsR"])
                st.write(f"{nl} left / {nr} right points")
                need = {"rectangle": 4, "circle": 3, "polygon": 3}[shape]
                if nl == nr and nl >= need and (shape != "rectangle" or nl == 4):
                    X = triangulate_rectified(np.array(st.session_state["ptsL"]), np.array(st.session_state["ptsR"]), f, B, cx, cy)
                    if np.all(np.isfinite(X)) and np.all(X[:, 2] > 0):
                        _report(shape, X)
                    else:
                        st.error("Non-positive disparity: check the point order / left-right assignment.")
                if st.checkbox("Also show dense depth map (SGBM)"):
                    d = compute_disparity(rL, rR)
                    Zm = depth_from_disparity(d, f, B)
                    z = np.nan_to_num(Zm, nan=0.0); zn = np.clip(z / max(np.nanpercentile(z[z > 0], 95), 1), 0, 1) if (z > 0).any() else z
                    st.image((cv2.applyColorMap((zn * 255).astype(np.uint8), cv2.COLORMAP_JET))[:, :, ::-1], caption="Depth (blue near → red far)")

    # ------------------------------------------------------------------ Part 3
    with p3:
        st.markdown("Width, height and depth-to-back-wall from planes fitted to the stereo point cloud; **length** = back-wall distance of view 1 + view 2 after turning 180° in place.")
        mode = st.radio("Input", ["Synthetic room demo", "My stereo video(s)"], horizontal=True, key="room_mode")
        if mode.startswith("Synthetic"):
            W, H = st.number_input("True width (mm)", 3000, 8000, 4500, 100), st.number_input("True height (mm)", 2000, 4000, 2500, 100)
            D1, D2 = st.number_input("Camera → back wall, view 1 (mm)", 3000, 6000, 4000, 100), st.number_input("Camera → back wall, view 2 (mm)", 2500, 6000, 3500, 100)
            if st.button("Render room + measure"):
                f, B, cx, cy = 350.0, 200.0, 320.0, 240.0
                room = (-2000, -2000 + W, -(H - 1200), 1200, -D2, D1)
                views = []
                for ang in (0, 180):
                    a = np.deg2rad(ang); Rm = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
                    L, R_ = render_room(room, Rm, f, cx, cy, B=B)
                    st.image(np.hstack([L, R_]), caption=f"view {ang}° (left | right)", clamp=True)
                    views.append(combine_frames([process_frame(L, R_, f, B, cx, cy)]))
                Ws = [v["width"] for v in views if "width" in v]
                st.table({"": ["width", "height", "length"],
                          "true (mm)": [W, H, D1 + D2],
                          "estimated (mm)": [round(float(np.mean(Ws)), 1), round(float(np.mean([v["height"] for v in views])), 1), round(room_length(*views), 1)]})
        else:
            calib_all = st.session_state.get("a7_calib")
            if calib_all is None:
                st.warning("First open **Step 1 — Stereo camera setup** above and give the camera information.")
            fmt = st.radio("Video format", ["One side-by-side video (left | right)", "Two separate videos (left, right)"], horizontal=True, key="r_fmt")
            sbs = fmt.startswith("One")
            if sbs:
                v1 = st.file_uploader("View 1 stereo video", type=["mp4", "mov", "avi"], key="r_v1")
                v2 = st.file_uploader("View 2 (turned 180° in place) — optional", type=["mp4", "mov", "avi"], key="r_v2")
            else:
                v1l = st.file_uploader("View 1 LEFT video", type=["mp4", "mov", "avi"], key="r_v1l")
                v1r = st.file_uploader("View 1 RIGHT video", type=["mp4", "mov", "avi"], key="r_v1r")
                v2l = st.file_uploader("View 2 LEFT video (turned 180°) — optional", type=["mp4", "mov", "avi"], key="r_v2l")
                v2r = st.file_uploader("View 2 RIGHT video — optional", type=["mp4", "mov", "avi"], key="r_v2r")
            nf = st.slider("Frames to sample", 5, 30, 12)
            ready = calib_all is not None and ((sbs and v1) or (not sbs and v1l and v1r))
            if ready and st.button("Measure room"):
                def save(up):
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as t:
                        t.write(up.getvalue()); return t.name
                def run(a, b=None):
                    pa = save(a); pb = save(b) if b is not None else None
                    try:
                        w, h = _video_size(pa)
                        if pb is None:
                            w //= 2
                        calib = _resolve(calib_all, w, h)
                        return analyse_video(calib, nf, video_lr=pa) if pb is None else analyse_video(calib, nf, left=pa, right=pb)
                    finally:
                        for p in (pa, pb):
                            if p: os.remove(p)
                try:
                    r1 = run(v1) if sbs else run(v1l, v1r)
                    st.write("View 1:", {k: round(v, 1) for k, v in r1.items() if not k.endswith("_n")})
                    r2 = None
                    if sbs and v2: r2 = run(v2)
                    if (not sbs) and v2l and v2r: r2 = run(v2l, v2r)
                    if r2 is not None:
                        st.write("View 2:", {k: round(v, 1) for k, v in r2.items() if not k.endswith("_n")})
                        st.success(f"Room length ≈ {room_length(r1, r2):.0f} mm")
                except Exception as e:
                    st.error(f"Could not measure the room: {e}")


if __name__ == "__main__":
    st.set_page_config(page_title="Assignment 7", layout="wide")
    render()
