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
    st.header("Assignment 7 — Stereo size estimation & room dimensions")
    p1, p2, p3 = st.tabs(["1. Calibrated stereo: object size", "2. Uncalibrated stereo (theory)", "3. Room dimensions"])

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
            calib_f = st.file_uploader("stereo_calib.npz (from stereo_calibrate.py)", type=["npz"])
            fl = st.file_uploader("Left photo", type=["jpg", "jpeg", "png"], key="s_l")
            fr = st.file_uploader("Right photo", type=["jpg", "jpeg", "png"], key="s_r")
            if calib_f and fl and fr:
                calib = np.load(calib_f)
                L = cv2.imdecode(np.frombuffer(fl.read(), np.uint8), 1); R_ = cv2.imdecode(np.frombuffer(fr.read(), np.uint8), 1)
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

    # ------------------------------------------------------------------ Part 2
    with p2:
        st.markdown("""
**The Part-2 derivation is submitted as a HANDWRITTEN scan (typed versions are not accepted).**
Outline of what it derives (see `uncalibrated_derivation_guide.md` in the repo):

1. Epipolar constraint `x'ᵀ F x = 0`, one row per match → normalized 8-point algorithm → `F`.
2. Epipole `e'` (`Fᵀe' = 0`), canonical cameras `P = [I | 0]`, `P' = [[e']ₓ F | e']` → *projective* reconstruction.
3. Projective ambiguity: distances are **not** preserved by an unknown 4×4 `H`.
4. Metric upgrade by self-calibration (square pixels, zero skew, principal point at centre):
   `E = KᵀFK` must have two equal singular values → solves `f`.
5. `E = U diag(1,1,0) Vᵀ` → `R, t`; triangulate → metric structure **up to one scale**.
6. One reference length in the scene fixes the scale → size of the unknown object.
""")
        if st.button("Run numeric cross-check of this derivation"):
            from uncalibrated_check import demo
            import io, contextlib
            for noise in (0.0, 0.1):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    demo(noise, 1)
                st.code(f"pixel noise = {noise}\n" + buf.getvalue())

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
            calib_f = st.file_uploader("stereo_calib.npz", type=["npz"], key="r_c")
            v1 = st.file_uploader("View 1 stereo video (side-by-side left|right)", type=["mp4", "mov", "avi"], key="r_v1")
            v2 = st.file_uploader("View 2 (turned 180° in place) — optional", type=["mp4", "mov", "avi"], key="r_v2")
            nf = st.slider("Frames to sample", 5, 30, 12)
            if calib_f and v1 and st.button("Measure room"):
                calib = np.load(calib_f)
                def run(up):
                    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as t:
                        t.write(up.read()); name = t.name
                    try: return analyse_video(calib, nf, video_lr=name)
                    finally: os.remove(name)
                r1 = run(v1); st.write("View 1:", {k: round(v, 1) for k, v in r1.items() if not k.endswith("_n")})
                if v2:
                    r2 = run(v2); st.write("View 2:", {k: round(v, 1) for k, v in r2.items() if not k.endswith("_n")})
                    st.success(f"Room length ≈ {room_length(r1, r2):.0f} mm")


if __name__ == "__main__":
    st.set_page_config(page_title="Assignment 7", layout="wide")
    render()
