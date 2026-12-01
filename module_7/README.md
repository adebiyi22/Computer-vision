# CSc 8830 — Assignment 7: Stereo size estimation and room dimensions

| File | Purpose |
|---|---|
| `stereo_calibrate.py` | Stereo calibration from checkerboard pairs → `stereo_calib.npz` (K1,D1,K2,D2,R,T) |
| `stereo_size.py` | **Part 1** – rectify, depth first (`Z=fB/d`), then size of rectangle / circle / polygon |
| `uncalibrated_derivation_guide.md` | **Part 2** – outline to copy BY HAND (typed derivations are not accepted) |
| `uncalibrated_check.py` | Numeric cross-check of every Part-2 formula (not required by the assignment) |
| `room_dimensions.py` | **Part 3** – room width/height/length from stereo video (plane fitting) |
| `assignment7_tab.py` | Streamlit UI (tab inside the combined web app, or standalone) |

## Install
`pip install -r requirements.txt`

## Run
```bash
python stereo_size.py --selftest          # Part 1 synthetic validation
python room_dimensions.py --selftest      # Part 3 synthetic validation (renders a room)
python uncalibrated_check.py              # Part 2 numeric check
streamlit run assignment7_tab.py          # web demo
```
### With your own data
1. Mount two cameras rigidly side by side (or one phone shifted by a fixed bar). Photograph a printed checkerboard from both at the same time, 15–25 pairs, same file names in `calib/left` and `calib/right`.
2. `python stereo_calibrate.py --left_dir calib/left --right_dir calib/right --cols 9 --rows 6 --square_size 25 --out stereo_calib.npz`
3. Object: `python stereo_size.py --calib stereo_calib.npz --left L.jpg --right R.jpg --shape rectangle --ptsL "x,y;..." --ptsR "x,y;..."` (or click points in the web app).
4. Room: record a side-by-side stereo clip, then `python room_dimensions.py --calib stereo_calib.npz --video_lr view1.mp4 --video_lr2 view2.mp4` (second clip after turning 180° in place gives the length).

Add the tab to the combined app: copy these `.py` files next to `app.py`, then
`from assignment7_tab import render` and `with tab7: render()` (already done in the provided `combined_webapp/app.py`).

Validation results on synthetic data are in `selftest_*.txt`; see the PDF report for discussion and references.
