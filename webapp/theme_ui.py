"""UI styling helpers for the CSc 8830 combined web app (look & feel only;
no computer-vision logic lives here)."""
import streamlit as st

REPO = "https://github.com/adebiyi22/Computer-vision"

MODULES = [
    ("Module 2", "Calibration & measurement", "Checkerboard calibration, then real-world size from one image by perspective projection."),
    ("Module 3", "Image blurring", "Spatial convolution vs. Fourier-domain multiplication, compared side by side."),
    ("Module 4", "Human segmentation", "Classical (non-ML) boundary extraction for RGB and thermal images."),
    ("Module 6", "Motion & SfM", "Dense optical flow, Lucas-Kanade tracking and planar structure from motion."),
    ("Assignment 7", "Stereo & room size", "Calibrated-stereo object size, uncalibrated-stereo theory, room dimensions."),
]

CSS = """
<style>
.block-container{padding-top:4rem;max-width:1180px}
#MainMenu,footer{visibility:hidden}
.hero{background:linear-gradient(120deg,#4F46E5 0%,#7C3AED 55%,#0EA5E9 100%);
  color:#fff;border-radius:18px;padding:30px 34px;margin-bottom:18px;
  box-shadow:0 10px 30px rgba(79,70,229,.25)}
.hero h1{color:#fff;margin:0 0 6px 0;font-size:2.1rem;line-height:1.15;padding:0}
.hero p{color:rgba(255,255,255,.88);margin:0;font-size:1.02rem}
.hero .tag{display:inline-block;background:rgba(255,255,255,.18);border-radius:999px;
  padding:3px 12px;font-size:.78rem;margin-bottom:10px;letter-spacing:.04em}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:20px}
.card{background:#fff;border:1px solid #E6E8F2;border-radius:14px;padding:14px 16px;
  box-shadow:0 2px 8px rgba(30,35,60,.05)}
.card .k{font-size:.72rem;font-weight:700;color:#4F46E5;text-transform:uppercase;letter-spacing:.06em}
.card .t{font-weight:700;margin:2px 0 4px 0;color:#1F2430}
.card .d{font-size:.82rem;color:#5B6178;line-height:1.35}
/* tabs as pills (role-based selectors work across Streamlit versions) */
[role="tablist"]{gap:6px;background:#F1F2F9;padding:6px;border-radius:12px;flex-wrap:wrap;border-bottom:0!important}
[role="tab"]{height:auto!important;padding:8px 16px!important;border-radius:9px!important;color:#4B516A!important;font-weight:600}
[role="tab"] p{font-weight:600;margin:0}
[role="tab"][aria-selected="true"]{background:#fff!important;color:#4F46E5!important;box-shadow:0 2px 8px rgba(30,35,60,.12)}
[role="tab"][aria-selected="true"] p{color:#4F46E5!important}
[data-baseweb="tab-highlight"],[data-baseweb="tab-border"],.react-aria-SelectionIndicator{display:none!important}
[role="tabpanel"] [role="tablist"]{background:transparent;padding:0;border-radius:0;border-bottom:1px solid #E6E8F2!important}
[role="tabpanel"] [role="tab"]{border-radius:8px 8px 0 0!important}
[role="tabpanel"] [role="tab"][aria-selected="true"]{box-shadow:none;border-bottom:3px solid #4F46E5}
h2,h3{color:#1F2430;letter-spacing:-.01em}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600;padding:.5rem 1.2rem;
  border:1px solid #D9DBEA}
.stButton>button:hover{border-color:#4F46E5;color:#4F46E5}
.stButton>button[kind="primary"]{background:linear-gradient(120deg,#4F46E5,#7C3AED);color:#fff;border:0}
[data-testid="stFileUploaderDropzone"]{border:2px dashed #C8CBE6;border-radius:14px;background:#FAFAFE}
[data-testid="stMetric"]{background:#fff;border:1px solid #E6E8F2;border-radius:12px;padding:10px 14px}
[data-testid="stExpander"]{border:1px solid #E6E8F2;border-radius:12px}
[data-testid="stSidebar"]{background:#F4F5FB}
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def header():
    st.markdown(
        '<div class="hero"><span class="tag">CSc 8830 · COMPUTER VISION</span>'
        '<h1>Computer Vision Lab</h1>'
        '<p>Interactive demos for every assignment: calibration, blurring, segmentation, '
        'motion and stereo. Pick a module below and upload your own images.</p></div>',
        unsafe_allow_html=True)
    cards = "".join(
        f'<div class="card"><div class="k">{k}</div><div class="t">{t}</div><div class="d">{d}</div></div>'
        for k, t, d in MODULES)
    with st.expander("What is in this app?", expanded=False):
        st.markdown(f'<div class="cards">{cards}</div>', unsafe_allow_html=True)


def sidebar():
    with st.sidebar:
        st.markdown("### CSc 8830")
        st.caption("Computer Vision course project")
        st.link_button("Source code on GitHub", REPO, use_container_width=True)
        st.markdown("---")
        st.markdown("**Quick guide**")
        st.markdown(
            "1. Choose a module tab on the main page.\n"
            "2. Upload your images (or use the built-in demo where offered).\n"
            "3. Click the run / measure button and read the results.")
        st.markdown("---")
        st.caption("Each tab runs the same code as the scripts in the repo.")
