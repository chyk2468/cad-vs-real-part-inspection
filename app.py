"""Streamlit front-end: upload CAD + mask + JSON + real photo -> part presence report.

Run:  streamlit run app.py
"""
import io, json, os, tempfile, time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import part_presence as pp
from make_pdf import scenario_figure, compress_pdf, nice, COL

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "samples")

SAMPLE_SETS = {
    "Case 1 - Test 1: bolt + washer removed": ("case1", "Real_test1.jpg", True),
    "Case 1 - Test 2: bolt + washer moved": ("case1", "Real_test2.jpg", True),
    "Case 1 - Test 3: bolt head scribbled": ("case1", "Real_test3.jpg", True),
    "Case 1 - Good assembly (all parts)": ("case1", "Real_good.jpg", False),
    "Case 2 - Plate, top 2 bolts missing": ("case2", "Real_good.jpg", False),
}

st.set_page_config(page_title="CAD vs Real - Part Inspection", page_icon="🔩", layout="wide",
                   initial_sidebar_state="expanded")


# ---------------------------------------------------------------- helpers
def decode(file_bytes):
    img = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not read image")
    return img


def parse_parts(json_bytes):
    data = json.loads(json_bytes.decode("utf-8"))
    parts = []
    for _, lst in data.items():
        for p in lst:
            parts.append((p["Name"], int(p["StencilValue"])))
    return parts


def read_sample(folder, name):
    with open(os.path.join(SAMPLES, folder, name), "rb") as f:
        return f.read()


@st.cache_data(show_spinner=False, max_entries=8)
def run_inspection(real_b, cad_b, mask_b, json_b, ref_b):
    real, cad, mask = decode(real_b), decode(cad_b), decode(mask_b)
    if cad.shape[:2] != real.shape[:2]:
        cad = cv2.resize(cad, real.shape[1::-1])
    if mask.shape[:2] != real.shape[:2]:
        mask = cv2.resize(mask, real.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    parts = parse_parts(json_b)
    t0 = time.time()
    if ref_b:
        ref = decode(ref_b)
        if ref.shape[:2] != real.shape[:2]:
            ref = cv2.resize(ref, real.shape[1::-1])
        results = pp.analyse_with_reference(real, ref, mask, parts)
        mode = "Mode B: CAD mask + golden reference photo"
    else:
        results = pp.analyse(real, cad, mask, parts)
        mode = "Mode A: CAD render + mask only"
    return real, cad, mask, results, mode, time.time() - t0


def fig_png(fig, dpi=130):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=dpi, bbox_inches="tight"); b.seek(0)
    return b.getvalue()


def make_pdf(fig):
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as t:
        path = t.name
    with PdfPages(path) as pdf:
        pdf.savefig(fig)
    compress_pdf(path)
    with open(path, "rb") as f:
        data = f.read()
    os.remove(path)
    return data


# ---------------------------------------------------------------- UI
st.title("🔩 CAD vs Real: Part Presence Inspection")
st.caption("Upload the CAD render, its stencil mask, the part JSON and a photo of the real assembly. "
           "Every part in the JSON is checked and marked PRESENT / ABSENT on both images.")

with st.sidebar:
    st.header("1. Input")
    source = st.radio("Data source", ["Use sample dataset", "Upload my own files"], index=0)
    if source == "Use sample dataset":
        choice = st.selectbox("Sample scenario", list(SAMPLE_SETS))
        folder, real_name, has_ref = SAMPLE_SETS[choice]
        use_ref = st.checkbox("Use golden reference photo (recommended)", value=has_ref, disabled=not has_ref,
                              help="Known-good real photo from the same viewpoint. Only Case 1 has one.")
        real_b = read_sample(folder, real_name)
        cad_b = read_sample(folder, "CAD.png")
        mask_b = read_sample(folder, "Mask.png")
        json_b = read_sample(folder, "parts.json")
        ref_b = read_sample(folder, "Real_good.jpg") if (use_ref and has_ref) else None
        title = choice
    else:
        up_real = st.file_uploader("Real image *", type=["png", "jpg", "jpeg", "bmp"])
        up_cad = st.file_uploader("CAD image *", type=["png", "jpg", "jpeg", "bmp"])
        up_mask = st.file_uploader("Mask image *", type=["png", "bmp", "tif", "tiff"],
                                   help="Stencil mask: red channel = part value from the JSON")
        up_json = st.file_uploader("Part names JSON *", type=["json"])
        up_ref = st.file_uploader("Golden reference photo (optional)", type=["png", "jpg", "jpeg", "bmp"],
                                  help="A known-good real photo from the same viewpoint. Makes the check much more reliable.")
        real_b = up_real.getvalue() if up_real else None
        cad_b = up_cad.getvalue() if up_cad else None
        mask_b = up_mask.getvalue() if up_mask else None
        json_b = up_json.getvalue() if up_json else None
        ref_b = up_ref.getvalue() if up_ref else None
        title = os.path.splitext(up_real.name)[0] if up_real else "Inspection"

    st.header("2. Run")
    ready = all(x is not None for x in (real_b, cad_b, mask_b, json_b))
    go = st.button("▶ Run inspection", type="primary", use_container_width=True, disabled=not ready)
    if not ready:
        st.info("Add the 4 required files to run.")

if go:
    st.session_state["job"] = (real_b, cad_b, mask_b, json_b, ref_b, title)

if "job" not in st.session_state:
    c1, c2 = st.columns(2)
    if source == "Use sample dataset":
        c1.image(decode(cad_b)[..., ::-1], caption="CAD image", use_container_width=True)
        c2.image(decode(real_b)[..., ::-1], caption="Real image", use_container_width=True)
    st.info("👈 Pick a sample or upload your files, then press **Run inspection**.")
    st.stop()

real_b, cad_b, mask_b, json_b, ref_b, title = st.session_state["job"]
try:
    with st.status("Running inspection...", expanded=True) as status:
        st.write("Reading images and part list")
        st.write("Aligning CAD mask to the real photo and checking every part")
        real, cad, mask, results, mode, secs = run_inspection(real_b, cad_b, mask_b, json_b, ref_b)
        st.write("Drawing results")
        fig = scenario_figure(real, cad, mask[..., 2], results, title, mode)
        png = fig_png(fig)
        status.update(label=f"Done in {secs:.1f} s", state="complete", expanded=False)
except Exception as e:  # show a readable error instead of a stack trace
    st.error(f"Could not run the inspection: {e}")
    st.stop()

judged = [r for r in results if r["status"] != "NOT_VISIBLE"]
cnt = {k: sum(r["status"] == k for r in judged) for k in ("PRESENT", "ABSENT", "MISPLACED", "UNCERTAIN")}
st.subheader(f"Result: {title}")
st.caption(mode)
m = st.columns(5)
m[0].metric("✅ Present", cnt["PRESENT"])
m[1].metric("❌ Absent", cnt["ABSENT"])
m[2].metric("↔️ Misplaced", cnt["MISPLACED"])
m[3].metric("⚠️ Check manually", cnt["UNCERTAIN"])
m[4].metric("👁️ Hidden (not judged)", len(results) - len(judged))

bad = [nice(r["part"]) for r in judged if r["status"] in ("ABSENT", "MISPLACED")]
if bad:
    st.error("**Absent / not as designed:** " + ", ".join(bad))
elif cnt["UNCERTAIN"]:
    st.warning("No part is confirmed missing, but some need a manual check.")
else:
    st.success("All visible parts are present.")

tab1, tab2, tab3 = st.tabs(["📄 Report", "🖼️ Full-size images", "📋 Table"])
with tab1:
    st.image(png, use_container_width=True)
with tab2:
    real_ann, cad_ann = pp.draw(real, cad, mask, results)
    a, b = st.columns(2)
    a.image(cad_ann[..., ::-1], caption="CAD image (annotated)", use_container_width=True)
    b.image(real_ann[..., ::-1], caption="Real image (annotated)", use_container_width=True)
with tab3:
    df = pd.DataFrame([{"#": i, "Part": nice(r["part"]), "Status": r["status"], "Score": r["score"],
                        "Visible px": r["visible_px"], "Offset (dx, dy)": f'({r["dx"]}, {r["dy"]})'}
                       for i, r in enumerate(judged, 1)])
    colors = {k: f"color: {v}; font-weight: bold" for k, v in COL.items()}
    st.dataframe(df.style.map(lambda v: colors.get(v, ""), subset=["Status"]),
                 use_container_width=True, hide_index=True)
    hidden = [nice(r["part"]) for r in results if r["status"] == "NOT_VISIBLE"]
    if hidden:
        with st.expander(f"{len(hidden)} parts hidden in this view (not judged)"):
            st.write(", ".join(hidden))

st.divider()
d1, d2, d3 = st.columns(3)
safe = "".join(ch if ch.isalnum() else "_" for ch in title)[:40]
d1.download_button("⬇ Download PDF report", make_pdf(fig), f"{safe}_report.pdf", "application/pdf",
                   use_container_width=True)
d2.download_button("⬇ Download JSON", json.dumps(results, indent=2), f"{safe}_report.json", "application/json",
                   use_container_width=True)
d3.download_button("⬇ Download CSV", pd.DataFrame(results).to_csv(index=False), f"{safe}_report.csv", "text/csv",
                   use_container_width=True)
plt.close(fig)
