"""Builds a clear, compact output PDF from the part_presence.py results.
Images are cropped to the assembly; contours, markers and all text are vector (sharp at any zoom)."""
import io, json, os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.offsetbox import OffsetImage, AnnotationBbox  # noqa: F401
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "Output_Screenshots.pdf")
IMG_W = 1500        # px width of each embedded crop
JPEG_Q = 85

COL = {"PRESENT": "#1a9e3a", "ABSENT": "#e02020", "MISPLACED": "#ff8c00",
       "UNCERTAIN": "#e6a800", "NOT_VISIBLE": "#999999"}
LABEL = {"PRESENT": "PRESENT", "ABSENT": "ABSENT (missing)", "MISPLACED": "MISPLACED",
         "UNCERTAIN": "UNCERTAIN (check)"}

SCEN = [
    dict(real="BG_00_TestImage.png", cad="FG_00.png", mask="Mask_00_00.bmp", sub="",
         rep="output/with_reference/case1_BG_00_TestImage_report.json",
         title="Test 1: top-right bolt + washer removed",
         mode="Mode B: CAD mask + golden reference photo",
         truth="Top-right bolt head and its large washer are missing."),
    dict(real="BG_00_TestImage2.png", cad="FG_00.png", mask="Mask_00_00.bmp", sub="",
         rep="output/with_reference/case1_BG_00_TestImage2_report.json",
         title="Test 2: top-right bolt + washer moved / rotated / resized",
         mode="Mode B: CAD mask + golden reference photo",
         truth="Top-right bolt and washer no longer match the design position/shape."),
    dict(real="BG_00_TestImage3.png", cad="FG_00.png", mask="Mask_00_00.bmp", sub="",
         rep="output/with_reference/case1_BG_00_TestImage3_report.json",
         title="Test 3: top-left bolt head scribbled over",
         mode="Mode B: CAD mask + golden reference photo",
         truth="Top-left bolt head is not a valid bolt; washer is still there."),
    dict(real="BG_00_TestImage.png", cad="FG_00.png", mask="Mask_00_00.bmp", sub="",
         rep="output/cad_only/case1_BG_00_TestImage_report.json",
         title="Test 1 again: CAD-only mode (no reference photo)",
         mode="Mode A: CAD render + mask only",
         truth="Top-right bolt head and its large washer are missing."),
    dict(real="BG_00.png", cad="FG_00.png", mask="Mask_00_00.bmp", sub="TestCase2",
         rep="output/cad_only/case2_BG_00_report.json",
         title="Test Case 2: bolted plate, top two bolts missing",
         mode="Mode A: CAD render + mask only",
         truth="The two top bolts on the plate are missing (holes visible)."),
]


def nice(name):
    if name.startswith("hex nut style"):
        return "Bolt head (" + name.split("_")[-1] + ")"
    return name.replace("_", " ")


def crop_box(ids):
    ys, xs = np.where(ids > 0)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    my, mx = int(0.06 * (y1 - y0)), int(0.06 * (x1 - x0))
    H, W = ids.shape
    return max(0, y0 - my), min(H, y1 + my), max(0, x0 - mx), min(W, x1 + mx)


def jpeg_array(bgr, w):
    s = w / bgr.shape[1]
    small = cv2.resize(bgr, (w, int(bgr.shape[0] * s)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "JPEG", quality=JPEG_Q); b.seek(0)
    return np.array(Image.open(b)), s


def draw_panel(ax, bgr, ids, box, results, title):
    y0, y1, x0, x1 = box
    img, s = jpeg_array(bgr[y0:y1, x0:x1], IMG_W)
    ax.imshow(img, interpolation="lanczos")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=6)
    ax.axis("off")
    for r in results:
        if r["status"] == "NOT_VISIBLE":
            continue
        reg = (ids[y0:y1, x0:x1] == r["stencil"]).astype(np.uint8)
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        big = reg.sum() > 0.05 * (ids[y0:y1, x0:x1] > 0).sum()
        c = COL[r["status"]]
        for cn in cnts:
            if cv2.contourArea(cn) < 40:
                continue
            p = cn[:, 0, :] * s
            p = np.vstack([p, p[:1]])
            lw = 1.0 if big else (2.6 if r["status"] != "PRESENT" else 1.6)
            ax.plot(p[:, 0], p[:, 1], color=c, lw=lw, alpha=0.95)
            if not big and r["status"] != "PRESENT":
                ax.fill(p[:, 0], p[:, 1], color=c, alpha=0.30, lw=0)
        if cnts and not big:
            cn = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cn)
            if r["status"] != "PRESENT":
                pad = 10
                ax.add_patch(plt.Rectangle(((x - pad) * s, (y - pad) * s), (w + 2 * pad) * s, (h + 2 * pad) * s,
                                           fill=False, ec=c, lw=2.5))
            washer = "washer" in r["part"].lower()
            tx = x * s - 3 if washer else (x + w) * s + 3
            ax.text(tx, y * s - 3, str(r["_n"]), fontsize=8.5, fontweight="bold",
                    color="white", ha="right" if washer else "left", va="bottom",
                    bbox=dict(boxstyle="circle,pad=0.18", fc=c, ec="white", lw=0.8))


def scenario_page(pdf, sc):
    d = os.path.join(D, sc["sub"]) if sc["sub"] else D
    real = cv2.imread(os.path.join(d, sc["real"]))
    cad = cv2.imread(os.path.join(d, sc["cad"]))
    ids = cv2.imread(os.path.join(d, sc["mask"]))[..., 2]
    results = json.load(open(os.path.join(HERE, sc["rep"])))
    fig = scenario_figure(real, cad, ids, results, sc["title"], sc["mode"], sc["truth"])
    pdf.savefig(fig); plt.close(fig)


def scenario_figure(real, cad, ids, results, title, mode, truth=""):
    """One A4-landscape result page: CAD | Real with outlines + numbered parts, table, summary."""
    if cad.shape[:2] != real.shape[:2]:
        cad = cv2.resize(cad, real.shape[1::-1])
    if ids.shape[:2] != real.shape[:2]:
        ids = cv2.resize(ids, real.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    results = [dict(r) for r in results]
    judged = [r for r in results if r["status"] != "NOT_VISIBLE"]
    for i, r in enumerate(judged, 1):
        r["_n"] = i
    box = crop_box(ids)

    fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
    fig.text(0.03, 0.955, title, fontsize=17, fontweight="bold")
    fig.text(0.03, 0.925, mode + (("   |   Ground truth: " + truth) if truth else ""), fontsize=10, color="#444")
    ax1 = fig.add_axes([0.02, 0.27, 0.36, 0.63])
    ax2 = fig.add_axes([0.39, 0.27, 0.36, 0.63])
    draw_panel(ax1, cad, ids, box, judged, "CAD image")
    draw_panel(ax2, real, ids, box, judged, "Real image")

    # results table (vector text)
    axt = fig.add_axes([0.765, 0.06, 0.225, 0.84]); axt.axis("off")
    axt.text(0, 1.0, "Part results", fontsize=12, fontweight="bold", va="top")
    y, dy = 0.955, min(0.05, 0.93 / (len(judged) + 3))
    for r in judged:
        c = COL[r["status"]]
        axt.text(0.0, y, f'{r["_n"]:>2}', fontsize=8.5, fontweight="bold", color="white", va="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc=c, ec="none"))
        axt.text(0.11, y, nice(r["part"])[:26], fontsize=8.5, va="center",
                 fontweight="bold" if r["status"] != "PRESENT" else "normal")
        axt.text(1.0, y, r["status"].replace("_", " "), fontsize=8, color=c, va="center", ha="right",
                 fontweight="bold")
        y -= dy
    nv = len(results) - len(judged)
    axt.text(0, y - 0.01, f"{nv} more parts are hidden in this\nview (not judged).", fontsize=8, color="#777", va="top")

    # summary box
    missing = [nice(r["part"]) for r in judged if r["status"] in ("ABSENT", "MISPLACED")]
    check = [nice(r["part"]) for r in judged if r["status"] == "UNCERTAIN"]
    present = [r for r in judged if r["status"] == "PRESENT"]
    axs = fig.add_axes([0.03, 0.04, 0.72, 0.19]); axs.axis("off")
    axs.add_patch(plt.Rectangle((0, 0), 1, 1, fc="#f6f7f9", ec="#d0d4da", transform=axs.transAxes))
    axs.text(0.015, 0.82, f"Present: {len(present)} parts (green)", fontsize=11, color=COL["PRESENT"], fontweight="bold")
    axs.text(0.015, 0.55, "Absent / not as designed: " + (", ".join(missing) if missing else "none"),
             fontsize=11, color=COL["ABSENT"], fontweight="bold", wrap=True)
    axs.text(0.015, 0.28, "Needs manual check: " + (", ".join(check) if check else "none"),
             fontsize=10.5, color="#b08200", fontweight="bold", wrap=True)
    axs.text(0.015, 0.06, "Green = present  |  Red = absent  |  Orange = misplaced  |  Yellow = uncertain",
             fontsize=9, color="#555")
    return fig


def compress_pdf(path, limit=950_000):
    """matplotlib embeds images losslessly -> recompress only the photos as JPEG (text/lines stay vector)."""
    import fitz, shutil
    for q in (85, 78, 70, 60):
        doc = fitz.open(path)
        doc.rewrite_images(quality=q, lossy=True, lossless=True, bitonal=False, color=True, gray=True)
        doc.save(path + ".tmp", garbage=4, deflate=True); doc.close()
        if os.path.getsize(path + ".tmp") < limit:
            break
    shutil.move(path + ".tmp", path)
    return q


def summary_page(pdf):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.05, 0.92, "CAD vs Real: Part Presence Check (Output)", fontsize=22, fontweight="bold")
    fig.text(0.05, 0.875, "Problem Statement 1: is every part listed in the JSON present in the real image?",
             fontsize=12, color="#444")
    txt = ("How it works:\n"
           "  1. Each part's pixels are taken from the CAD stencil mask (part name and value from the JSON).\n"
           "  2. Mode A (CAD only): the part's CAD outline is matched to edges in the real photo, with shift and\n"
           "     rotation search, plus an interior-texture check (a missing bolt leaves flat plate).\n"
           "  3. Mode B (CAD mask + golden photo): each part region is compared with a known-good real photo,\n"
           "     with a shift search to tell MISPLACED apart from ABSENT.\n"
           "  4. Results are drawn on both the CAD and the Real image and saved as JSON/CSV.")
    fig.text(0.05, 0.82, txt, fontsize=11, va="top", family="DejaVu Sans")
    rows = [["Scenario", "Ground truth", "Mode B (golden ref)", "Mode A (CAD only)"],
            ["Test 1", "TR bolt + washer removed", "Correct: both ABSENT", "Correct: both ABSENT"],
            ["Test 2", "TR bolt + washer moved", "Correct: both flagged", "Washer flagged as uncertain"],
            ["Test 3", "TL bolt head scribbled", "Correct: bolt ABSENT", "Missed (scribble looks like edges)"],
            ["Test Case 2", "Top 2 bolts missing", "No golden photo given", "Both flagged UNCERTAIN; others PRESENT"]]
    ax = fig.add_axes([0.05, 0.30, 0.9, 0.30]); ax.axis("off")
    t = ax.table(cellText=rows[1:], colLabels=rows[0], loc="upper center", cellLoc="left",
                 colWidths=[0.12, 0.24, 0.24, 0.40])
    t.auto_set_font_size(False); t.set_fontsize(11); t.scale(1, 2.2)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("#c8ccd2")
        if r == 0:
            cell.set_facecolor("#2b3a55"); cell.set_text_props(color="white", fontweight="bold")
        elif c == 2:
            cell.set_text_props(color=COL["PRESENT"], fontweight="bold")
        elif c == 3:
            cell.set_text_props(color="#b08200" if r != 1 else COL["PRESENT"], fontweight="bold")
    fig.text(0.05, 0.22, "Legend: Green = present   Red = absent   Orange = misplaced   Yellow = uncertain (manual check)",
             fontsize=10, color="#555")
    pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    with PdfPages(OUT) as pdf:
        summary_page(pdf)
        for sc in SCEN:
            scenario_page(pdf, sc)
    q = compress_pdf(OUT)
    print(OUT, os.path.getsize(OUT), "bytes, jpeg quality", q)
