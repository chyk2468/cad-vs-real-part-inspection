"""
CAD vs Real part-presence checker (Problem Statement 1).

Inputs (same camera viewpoint, CAD render already registered to the photo):
  real  : photo of the physical assembly         (BG_00*.png / *_Real.jpeg)
  cad   : rendered CAD image                     (FG_00.png  / *_CAD.png)
  mask  : stencil mask, red channel = part id    (Mask_00_00.bmp / *_Mask.png)
  json  : part name -> stencil value             (0000.json / *_PartNamesToPixelMap.json)

For each part in the JSON:
  1. take its visible pixels from the mask (skip if too small to judge)
  2. compare the part's *structure* (edge/gradient map) in CAD vs Real with a
     small shift search (absorbs a few px of misregistration)   -> match score
  3. compare how much the part "stands out" from its surroundings in Real vs CAD
     (a missing bolt leaves flat plate behind)                    -> contrast score
  4. combine -> PRESENT / ABSENT / NOT_VISIBLE

Outputs: annotated Real + CAD images, side-by-side report image, JSON + CSV report.
"""
import argparse, csv, json, os
import cv2
import numpy as np

SCALE = 0.5            # work at half resolution (photos are ~12 MP)
MIN_AREA = 120         # visible px (at SCALE) needed to judge a part
SEARCH = 24            # +/- px global shift search (at SCALE)
LOCAL = 4              # +/- px per-part refinement (at SCALE)
PRESENT_THR = 0.45     # CAD-only: score >= this -> PRESENT
UNCERTAIN_THR = 0.30   # CAD-only: between the two -> UNCERTAIN (send to manual review)
REF_SIM = 0.60         # reference mode: NCC needed to call a part "same as golden"
REF_SEARCH = 40        # reference mode: +/- px search for a displaced part (at SCALE)
MISPLACED_PX = 12      # reference mode: offset (full-res px) above which a found part is MISPLACED


def judgeable(region):
    """Enough visible pixels, and not just scattered slivers (heavily occluded part)."""
    area = int(region.sum())
    if area < MIN_AREA:
        return False
    n, lab, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    biggest = stats[1:, cv2.CC_STAT_AREA].max() if n > 1 else 0
    return biggest >= max(MIN_AREA, 0.5 * area)


def load(path, flags=cv2.IMREAD_COLOR):
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_parts(json_path):
    with open(json_path) as f:
        data = json.load(f)
    parts = []
    for _, lst in data.items():           # {"<mask file>": [ {Name, StencilValue}, ... ]}
        for p in lst:
            parts.append((p["Name"], int(p["StencilValue"])))
    return parts


def norm_gray(bgr):
    """Grayscale + CLAHE so a dark CAD render and a bright photo are comparable."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)


N_BINS = 4  # edge-orientation bins (0, 45, 90, 135 deg, mod 180)


def oriented_edges(bgr):
    """Canny edges split by gradient orientation, each slightly dilated."""
    g = cv2.GaussianBlur(norm_gray(bgr), (5, 5), 0)
    med = np.median(g)
    edges = cv2.Canny(g, int(max(10, 0.5 * med)), int(min(255, 1.2 * med))) > 0
    gx = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1)
    b = ((np.degrees(np.arctan2(gy, gx)) % 180 + 22.5) // 45).astype(int) % N_BINS
    k = np.ones((5, 5), np.uint8)
    maps = []
    for i in range(N_BINS):
        e = (edges & (b == i)).astype(np.uint8)
        maps.append(cv2.dilate(e, k) > 0)
    return maps, edges


def contour_points(region):
    """Boundary pixels of a part and the orientation bin of their normal."""
    r = region.astype(np.uint8)
    border = (r - cv2.erode(r, np.ones((3, 3), np.uint8))) > 0
    f = cv2.GaussianBlur(r.astype(np.float32), (7, 7), 0)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0); gy = cv2.Sobel(f, cv2.CV_32F, 0, 1)
    ys, xs = np.where(border)
    b = ((np.degrees(np.arctan2(gy[ys, xs], gx[ys, xs])) % 180 + 22.5) // 45).astype(int) % N_BINS
    return ys, xs, b


def support(maps, ys, xs, b, dx, dy):
    H, W = maps[0].shape
    y = np.clip(np.round(ys + dy).astype(int), 0, H - 1); x = np.clip(np.round(xs + dx).astype(int), 0, W - 1)
    hit = np.zeros(len(ys), bool)
    for i in range(N_BINS):           # accept same bin or a neighbouring bin
        sel = (b == i) | (b == (i + 1) % N_BINS) | (b == (i - 1) % N_BINS)
        hit[sel] |= maps[i][y[sel], x[sel]]
    return hit.mean()


def rotate_pts(ys, xs, b, deg):
    """Rotate contour points (and their normal bins) about their centroid."""
    if deg == 0:
        return ys, xs, b
    cy, cx = ys.mean(), xs.mean()
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    ry = cy + (ys - cy) * c + (xs - cx) * s
    rx = cx + (xs - cx) * c - (ys - cy) * s
    nb = (b - int(round(deg / 45.0))) % N_BINS
    return ry, rx, nb


def best_pose(maps, ys, xs, b, gdx, gdy, angles):
    """Best outline support over small shifts and in-plane rotations."""
    best = (-1.0, 0, 0, 0)
    for a in angles:
        ry, rx, rb = rotate_pts(ys, xs, b, a)
        for dy in range(-LOCAL, LOCAL + 1):
            for dx in range(-LOCAL, LOCAL + 1):
                s = support(maps, ry, rx, rb, gdx + dx, gdy + dy)
                if s > best[0]:
                    best = (s, gdx + dx, gdy + dy, a)
    return best


def interior_texture(edges, ids, region, shift, parents):
    """Edge density inside the part minus that of the plate it sits on (0 = looks like bare plate)."""
    r = region.astype(np.uint8)
    rad = max(8, int(np.sqrt(r.sum()) * 0.8))
    ring = cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1,) * 2)) > 0
    ring = cv2.erode((ring & np.isin(ids, parents)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    e = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    e = np.roll(e, (-shift[1], -shift[0]), (0, 1))
    inside = e[region].mean()
    base = e[ring].mean() if ring.any() else 0.0
    return float(np.clip((inside - base) / 0.25, 0, 1))


def chance_level(edges, region):
    """Edge density in a ring around the part = outline support expected by luck."""
    r = region.astype(np.uint8)
    rad = max(6, int(np.sqrt(r.sum()) * 0.5))
    ring = cv2.dilate(r, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1,) * 2)) > 0
    ring &= ~region
    d = cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(d[ring].mean()) * 0.75 if ring.any() else 0.0   # ~3 of 4 bins accepted


def analyse(real_bgr, cad_bgr, mask_bgr, parts):
    real = cv2.resize(real_bgr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    cad = cv2.resize(cad_bgr, (real.shape[1], real.shape[0]), interpolation=cv2.INTER_AREA)
    ids = cv2.resize(mask_bgr[..., 2], (real.shape[1], real.shape[0]), interpolation=cv2.INTER_NEAREST)

    real_maps, real_edges = oriented_edges(real)
    cad_maps, _ = oriented_edges(cad)

    # 1) global registration refinement: best shift of the whole stencil outline
    allpts = contour_points(ids > 0)
    gbest = max(((support(real_maps, *allpts, dx, dy), dx, dy)
                 for dy in range(-SEARCH, SEARCH + 1, 2) for dx in range(-SEARCH, SEARCH + 1, 2)))
    gdx, gdy = gbest[1], gbest[2]

    tot = (ids > 0).sum()
    u, c = np.unique(ids[ids > 0], return_counts=True)
    parents = u[c > 0.05 * tot]                       # big carrier parts (box, cover)

    results = []
    for name, val in parts:
        region = ids == val
        area = int(region.sum())
        rec = {"part": name, "stencil": val, "visible_px": int(area / SCALE ** 2)}
        if not judgeable(region):
            rec.update(status="NOT_VISIBLE", score=None, outline=None, texture=None,
                       rot_deg=None, dx=0, dy=0)
            results.append(rec); continue
        ys, xs, b = contour_points(region)
        if len(ys) > 1500:                                  # subsample long outlines for speed
            k = np.linspace(0, len(ys) - 1, 1500).astype(int); ys, xs, b = ys[k], xs[k], b[k]
        small = val not in parents
        # fasteners can sit at any rotation (hex = 60 deg symmetry); big parts only a little
        angles = range(-30, 31, 5) if small else (-2, 0, 2)
        s_real, dx, dy, ang = best_pose(real_maps, ys, xs, b, gdx, gdy, angles)
        s_cad = support(cad_maps, ys, xs, b, 0, 0)
        ch = chance_level(real_edges, np.roll(region, (dy, dx), (0, 1)))
        outline = float(np.clip((s_real - ch) / max(min(s_cad, 1.0) - ch, 0.15), 0, 1))
        texture = interior_texture(real_edges, ids, region, (dx, dy), parents) if small else outline
        score = 0.7 * outline + 0.3 * texture
        hi, lo = (PRESENT_THR, UNCERTAIN_THR) if small else (0.20, 0.10)
        status = "PRESENT" if score >= hi else ("UNCERTAIN" if score >= lo else "ABSENT")
        rec.update(status=status, score=round(score, 3),
                   outline=round(outline, 3), texture=round(texture, 3), rot_deg=ang,
                   dx=int(dx / SCALE), dy=int(dy / SCALE))
        results.append(rec)
    return results


def masked_ncc(a, b, m):
    a = a[m].astype(np.float32); b = b[m].astype(np.float32)
    a -= a.mean(); b -= b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def analyse_with_reference(test_bgr, ref_bgr, mask_bgr, parts):
    """CAD mask tells WHERE each part is and WHAT it is called; a known-good real
    photo (golden sample) tells what it should LOOK like. Per part:
      sim_here  = similarity test vs golden at the CAD location
      sim_best  = best similarity within +/- REF_SEARCH px (part moved?)"""
    test = cv2.resize(test_bgr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    ref = cv2.resize(ref_bgr, (test.shape[1], test.shape[0]), interpolation=cv2.INTER_AREA)
    ids = cv2.resize(mask_bgr[..., 2], (test.shape[1], test.shape[0]), interpolation=cv2.INTER_NEAREST)
    tg, rg = norm_gray(test), norm_gray(ref)
    H, W = tg.shape
    results = []
    for name, val in parts:
        region = ids == val
        area = int(region.sum())
        rec = {"part": name, "stencil": val, "visible_px": int(area / SCALE ** 2)}
        if not judgeable(region):
            rec.update(status="NOT_VISIBLE", score=None, sim_here=None, sim_best=None, dx=0, dy=0)
            results.append(rec); continue
        m = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        ys, xs = np.where(m)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        t_ref, mm = rg[y0:y1, x0:x1], m[y0:y1, x0:x1]

        def sim(dx, dy):
            if y0 + dy < 0 or x0 + dx < 0 or y1 + dy > H or x1 + dx > W:
                return -1.0
            return masked_ncc(t_ref, tg[y0 + dy:y1 + dy, x0 + dx:x1 + dx], mm)

        here = max(sim(dx, dy) for dy in (-2, 0, 2) for dx in (-2, 0, 2))
        best, bdx, bdy = here, 0, 0
        if here < REF_SIM:
            for dy in range(-REF_SEARCH, REF_SEARCH + 1, 2):
                for dx in range(-REF_SEARCH, REF_SEARCH + 1, 2):
                    s = sim(dx, dy)
                    if s > best:
                        best, bdx, bdy = s, dx, dy
        off = np.hypot(bdx, bdy) / SCALE
        if here >= REF_SIM:
            status = "PRESENT"
        elif best >= REF_SIM and off > MISPLACED_PX:
            status = "MISPLACED"
        else:
            status = "ABSENT"
        rec.update(status=status, score=round(here, 3), sim_here=round(here, 3), sim_best=round(best, 3),
                   dx=int(bdx / SCALE), dy=int(bdy / SCALE))
        results.append(rec)
    return results


def draw(real_bgr, cad_bgr, mask_bgr, results):
    ids = mask_bgr[..., 2]
    out_real, out_cad = real_bgr.copy(), cad_bgr.copy()
    ov_r, ov_c = out_real.copy(), out_cad.copy()
    colors = {"PRESENT": (0, 200, 0), "ABSENT": (0, 0, 255), "MISPLACED": (0, 140, 255), "UNCERTAIN": (0, 220, 255)}
    big = {"box", "Box", "side_cover", "Side cover 2", "Side cover-1"}  # don't flood big parts
    th = max(2, real_bgr.shape[1] // 800)
    fs = real_bgr.shape[1] / 2500
    for r in results:
        if r["status"] not in colors:
            continue
        c = colors[r["status"]]
        reg = (ids == r["stencil"]).astype(np.uint8)
        cnts, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if r["part"] not in big:
            ov_c[reg > 0] = c
            if r["status"] != "PRESENT":
                ov_r[reg > 0] = c
        cv2.drawContours(out_cad, cnts, -1, c, th)
        cv2.drawContours(out_real, cnts, -1, c, th)
        if r["status"] in ("ABSENT", "MISPLACED", "UNCERTAIN"):
            x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
            label = {"ABSENT": "MISSING: ", "MISPLACED": "MOVED: ", "UNCERTAIN": "CHECK: "}[r["status"]]
            for img in (out_real, out_cad):
                cv2.rectangle(img, (x - 10, y - 10), (x + w + 10, y + h + 10), c, th * 2)
                cv2.putText(img, label + r["part"][:28], (x, max(y - 20, 30)),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, c, th * 2, cv2.LINE_AA)
    out_real = cv2.addWeighted(ov_r, 0.35, out_real, 0.65, 0)
    out_cad = cv2.addWeighted(ov_c, 0.35, out_cad, 0.65, 0)
    return out_real, out_cad


def report_panel(real_ann, cad_ann, results, title):
    h = 900
    s = h / real_ann.shape[0]
    a = cv2.resize(cad_ann, None, fx=s, fy=s); b = cv2.resize(real_ann, None, fx=s, fy=s)
    cv2.putText(a, "CAD", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    cv2.putText(b, "REAL", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
    table = np.full((h, 620, 3), 255, np.uint8)
    cv2.putText(table, title[:40], (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    y = 62
    judged = [r for r in results if r["status"] != "NOT_VISIBLE"]
    for r in judged:
        c = {"PRESENT": (0, 150, 0), "ABSENT": (0, 0, 230), "MISPLACED": (0, 110, 230), "UNCERTAIN": (0, 150, 190)}[r["status"]]
        cv2.putText(table, f'{r["part"][:36]:36s} {r["status"]:9s} {r["score"]:.2f}', (10, y),
                    cv2.FONT_HERSHEY_PLAIN, 1.15, c, 1 + (r["status"] == "ABSENT"))
        y += 24
    nv = [r["part"] for r in results if r["status"] == "NOT_VISIBLE"]
    if nv:
        cv2.putText(table, f"Not visible in this view: {len(nv)} parts", (10, y + 10),
                    cv2.FONT_HERSHEY_PLAIN, 1.15, (120, 120, 120), 1)
    return np.hstack([a, b, table])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--cad", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", default="output")
    ap.add_argument("--name", default=None)
    ap.add_argument("--ref", default=None,
                    help="optional known-good real photo (golden sample) from the same viewpoint")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    name = a.name or os.path.splitext(os.path.basename(a.real))[0]
    real, cad, mask = load(a.real), load(a.cad), load(a.mask)
    if cad.shape[:2] != real.shape[:2]:
        cad = cv2.resize(cad, real.shape[1::-1])
    if mask.shape[:2] != real.shape[:2]:
        mask = cv2.resize(mask, real.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    parts = load_parts(a.json)

    if a.ref:
        ref = load(a.ref)
        if ref.shape[:2] != real.shape[:2]:
            ref = cv2.resize(ref, real.shape[1::-1])
        results = analyse_with_reference(real, ref, mask, parts)
        mode = "CAD mask + golden reference"
    else:
        results = analyse(real, cad, mask, parts)
        mode = "CAD only"
    real_ann, cad_ann = draw(real, cad, mask, results)
    cv2.imwrite(os.path.join(a.out, f"{name}_real_annotated.jpg"), real_ann)
    cv2.imwrite(os.path.join(a.out, f"{name}_cad_annotated.jpg"), cad_ann)
    cv2.imwrite(os.path.join(a.out, f"{name}_report.jpg"), report_panel(real_ann, cad_ann, results, name))
    with open(os.path.join(a.out, f"{name}_report.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(a.out, f"{name}_report.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys())); w.writeheader(); w.writerows(results)

    print(f"\n== {name}  [{mode}] ==")
    for st in ("PRESENT", "ABSENT", "MISPLACED", "UNCERTAIN", "NOT_VISIBLE"):
        lst = [r for r in results if r["status"] == st]
        if not lst:
            continue
        print(f"{st:12s} ({len(lst)}): " + ", ".join(
            f'{r["part"]}' + (f'[{r["score"]}]' if r["score"] is not None else '') for r in lst))


if __name__ == "__main__":
    main()
