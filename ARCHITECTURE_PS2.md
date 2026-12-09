# Problem Statement 2: Is each part at the correct location and the correct size?

Goal: go beyond present/absent. For each part, say whether it sits **where the CAD says**
and has **the dimensions the CAD says**, within a tolerance, and give the error in mm.

## High-level architecture

```
                ┌───────────────────────── OFFLINE (once per product / station) ─────────────────────────┐
 CAD (STEP/GLB) │ 1. Scene setup: calibrated camera K, lens distortion, fixture pose                        │
 + BOM / PMI    │ 2. Render per viewpoint: RGB, instance mask (stencil), DEPTH, normals, part-ID → name JSON │
                │ 3. Per-part spec: 3D centroid, axes, key dims (hex AF, washer OD, plate W×H), tolerances   │
                │ 4. Optional: golden real photo per viewpoint + synthetic training set (domain-randomised)  │
                └────────────────────────────────────────────────┬──────────────────────────────────────────┘
                                                                 │ part specs, masks, depth
                ┌─────────────────────────────── ONLINE (every inspected unit) ──────────────────────────────┐
 Camera image ─►│ A. Preprocess: undistort, white-balance, (optional) depth / stereo / structured light       │
                │ B. Global registration CAD↔image: 2D-3D pose (PnP on fiducials / plate corners / edges),   │
                │    refine with edge-based ICP (chamfer) → gives the pixel ↔ mm scale on each surface plane   │
                │ C. Per-part detection & segmentation in the REAL image                                    │
                │    • instance-segmentation model (Mask R-CNN / YOLOv8-seg / SAM prompted by CAD boxes)      │
                │      trained on synthetic renders + few real images                                       │
                │    • class = part type (bolt M8, washer, nut…); matched 1:1 to CAD instances (Hungarian on │
                │      distance + class + size)                                                             │
                │ D. Measurement per matched part                                                           │
                │    • Location: Δ = centroid_real − centroid_CAD, back-projected to mm on the part's plane   │
                │      (homography from step B, or depth if available); also rotation, and tilt from normals │
                │    • Dimension: fit primitives to the real mask/edges (hexagon → across-flats, circle →    │
                │      diameter, rectangle → W×H, using sub-pixel edges); compare with the CAD spec in mm    │
                │    • Shape agreement: IoU / Chamfer distance of real contour vs CAD contour after alignment │
                │ E. Decision engine: per-part rules from PMI tolerances                                    │
                │      PRESENT_OK | MISSING | MISPLACED (|Δ|>tol) | WRONG_SIZE (|Δdim|>tol) | WRONG_PART |     │
                │      EXTRA_PART (real detection with no CAD match) | UNCERTAIN (low confidence → human)     │
                │ F. Output: overlay (CAD vs real contours, arrows for offset), JSON/CSV report, MES/QMS API  │
                └───────────────────────────────────────────────────────────────────────────────────────────┘
                                         │ operator feedback / confirmed defects
                                         ▼
                      Active-learning loop: label hard cases → retrain segmenter, retune tolerances
```

## Key design decisions

| Concern | Choice | Why |
|---|---|---|
| Pixel → mm | Calibrated camera + CAD pose (PnP), or a depth camera | Location and size need metric units. One camera gives scale only on known planes, so use a homography for each CAD face |
| Registration | Coarse: fiducials or plate corners. Fine: edge-chamfer ICP (as in the PS1 code's global shift search) | A small misregistration would otherwise read as "misplaced" |
| Finding parts | Instance segmentation trained on **synthetic CAD renders** (domain randomisation) plus a few real images. The CAD mask is used as the prior or prompt | The PS1 work showed that comparing raw pixels between CAD and photo is weak. Learned features close that gap |
| Correspondence | Hungarian matching of CAD instances to detections (cost = distance + class + size) | Handles repeated identical parts (5 bolts) and spots swapped or extra parts |
| Size measurement | Sub-pixel edge fitting of primitives (hexagon, circle, rectangle) | Accurate, explainable, and unaffected by rotation |
| 3D effects | Depth or stereo, or a 2nd viewpoint, for height-type checks (bolt not fully tightened, tilted plate) | One 2D view cannot see out-of-plane errors |
| Tolerances | Taken from CAD PMI / BOM per part (e.g. ±1 mm position, ±0.3 mm dims) | The rules come from the engineering spec, not hand-tuned thresholds |
| Golden sample | Optional per-station reference image | Cheap and very robust in a fixed fixture (PS1 Mode B shows this) |

## How the existing PS1 code extends to PS2

- `analyse_with_reference` already returns the best offset `(dx, dy)` and a **MISPLACED** state. Changing pixels to mm with the calibrated homography gives the position error.
- `best_pose` (CAD-only) already estimates each part's shift and **rotation** against its CAD outline. Adding a scale search (0.8–1.2×) gives a first-order **size** check: the best scale far from 1.0 means wrong size.
- For example, in Test2 the top-right bolt + washer were moved, rotated and resized. The current code flags it. The PS2 pipeline would label it MISPLACED + WRONG_SIZE with the mm values.

## Tech stack

Python, OpenCV (calibration, PnP, edges, fitting), PyTorch + Ultralytics/Detectron2 (segmentation),
BlenderProc / Unity Perception (synthetic data from CAD), Open3D (depth/ICP), FastAPI service,
SQLite/Postgres for results, a simple web dashboard for operators.

## Validation

- Seeded defect set: remove, shift (1/2/5 mm), rotate, and swap the size (M8 vs M10) of each part.
- Metrics: per-part detection precision/recall, mean absolute position error (mm), dimension error (mm), false-reject rate.
- Gauge R&R: repeat the same unit 10×, so the measurement spread is well under the tolerance.
