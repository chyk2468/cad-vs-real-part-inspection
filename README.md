# CAD vs Real: Part Presence Check (Problem Statement 1)

Takes a CAD render, its stencil mask, the part list (JSON) and a photo of the real
assembly, and reports every part in the JSON as **PRESENT**, **ABSENT**, **MISPLACED**,
**UNCERTAIN** or **NOT_VISIBLE**. The result is drawn on both the CAD and the Real image.

## Dataset (from the Drive folder)

| File | Meaning |
|---|---|
| `data/BG_00.png` | Real photo, known-good assembly (all parts fitted) |
| `data/BG_00_TestImage.png` | Real photo, top-right bolt + washer removed |
| `data/BG_00_TestImage2.png` | Real photo, top-right bolt + washer moved, rotated and resized |
| `data/BG_00_TestImage3.png` | Real photo, top-left bolt head scribbled over (washer still there) |
| `data/FG_00.png` | CAD render from the same viewpoint |
| `data/Mask_00_00.bmp` | Stencil mask. The **red channel** holds the part id |
| `data/0000.json` | Part name → stencil value |
| `data/TestCase2/*` | Second assembly (bolted plate). The top 2 bolts are missing in the real photo |

## Run

```
pip install opencv-python numpy
python part_presence.py --real data/BG_00_TestImage.png --cad data/FG_00.png \
       --mask data/Mask_00_00.bmp --json data/0000.json --out output --name test1
# optional: add a golden reference photo (known-good real assembly)
python part_presence.py ... --ref data/BG_00.png
sh run_all.sh          # runs every scenario -> output/cad_only, output/with_reference
```

Outputs for each run: `*_report.jpg` (CAD | Real | table side by side),
`*_real_annotated.jpg`, `*_cad_annotated.jpg`, `*_report.json`, `*_report.csv`.
Colours: green = present, red = missing, orange = moved, yellow = check manually.

## Method

1. **Parts from the mask.** Each JSON entry gives a stencil value. The pixels with that value are the part's visible region.
   A part is `NOT_VISIBLE` (not judged) if it has too few visible pixels, or if it only shows up as scattered slivers because it is hidden behind other parts.
2. **Mode A: CAD only** (`analyse`)
   - Orientation-aware **edge-support / chamfer matching**: for each boundary pixel of the part's CAD outline, check whether the real photo has an edge nearby with the same orientation.
   - One global shift search fixes the CAD↔photo misregistration. Then each part gets a small local shift search, plus a **±30° rotation search** for fasteners, because real bolt heads never sit at the same rotation as the CAD.
   - The score is normalised by chance (the edge density around the part) and by how visible the same outline is in the CAD render. An **interior-texture** cue is added on top: a missing bolt leaves bare, flat plate.
   - Result: PRESENT ≥ 0.45, UNCERTAIN 0.30–0.45, ABSENT < 0.30. Large carrier parts (box, covers) use lower thresholds.
3. **Mode B: CAD mask + golden reference** (`analyse_with_reference`, `--ref`)
   - The CAD mask says *where* each part is and *what it is called*. A known-good real photo says what the part *should look like*.
   - Per part: masked NCC between the test image and the golden image at the CAD location. If that fails, a ±80 px search tells **MISPLACED** (found elsewhere) apart from **ABSENT**.

## Results on the provided data

| Scenario | Mode B (with golden reference) | Mode A (CAD only) |
|---|---|---|
| Test1: bolt + washer removed | ✅ `…BRep_1.021` + `large_washer_1` ABSENT, everything else PRESENT | ✅ the same two ABSENT |
| Test2: bolt + washer moved/rotated/resized | ✅ `…BRep_1.021` + `large_washer_1` flagged (no longer match the design) | ⚠️ washer UNCERTAIN, bolt still looks "present" |
| Test3: bolt head scribbled | ✅ only `…BRep_1.017` ABSENT | ❌ the scribble's edges look like a bolt |
| TestCase2: top 2 bolts missing | n/a (no golden photo) | ⚠️ `Bolts_M8_1/2` UNCERTAIN, `Bolts_M8_3/4` PRESENT (0.86–0.90) |

**Honest limits of CAD-only:**
- The render and the photo differ a lot: different colours, no stamped markings in the CAD, and different bolt rotation. A pure CAD-to-photo comparison therefore gives a grey zone, which is reported as UNCERTAIN.
- `M8_nuts_3` (the inner bolt) is always flagged in case 1. The real build differs from the CAD there.
- With one golden photo for each station or viewpoint, the check becomes reliable. That is the recommended production setup (see `ARCHITECTURE_PS2.md`).

## Streamlit web app

```
pip install -r requirements.txt
streamlit run app.py          # opens http://localhost:8501
```

- **Use sample dataset**: pick a scenario (Test 1/2/3, good assembly, Case 2) and press **Run inspection**.
- **Upload my own files**: Real image, CAD image, Mask, JSON (+ optional golden reference photo).
- The app shows counts (present / absent / misplaced / check), the report page, full-size annotated
  CAD and Real images, and a colour-coded table. You can download the PDF, JSON and CSV.

### Host on Streamlit Community Cloud (free)
1. Push this folder to a GitHub repo. `data/` and `output/` are ignored. `samples/` (12 MB) carries the demo data.
2. Go to https://share.streamlit.io, then **Create app**. Pick the repo, set the branch, and set **Main file = `app.py`**. Then **Deploy**.
3. You get a public URL like `https://<name>.streamlit.app`.
