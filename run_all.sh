#!/bin/sh
# Runs the presence checker on every scenario in the dataset.
cd "$(dirname "$0")"
D=data
# Mode A: CAD only (render + mask + json vs real photo)
for R in BG_00 BG_00_TestImage BG_00_TestImage2 BG_00_TestImage3; do
  python -I part_presence.py --real $D/$R.png --cad $D/FG_00.png --mask $D/Mask_00_00.bmp --json $D/0000.json --out output/cad_only --name case1_$R
done
python -I part_presence.py --real $D/TestCase2/BG_00.png --cad $D/TestCase2/FG_00.png --mask $D/TestCase2/Mask_00_00.bmp --json $D/TestCase2/0000.json --out output/cad_only --name case2_BG_00
# Mode B: CAD mask + golden reference photo (BG_00 = known-good assembly)
for R in BG_00_TestImage BG_00_TestImage2 BG_00_TestImage3; do
  python -I part_presence.py --real $D/$R.png --cad $D/FG_00.png --mask $D/Mask_00_00.bmp --json $D/0000.json --ref $D/BG_00.png --out output/with_reference --name case1_$R
done
