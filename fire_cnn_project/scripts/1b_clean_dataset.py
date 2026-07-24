"""
Scan dataset/ and remove any file that is not a valid JPEG/PNG/GIF/BMP image.
Run this AFTER 1_download_dataset.py and BEFORE 2_train_cnn.py if you hit:
  "Unknown image file format. One of JPEG, PNG, GIF, BMP required."
"""
import os
from pathlib import Path

# Pillow is already in requirements.txt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

VALID_EXT = {".jpg", ".jpeg", ".png", ".gif", ".bmp"}
VALID_FORMATS = {"JPEG", "PNG", "GIF", "BMP", "MPO"}  # MPO = multi-frame JPEG, fine

removed = 0
kept = 0
if not DATASET.exists():
    raise SystemExit(f"Dataset folder not found: {DATASET}\nRun 1_download_dataset.py first.")

for path in DATASET.rglob("*"):
    if not path.is_file():
        continue
    # Drop files with wrong extension outright
    if path.suffix.lower() not in VALID_EXT:
        print(f"REMOVE (bad ext): {path}")
        path.unlink(missing_ok=True)
        removed += 1
        continue
    # Try to actually decode the image
    try:
        with Image.open(path) as im:
            im.verify()  # checks header
        with Image.open(path) as im:
            im.load()    # full decode
            fmt = (im.format or "").upper()
        if fmt not in VALID_FORMATS:
            raise ValueError(f"unsupported format: {fmt}")
        kept += 1
    except Exception as e:
        print(f"REMOVE (corrupt): {path}  [{e}]")
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        removed += 1

print(f"\nDone. Kept {kept} valid images, removed {removed} bad files.")
