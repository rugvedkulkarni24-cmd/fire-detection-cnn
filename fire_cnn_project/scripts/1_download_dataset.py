
import os, io, zipfile, random, shutil, urllib.request, ssl

random.seed(42)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "dataset", "_raw")
OUT  = os.path.join(ROOT, "dataset")


URL = "https://github.com/DeepQuestAI/Fire-Smoke-Dataset/releases/download/v1/FIRE-SMOKE-DATASET.zip"

os.makedirs(RAW, exist_ok=True)
zip_path = os.path.join(RAW, "fire.zip")

if not os.path.exists(zip_path):
    print(f"Downloading dataset (~150 MB) from:\n  {URL}")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(URL, context=ctx) as r, open(zip_path, "wb") as f:
        shutil.copyfileobj(r, f)
    print("Download complete.")
else:
    print("Zip already downloaded, skipping.")

print("Extracting...")
with zipfile.ZipFile(zip_path) as z:
    z.extractall(RAW)

SRC = os.path.join(RAW, "FIRE-SMOKE-DATASET")
MAP = {
    ("Train", "Fire"):    ("train", "fire"),
    ("Train", "Smoke"):   ("train", "fire"),
    ("Train", "Neutral"): ("train", "no_fire"),
    ("Test",  "Fire"):    ("val",   "fire"),
    ("Test",  "Smoke"):   ("val",   "fire"),
    ("Test",  "Neutral"): ("val",   "no_fire"),
}

for (split_src, cls_src), (split_dst, cls_dst) in MAP.items():
    src_dir = os.path.join(SRC, split_src, cls_src)
    dst_dir = os.path.join(OUT, split_dst, cls_dst)
    os.makedirs(dst_dir, exist_ok=True)
    if not os.path.isdir(src_dir):
        print(f"  ! missing: {src_dir}")
        continue
    n = 0
    for name in os.listdir(src_dir):
        s = os.path.join(src_dir, name)
        d = os.path.join(dst_dir, f"{split_src}_{cls_src}_{name}")
        if os.path.isfile(s):
            shutil.copyfile(s, d)
            n += 1
    print(f"  {split_src}/{cls_src:8s} -> {split_dst}/{cls_dst:8s}  ({n} images)")

print("\nDone. Folder layout:")
for split in ("train", "val"):
    for cls in ("fire", "no_fire"):
        p = os.path.join(OUT, split, cls)
        print(f"  {split}/{cls}: {len(os.listdir(p))} images")
