import argparse, hashlib, json, os, random, shutil, zipfile
from pathlib import Path
from collections import defaultdict
from PIL import Image

IMG_SIZE = 224
JPEG_QUALITY = 85
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw_sources"
OUT = ROOT / "data"
MAPPING_FILE = OUT / "class_mapping.json"
LABELS_CSV = OUT / "labels.csv"

def load_mapping():
    if not MAPPING_FILE.exists(): raise SystemExit(f"Missing {MAPPING_FILE}")
    return json.loads(MAPPING_FILE.read_text(encoding="utf-8-sig"))

def normalize(name: str) -> str:
    return name.lower().replace("___", "_").replace(" ", "_").replace("-", "_").strip("_")

def image_hash(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""): h.update(chunk)
    return h.hexdigest()

def gather_class_images(src_dir: Path, wanted_norm: str):
    images = []
    for p in src_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            if normalize(p.parent.name) == wanted_norm: images.append(p)
    return images

def resize_and_save(src: Path, dst: Path):
    try:
        with Image.open(src) as im:
            im = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
            dst.parent.mkdir(parents=True, exist_ok=True)
            im.save(dst, "JPEG", quality=JPEG_QUALITY, optimize=True)
        return True
    except Exception as e:
        print(f"[warn] could not process {src}: {e}")
        return False

def make_zip(folder: Path, zip_path: Path):
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in folder.rglob("*"):
            if f.is_file(): z.write(f, f.relative_to(folder))
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    marker = "  ! OVER 50MB!" if size_mb > 50 else ""
    print(f"  -> {zip_path.name}: {size_mb:.1f} MB{marker}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    mapping = load_mapping()
    tmp_dir = OUT / "_tmp"
    if tmp_dir.exists(): shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    label_rows = []

    for crop_name, cfg in mapping["train"].items():
        print(f"\n=== TRAIN: {crop_name} ===")
        src_root = RAW / cfg["source_dir"]
        if not src_root.exists():
            print(f"[warn] source missing: {src_root}")
            continue
        crop_out = tmp_dir / "train" / crop_name
        seen_hashes = set()
        for canonical, variants in cfg["classes"].items():
            found = []
            for v in variants: found.extend(gather_class_images(src_root, normalize(v)))
            random.shuffle(found)
            kept = 0
            for img in found:
                if kept >= args.cap: break
                h = image_hash(img)
                if h in seen_hashes: continue
                seen_hashes.add(h)
                split = random.choices(list(SPLIT.keys()), weights=list(SPLIT.values()))[0]
                dst = crop_out / split / canonical / f"{img.stem}_{kept}.jpg"
                if resize_and_save(img, dst):
                    kept += 1
                    label_rows.append({"filename": str(dst.relative_to(tmp_dir)), "crop": crop_name, "disease": canonical, "split": split, "source": cfg["source_dir"]})
            status = "OK" if kept > 0 else "! WARN not found"
            print(f"  {canonical:35s} {kept:4d} images  {status}")

    for crop_name, cfg in mapping.get("field_test", {}).items():
        print(f"\n=== FIELD TEST: {crop_name} ===")
        src_root = RAW / cfg["source_dir"]
        if not src_root.exists(): continue
        crop_out = tmp_dir / "field_test" / crop_name
        for canonical, variants in cfg["classes"].items():
            found = []
            for v in variants: found.extend(gather_class_images(src_root, normalize(v)))
            kept = 0
            for img in found[:args.cap]:
                dst = crop_out / canonical / f"{img.stem}_{kept}.jpg"
                if resize_and_save(img, dst):
                    kept += 1
                    label_rows.append({"filename": str(dst.relative_to(tmp_dir)), "crop": crop_name, "disease": canonical, "split": "field_test", "source": cfg["source_dir"]})
            status = "OK" if kept > 0 else "! WARN not found"
            print(f"  {canonical:35s} {kept:4d} images  {status}")

    import csv
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "crop", "disease", "split", "source"])
        writer.writeheader()
        writer.writerows(label_rows)
    print(f"\nWrote {len(label_rows)} rows -> {LABELS_CSV}")

    print("\n=== Zipping ===")
    if (tmp_dir / "train").exists():
        for crop_dir in (tmp_dir / "train").iterdir(): make_zip(crop_dir, OUT / "train" / f"{crop_dir.name}.zip")
    if (tmp_dir / "field_test").exists():
        for crop_dir in (tmp_dir / "field_test").iterdir(): make_zip(crop_dir, OUT / "field_test" / f"{crop_dir.name}_plantdoc.zip")
    print("\nAll done!")

if __name__ == "__main__": main()
