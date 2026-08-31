"""
STEP 5a -- REPORT ONLY, fix nothing.

build_crop_manifest.py computed crop geometry from train_label.json's
label-file (width, height) fields with no pixel reads. src/inference.py
reads actual decoded image dimensions (im.size after PIL.Image.open). For
200 val images, compare label-file (width, height) against the decoded
image's actual dimensions. Reports any mismatch and its size only -- does
not touch build_crop_manifest.py, the manifest, or any cached feature.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_LABEL_JSON = ROOT / "data/raw/train_dataset/train_dataset/train_label.json"
SPLIT_CSV = ROOT / "configs/split_assignment.csv"
IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"

N_SAMPLE = 200
SEED = 20260827


def main():
    with open(TRAIN_LABEL_JSON) as f:
        td = json.load(f)
    label_dims = {im["id"]: (im["width"], im["height"], im["filename"]) for im in td["images"]}

    split_df = pd.read_csv(SPLIT_CSV, dtype={"source_image_id": str})
    val_ids = split_df.loc[split_df["split"] == "val", "source_image_id"].tolist()
    sample_ids = pd.Series(val_ids).sample(n=N_SAMPLE, random_state=SEED).tolist()

    print(f"checking {len(sample_ids)} val images: label-file (w,h) vs PIL-decoded actual (w,h)")

    mismatches = []
    for img_id in sample_ids:
        lw, lh, fname = label_dims[img_id]
        with Image.open(IMAGES_DIR / fname) as im:
            aw, ah = im.size
        if (lw, lh) != (aw, ah):
            mismatches.append(dict(
                image_id=img_id, filename=fname,
                label_w=lw, label_h=lh, actual_w=aw, actual_h=ah,
                dw=aw - lw, dh=ah - lh,
            ))

    print(f"\n=== STEP 5a: label-file dims vs decoded actual dims, n={len(sample_ids)} ===")
    print(f"mismatches: {len(mismatches)} / {len(sample_ids)} "
          f"({100*len(mismatches)/len(sample_ids):.1f}%)")
    if mismatches:
        print(f"\n{'image_id':<18} {'filename':<24} {'label(w,h)':<14} {'actual(w,h)':<14} {'d(w,h)':<12}")
        for m in mismatches:
            print(f"{m['image_id']:<18} {m['filename']:<24} "
                  f"{m['label_w']}x{m['label_h']:<10} {m['actual_w']}x{m['actual_h']:<10} "
                  f"{m['dw']:+d},{m['dh']:+d}")
    else:
        print("no mismatches found in this sample.")

    return mismatches


if __name__ == "__main__":
    main()
