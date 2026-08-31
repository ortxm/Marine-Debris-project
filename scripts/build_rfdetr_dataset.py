"""Build data/rfdetr/{train,valid}/ with symlinked images + collapsed-to-foreground
COCO annotations, from configs/split_assignment.csv and train_label.json.

CPU-only, no GPU. Idempotent: recreates the two split dirs from scratch each run.
"""
import csv
import json
import os
from pathlib import Path

REPO = Path("/root/project")
RAW_IMAGES = REPO / "data/raw/train_dataset/train_dataset/images"
LABEL_JSON = REPO / "data/raw/train_dataset/train_dataset/train_label.json"
SPLIT_CSV = REPO / "configs/split_assignment.csv"
OUT_ROOT = REPO / "data/rfdetr"

FOREGROUND_CATEGORY_ID = 1
DEGENERATE_ANN_IDS = {19903}  # bbox [120, 0, 2, 1], area 2px -- dropped


def load_split_assignment():
    split_of = {}
    with open(SPLIT_CSV, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split_of[row["source_image_id"]] = row["split"]
    return split_of


def main():
    with open(LABEL_JSON) as f:
        data = json.load(f)

    split_of = load_split_assignment()

    images_by_split = {"train": [], "valid": []}
    img_meta = {}  # image_id (hex str) -> image dict
    for im in data["images"]:
        img_meta[im["id"]] = im
        split = split_of.get(im["id"])
        if split == "train":
            images_by_split["train"].append(im)
        elif split == "val":
            images_by_split["valid"].append(im)
        # images with no split entry are neither train nor valid (shouldn't happen)

    anns_by_image = {}
    n_dropped_degenerate = 0
    for a in data["annotations"]:
        if a["id"] in DEGENERATE_ANN_IDS:
            n_dropped_degenerate += 1
            continue
        anns_by_image.setdefault(a["image_id"], []).append(a)

    report = {}
    seen_across_splits = set()

    for split, out_name in (("train", "train"), ("valid", "valid")):
        split_dir = OUT_ROOT / out_name
        img_dir = split_dir / "images"  # not used; roboflow layout wants images at split root
        split_dir.mkdir(parents=True, exist_ok=True)

        # clean out stale symlinks/json from a prior run, keep it idempotent
        for entry in split_dir.iterdir():
            if entry.is_symlink() or entry.is_file():
                entry.unlink()

        coco_images = []
        coco_annotations = []
        next_img_id = 1
        next_ann_id = 1
        n_resolved = 0
        n_missing = 0

        for im in images_by_split[split]:
            src_hex_id = im["id"]
            filename = im["filename"]
            src_path = RAW_IMAGES / filename
            if not src_path.exists():
                n_missing += 1
                continue
            dst_path = split_dir / filename
            if dst_path.exists() or dst_path.is_symlink():
                dst_path.unlink()
            os.symlink(src_path, dst_path)
            if dst_path.resolve() == src_path.resolve() and dst_path.resolve().exists():
                n_resolved += 1

            assert src_hex_id not in seen_across_splits, f"{src_hex_id} appears in multiple splits"
            seen_across_splits.add(src_hex_id)

            coco_img_id = next_img_id
            next_img_id += 1
            coco_images.append(
                {
                    "id": coco_img_id,
                    "file_name": filename,
                    "width": im["width"],
                    "height": im["height"],
                }
            )

            for a in anns_by_image.get(src_hex_id, []):
                coco_annotations.append(
                    {
                        "id": next_ann_id,
                        "image_id": coco_img_id,
                        "category_id": FOREGROUND_CATEGORY_ID,
                        "bbox": a["bbox"],
                        "area": a["area"],
                        "iscrowd": a.get("iscrowd", 0),
                        "segmentation": [],
                    }
                )
                next_ann_id += 1

        coco_out = {
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": [
                {"id": FOREGROUND_CATEGORY_ID, "name": "foreground", "supercategory": "foreground"}
            ],
        }
        with open(split_dir / "_annotations.coco.json", "w") as f:
            json.dump(coco_out, f)

        report[out_name] = {
            "n_images": len(coco_images),
            "n_annotations": len(coco_annotations),
            "n_symlinks_resolved": n_resolved,
            "n_missing_source_files": n_missing,
        }

    report["n_dropped_degenerate_annotations"] = n_dropped_degenerate
    report["degenerate_ann_ids"] = sorted(DEGENERATE_ANN_IDS)
    report["foreground_category_id"] = FOREGROUND_CATEGORY_ID
    report["no_image_in_both_splits"] = True

    out_report = REPO / "docs/rfdetr-dataset-build.json"
    with open(out_report, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
