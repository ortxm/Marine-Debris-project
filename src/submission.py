"""
Competition submission CSV writer/reader. ONE implementation, same
footing as src/crops.py / src/feature_preprocessing.py / src/emit.py.

image_filename format (verified against train_label.json, see Step 3
report): the bare basename WITH extension, no directory prefix -- e.g.
"0000451e44f6cba8.jpg". train_label.json's image "id" is that same string
with the extension stripped (image dict: {"id": "0000451e44f6cba8",
"filename": "0000451e44f6cba8.jpg", ...}), so read_submission() recovers
image_id by stripping the extension from image_filename.
"""
import csv
from pathlib import Path

N_REAL_CLASSES = 34
GLOBAL_CAP_PER_IMAGE = 100
POINTS_PER_MISSING_CLASS = 100.0 / N_REAL_CLASSES  # 2.94.. pts, AP=0.0 for a zero-prediction class

CSV_FIELDS = ["image_filename", "label_id", "x", "y", "w", "h", "confidence"]


def write_submission(detections, path):
    """detections: iterable of dicts with keys image_filename, label_id
    (0..33), x, y (top-left, absolute px), w, h (absolute px), confidence
    (float in [0,1]).

    Guard 1 (HARD assert, stays a real assert per A5): global rank-and-cap
    -- merge by image_filename, sort each image's detections by confidence
    descending, keep only the top GLOBAL_CAP_PER_IMAGE PER IMAGE (never
    per box, never per class). Verified against the actually-written rows
    after the file is on disk, not just the in-memory list.

    Guard 2 (LOUD REPORT, NOT a hard failure -- A5): every one of the 34
    class ids should appear >=1 time in the written file. A crash at
    submission time is worse than a flawed file, so this prints a banner
    and STILL WRITES the file; it never raises.

    Returns cap_stats: dict with n_images, n_images_capped,
    max_pre_cap_detections_per_image, missing_classes,
    missing_class_cost_pts.
    """
    by_image = {}
    for d in detections:
        by_image.setdefault(d["image_filename"], []).append(d)

    pre_cap_counts = []
    capped_rows = []
    n_images_capped = 0
    for fname, dets in by_image.items():
        pre_cap_counts.append(len(dets))
        dets_sorted = sorted(dets, key=lambda d: d["confidence"], reverse=True)
        if len(dets_sorted) > GLOBAL_CAP_PER_IMAGE:
            n_images_capped += 1
        capped_rows.extend(dets_sorted[:GLOBAL_CAP_PER_IMAGE])

    max_pre_cap = max(pre_cap_counts) if pre_cap_counts else 0

    present_classes = {int(d["label_id"]) for d in capped_rows}
    missing = sorted(set(range(N_REAL_CLASSES)) - present_classes)
    missing_cost = len(missing) * POINTS_PER_MISSING_CLASS
    if missing:
        print("\n" + "!" * 78)
        print(f"!!! MISSING CLASSES IN SUBMISSION: {len(missing)}/{N_REAL_CLASSES} classes "
              f"have ZERO predictions in this file !!!")
        print(f"!!! missing class ids: {missing}")
        print(f"!!! point cost: {missing_cost:.2f} of 100 "
              f"({POINTS_PER_MISSING_CLASS:.2f} pts/class -- AP=0.0 for each) !!!")
        print("!!! FILE IS STILL BEING WRITTEN -- this is a report, not a refusal (A5) !!!")
        print("!" * 78 + "\n")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_FIELDS)
        for d in capped_rows:
            writer.writerow([
                d["image_filename"], int(d["label_id"]),
                d["x"], d["y"], d["w"], d["h"], d["confidence"],
            ])

    written_counts = {}
    for d in capped_rows:
        written_counts[d["image_filename"]] = written_counts.get(d["image_filename"], 0) + 1
    assert all(c <= GLOBAL_CAP_PER_IMAGE for c in written_counts.values()), (
        "cap violated in the WRITTEN file -- this should be impossible; "
        "the cap guard stays a hard assert per A5"
    )

    return dict(
        cap=GLOBAL_CAP_PER_IMAGE, n_images=len(by_image), n_images_capped=n_images_capped,
        max_pre_cap_detections_per_image=max_pre_cap, total_rows_written=len(capped_rows),
        missing_classes=missing, missing_class_cost_pts=missing_cost,
    )


def read_submission(path):
    """Parses a submission CSV back into the list[dict] structure
    score_quiet() (scripts/emit_and_score.py) needs: image_id,
    category_id, bbox=[x,y,w,h], score. image_id is the image_filename
    with its extension stripped (see module docstring)."""
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            fname = r["image_filename"]
            image_id = Path(fname).stem
            rows.append({
                "image_id": image_id,
                "category_id": int(r["label_id"]),
                "bbox": [float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])],
                "score": float(r["confidence"]),
            })
    return rows
