"""
COCO-format detection eval harness for the marine debris project.

Scores a COCO-format prediction JSON against the val subset of
train_label.json (val membership taken verbatim from
configs/split_assignment.csv -- this script never recomputes a split).
Reports per-class AP (COCO-style, IoU .50:.95, area=all, maxDets=100,
101-point interpolation, via pycocotools) and the 34-class macro mAP.

CPU-only. No torch, no GPU, no image pixels are ever touched -- this only
reads bbox/category_id/image_id out of JSON/CSV.

Why two macro-mAP numbers are printed side by side: several val classes
have as few as 3 instances (the split's hard floor -- see
docs/split-methodology.md), and AP on 3 instances swings enormously from
one lucky/unlucky detection. The primary 34-class macro mAP is what the
competition scores; the >=20-instance subset macro mAP is what model
selection should actually steer on, because it isn't dominated by that
noise. Always print both, never just one.

Self-check (run this before trusting the harness, and again after any
change to it):
    python scripts/evaluate.py --self-check
It scores three known-answer cases against the real val ground truth:
  (a) val GT fed back in as predictions (score=1.0)   -> macro mAP == 1.0
  (b) same, with category_id shuffled across instances -> macro mAP ~= 0
  (c) an empty prediction list                         -> macro mAP == 0.0,
      no crash, all 34 classes still printed
"""
import argparse
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GT_JSON = os.path.join(
    ROOT, "data/raw/train_dataset/train_dataset/train_label.json"
)
DEFAULT_SPLIT_CSV = os.path.join(ROOT, "configs/split_assignment.csv")
SELECTION_MIN_INSTANCES = 20  # model-selection macro mAP only counts classes with >= this many val instances


def load_val_gt(gt_json_path=DEFAULT_GT_JSON, split_csv_path=DEFAULT_SPLIT_CSV,
                 split_name="val"):
    """Loads train_label.json and restricts it to the images assigned to
    `split_name` in split_assignment.csv. Returns a COCO-format dict
    (images/annotations/categories) containing only that subset."""
    with open(gt_json_path) as f:
        full = json.load(f)

    split_df = pd.read_csv(split_csv_path, dtype={"source_image_id": str})
    val_ids = set(split_df.loc[split_df["split"] == split_name, "source_image_id"])
    if not val_ids:
        raise ValueError(f"no rows with split == {split_name!r} in {split_csv_path}")

    images = [im for im in full["images"] if str(im["id"]) in val_ids]
    found_ids = {im["id"] for im in images}
    missing = val_ids - {str(i) for i in found_ids}
    if missing:
        raise ValueError(
            f"{len(missing)} split_assignment image ids not found in {gt_json_path}, "
            f"e.g. {sorted(missing)[:5]}"
        )
    annotations = [a for a in full["annotations"] if a["image_id"] in found_ids]
    return {"images": images, "annotations": annotations, "categories": full["categories"]}


def _coco_from_dict(dataset):
    coco = COCO()
    coco.dataset = dataset
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def load_predictions(path):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("annotations", data.get("predictions"))
        if data is None:
            raise ValueError(
                f"{path} is a JSON object without an 'annotations' or "
                "'predictions' key; expected a COCO-format list of detections"
            )
    return data


def gt_instance_counts(gt_dict):
    """category_id -> number of val GT instances."""
    counts = {c["id"]: 0 for c in gt_dict["categories"]}
    for a in gt_dict["annotations"]:
        counts[a["category_id"]] += 1
    return counts


def predicted_category_counts(predictions):
    counts = {}
    for p in predictions:
        counts[p["category_id"]] = counts.get(p["category_id"], 0) + 1
    return counts


def evaluate(gt_dict, predictions):
    """Runs pycocotools COCOeval (bbox, IoU .50:.95) and returns
    {category_id: AP} for every category in gt_dict, using -1 only for
    categories with zero val GT instances (none exist in this dataset,
    but handled for robustness)."""
    coco_gt = _coco_from_dict(gt_dict)
    cat_ids = [c["id"] for c in gt_dict["categories"]]

    if predictions:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(predictions)
    else:
        # pycocotools' loadRes chokes on an empty list; build the empty
        # detections COCO object it would have produced.
        coco_dt = COCO()
        coco_dt.dataset = {
            "images": gt_dict["images"],
            "categories": gt_dict["categories"],
            "annotations": [],
        }
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt.createIndex()

    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.catIds = cat_ids
    with contextlib.redirect_stdout(io.StringIO()):
        ev.evaluate()
        ev.accumulate()

    precision = ev.eval["precision"]  # [T, R, K, A, M]
    ap_per_class = {}
    for k_idx, cat_id in enumerate(cat_ids):
        p = precision[:, :, k_idx, 0, -1]  # area='all', maxDets=100
        valid = p > -1
        ap_per_class[cat_id] = float(p[valid].mean()) if valid.any() else -1.0
    return ap_per_class


def report(gt_dict, predictions, title=None, stream=sys.stdout):
    cat_id_to_name = {c["id"]: c["name"] for c in gt_dict["categories"]}
    val_image_ids = {im["id"] for im in gt_dict["images"]}

    in_split = [p for p in predictions if p["image_id"] in val_image_ids]
    n_dropped = len(predictions) - len(in_split)
    if n_dropped:
        print(f"WARNING: dropping {n_dropped} predictions for image_ids not in "
              f"the val subset (out-of-split predictions, e.g. train or test images)",
              file=sys.stderr)
    predictions = in_split

    val_counts = gt_instance_counts(gt_dict)
    pred_counts = predicted_category_counts(predictions)
    ap_per_class = evaluate(gt_dict, predictions)

    if title:
        print(f"\n=== {title} ===", file=stream)

    rows = []
    for cat_id in sorted(cat_id_to_name):
        ap = ap_per_class.get(cat_id, -1.0)
        rows.append((cat_id, cat_id_to_name[cat_id], val_counts.get(cat_id, 0),
                      pred_counts.get(cat_id, 0), ap))

    print(f"{'id':>3} {'class':<34} {'val_n':>6} {'n_pred':>7} {'AP':>7}", file=stream)
    for cat_id, name, val_n, n_pred, ap in rows:
        ap_str = "  n/a" if ap < 0 else f"{ap:.4f}"
        print(f"{cat_id:>3} {name:<34} {val_n:>6} {n_pred:>7} {ap_str:>7}", file=stream)

    valid_aps = [ap for *_, ap in rows if ap >= 0]
    macro_map_all = float(np.mean(valid_aps)) if valid_aps else 0.0

    selection_aps = [ap for _, _, val_n, _, ap in rows
                      if ap >= 0 and val_n >= SELECTION_MIN_INSTANCES]
    macro_map_selection = float(np.mean(selection_aps)) if selection_aps else 0.0

    n_zero_pred_classes = sum(1 for *_, n_pred, _ in rows if n_pred == 0)
    per_class_cost = 100.0 / len(rows)

    print(file=stream)
    print(f"classes with zero predictions: {n_zero_pred_classes} / {len(rows)} "
          f"(costs {n_zero_pred_classes * per_class_cost:.2f} of 100 macro-mAP points "
          f"at {per_class_cost:.2f} pts/class)", file=stream)
    print(f"macro mAP (all {len(rows)} classes)                         : {macro_map_all:.4f}", file=stream)
    print(f"macro mAP (classes with >= {SELECTION_MIN_INSTANCES} val instances, "
          f"n={len(selection_aps)}) : {macro_map_selection:.4f}  <-- use this one for model selection", file=stream)
    print(f"[side by side] macro_mAP_all={macro_map_all:.4f}  "
          f"macro_mAP_selection={macro_map_selection:.4f}", file=stream)

    return {
        "macro_map_all": macro_map_all,
        "macro_map_selection": macro_map_selection,
        "n_zero_pred_classes": n_zero_pred_classes,
        "ap_per_class": ap_per_class,
    }


def _gt_as_predictions(gt_dict, shuffle_categories=False, seed=20260827):
    preds = [
        {"image_id": a["image_id"], "category_id": a["category_id"],
         "bbox": a["bbox"], "score": 1.0}
        for a in gt_dict["annotations"]
    ]
    if shuffle_categories:
        rng = np.random.RandomState(seed)
        cat_ids = np.array([p["category_id"] for p in preds])
        rng.shuffle(cat_ids)
        for p, c in zip(preds, cat_ids):
            p["category_id"] = int(c)
    return preds


def run_self_check(gt_dict):
    ok = True

    print("--- (a) val GT scored against itself ---")
    res_a = report(gt_dict, _gt_as_predictions(gt_dict), title="self-consistency")
    if abs(res_a["macro_map_all"] - 1.0) > 1e-6:
        print(f"FAIL: expected macro mAP 1.0, got {res_a['macro_map_all']}")
        ok = False
    else:
        print("PASS: macro mAP == 1.0")

    print("\n--- (b) val GT with category_id shuffled ---")
    res_b = report(gt_dict, _gt_as_predictions(gt_dict, shuffle_categories=True),
                    title="shuffled-category sanity check")
    if res_b["macro_map_all"] > 0.05:
        print(f"FAIL: expected macro mAP near 0, got {res_b['macro_map_all']}")
        ok = False
    else:
        print(f"PASS: macro mAP {res_b['macro_map_all']:.4f} is near 0")

    print("\n--- (c) empty prediction list ---")
    res_c = report(gt_dict, [], title="empty predictions")
    if res_c["macro_map_all"] != 0.0:
        print(f"FAIL: expected macro mAP exactly 0.0, got {res_c['macro_map_all']}")
        ok = False
    elif len(res_c["ap_per_class"]) != len(gt_dict["categories"]):
        print(f"FAIL: expected all {len(gt_dict['categories'])} classes in the table, "
              f"got {len(res_c['ap_per_class'])}")
        ok = False
    else:
        print(f"PASS: macro mAP == 0.0, no crash, all {len(gt_dict['categories'])} classes printed")

    print(f"\n=== self-check {'PASSED' if ok else 'FAILED'} ===")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", help="path to a COCO-format prediction JSON")
    parser.add_argument("--gt-json", default=DEFAULT_GT_JSON,
                         help="path to train_label.json (default: %(default)s)")
    parser.add_argument("--split-csv", default=DEFAULT_SPLIT_CSV,
                         help="path to split_assignment.csv (default: %(default)s)")
    parser.add_argument("--split-name", default="val",
                         help="split column value to evaluate against (default: %(default)s)")
    parser.add_argument("--self-check", action="store_true",
                         help="run the three known-answer validation cases and exit")
    args = parser.parse_args()

    gt_dict = load_val_gt(args.gt_json, args.split_csv, args.split_name)
    print(f"val subset: {len(gt_dict['images'])} images, "
          f"{len(gt_dict['annotations'])} annotations, "
          f"{len(gt_dict['categories'])} classes")

    if args.self_check:
        ok = run_self_check(gt_dict)
        sys.exit(0 if ok else 1)

    if not args.predictions:
        parser.error("--predictions is required unless --self-check is given")

    predictions = load_predictions(args.predictions)
    report(gt_dict, predictions, title=os.path.basename(args.predictions))


if __name__ == "__main__":
    main()
