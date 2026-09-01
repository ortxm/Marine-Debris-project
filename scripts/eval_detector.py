"""
Evaluate one or more trained-detector checkpoints. rfdetr env, GPU.
Takes N checkpoint paths, runs inference at threshold=0.01 for each (same
operating point as scripts/zeroshot_baseline.py, for direct
comparability), and writes a boxes parquet per checkpoint.

--split val (default): full 2,342-image val split, GT-based report
(recall vs threshold, vs top-N, size buckets, per-class, IoU histogram)
APPENDED per checkpoint to docs/detector-eval.md (never overwrites --
results accumulate across many runs, keyed by checkpoint name).

--split test: all 2,092 test images, read directly from
data/raw/test_dataset/prelim test set/ (read-only -- no dataset_dir
symlink tree needed, since predict() only wants a list of image paths,
unlike training's Roboflow-format requirement). Writes
boxes_<checkpoint>_test.parquet ONLY -- no recall/size-bucket/per-class/
IoU-histogram computation and nothing appended to docs/detector-eval.md,
since test has no GT at all.

Per checkpoint, reports:
  a) class-agnostic recall @ IoU 0.5 vs score threshold
     {0.01,0.05,0.10,0.20,0.30,0.50}, with mean boxes/image at each --
     THE MOST IMPORTANT TABLE. Checkpoint selection is on THIS, not on
     val/mAP_50 (mAP penalizes exactly the low-confidence boxes we want
     to keep -- see docs/detector-zeroshot.md's detection-budget sweep).
  a2) the same recall metric vs top-N boxes/image kept by objectness,
     N in {10,20,30,33,50,100,150,300} -- the number that pairs with a
     100-detection/image cap and a classifier hypothesis count k. This is
     the table to diff directly against the zero-shot baseline
     (0.7648 at N=100, 0.6874 at N=33 -- docs/detector-zeroshot.md).
  b) recall @ IoU 0.5 by RELATIVE size bucket (sqrt(area)/sqrt(image_area),
     cuts 0.05/0.15 -- see docs/detector-zeroshot.md's size-bucket
     correction) at threshold=0.01 (best-recall threshold; recall is
     monotonic non-increasing in threshold) and at N=33/N=100.
  c) per-class recall @ IoU 0.5 for all 34 GT categories at N=100 (our
     chosen operating point, see docs/detector-zeroshot.md's
     recall(N) x oracle-AP@50 table) -- uses the ORIGINAL uncollapsed
     train_label.json categories for val images, since the detector's
     single-foreground boxes still get attributed to whichever GT
     category they matched.
  d) histogram of achieved IoU for matched boxes (10 bins, 0.5-1.0),
     full 0.01-threshold set.

Checkpoint loading handles BOTH formats present in a training run's
output_dir (verified against runs/rfdetr_medium_1024 checkpoint_12.ckpt
and checkpoint_best_ema.pth):
  - `checkpoint_{epoch}.ckpt`: a raw PTL Trainer checkpoint (no "args"/
    "model_name" key -- RFDETR.from_checkpoint() would KeyError on this).
    Its state_dict is LightningModule-prefixed ("model.<param>", one
    prefix, since RFDETRModelModule.model IS the underlying nn.Module).
    Loaded by constructing RFDETRMedium(resolution=RESOLUTION,
    num_classes=NUM_CLASSES) fresh and strict-loading the
    prefix-stripped state_dict directly into `.model.model` -- verified
    empirically (0 missing/unexpected keys, 0 shape mismatches) against
    this run's checkpoints before this script was written.
  - `checkpoint_best_ema.pth` / `checkpoint_best_regular.pth` /
    `checkpoint_best_total.pth` / `last_ema.pth`: BestModelCallback's
    stripped {model, args, model_name, ...} format -- exactly what
    RFDETR.from_checkpoint() is designed to load; used directly.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

REPO = Path("/root/project")
VAL_COCO_JSON = REPO / "data/rfdetr/valid/_annotations.coco.json"
VAL_IMG_DIR = REPO / "data/rfdetr/valid"
# Points directly at data/raw (read-only, per CLAUDE.md) rather than a third symlink dir --
# predict() only needs a list of image paths, not a Roboflow-format annotated dataset_dir like
# training needs. 2,092 .jpg files confirmed directly under this directory (no images/
# subdirectory, unlike train_dataset), by filename listing only -- no image content read.
TEST_IMG_DIR = REPO / "data/raw/test_dataset/prelim test set"
TRAIN_LABEL_JSON = REPO / "data/raw/train_dataset/train_dataset/train_label.json"
SPLIT_CSV = REPO / "configs/split_assignment.csv"
BOXES_OUT_DIR = REPO / "data/processed"
OUT_REPORT = REPO / "docs/detector-eval.md"

RESOLUTION = 1024
NUM_CLASSES = 1  # single foreground class -- matches training_config.json for runs/rfdetr_medium_1024
SCORE_THRESHOLD = 0.01  # inference threshold -- lowest we sweep from, matches zeroshot_baseline.py

IOU_THRESH = 0.5
THRESHOLDS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50]
TOPN_VALUES = [10, 20, 30, 33, 50, 100, 150, 300]
PER_CLASS_N = 100  # operating point for the per-class recall table (part c)
REL_BUCKET_CUTS = (0.05, 0.15)
REL_BUCKET_NAMES = ["small_<0.05", "medium_0.05-0.15", "large_>=0.15"]
IOU_HIST_BINS = [0.5 + 0.05 * i for i in range(11)]  # 10 bins from 0.5 to 1.0


def load_val_gt_collapsed():
    """Foreground-collapsed val GT with per-box relative size, keyed by filename. Same source as
    zeroshot_baseline.py/sweep_zeroshot_threshold.py for exact comparability."""
    with open(VAL_COCO_JSON) as f:
        d = json.load(f)
    img_by_id = {im["id"]: im for im in d["images"]}
    gt_by_filename = {im["file_name"]: [] for im in d["images"]}
    for a in d["annotations"]:
        im = img_by_id[a["image_id"]]
        fn = im["file_name"]
        x, y, w, h = a["bbox"]
        area = a["area"]
        img_area = im["width"] * im["height"]
        rel = (area / img_area) ** 0.5 if img_area > 0 else float("nan")
        gt_by_filename[fn].append(dict(x=x, y=y, w=w, h=h, area=area, rel=rel))
    return gt_by_filename


def load_val_gt_per_class():
    """ORIGINAL 34-category val GT (not collapsed), keyed by filename, for part (c)."""
    with open(TRAIN_LABEL_JSON) as f:
        data = json.load(f)
    split_of = {}
    import csv
    with open(SPLIT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            split_of[row["source_image_id"]] = row["split"]
    cat_names = {c["id"]: c["name"] for c in data["categories"]}
    val_image_ids = {im["id"] for im in data["images"] if split_of.get(im["id"]) == "val"}
    fn_by_id = {im["id"]: im["filename"] for im in data["images"]}
    gt_by_filename = {fn_by_id[i]: [] for i in val_image_ids}
    for a in data["annotations"]:
        if a["image_id"] not in val_image_ids:
            continue
        fn = fn_by_id[a["image_id"]]
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue  # degenerate annotation 19903, dropped same as build_rfdetr_dataset.py
        gt_by_filename[fn].append(dict(x=x, y=y, w=w, h=h, category_id=a["category_id"]))
    return gt_by_filename, cat_names


def rel_bucket(rel):
    lo, hi = REL_BUCKET_CUTS
    if rel < lo:
        return "small_<0.05"
    if rel < hi:
        return "medium_0.05-0.15"
    return "large_>=0.15"


def xywh_to_xyxy(x, y, w, h):
    return x, y, x + w, y + h


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_match(preds_xyxy_sorted, gt_xyxy):
    """Returns (gt_used: list[bool], achieved_iou: list[float|None] parallel to gt_xyxy)."""
    gt_used = [False] * len(gt_xyxy)
    achieved_iou = [None] * len(gt_xyxy)
    for pb in preds_xyxy_sorted:
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gt_xyxy):
            if gt_used[j]:
                continue
            v = iou_xyxy(pb, gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= IOU_THRESH and best_j >= 0:
            gt_used[best_j] = True
            achieved_iou[best_j] = best_iou
    return gt_used, achieved_iou


def preds_by_image_sorted(df):
    """fn -> list of (xyxy, score) tuples, sorted descending by score."""
    out = {}
    for fn, g in df.groupby("image_filename", sort=False):
        g = g.sort_values("objectness", ascending=False)
        boxes = list(zip(g.x, g.y, g.x + g.w, g.y + g.h))
        out[fn] = list(zip(boxes, g.objectness))
    return out


def recall_at(preds_by_filename, gt_by_filename, top_n=None, score_threshold=None):
    total = matched = 0
    bucket_total = {n: 0 for n in REL_BUCKET_NAMES}
    bucket_matched = {n: 0 for n in REL_BUCKET_NAMES}
    n_boxes_total = 0
    iou_values = []
    for fn, gts in gt_by_filename.items():
        entries = preds_by_filename.get(fn, [])
        if score_threshold is not None:
            entries = [e for e in entries if e[1] >= score_threshold]
        if top_n is not None:
            entries = entries[:top_n]
        preds = [e[0] for e in entries]
        n_boxes_total += len(preds)
        gt_xyxy = [xywh_to_xyxy(g["x"], g["y"], g["w"], g["h"]) for g in gts]
        gt_used, achieved_iou = greedy_match(preds, gt_xyxy)
        for j, g in enumerate(gts):
            total += 1
            b = rel_bucket(g["rel"])
            bucket_total[b] += 1
            if gt_used[j]:
                matched += 1
                bucket_matched[b] += 1
                iou_values.append(achieved_iou[j])
    n_images = len(gt_by_filename)
    return dict(
        recall=matched / total if total else float("nan"),
        matched=matched, total=total,
        mean_boxes_per_image=n_boxes_total / n_images if n_images else float("nan"),
        bucket_recall={n: (bucket_matched[n] / bucket_total[n] if bucket_total[n] else float("nan")) for n in REL_BUCKET_NAMES},
        bucket_total=bucket_total, bucket_matched=bucket_matched,
        iou_values=iou_values,
    )


def per_class_recall(preds_by_filename, gt_by_filename_percat, cat_names, top_n):
    per_class_total = {cid: 0 for cid in cat_names}
    per_class_matched = {cid: 0 for cid in cat_names}
    for fn, gts in gt_by_filename_percat.items():
        entries = preds_by_filename.get(fn, [])[:top_n]
        preds = [e[0] for e in entries]
        gt_xyxy = [xywh_to_xyxy(g["x"], g["y"], g["w"], g["h"]) for g in gts]
        gt_used, _ = greedy_match(preds, gt_xyxy)
        for j, g in enumerate(gts):
            cid = g["category_id"]
            per_class_total[cid] = per_class_total.get(cid, 0) + 1
            if gt_used[j]:
                per_class_matched[cid] = per_class_matched.get(cid, 0) + 1
    return per_class_total, per_class_matched


def load_rfdetr_checkpoint(path):
    import torch
    from rfdetr import RFDETR, RFDETRMedium

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "args" in ckpt and "model_name" in ckpt:
        # BestModelCallback's stripped .pth format -- exactly what from_checkpoint() targets.
        return RFDETR.from_checkpoint(str(path))
    if "state_dict" in ckpt:
        # Raw PTL Trainer .ckpt -- no args/model_name key. Verified empirically (this session)
        # that a freshly constructed RFDETRMedium(resolution=RESOLUTION, num_classes=NUM_CLASSES)
        # has an EXACT key/shape match (0 missing, 0 unexpected, 0 mismatched) against this
        # state_dict once the single "model." LightningModule prefix is stripped.
        sd = {k[len("model."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
        model = RFDETRMedium(resolution=RESOLUTION, num_classes=NUM_CLASSES)
        missing, unexpected = model.model.model.load_state_dict(sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(f"{path}: state_dict mismatch, missing={missing} unexpected={unexpected}")
        return model
    raise ValueError(f"{path}: unrecognized checkpoint format (keys={list(ckpt.keys())})")


def run_inference(model, images_meta, batch_size, log_path, img_dir):
    rows = []
    t0 = time.time()
    n = len(images_meta)
    with open(log_path, "a") as logf:
        for start in range(0, n, batch_size):
            batch = images_meta[start:start + batch_size]
            paths = [str(img_dir / im["file_name"]) for im in batch]
            preds = model.predict(paths, threshold=SCORE_THRESHOLD)
            if not isinstance(preds, list):
                preds = [preds]
            for im, det in zip(batch, preds):
                xyxy = det.xyxy
                conf = det.confidence
                for k in range(len(xyxy)):
                    x1, y1, x2, y2 = [float(v) for v in xyxy[k]]
                    rows.append(dict(image_filename=im["file_name"], x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                                      objectness=float(conf[k])))
            elapsed = time.time() - t0
            done = min(start + batch_size, n)
            msg = f"{done}/{n} images, elapsed={elapsed:.1f}s, {done/elapsed:.2f} img/s"
            print(msg)
            logf.write(msg + "\n")
            logf.flush()
    return pd.DataFrame(rows)


def write_report(ckpt_name, ckpt_path, stats1, topn_results, rel_full, rel_n33, rel_n100,
                  per_class_total, per_class_matched, cat_names, iou_values, n_images, total_gt):
    lines = []
    lines.append(f"\n---\n\n# Checkpoint: `{ckpt_name}`\n\n")
    lines.append(f"Path: `{ckpt_path}`. Val split: {n_images} images, {total_gt} GT boxes. "
                 f"Inference threshold={SCORE_THRESHOLD}, resolution={RESOLUTION}.\n\n")

    lines.append("## (a) recall @ IoU 0.5 vs score threshold -- checkpoint selection metric\n\n")
    lines.append("| threshold | recall | mean boxes/img |\n|---|---|---|\n")
    for t, res in stats1:
        lines.append(f"| {t:.2f} | {res['recall']:.4f} | {res['mean_boxes_per_image']:.2f} |\n")

    lines.append("\n## (a2) recall @ IoU 0.5 vs top-N boxes/image -- compare directly to zero-shot "
                 "baseline (0.7648 at N=100, 0.6874 at N=33)\n\n")
    lines.append("| N | recall | matched | total |\n|---|---|---|---|\n")
    for n, res in topn_results.items():
        lines.append(f"| {n} | {res['recall']:.4f} | {res['matched']} | {res['total']} |\n")

    lines.append(f"\n## (b) recall by RELATIVE size bucket, threshold={SCORE_THRESHOLD} (full set)\n\n")
    lines.append("| bucket | recall | matched | total |\n|---|---|---|---|\n")
    for b in REL_BUCKET_NAMES:
        lines.append(f"| {b} | {rel_full['bucket_recall'][b]:.4f} | {rel_full['bucket_matched'][b]} | {rel_full['bucket_total'][b]} |\n")
    for label, res in (("N=33", rel_n33), ("N=100", rel_n100)):
        lines.append(f"\n### (b) recall by RELATIVE size bucket at {label}\n\n")
        lines.append("| bucket | recall | matched | total |\n|---|---|---|---|\n")
        for b in REL_BUCKET_NAMES:
            lines.append(f"| {b} | {res['bucket_recall'][b]:.4f} | {res['bucket_matched'][b]} | {res['bucket_total'][b]} |\n")

    lines.append(f"\n## (c) per-class recall @ IoU 0.5, N={PER_CLASS_N} (original 34 GT categories)\n\n")
    lines.append("| category_id | name | recall | matched | total |\n|---|---|---|---|---|\n")
    for cid in sorted(cat_names):
        tot = per_class_total.get(cid, 0)
        mat = per_class_matched.get(cid, 0)
        r = mat / tot if tot else float("nan")
        lines.append(f"| {cid} | {cat_names[cid]} | {r:.4f} | {mat} | {tot} |\n")

    lines.append(f"\n## (d) histogram of achieved IoU for matched boxes, threshold={SCORE_THRESHOLD} "
                 f"(n={len(iou_values)})\n\n")
    lines.append("| bin | count |\n|---|---|\n")
    counts = [0] * (len(IOU_HIST_BINS) - 1)
    for v in iou_values:
        for i in range(len(IOU_HIST_BINS) - 1):
            if IOU_HIST_BINS[i] <= v < IOU_HIST_BINS[i + 1] or (i == len(IOU_HIST_BINS) - 2 and v >= IOU_HIST_BINS[-1]):
                counts[i] += 1
                break
    for i, c in enumerate(counts):
        lines.append(f"| [{IOU_HIST_BINS[i]:.2f}, {IOU_HIST_BINS[i+1]:.2f}) | {c} |\n")

    with open(OUT_REPORT, "a") as f:
        f.writelines(lines)
    print(f"appended report for {ckpt_name} to {OUT_REPORT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--log", type=str, required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val",
                     help="val (default): full recall/size-bucket/per-class/IoU-histogram report against GT, "
                          "appended to docs/detector-eval.md. test: boxes-only, NO metrics (test has no GT) -- "
                          "writes boxes_<checkpoint>_test.parquet over all 2,092 test images and nothing else. "
                          f"Test images read directly from {TEST_IMG_DIR} (read-only, per CLAUDE.md).")
    args = ap.parse_args()

    BOXES_OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.split == "test":
        images_meta = [{"file_name": p.name} for p in sorted(TEST_IMG_DIR.glob("*.jpg"))]
        print(f"test split: {len(images_meta)} images from {TEST_IMG_DIR}")
        for ckpt_path in args.checkpoints:
            ckpt_path = Path(ckpt_path)
            ckpt_name = ckpt_path.stem
            print(f"=== running test-split inference for {ckpt_name} ({ckpt_path}) ===")

            model = load_rfdetr_checkpoint(ckpt_path)
            df = run_inference(model, images_meta, args.batch_size, args.log, img_dir=TEST_IMG_DIR)
            del model
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            boxes_path = BOXES_OUT_DIR / f"boxes_{ckpt_name}_test.parquet"
            df.to_parquet(boxes_path, index=False)
            print(f"wrote {boxes_path} ({len(df)} rows)")
        print(f"done, {len(args.checkpoints)} checkpoint(s), test split, boxes-only (no metrics -- no GT on test)")
        return

    gt_collapsed = load_val_gt_collapsed()
    gt_percat, cat_names = load_val_gt_per_class()
    with open(VAL_COCO_JSON) as f:
        images_meta = json.load(f)["images"]
    total_gt = sum(len(v) for v in gt_collapsed.values())

    for ckpt_path in args.checkpoints:
        ckpt_path = Path(ckpt_path)
        ckpt_name = ckpt_path.stem
        print(f"=== evaluating {ckpt_name} ({ckpt_path}) ===")

        model = load_rfdetr_checkpoint(ckpt_path)
        df = run_inference(model, images_meta, args.batch_size, args.log, img_dir=VAL_IMG_DIR)
        del model
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        boxes_path = BOXES_OUT_DIR / f"boxes_{ckpt_name}.parquet"
        df.to_parquet(boxes_path, index=False)
        print(f"wrote {boxes_path} ({len(df)} rows)")

        preds_sorted = preds_by_image_sorted(df)

        # (a) threshold sweep
        stats1 = [(t, recall_at(preds_sorted, gt_collapsed, score_threshold=t)) for t in THRESHOLDS]

        # (a2) top-N sweep
        topn_results = {n: recall_at(preds_sorted, gt_collapsed, top_n=n) for n in TOPN_VALUES}

        # (b) relative size buckets: full 0.01 set, N=33, N=100
        rel_full = recall_at(preds_sorted, gt_collapsed)
        rel_n33 = recall_at(preds_sorted, gt_collapsed, top_n=33)
        rel_n100 = recall_at(preds_sorted, gt_collapsed, top_n=100)

        # (c) per-class recall at N=PER_CLASS_N
        per_class_total, per_class_matched = per_class_recall(preds_sorted, gt_percat, cat_names, PER_CLASS_N)

        # (d) IoU histogram, full 0.01 set (reuse rel_full's iou_values)
        iou_values = rel_full["iou_values"]

        write_report(ckpt_name, ckpt_path, stats1, topn_results, rel_full, rel_n33, rel_n100,
                     per_class_total, per_class_matched, cat_names, iou_values,
                     len(gt_collapsed), total_gt)

    print(f"done, {len(args.checkpoints)} checkpoint(s) evaluated")


if __name__ == "__main__":
    main()
