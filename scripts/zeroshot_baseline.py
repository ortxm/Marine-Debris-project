"""
Zero-shot RF-DETR Medium (COCO-pretrained) class-agnostic recall baseline
on the val split. rfdetr env, GPU. Single run does all of:

  - infer over data/rfdetr/valid (2,342 images) at resolution 1024,
    threshold 0.01, ALL COCO classes collapsed to one foreground label
  - write data/processed/boxes_zeroshot.parquet (image_filename, x, y, w,
    h, objectness -- absolute px, original image coords, top-left x,y)
  - class-agnostic recall @ IoU 0.5: overall, by COCO size bucket, mean
    boxes/image
  - 5 audit images (different aspect ratios) with emitted boxes drawn on
    the ORIGINAL image, saved to docs/audit/detector/
  - docs/detector-zeroshot.md with all numbers

Coordinate space (verified from rfdetr source, see session record):
  - rfdetr.detr.RFDETR.predict() resizes via torchvision F.resize to an
    exact (resolution, resolution) square -- an ASPECT-DISTORTING STRETCH,
    not a letterbox. No padding is ever introduced.
  - rfdetr.models.postprocess.PostProcess._gather_and_scale_boxes scales
    normalized cxcywh boxes by target_sizes, which detr.py populates from
    each image's ORIGINAL (h, w) captured before the resize (detr.py
    orig_sizes list, ~line 2412; target_sizes passed at ~line 2510-2511).
  - Net effect: predict() boxes come back in ORIGINAL image pixel
    coordinates with no offset-removal step needed, because there was no
    padding to remove. This script trusts that and does not re-derive it.

Resumable: if the output parquet already exists with a superset of the
val image filenames, inference is skipped and only the recall/report
steps re-run (idempotent on re-invocation, e.g. after an interrupted run
-- but a full 2,342-image run is expected to complete in ~20 min so this
is a safety net, not the expected path).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO = Path("/root/project")
VAL_COCO_JSON = REPO / "data/rfdetr/valid/_annotations.coco.json"
VAL_IMG_DIR = REPO / "data/rfdetr/valid"
OUT_PARQUET = REPO / "data/processed/boxes_zeroshot.parquet"
OUT_REPORT = REPO / "docs/detector-zeroshot.md"
AUDIT_DIR = REPO / "docs/audit/detector"

RESOLUTION = 1024
SCORE_THRESHOLD = 0.01
VIZ_SCORE_THRESHOLD = 0.30  # readability only, not used for any recall number

SIZE_BUCKETS = [("small_<32^2", 0, 32 ** 2), ("medium_32^2-96^2", 32 ** 2, 96 ** 2), ("large_>96^2", 96 ** 2, float("inf"))]
IOU_THRESH = 0.5

AUDIT_FILENAMES = [
    "00439c8b772e3d8a.jpg",  # portrait 1108x1477
    "0101243674894aeb.jpg",  # landscape 1477x1108
    "00088fbda38bff1f.jpg",  # 820x547
    "023d174d0c395300.jpg",  # 4032x3024
    "035e552ddf0312a7.jpg",  # 4032x2268 (16:9, distinct ratio from the 4032x3024 one)
]


def load_val_gt():
    with open(VAL_COCO_JSON) as f:
        d = json.load(f)
    img_by_id = {im["id"]: im for im in d["images"]}
    gt_by_filename = {}
    for im in d["images"]:
        gt_by_filename[im["file_name"]] = []
    for a in d["annotations"]:
        fn = img_by_id[a["image_id"]]["file_name"]
        x, y, w, h = a["bbox"]
        gt_by_filename[fn].append((x, y, w, h, a["area"]))
    return d["images"], gt_by_filename


def xywh_to_xyxy(b):
    x, y, w, h = b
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


def run_inference(images_meta, batch_size, log_path):
    from rfdetr import RFDETRMedium

    model = RFDETRMedium(resolution=RESOLUTION)
    rows = []
    t0 = time.time()
    n = len(images_meta)
    with open(log_path, "a") as logf:
        for start in range(0, n, batch_size):
            batch = images_meta[start:start + batch_size]
            paths = [str(VAL_IMG_DIR / im["file_name"]) for im in batch]
            preds = model.predict(paths, threshold=SCORE_THRESHOLD)
            if not isinstance(preds, list):
                preds = [preds]
            for im, det in zip(batch, preds):
                xyxy = det.xyxy  # (K,4) absolute, original-image coords per postprocess contract
                conf = det.confidence
                for k in range(len(xyxy)):
                    x1, y1, x2, y2 = [float(v) for v in xyxy[k]]
                    rows.append(dict(
                        image_filename=im["file_name"],
                        x=x1, y=y1, w=x2 - x1, h=y2 - y1,
                        objectness=float(conf[k]),
                    ))
            elapsed = time.time() - t0
            done = min(start + batch_size, n)
            msg = f"{done}/{n} images, elapsed={elapsed:.1f}s, {done/elapsed:.2f} img/s"
            print(msg)
            logf.write(msg + "\n")
            logf.flush()
    return pd.DataFrame(rows), model


def compute_recall(df, gt_by_filename):
    preds_by_filename = {fn: [] for fn in gt_by_filename}
    for row in df.itertuples():
        preds_by_filename.setdefault(row.image_filename, []).append(row)

    total_gt = 0
    matched_gt = 0
    bucket_total = {name: 0 for name, _, _ in SIZE_BUCKETS}
    bucket_matched = {name: 0 for name, _, _ in SIZE_BUCKETS}
    per_class_na = None  # not applicable, class-agnostic
    n_boxes_total = 0
    n_images = len(gt_by_filename)

    for fn, gts in gt_by_filename.items():
        preds = sorted(preds_by_filename.get(fn, []), key=lambda r: -r.objectness)
        n_boxes_total += len(preds)
        pred_xyxy = [(r.x, r.y, r.x + r.w, r.y + r.h) for r in preds]
        gt_used = [False] * len(gts)
        gt_xyxy = [xywh_to_xyxy(g[:4]) for g in gts]

        for pb in pred_xyxy:
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gt_xyxy):
                if gt_used[j]:
                    continue
                v = iou_xyxy(pb, gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= IOU_THRESH and best_j >= 0:
                gt_used[best_j] = True

        for j, (x, y, w, h, area) in enumerate(gts):
            total_gt += 1
            for name, lo, hi in SIZE_BUCKETS:
                if lo <= area < hi:
                    bucket_total[name] += 1
                    if gt_used[j]:
                        bucket_matched[name] += 1
                    break
            if gt_used[j]:
                matched_gt += 1

    overall_recall = matched_gt / total_gt if total_gt else float("nan")
    bucket_recall = {
        name: (bucket_matched[name] / bucket_total[name] if bucket_total[name] else float("nan"))
        for name, _, _ in SIZE_BUCKETS
    }
    mean_boxes_per_image = n_boxes_total / n_images if n_images else float("nan")
    return dict(
        overall_recall=overall_recall,
        total_gt=total_gt,
        matched_gt=matched_gt,
        bucket_recall=bucket_recall,
        bucket_total=bucket_total,
        bucket_matched=bucket_matched,
        mean_boxes_per_image=mean_boxes_per_image,
        n_boxes_total=n_boxes_total,
        n_images=n_images,
    )


def draw_audit_images(df, gt_by_filename):
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    for fn in AUDIT_FILENAMES:
        src = VAL_IMG_DIR / fn
        if not src.exists():
            print(f"WARNING: audit image {fn} not found, skipping")
            continue
        im = Image.open(src).convert("RGB")
        draw = ImageDraw.Draw(im)
        # GT in green
        for x, y, w, h, _area in gt_by_filename.get(fn, []):
            draw.rectangle([x, y, x + w, y + h], outline=(0, 200, 0), width=4)
        # predictions >= VIZ_SCORE_THRESHOLD in red
        rows = df[(df.image_filename == fn) & (df.objectness >= VIZ_SCORE_THRESHOLD)]
        for r in rows.itertuples():
            draw.rectangle([r.x, r.y, r.x + r.w, r.y + r.h], outline=(220, 0, 0), width=3)
        out_path = AUDIT_DIR / f"{Path(fn).stem}_audit.jpg"
        im.save(out_path, quality=90)
        print(f"wrote {out_path} (gt={len(gt_by_filename.get(fn, []))}, "
              f"pred@{VIZ_SCORE_THRESHOLD}={len(rows)})")


def write_report(stats, images_meta):
    lines = []
    lines.append("# RF-DETR Medium zero-shot (COCO-pretrained) class-agnostic recall baseline\n")
    lines.append(f"- Val split: {stats['n_images']} images, {stats['total_gt']} GT boxes\n")
    lines.append(f"- Resolution: {RESOLUTION}, score threshold for parquet/recall: {SCORE_THRESHOLD}\n")
    lines.append(f"- Mean boxes/image (at threshold {SCORE_THRESHOLD}): {stats['mean_boxes_per_image']:.2f}\n")
    lines.append(f"- **Overall class-agnostic recall @ IoU 0.5: {stats['overall_recall']:.4f}** "
                 f"({stats['matched_gt']}/{stats['total_gt']})\n")
    lines.append("\n## Recall by COCO size bucket\n")
    lines.append("| bucket | recall | matched | total |\n|---|---|---|---|\n")
    for name, _, _ in SIZE_BUCKETS:
        r = stats["bucket_recall"][name]
        lines.append(f"| {name} | {r:.4f} | {stats['bucket_matched'][name]} | {stats['bucket_total'][name]} |\n")
    lines.append("\n## Audit images\n")
    lines.append(f"Green = GT, Red = predictions with score >= {VIZ_SCORE_THRESHOLD} "
                 "(display threshold only, not used in any recall number above).\n\n")
    for fn in AUDIT_FILENAMES:
        lines.append(f"- `docs/audit/detector/{Path(fn).stem}_audit.jpg`\n")
    with open(OUT_REPORT, "w") as f:
        f.writelines(lines)
    print(f"wrote {OUT_REPORT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--log", type=str, required=True)
    args = ap.parse_args()

    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    images_meta, gt_by_filename = load_val_gt()
    val_filenames = set(gt_by_filename.keys())

    if OUT_PARQUET.exists():
        existing = pd.read_parquet(OUT_PARQUET)
        if val_filenames.issubset(set(existing.image_filename.unique())):
            print(f"{OUT_PARQUET} already covers all {len(val_filenames)} val images, skipping inference")
            df = existing[existing.image_filename.isin(val_filenames)].copy()
        else:
            df, _ = run_inference(images_meta, args.batch_size, args.log)
            df.to_parquet(OUT_PARQUET, index=False)
            print(f"wrote {OUT_PARQUET} ({len(df)} rows)")
    else:
        df, _ = run_inference(images_meta, args.batch_size, args.log)
        df.to_parquet(OUT_PARQUET, index=False)
        print(f"wrote {OUT_PARQUET} ({len(df)} rows)")

    stats = compute_recall(df, gt_by_filename)
    print(json.dumps({k: v for k, v in stats.items() if k not in ("bucket_total", "bucket_matched")}, indent=2))

    draw_audit_images(df, gt_by_filename)
    write_report(stats, images_meta)


if __name__ == "__main__":
    main()
