"""
CPU-only, no model loading. Reads the already-computed
data/processed/boxes_zeroshot.parquet (667,219 rows from the zero-shot
RF-DETR Medium run) plus val GT, and answers: at our real operating
budget (100 detections/image TOTAL, shared across k class hypotheses per
box), what class-agnostic recall @ IoU 0.5 do we actually get -- not the
0.8207 headline, which was measured at 284.9 boxes/image (num_queries=300,
essentially the unfiltered proposal set).

Sweep 1: recall @ IoU 0.5 vs score threshold.
Sweep 2: recall @ IoU 0.5 vs top-N boxes/image kept by objectness, where N
is a detection-budget candidate (10/20/30/33/50/100/150/300). 33/50/100
pair with k=3/2/1 against the 100-detection cap.
Size-bucket recall (RELATIVE, not absolute-pixel -- see note below) at
N=33 and N=100.
Final table: recall(N) x oracle-box AP@50 for the four (N, k) pairs the
session already measured AP@50 for, to see which maximizes the product.

RELATIVE SIZE BUCKETS: the previous absolute-pixel COCO buckets
(<32^2, 32^2-96^2, >96^2) put only 15/4831 GT instances in "small",
because these images run up to 4032x3024 -- that table described the
dataset's absolute scale, not the detector's capability at a given
*relative* object size. Bucket instead on sqrt(area)/sqrt(image_area) at
cut points 0.05 and 0.15. Use this version for all size reporting from
here on (including scripts/eval_detector.py later).

Appends all output to docs/detector-zeroshot.md (never overwrites the
zero-shot run's original section).
"""
import json
from pathlib import Path

import pandas as pd

REPO = Path("/root/project")
PARQUET = REPO / "data/processed/boxes_zeroshot.parquet"
VAL_COCO_JSON = REPO / "data/rfdetr/valid/_annotations.coco.json"
OUT_REPORT = REPO / "docs/detector-zeroshot.md"

IOU_THRESH = 0.5
THRESHOLDS = [0.01, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70]
TOPN_VALUES = [10, 20, 30, 33, 50, 100, 150, 300]
REL_BUCKET_CUTS = (0.05, 0.15)  # sqrt(area)/sqrt(image_area)

# (N, k, oracle-box AP@50 measured elsewhere -- docs/e2e-results.md)
FINAL_PAIRS = [
    (100, 1, 0.7994),
    (50, 2, 0.8400),
    (33, 3, 0.8495),
    (10, 10, 0.8595),
]


def load_val_gt():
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


def rel_bucket(rel):
    lo, hi = REL_BUCKET_CUTS
    if rel < lo:
        return "small_<0.05"
    if rel < hi:
        return "medium_0.05-0.15"
    return "large_>=0.15"


REL_BUCKET_NAMES = ["small_<0.05", "medium_0.05-0.15", "large_>=0.15"]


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


def match_recall(preds_sorted_xyxy_by_image, gt_by_filename, by_relative_bucket=False):
    """preds_sorted_xyxy_by_image: dict filename -> list of xyxy tuples,
    ALREADY sorted by descending objectness (caller's responsibility, so
    this function stays agnostic to score/threshold/topN policy)."""
    total = matched = 0
    bucket_total = {n: 0 for n in REL_BUCKET_NAMES}
    bucket_matched = {n: 0 for n in REL_BUCKET_NAMES}
    n_boxes_total = 0

    for fn, gts in gt_by_filename.items():
        preds = preds_sorted_xyxy_by_image.get(fn, [])
        n_boxes_total += len(preds)
        gt_xyxy = [xywh_to_xyxy(g["x"], g["y"], g["w"], g["h"]) for g in gts]
        gt_used = [False] * len(gts)

        for pb in preds:
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(gt_xyxy):
                if gt_used[j]:
                    continue
                v = iou_xyxy(pb, gb)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= IOU_THRESH and best_j >= 0:
                gt_used[best_j] = True

        for j, g in enumerate(gts):
            total += 1
            if gt_used[j]:
                matched += 1
            if by_relative_bucket:
                b = rel_bucket(g["rel"])
                bucket_total[b] += 1
                if gt_used[j]:
                    bucket_matched[b] += 1

    n_images = len(gt_by_filename)
    result = dict(
        recall=matched / total if total else float("nan"),
        matched=matched, total=total,
        mean_boxes_per_image=n_boxes_total / n_images if n_images else float("nan"),
        max_boxes_per_image=None,  # filled by caller when relevant
        n_boxes_total=n_boxes_total,
    )
    if by_relative_bucket:
        result["bucket_recall"] = {
            n: (bucket_matched[n] / bucket_total[n] if bucket_total[n] else float("nan"))
            for n in REL_BUCKET_NAMES
        }
        result["bucket_total"] = bucket_total
        result["bucket_matched"] = bucket_matched
    return result


def preds_by_image_sorted(df):
    out = {}
    for fn, g in df.groupby("image_filename", sort=False):
        g = g.sort_values("objectness", ascending=False)
        out[fn] = list(zip(g.x, g.y, g.x + g.w, g.y + g.h))
    return out


def main():
    df = pd.read_parquet(PARQUET)
    gt_by_filename = load_val_gt()

    lines = []
    lines.append("\n---\n\n# Detection-budget sweep (post zero-shot)\n\n")
    lines.append(
        "Headline 0.8207 was measured at 284.9 boxes/image (num_queries=300, "
        "essentially the whole proposal set). Real budget is 100 detections/image "
        "TOTAL, shared across k class hypotheses per box. Sweeps below find the "
        "operating-point recall.\n\n"
    )

    # -------- Sweep 1: by score threshold --------
    lines.append("## Sweep 1: recall @ IoU 0.5 vs score threshold\n\n")
    lines.append("| threshold | recall | mean boxes/img | max boxes/img |\n|---|---|---|---|\n")
    for t in THRESHOLDS:
        sub = df[df.objectness >= t]
        preds = preds_by_image_sorted(sub)
        res = match_recall(preds, gt_by_filename)
        counts = sub.groupby("image_filename").size()
        max_bpi = int(counts.max()) if len(counts) else 0
        # images with zero surviving boxes at this threshold still count (0 boxes)
        max_bpi = max(max_bpi, 0)
        lines.append(f"| {t:.2f} | {res['recall']:.4f} | {res['mean_boxes_per_image']:.2f} | {max_bpi} |\n")
        print(f"threshold={t:.2f} recall={res['recall']:.4f} mean_bpi={res['mean_boxes_per_image']:.2f} max_bpi={max_bpi}")

    # -------- Sweep 2: by top-N per image --------
    all_preds_sorted = preds_by_image_sorted(df)  # objectness-desc, full 0.01-threshold set

    def topn_preds(n):
        return {fn: boxes[:n] for fn, boxes in all_preds_sorted.items()}

    lines.append("\n## Sweep 2: recall @ IoU 0.5 vs top-N boxes/image (by objectness)\n\n")
    lines.append("N=33/50/100 pair with k=3/2/1 against the 100-detection cap.\n\n")
    lines.append("| N | recall | matched | total |\n|---|---|---|---|\n")
    topn_results = {}
    for n in TOPN_VALUES:
        res = match_recall(topn_preds(n), gt_by_filename, by_relative_bucket=(n in (33, 100)))
        topn_results[n] = res
        lines.append(f"| {n} | {res['recall']:.4f} | {res['matched']} | {res['total']} |\n")
        print(f"N={n} recall={res['recall']:.4f} ({res['matched']}/{res['total']})")

    # -------- Relative size buckets, full set (parallels the absolute table above it in the doc) --------
    full_res_rel = match_recall(all_preds_sorted, gt_by_filename, by_relative_bucket=True)
    lines.append(
        "\n## Recall by RELATIVE size bucket (sqrt(area)/sqrt(image_area)), full 0.01-threshold set\n\n"
        "Absolute-pixel COCO buckets put only 15/4831 GT instances in \"small\" (sources run to "
        "4032x3024) -- that described dataset scale, not detector capability. This is the relative "
        "version; use it for all size reporting from here on.\n\n"
    )
    lines.append("| bucket | recall | matched | total |\n|---|---|---|---|\n")
    for b in REL_BUCKET_NAMES:
        r = full_res_rel["bucket_recall"][b]
        lines.append(f"| {b} | {r:.4f} | {full_res_rel['bucket_matched'][b]} | {full_res_rel['bucket_total'][b]} |\n")
        print(f"[full set] {b}: recall={r:.4f} ({full_res_rel['bucket_matched'][b]}/{full_res_rel['bucket_total'][b]})")

    # -------- Relative size buckets at N=33 and N=100 --------
    for n in (33, 100):
        res = topn_results[n]
        lines.append(f"\n## Recall by RELATIVE size bucket at N={n}\n\n")
        lines.append("| bucket | recall | matched | total |\n|---|---|---|---|\n")
        for b in REL_BUCKET_NAMES:
            r = res["bucket_recall"][b]
            lines.append(f"| {b} | {r:.4f} | {res['bucket_matched'][b]} | {res['bucket_total'][b]} |\n")
            print(f"[N={n}] {b}: recall={r:.4f} ({res['bucket_matched'][b]}/{res['bucket_total'][b]})")

    # -------- Final table: recall(N) x oracle AP@50 --------
    lines.append(
        "\n## Detection-budget estimate: recall(N) x oracle-box AP@50\n\n"
        "recall(N) from Sweep 2 above; oracle-box AP@50 from docs/e2e-results.md "
        "(measured with perfect boxes at that k). Product is an ESTIMATE, not a "
        "measurement -- it assumes the classifier's oracle-box AP@50 transfers "
        "unchanged onto the live detector's boxes at that N.\n\n"
    )
    lines.append("| N | k | recall(N) | oracle AP@50 | product |\n|---|---|---|---|---|\n")
    best = None
    for n, k, oracle_ap in FINAL_PAIRS:
        r = topn_results[n]["recall"]
        product = r * oracle_ap
        lines.append(f"| {n} | {k} | {r:.4f} | {oracle_ap:.4f} | {product:.4f} |\n")
        print(f"N={n} k={k} recall={r:.4f} oracle_ap={oracle_ap:.4f} product={product:.4f}")
        if best is None or product > best[1]:
            best = ((n, k), product)
    lines.append(f"\n**Best product: N={best[0][0]}, k={best[0][1]} -> {best[1]:.4f}**\n")
    print(f"BEST: N={best[0][0]} k={best[0][1]} product={best[1]:.4f}")

    with open(OUT_REPORT, "a") as f:
        f.writelines(lines)
    print(f"appended to {OUT_REPORT}")


if __name__ == "__main__":
    main()
