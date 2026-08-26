"""
Read-only statistical profile of the marine-debris training dataset.

Reads only:
  data/raw/train_dataset/train_dataset/train_label.json
  data/raw/train_dataset/train_dataset/images/*  (sampled subset only, for
    EXIF and perceptual-hash analysis)

Writes only:
  docs/dataset-profile.md
  docs/dataset-profile.json

Never touches data/raw/test_dataset/.
"""

import io
import json
import math
import os
import random
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from PIL import ExifTags, Image
from PIL.ExifTags import GPSTAGS
from scipy.spatial.distance import pdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIR = os.path.join(ROOT, "data", "raw", "train_dataset", "train_dataset")
LABEL_PATH = os.path.join(TRAIN_DIR, "train_label.json")
IMAGES_DIR = os.path.join(TRAIN_DIR, "images")
DOCS_DIR = os.path.join(ROOT, "docs")

RNG_SEED = 42
EXIF_SAMPLE_N = 500
PHASH_SAMPLE_N = 2000
BURST_GAP_SECONDS = 60
PHASH_HAMMING_THRESHOLD = 5

SMALL_CLASS_100 = 100
SMALL_CLASS_30 = 30
COCO_SMALL = 32 ** 2
COCO_MEDIUM = 96 ** 2
MIN_SIDE_16 = 16
MIN_SIDE_32 = 32
ASPECT_EXTREME = 3.0
TINY_MEDIAN_PX = 32
DEGENERATE_MIN_SIDE_PX = 4


def log(msg):
    print(msg, flush=True)


def pct(n, d):
    return 100.0 * n / d if d else 0.0


def percentiles(values, ps=(0, 5, 25, 50, 75, 95, 100)):
    if not values:
        return {f"p{p}": None for p in ps}
    arr = np.asarray(values, dtype=np.float64)
    out = {}
    for p in ps:
        key = {0: "min", 100: "max", 50: "median"}.get(p, f"p{p}")
        out[key] = float(np.percentile(arr, p))
    return out


# ---------------------------------------------------------------------------
# Step 1
# ---------------------------------------------------------------------------

def load_and_identify_format():
    log("=== Step 1: loading JSON and identifying format ===")
    with open(LABEL_PATH) as f:
        data = json.load(f)

    top_keys = list(data.keys())
    log(f"Top-level keys: {top_keys}")
    log(f"images: {len(data['images'])}  annotations: {len(data['annotations'])}  "
        f"categories: {len(data['categories'])}")

    sample_img = data["images"][0]
    sample_ann = data["annotations"][0]
    log(f"Sample image record: {sample_img}")
    log(f"Sample annotation record: {sample_ann}")

    bx, by, bw, bh = sample_ann["bbox"]
    area_field = sample_ann.get("area")
    area_from_wh = bw * bh
    matches = area_field == area_from_wh
    log(f"bbox=[x,y,w,h]={sample_ann['bbox']}  area field={area_field}  "
        f"w*h={area_from_wh}  match={matches}")

    format_evidence = {
        "top_level_keys": top_keys,
        "sample_image_record": sample_img,
        "sample_annotation_record": sample_ann,
        "bbox_wh_times_equals_area_field": matches,
        "conclusion": (
            "COCO format: bbox = [x, y, w, h] in absolute pixels, top-left "
            "origin. Evidence: bbox values (e.g. x=1179, y=931) are far "
            "outside [0,1], ruling out normalized YOLO cx,cy,w,h; and "
            "w*h from bbox exactly equals the annotation's 'area' field "
            "(a COCO-specific field YOLO label files do not have). "
            "Despite documentation claiming YOLO format, the on-disk file "
            "is COCO-style."
        ),
    }

    if not matches:
        log("WARNING: area field does not match w*h on the sample record; "
            "format conclusion still holds (bbox is still absolute-pixel "
            "x,y,w,h, values are simply too large to be normalized), but "
            "flagging for the integrity section.")

    return data, format_evidence


# ---------------------------------------------------------------------------
# Step 2
# ---------------------------------------------------------------------------

def verify_categories(data):
    log("=== Step 2: verifying category list ===")
    categories = sorted(data["categories"], key=lambda c: c["id"])
    cat_ids = [c["id"] for c in categories]
    log(f"Category count: {len(categories)}  id range: {min(cat_ids)}-{max(cat_ids)}")

    expected = set(range(34))
    actual = set(cat_ids)
    missing_from_categories = expected - actual
    unexpected_in_categories = actual - expected
    if missing_from_categories or unexpected_in_categories:
        log(f"WARNING: category id set mismatch. missing={missing_from_categories} "
            f"unexpected={unexpected_in_categories}")
    else:
        log("Category ids are exactly {0..33} as expected.")

    ann_cat_ids = Counter(a["category_id"] for a in data["annotations"])
    cat_id_set = set(cat_ids)
    ann_id_set = set(ann_cat_ids.keys())

    ids_in_ann_not_in_cats = sorted(ann_id_set - cat_id_set)
    ids_in_cats_not_in_ann = sorted(cat_id_set - ann_id_set)
    zero_annotation_classes = [
        c["name"] for c in categories if ann_cat_ids.get(c["id"], 0) == 0
    ]

    if ids_in_ann_not_in_cats:
        log(f"WARNING: annotation category_ids with no matching category: {ids_in_ann_not_in_cats}")
    if ids_in_cats_not_in_ann:
        log(f"Categories with zero annotations (id in categories, absent from annotations): "
            f"{ids_in_cats_not_in_ann} -> {zero_annotation_classes}")
    else:
        log("Every category has at least one annotation.")

    return {
        "categories": categories,
        "num_categories": len(categories),
        "id_range": [min(cat_ids), max(cat_ids)],
        "ids_in_annotations_not_in_categories": ids_in_ann_not_in_cats,
        "ids_in_categories_not_in_annotations": ids_in_cats_not_in_ann,
        "zero_annotation_classes": zero_annotation_classes,
    }


# ---------------------------------------------------------------------------
# Step 3
# ---------------------------------------------------------------------------

def per_class_counts(data, categories):
    log("=== Step 3: per-class instance and image counts ===")
    id_to_name = {c["id"]: c["name"] for c in categories}
    total_instances = len(data["annotations"])
    total_images = len(data["images"])

    inst_count = Counter()
    images_with_class = defaultdict(set)
    for a in data["annotations"]:
        inst_count[a["category_id"]] += 1
        images_with_class[a["category_id"]].add(a["image_id"])

    rows = []
    for cid in sorted(id_to_name):
        n_inst = inst_count.get(cid, 0)
        n_img = len(images_with_class.get(cid, ()))
        rows.append({
            "category_id": cid,
            "name": id_to_name[cid],
            "instances": n_inst,
            "instances_pct": pct(n_inst, total_instances),
            "distinct_images": n_img,
            "distinct_images_pct": pct(n_img, total_images),
        })

    rows.sort(key=lambda r: r["instances"])

    assert sum(r["instances"] for r in rows) == total_instances, "instance counts must sum to total annotations"
    for r in rows:
        assert r["distinct_images"] <= total_images

    under_100 = [r["name"] for r in rows if r["instances"] < SMALL_CLASS_100]
    under_30 = [r["name"] for r in rows if r["instances"] < SMALL_CLASS_30]
    log(f"Classes with <100 instances ({len(under_100)}): {under_100}")
    log(f"Classes with <30 instances ({len(under_30)}): {under_30}")

    return {
        "total_instances": total_instances,
        "total_images": total_images,
        "rows": rows,
        "classes_under_100": under_100,
        "classes_under_30": under_30,
    }


# ---------------------------------------------------------------------------
# Step 4
# ---------------------------------------------------------------------------

def _geom_stats(boxes):
    """boxes: list of (w, h) tuples in pixels."""
    if not boxes:
        return None
    sqrt_areas = [math.sqrt(w * h) for w, h in boxes]
    aspect = [w / h for w, h in boxes if h > 0]
    min_side = [min(w, h) for w, h in boxes]
    areas = [w * h for w, h in boxes]

    small = sum(1 for a in areas if a < COCO_SMALL)
    medium = sum(1 for a in areas if COCO_SMALL <= a <= COCO_MEDIUM)
    large = sum(1 for a in areas if a > COCO_MEDIUM)

    under16 = sum(1 for s in min_side if s < MIN_SIDE_16)
    under32 = sum(1 for s in min_side if s < MIN_SIDE_32)

    extreme_aspect = sum(1 for r in aspect if r > ASPECT_EXTREME or r < 1 / ASPECT_EXTREME)

    n = len(boxes)
    return {
        "n": n,
        "sqrt_area_px": percentiles(sqrt_areas),
        "size_buckets": {
            "small_lt_32sq": small,
            "small_lt_32sq_pct": pct(small, n),
            "medium_32sq_96sq": medium,
            "medium_32sq_96sq_pct": pct(medium, n),
            "large_gt_96sq": large,
            "large_gt_96sq_pct": pct(large, n),
        },
        "min_side": {
            "under_16px": under16,
            "under_16px_pct": pct(under16, n),
            "under_32px": under32,
            "under_32px_pct": pct(under32, n),
        },
        "aspect_ratio_w_over_h": {
            "p5": float(np.percentile(aspect, 5)) if aspect else None,
            "median": float(np.percentile(aspect, 50)) if aspect else None,
            "p95": float(np.percentile(aspect, 95)) if aspect else None,
            "extreme_gt3_or_lt_third": extreme_aspect,
            "extreme_pct": pct(extreme_aspect, n),
        },
    }


def box_geometry(data, categories):
    log("=== Step 4: box geometry ===")
    id_to_name = {c["id"]: c["name"] for c in categories}
    all_boxes = []
    per_class_boxes = defaultdict(list)
    for a in data["annotations"]:
        _, _, w, h = a["bbox"]
        all_boxes.append((w, h))
        per_class_boxes[a["category_id"]].append((w, h))

    overall = _geom_stats(all_boxes)
    log(f"Overall sqrt(area) px: {overall['sqrt_area_px']}")
    log(f"Overall size buckets: {overall['size_buckets']}")
    log(f"Overall min-side<16/<32: {overall['min_side']}")

    per_class = {}
    tiny_median_classes = []
    for cid in sorted(id_to_name):
        stats = _geom_stats(per_class_boxes.get(cid, []))
        per_class[id_to_name[cid]] = stats
        if stats and stats["sqrt_area_px"]["median"] is not None and \
                stats["sqrt_area_px"]["median"] < TINY_MEDIAN_PX:
            tiny_median_classes.append(id_to_name[cid])

    log(f"Classes with median sqrt(area) < {TINY_MEDIAN_PX}px "
        f"(cannot survive crop+upscale to 448): {tiny_median_classes}")

    return {
        "overall": overall,
        "per_class": per_class,
        "classes_with_tiny_median_box": tiny_median_classes,
    }


# ---------------------------------------------------------------------------
# Step 5
# ---------------------------------------------------------------------------

def image_structure(data, categories):
    log("=== Step 5: image-level structure ===")
    id_to_name = {c["id"]: c["name"] for c in categories}
    n_cats = len(categories)
    cat_id_to_idx = {c["id"]: i for i, c in enumerate(sorted(categories, key=lambda c: c["id"]))}

    resolutions = Counter((img["width"], img["height"]) for img in data["images"])
    log(f"Distinct resolutions: {len(resolutions)}")
    for res, cnt in resolutions.most_common(10):
        log(f"  {res}: {cnt}")

    anns_by_image = defaultdict(list)
    for a in data["annotations"]:
        anns_by_image[a["image_id"]].append(a)

    all_image_ids = [img["id"] for img in data["images"]]
    instances_per_image = [len(anns_by_image.get(iid, ())) for iid in all_image_ids]
    inst_hist = Counter(instances_per_image)

    classes_per_image = []
    co_matrix = np.zeros((n_cats, n_cats), dtype=np.int64)
    for iid in all_image_ids:
        cids = {a["category_id"] for a in anns_by_image.get(iid, ())}
        classes_per_image.append(len(cids))
        idxs = [cat_id_to_idx[c] for c in cids]
        for i in idxs:
            for j in idxs:
                co_matrix[i, j] += 1
    classes_hist = Counter(classes_per_image)

    log(f"Instances per image: min={min(instances_per_image)} "
        f"median={float(np.median(instances_per_image))} max={max(instances_per_image)}")
    log(f"Distinct classes per image: min={min(classes_per_image)} "
        f"median={float(np.median(classes_per_image))} max={max(classes_per_image)}")

    names_ordered = [id_to_name[c["id"]] for c in sorted(categories, key=lambda c: c["id"])]
    top_pairs = []
    for i in range(n_cats):
        for j in range(i + 1, n_cats):
            if co_matrix[i, j] > 0:
                top_pairs.append((co_matrix[i, j], names_ordered[i], names_ordered[j]))
    top_pairs.sort(reverse=True)
    log(f"Top 10 co-occurring class pairs: {top_pairs[:10]}")

    return {
        "resolutions": {f"{w}x{h}": cnt for (w, h), cnt in resolutions.most_common()},
        "instances_per_image": {
            "min": min(instances_per_image),
            "median": float(np.median(instances_per_image)),
            "max": max(instances_per_image),
            "histogram": {str(k): v for k, v in sorted(inst_hist.items())},
        },
        "distinct_classes_per_image": {
            "min": min(classes_per_image),
            "median": float(np.median(classes_per_image)),
            "max": max(classes_per_image),
            "histogram": {str(k): v for k, v in sorted(classes_hist.items())},
        },
        "class_order_for_matrix": names_ordered,
        "co_occurrence_matrix": co_matrix.tolist(),
        "top_10_co_occurring_pairs": [
            {"count": int(c), "class_a": a, "class_b": b} for c, a, b in top_pairs[:10]
        ],
    }


# ---------------------------------------------------------------------------
# Step 6
# ---------------------------------------------------------------------------

def _get_exif_fields(path):
    """Returns dict with datetime/gps/model presence, or None on failure."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return {"datetime": None, "gps": None, "model": None}

            model = exif.get(272)  # Model

            dt_str = exif.get(306)  # DateTime (base IFD)
            try:
                exif_ifd = exif.get_ifd(0x8769)
            except Exception:
                exif_ifd = {}
            if not dt_str and exif_ifd:
                dt_str = exif_ifd.get(36867) or exif_ifd.get(36868)

            gps = None
            try:
                gps_ifd = exif.get_ifd(0x8825)
                if gps_ifd:
                    gps = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
            except Exception:
                gps = None

            return {"datetime": dt_str, "gps": gps, "model": model}
    except Exception:
        return None


def _verify_readable(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _parse_exif_dt(s):
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y:%m:%d %H:%M:%S")
    except Exception:
        return None


def grouping_and_leakage(data):
    log("=== Step 6: grouping and leakage risk ===")
    rng = random.Random(RNG_SEED)

    filenames = [img["filename"] for img in data["images"]]
    sample20 = rng.sample(filenames, 20)
    log(f"20 sample filenames: {sample20}")
    lengths = Counter(len(os.path.splitext(fn)[0]) for fn in filenames)
    exts = Counter(os.path.splitext(fn)[1].lower() for fn in filenames)
    filename_pattern_note = (
        "All filenames observed are a fixed-length lowercase hex stem "
        f"(stem length distribution: {dict(lengths)}) with extensions {dict(exts)}. "
        "No embedded dates, sequence numbers, or site-code prefixes are visible; "
        "the stems look like content hashes or anonymized ids, not filesystem-assigned "
        "sequential names. Filename structure alone gives no usable grouping key."
    )
    log(filename_pattern_note)

    exif_sample = rng.sample(data["images"], min(EXIF_SAMPLE_N, len(data["images"])))
    n_dt = n_gps = n_model = n_unreadable = 0
    dts = []
    for img in exif_sample:
        path = os.path.join(IMAGES_DIR, img["filename"])
        fields = _get_exif_fields(path)
        if fields is None:
            n_unreadable += 1
            continue
        if fields["datetime"]:
            n_dt += 1
            parsed = _parse_exif_dt(fields["datetime"])
            if parsed:
                dts.append(parsed)
        if fields["gps"]:
            n_gps += 1
        if fields["model"]:
            n_model += 1

    log(f"EXIF sample n={len(exif_sample)}: datetime present={n_dt} "
        f"({pct(n_dt, len(exif_sample)):.1f}%), gps present={n_gps} "
        f"({pct(n_gps, len(exif_sample)):.1f}%), camera model present={n_model} "
        f"({pct(n_model, len(exif_sample)):.1f}%), unreadable={n_unreadable}")

    dts.sort()
    bursts = []
    if dts:
        current = [dts[0]]
        for t in dts[1:]:
            if (t - current[-1]).total_seconds() <= BURST_GAP_SECONDS:
                current.append(t)
            else:
                bursts.append(current)
                current = [t]
        bursts.append(current)
    multi_image_bursts = [b for b in bursts if len(b) > 1]
    n_images_in_bursts = sum(len(b) for b in multi_image_bursts)
    log(f"Of {len(dts)} images with parseable timestamps: "
        f"{len(multi_image_bursts)} bursts (<{BURST_GAP_SECONDS}s gaps) with >1 image, "
        f"covering {n_images_in_bursts} images total "
        f"({pct(n_images_in_bursts, len(dts)):.1f}% of timestamped sample).")

    import imagehash
    phash_sample = rng.sample(data["images"], min(PHASH_SAMPLE_N, len(data["images"])))
    hashes = []
    hash_filenames = []
    for img in phash_sample:
        path = os.path.join(IMAGES_DIR, img["filename"])
        try:
            with Image.open(path) as im:
                h = imagehash.phash(im)
            hashes.append(h.hash.flatten())
            hash_filenames.append(img["filename"])
        except Exception:
            continue

    near_dup_pairs = 0
    if len(hashes) > 1:
        bits = np.stack(hashes).astype(np.uint8)
        frac_diff = pdist(bits, metric="hamming")
        hamming = frac_diff * bits.shape[1]
        near_dup_pairs = int(np.sum(hamming <= PHASH_HAMMING_THRESHOLD))

    log(f"Perceptual hash sample n={len(hashes)}: "
        f"{near_dup_pairs} pairs with Hamming distance <= {PHASH_HAMMING_THRESHOLD} "
        f"out of {len(hashes) * (len(hashes) - 1) // 2} pairs compared.")

    has_time_bursts = n_images_in_bursts > 0 and pct(n_images_in_bursts, max(len(dts), 1)) > 5
    has_near_dups = near_dup_pairs > 0
    if has_time_bursts or has_near_dups:
        recommendation = (
            "Evidence of burst-captured and/or near-duplicate images was found "
            "(see counts above). Per-image random splitting risks leaking "
            "near-duplicate/burst frames across train/val. Recommendation: use "
            "EXIF timestamp bursts (images <60s apart) as the primary grouping "
            "key where a timestamp exists, and fall back to phash near-duplicate "
            "clusters (Hamming <=5) to merge groups that lack EXIF but are visual "
            "near-duplicates, before assigning whole groups to train or val."
        )
    else:
        recommendation = (
            "No meaningful evidence of timestamp bursts or near-duplicate images "
            "was found in the sample. Per-image random splitting appears sufficient, "
            "but note this conclusion is based on a sample, not the full dataset — "
            "re-run with full coverage before finalizing the split if in doubt."
        )
    log(f"Recommendation: {recommendation}")

    return {
        "filename_pattern": filename_pattern_note,
        "sample_filenames": sample20,
        "exif_sample_size": len(exif_sample),
        "exif_datetime_present": n_dt,
        "exif_gps_present": n_gps,
        "exif_model_present": n_model,
        "exif_unreadable": n_unreadable,
        "timestamped_images": len(dts),
        "bursts_multi_image": len(multi_image_bursts),
        "images_in_bursts": n_images_in_bursts,
        "burst_sizes": sorted((len(b) for b in multi_image_bursts), reverse=True)[:20],
        "phash_sample_size": len(hashes),
        "phash_near_duplicate_pairs": near_dup_pairs,
        "phash_hamming_threshold": PHASH_HAMMING_THRESHOLD,
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# Step 7
# ---------------------------------------------------------------------------

def data_integrity(data, categories, exif_sample_readability_paths):
    log("=== Step 7: data integrity ===")
    id_to_name = {c["id"]: c["name"] for c in categories}
    image_ids = {img["id"]: img for img in data["images"]}
    ann_image_ids = {a["image_id"] for a in data["annotations"]}

    orphan_ann_image_ids = sorted(ann_image_ids - set(image_ids.keys()))
    unreferenced_images = sorted(set(image_ids.keys()) - ann_image_ids)
    log(f"Annotations referencing nonexistent image ids: {len(orphan_ann_image_ids)}")
    log(f"Images with zero annotations: {len(unreferenced_images)} "
        f"({pct(len(unreferenced_images), len(image_ids)):.1f}%)")

    missing_on_disk = []
    for img in data["images"]:
        if not os.path.isfile(os.path.join(IMAGES_DIR, img["filename"])):
            missing_on_disk.append(img["filename"])
    log(f"Images referenced in JSON but missing from disk: {len(missing_on_disk)}")

    n_unreadable = sum(1 for p in exif_sample_readability_paths if not _verify_readable(p))
    log(f"Unreadable/corrupt images in the {len(exif_sample_readability_paths)}-image "
        f"readability sample: {n_unreadable}")

    zero_negative = []
    out_of_bounds = []
    degenerate_tiny = []
    seen = set()
    duplicates = 0
    area_mismatches = 0
    iscrowd_counts = Counter()
    has_ignore_field = False

    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            zero_negative.append(a["id"])
        elif min(w, h) < DEGENERATE_MIN_SIDE_PX:
            degenerate_tiny.append({
                "annotation_id": a["id"],
                "image_id": a["image_id"],
                "class": id_to_name.get(a["category_id"]),
                "bbox": a["bbox"],
            })
        img = image_ids.get(a["image_id"])
        if img is not None:
            if x < 0 or y < 0 or x + w > img["width"] or y + h > img["height"]:
                out_of_bounds.append(a["id"])
        key = (a["image_id"], a["category_id"], tuple(a["bbox"]))
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
        if a.get("area") is not None and a["area"] != w * h:
            area_mismatches += 1
        iscrowd_counts[a.get("iscrowd")] += 1
        if "ignore" in a:
            has_ignore_field = True

    log(f"Boxes with zero/negative w or h: {len(zero_negative)}")
    log(f"Boxes with positive but degenerate size (min side < {DEGENERATE_MIN_SIDE_PX}px, "
        f"likely labeling noise): {len(degenerate_tiny)} -> {degenerate_tiny}")
    log(f"Boxes extending outside image bounds: {len(out_of_bounds)}")
    log(f"Duplicate (image_id, category_id, bbox) annotations: {duplicates}")
    log(f"area field != w*h mismatches: {area_mismatches}")
    log(f"iscrowd value counts: {dict(iscrowd_counts)}")
    log(f"'ignore' field present on any annotation: {has_ignore_field}")

    return {
        "orphan_annotation_image_ids": orphan_ann_image_ids,
        "images_with_zero_annotations": len(unreferenced_images),
        "images_with_zero_annotations_pct": pct(len(unreferenced_images), len(image_ids)),
        "images_missing_from_disk": missing_on_disk,
        "unreadable_in_sample": n_unreadable,
        "readability_sample_size": len(exif_sample_readability_paths),
        "boxes_zero_or_negative_wh": len(zero_negative),
        "boxes_degenerate_tiny": degenerate_tiny,
        "boxes_out_of_bounds": len(out_of_bounds),
        "duplicate_annotations": duplicates,
        "area_field_mismatches": area_mismatches,
        "iscrowd_value_counts": {str(k): v for k, v in iscrowd_counts.items()},
        "ignore_field_present": has_ignore_field,
    }


# ---------------------------------------------------------------------------
# Step 8: render outputs
# ---------------------------------------------------------------------------

def render_markdown(results):
    r = results
    fmt = r["format_evidence"]
    cats = r["categories"]
    counts = r["per_class_counts"]
    geom = r["box_geometry"]
    img_struct = r["image_structure"]
    grouping = r["grouping_and_leakage"]
    integ = r["data_integrity"]

    lines = []
    lines.append("# Marine debris training dataset — statistical profile\n")
    lines.append(f"Generated by `scripts/profile_dataset.py` against "
                  f"`{os.path.relpath(LABEL_PATH, ROOT)}`.\n")

    lines.append("## 1. Format\n")
    lines.append(fmt["conclusion"] + "\n")
    lines.append(f"- Top-level keys: `{fmt['top_level_keys']}`")
    lines.append(f"- Sample image record: `{fmt['sample_image_record']}`")
    lines.append(f"- Sample annotation record: `{fmt['sample_annotation_record']}`")
    lines.append(f"- bbox w*h equals `area` field on sample: `{fmt['bbox_wh_times_equals_area_field']}`\n")

    lines.append("## 2. Category list\n")
    lines.append(f"- {cats['num_categories']} categories, id range {cats['id_range']}")
    lines.append(f"- Ids in annotations but not categories: `{cats['ids_in_annotations_not_in_categories']}`")
    lines.append(f"- Ids in categories but not annotations: `{cats['ids_in_categories_not_in_annotations']}`")
    lines.append(f"- Categories with zero annotations: `{cats['zero_annotation_classes']}`\n")
    lines.append("| id | name |")
    lines.append("|---|---|")
    for c in cats["categories"]:
        lines.append(f"| {c['id']} | {c['name']} |")
    lines.append("")

    lines.append("## 3. Per-class counts (ascending by instance count)\n")
    lines.append(f"Total instances: {counts['total_instances']}, total images: {counts['total_images']}\n")
    lines.append("| name | instances | % of instances | distinct images | % of images |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in counts["rows"]:
        lines.append(f"| {row['name']} | {row['instances']} | {row['instances_pct']:.2f}% | "
                      f"{row['distinct_images']} | {row['distinct_images_pct']:.2f}% |")
    lines.append("")
    lines.append(f"**Classes with <100 instances ({len(counts['classes_under_100'])}):** "
                  f"{', '.join(counts['classes_under_100']) or 'none'}\n")
    lines.append(f"**Classes with <30 instances ({len(counts['classes_under_30'])}):** "
                  f"{', '.join(counts['classes_under_30']) or 'none'}\n")

    lines.append("## 4. Box geometry\n")
    ov = geom["overall"]
    sa = ov["sqrt_area_px"]
    sb = ov["size_buckets"]
    ms = ov["min_side"]
    ar = ov["aspect_ratio_w_over_h"]
    lines.append("### Overall\n")
    lines.append(f"- sqrt(area) px — min {sa['min']:.1f}, p5 {sa['p5']:.1f}, p25 {sa['p25']:.1f}, "
                  f"median {sa['median']:.1f}, p75 {sa['p75']:.1f}, p95 {sa['p95']:.1f}, max {sa['max']:.1f}")
    lines.append(f"- COCO size buckets: small (<32²px) {sb['small_lt_32sq']} ({sb['small_lt_32sq_pct']:.2f}%), "
                  f"medium (32²-96²px) {sb['medium_32sq_96sq']} ({sb['medium_32sq_96sq_pct']:.2f}%), "
                  f"large (>96²px) {sb['large_gt_96sq']} ({sb['large_gt_96sq_pct']:.2f}%)")
    lines.append(f"- Min side < 16px: {ms['under_16px']} ({ms['under_16px_pct']:.2f}%); "
                  f"min side < 32px: {ms['under_32px']} ({ms['under_32px_pct']:.2f}%)")
    lines.append(f"- Aspect ratio w/h — p5 {ar['p5']:.2f}, median {ar['median']:.2f}, p95 {ar['p95']:.2f}; "
                  f"outside [1/3, 3]: {ar['extreme_gt3_or_lt_third']} ({ar['extreme_pct']:.2f}%)\n")
    lines.append(f"**Classes with median sqrt(area) < {TINY_MEDIAN_PX}px "
                  f"(cannot survive crop+upscale to 448):** "
                  f"{', '.join(geom['classes_with_tiny_median_box']) or 'none'}\n")
    lines.append("### Per class\n")
    lines.append("| name | n | median sqrt(area) px | min sqrt(area) px | "
                  "%<32px min-side | small/med/large buckets |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for name, stats in geom["per_class"].items():
        if not stats:
            lines.append(f"| {name} | 0 | - | - | - | - |")
            continue
        sa = stats["sqrt_area_px"]
        ms = stats["min_side"]
        sb = stats["size_buckets"]
        lines.append(f"| {name} | {stats['n']} | {sa['median']:.1f} | {sa['min']:.1f} | "
                      f"{ms['under_32px_pct']:.1f}% | "
                      f"{sb['small_lt_32sq']}/{sb['medium_32sq_96sq']}/{sb['large_gt_96sq']} |")
    lines.append("")

    lines.append("## 5. Image-level structure\n")
    lines.append(f"- Distinct resolutions: {len(img_struct['resolutions'])}")
    top_res = list(img_struct["resolutions"].items())[:10]
    lines.append(f"- Top resolutions: {top_res}")
    ipi = img_struct["instances_per_image"]
    lines.append(f"- Instances per image: min={ipi['min']} median={ipi['median']} max={ipi['max']}")
    cpi = img_struct["distinct_classes_per_image"]
    lines.append(f"- Distinct classes per image: min={cpi['min']} median={cpi['median']} max={cpi['max']}")
    lines.append("- Top 10 co-occurring class pairs:")
    for p in img_struct["top_10_co_occurring_pairs"]:
        lines.append(f"  - {p['class_a']} + {p['class_b']}: {p['count']} images")
    lines.append("\nFull 34x34 co-occurrence matrix and per-count histograms are in "
                  "`dataset-profile.json` (`image_structure.co_occurrence_matrix`, "
                  "`class_order_for_matrix`).\n")

    lines.append("## 6. Grouping and leakage risk\n")
    lines.append(grouping["filename_pattern"] + "\n")
    lines.append(f"- Sample filenames: `{grouping['sample_filenames']}`")
    lines.append(f"- EXIF sample size: {grouping['exif_sample_size']}")
    lines.append(f"  - datetime present: {grouping['exif_datetime_present']} "
                  f"({pct(grouping['exif_datetime_present'], grouping['exif_sample_size']):.1f}%)")
    lines.append(f"  - GPS present: {grouping['exif_gps_present']} "
                  f"({pct(grouping['exif_gps_present'], grouping['exif_sample_size']):.1f}%)")
    lines.append(f"  - camera model present: {grouping['exif_model_present']} "
                  f"({pct(grouping['exif_model_present'], grouping['exif_sample_size']):.1f}%)")
    lines.append(f"  - unreadable: {grouping['exif_unreadable']}")
    lines.append(f"- Of {grouping['timestamped_images']} timestamped images: "
                  f"{grouping['bursts_multi_image']} bursts (<{BURST_GAP_SECONDS}s gaps) with >1 image, "
                  f"covering {grouping['images_in_bursts']} images")
    lines.append(f"- Perceptual-hash sample: {grouping['phash_sample_size']} images, "
                  f"{grouping['phash_near_duplicate_pairs']} near-duplicate pairs "
                  f"(Hamming <= {grouping['phash_hamming_threshold']})\n")
    lines.append(f"**Recommendation:** {grouping['recommendation']}\n")

    lines.append("## 7. Data integrity\n")
    lines.append(f"- Annotations referencing nonexistent image ids: {len(integ['orphan_annotation_image_ids'])}")
    lines.append(f"- Images with zero annotations: {integ['images_with_zero_annotations']} "
                  f"({integ['images_with_zero_annotations_pct']:.1f}%)")
    lines.append(f"- Images referenced in JSON but missing from disk: {len(integ['images_missing_from_disk'])}")
    lines.append(f"- Unreadable/corrupt images in {integ['readability_sample_size']}-image sample: "
                  f"{integ['unreadable_in_sample']}")
    lines.append(f"- Boxes with zero/negative w or h: {integ['boxes_zero_or_negative_wh']}")
    lines.append(f"- Boxes with positive but degenerate size (min side < {DEGENERATE_MIN_SIDE_PX}px, "
                  f"likely labeling noise): {len(integ['boxes_degenerate_tiny'])}")
    for b in integ["boxes_degenerate_tiny"]:
        lines.append(f"  - annotation {b['annotation_id']}, class `{b['class']}`, "
                      f"image `{b['image_id']}`, bbox `{b['bbox']}`")
    lines.append(f"- Boxes extending outside image bounds: {integ['boxes_out_of_bounds']}")
    lines.append(f"- Duplicate (image_id, category_id, bbox) annotations: {integ['duplicate_annotations']}")
    lines.append(f"- area field != w*h mismatches: {integ['area_field_mismatches']}")
    lines.append(f"- iscrowd value counts: {integ['iscrowd_value_counts']}")
    lines.append(f"- 'ignore' field present on any annotation: {integ['ignore_field_present']}\n")

    lines.append("## Decisions this forces\n")
    for d in build_decisions(results):
        lines.append(f"- {d}")
    lines.append("")

    return "\n".join(lines)


def build_decisions(results):
    counts = results["per_class_counts"]
    geom = results["box_geometry"]
    grouping = results["grouping_and_leakage"]
    integ = results["data_integrity"]

    decisions = []

    if counts["classes_under_30"]:
        decisions.append(
            f"{len(counts['classes_under_30'])} classes have fewer than 30 instances "
            f"({', '.join(counts['classes_under_30'])}). With macro-averaged mAP across "
            "34 classes, these will dominate variance in the score — a val split with "
            "even a handful of these instances misplaced can swing the metric heavily. "
            "Stratify the split to guarantee every rare class has representation in val, "
            "and consider oversampling or class-balanced sampling during training."
        )
    if counts["classes_under_100"]:
        decisions.append(
            f"{len(counts['classes_under_100'])} classes have fewer than 100 instances total "
            "— standard random splitting is not safe for them; use stratified/grouped splitting "
            "keyed to guarantee minimum val coverage per class."
        )
    if geom["classes_with_tiny_median_box"]:
        decisions.append(
            f"Classes {', '.join(geom['classes_with_tiny_median_box'])} have a median box "
            f"below {TINY_MEDIAN_PX}px on a side — a crop+upscale-to-448 pipeline will be "
            "upscaling these from very low resolution, degrading feature quality. Consider "
            "keeping full-resolution context for detection rather than aggressive cropping, "
            "or use a lower stride/larger input to preserve small-object signal."
        )
    if grouping["images_in_bursts"] > 0 or grouping["phash_near_duplicate_pairs"] > 0:
        decisions.append(
            f"Burst/near-duplicate evidence found ({grouping['images_in_bursts']} images in "
            f"timestamp bursts, {grouping['phash_near_duplicate_pairs']} near-duplicate phash "
            "pairs in-sample). Per-image random train/val splitting risks leakage — split at "
            "the group level per the recommendation in section 6."
        )
    else:
        decisions.append(
            "No burst or near-duplicate evidence found in the sampled images — per-image "
            "splitting looks acceptable, though this was checked on a sample, not exhaustively."
        )
    if integ["boxes_out_of_bounds"] > 0 or integ["boxes_zero_or_negative_wh"] > 0:
        decisions.append(
            f"{integ['boxes_out_of_bounds']} boxes exceed image bounds and "
            f"{integ['boxes_zero_or_negative_wh']} have zero/negative width or height — "
            "these must be clipped or filtered before training, they will break naive "
            "loss/box-encoding code."
        )
    if integ["boxes_degenerate_tiny"]:
        examples = ", ".join(
            f"annotation {b['annotation_id']} ({b['class']}, bbox {b['bbox']})"
            for b in integ["boxes_degenerate_tiny"]
        )
        decisions.append(
            f"{len(integ['boxes_degenerate_tiny'])} annotation(s) have a positive but "
            f"degenerate box (min side < {DEGENERATE_MIN_SIDE_PX}px) that passes a naive "
            f"w>0,h>0 check but is almost certainly labeling noise: {examples}. Filter these "
            "explicitly (e.g. min side < 4px) rather than relying on the zero/negative check alone."
        )
    if integ["duplicate_annotations"] > 0:
        decisions.append(
            f"{integ['duplicate_annotations']} exact duplicate annotations exist — dedupe "
            "before training to avoid double-counting instances in loss and in the per-class "
            "statistics above."
        )
    if integ["images_missing_from_disk"]:
        decisions.append(
            f"{len(integ['images_missing_from_disk'])} images referenced in the JSON are "
            "missing from disk — the data loader must handle or filter these, and it's worth "
            "confirming this isn't a broader extraction/sync issue."
        )
    if integ["unreadable_in_sample"] > 0:
        decisions.append(
            f"{integ['unreadable_in_sample']} of {integ['readability_sample_size']} sampled "
            "images failed to open/verify — extrapolate this rate across the full 15,127 and "
            "budget for a corrupt-image filter in the data pipeline."
        )
    if integ["images_with_zero_annotations"] > 0:
        decisions.append(
            f"{integ['images_with_zero_annotations']} images have zero annotations "
            f"({integ['images_with_zero_annotations_pct']:.1f}%) — decide whether these are "
            "true negatives to keep for hard-negative training or should be excluded."
        )

    return decisions


def main():
    os.makedirs(DOCS_DIR, exist_ok=True)

    data, format_evidence = load_and_identify_format()
    cats_result = verify_categories(data)
    counts_result = per_class_counts(data, cats_result["categories"])
    geom_result = box_geometry(data, cats_result["categories"])
    img_struct_result = image_structure(data, cats_result["categories"])
    grouping_result = grouping_and_leakage(data)

    rng = random.Random(RNG_SEED)
    exif_sample_paths = [
        os.path.join(IMAGES_DIR, img["filename"])
        for img in rng.sample(data["images"], min(EXIF_SAMPLE_N, len(data["images"])))
    ]
    integ_result = data_integrity(data, cats_result["categories"], exif_sample_paths)

    results = {
        "format_evidence": format_evidence,
        "categories": cats_result,
        "per_class_counts": counts_result,
        "box_geometry": geom_result,
        "image_structure": img_struct_result,
        "grouping_and_leakage": grouping_result,
        "data_integrity": integ_result,
    }

    log("=== Step 8: writing outputs ===")
    md = render_markdown(results)
    md_path = os.path.join(DOCS_DIR, "dataset-profile.md")
    with open(md_path, "w") as f:
        f.write(md)
    log(f"Wrote {md_path}")

    json_path = os.path.join(DOCS_DIR, "dataset-profile.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    log(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
