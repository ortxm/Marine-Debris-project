"""
Build the crop manifest for feature-cached training (foreground + background
crops, pre-generated jitter views). Manifest only -- no cropped JPEGs are
written to disk, except the 100-crop audit contact sheet (20 foreground, 20
rare-class, 60 background -- background gets the largest sample since it's
the one class that can silently poison the classifier).

Read-only against data/raw/ and configs/split_assignment.csv. Writes
configs/crop_manifest.parquet, configs/crop_manifest_sample.csv,
docs/crop-manifest-methodology.md, and docs/audit/crops/*.jpg (+ 6 contact
sheets: overview, foreground, rare, background_1/2/3).

Crop geometry (expand-to-square, pad with ImageNet-mean gray, bilinear
resize to 448) is defined once in src/crops.py and reused here purely for
its geometry helpers (no pixel I/O) except in the contact-sheet stage.

Background crops are sampled by rejection sampling: a candidate square is
accepted only if, against every GT box in its source image, IoA
(intersection / gt_box_area) < 0.15 AND IoS (intersection / square_area)
< 0.15 AND its own pad_fraction does not exceed the split-matched
foreground p95. IoA alone lets a large square that fully contains a small
GT box through (e.g. IoU 0.03 for a square that visibly contains debris);
IoS is the inverse case -- a modest square sitting inside a much larger GT
box, where IoA (normalized by the huge box's own area) stays low even
though the square's content is almost entirely that box. Source images
where a single GT box covers more than 40% of frame area are excluded from
background eligibility outright (mostly redundant with the IoS check, but
avoids wasting rejection-sampling attempts on a cluttered scene). IoU is
still computed and recorded (bg_max_iou) but is reporting-only, since
IoU <= min(IoA, IoS) always. The pad_fraction rule keeps background crops
from being systematically more padded than foreground crops (which are
object-centered), which would let a classifier learn "padding =>
background" as a shortcut. Background side length is sampled in
resolution-normalized relative terms (side / sqrt(w*h)) from the
foreground side distribution, not in absolute pixels, since the dataset
spans a ~5x resolution range.

Usage:
  /opt/miniforge3/envs/cv/bin/python scripts/build_crop_manifest.py
"""

import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.crops import (  # noqa: E402
    CONTEXT_SCALE, CROP_SIZE,
    apply_jitter, bbox_to_square, crop_square_to_tensor,
    square_pad_fraction, square_pad_geometry,
)

TRAIN_DIR = os.path.join(ROOT, "data", "raw", "train_dataset", "train_dataset")
LABEL_PATH = os.path.join(TRAIN_DIR, "train_label.json")
IMAGES_DIR = os.path.join(TRAIN_DIR, "images")
CONFIGS_DIR = os.path.join(ROOT, "configs")
DOCS_DIR = os.path.join(ROOT, "docs")
AUDIT_DIR = os.path.join(DOCS_DIR, "audit")
CROPS_AUDIT_DIR = os.path.join(AUDIT_DIR, "crops")
SPLIT_CSV = os.path.join(CONFIGS_DIR, "split_assignment.csv")
FONT_PATH = "/opt/miniforge3/envs/cv/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans.ttf"

SEED_JITTER = 20260827
SEED_BACKGROUND = 20260827  # separate random.Random instance from SEED_JITTER's

K_COMMON = 16
K_RARE = 64
K_RARE_THRESHOLD = 200
K_BACKGROUND_TRAIN = 16
EXCLUDED_TRAIN_ANNOTATION_IDS = {19903}  # degenerate bbox, min side < 4px

BG_MAX_ANNOTATIONS = 10          # source images must have <= this many GT boxes
BG_FRACTION_OF_FOREGROUND = 0.2
BG_MAX_ATTEMPTS_PER_IMAGE = 50
BG_IOA_THRESHOLD = 0.15          # intersection / gt_box_area
BG_IOS_THRESHOLD = 0.15          # intersection / square_area -- catches a modest square inside a huge GT box
BG_DOMINANT_BOX_FRACTION = 0.4   # exclude source images where any single GT box covers more of the frame than this
LEGACY_IOU_ONLY_THRESHOLD = 0.3  # informational only: the original (pre-fix) naive IoU-alone rule
BG_SPARSE_POOL_MIN = 30          # (bucket, split) pools smaller than this fall back to global
BG_COUNT_FLOOR_FRACTION = 0.8    # sanity floor: final bg count must be >= this fraction of target

JITTER_PROFILES = {
    "narrow": {"dxdy_bound": 0.08, "scale_lo": 0.90, "scale_hi": 1.10},
    "wide": {"dxdy_bound": 0.12, "scale_lo": 0.85, "scale_hi": 1.30},  # rare (K=64) classes only
}
PHOTOMETRIC_LO = 0.85
PHOTOMETRIC_HI = 1.15

CONTACT_SHEET_N_PER_GROUP = 20
CONTACT_SHEET_N_BACKGROUND = 60
CONTACT_SHEET_N_BACKGROUND_SHEETS = 3
CSV_SAMPLE_ROWS = 100

COLUMN_ORDER = [
    "view_id", "crop_id", "kind", "split", "view_idx", "k_total", "is_center_view",
    "image_id", "source_filename", "image_width", "image_height", "resolution_bucket",
    "annotation_id", "category_id", "category_name", "context_scale",
    "base_square_cx", "base_square_cy", "base_square_side", "base_pad_fraction",
    "jitter_profile", "jitter_dxdy_bound", "jitter_scale_lo", "jitter_scale_hi",
    "jitter_dx_frac", "jitter_dy_frac", "jitter_scale", "jitter_flip",
    "jitter_brightness", "jitter_contrast", "jitter_saturation",
    "square_cx", "square_cy", "square_side",
    "pad_left", "pad_top", "pad_right", "pad_bottom",
    "bg_max_iou", "bg_max_ioa", "bg_max_ios", "bg_fallback_used", "crop_size_px",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def percentiles(values, ps=(0, 5, 25, 50, 75, 95, 100)):
    if not values:
        return {f"p{p}": None for p in ps}
    arr = np.asarray(values, dtype=np.float64)
    out = {}
    for p in ps:
        key = {0: "min", 100: "max", 50: "median"}.get(p, f"p{p}")
        out[key] = float(np.percentile(arr, p))
    return out


def load_data():
    with open(LABEL_PATH) as f:
        return json.load(f)


def load_split_assignment():
    split_of, bucket_of = {}, {}
    with open(SPLIT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            split_of[row["source_image_id"]] = row["split"]
            bucket_of[row["source_image_id"]] = int(row["resolution_bucket"])
    return split_of, bucket_of


def build_anns_by_image(data):
    anns_by_image = defaultdict(list)
    for a in data["annotations"]:
        anns_by_image[a["image_id"]].append(a)
    return anns_by_image


# ---------------------------------------------------------------------------
# Geometry: IoU / IoA / IoS of a candidate square against GT boxes
# IoA = intersection / gt_box_area (catches a small GT box swallowed by a
# large square). IoS = intersection / square_area (the inverse: a modest
# square sitting inside a much larger GT box). IoU is always <= min(IoA,
# IoS), so it is reporting-only, not an acceptance criterion.
# ---------------------------------------------------------------------------

def square_gt_overlap(square, box):
    scx, scy, sside = square
    sl, st, sr, sb = scx - sside / 2.0, scy - sside / 2.0, scx + sside / 2.0, scy + sside / 2.0
    bx, by, bw, bh = box
    bl, bt, br, bb = bx, by, bx + bw, by + bh
    ix = max(0.0, min(sr, br) - max(sl, bl))
    iy = max(0.0, min(sb, bb) - max(st, bt))
    inter = ix * iy
    gt_area = bw * bh
    sq_area = sside * sside
    union = sq_area + gt_area - inter
    iou = inter / union if union > 0 else 0.0
    ioa = inter / gt_area if gt_area > 0 else 0.0
    ios = inter / sq_area if sq_area > 0 else 0.0
    return iou, ioa, ios


def max_iou_ioa_ios(square, boxes):
    if not boxes:
        return 0.0, 0.0, 0.0
    ious, ioas, ioss = [], [], []
    for b in boxes:
        iou, ioa, ios = square_gt_overlap(square, b)
        ious.append(iou)
        ioas.append(ioa)
        ioss.append(ios)
    return max(ious), max(ioas), max(ioss)


# ---------------------------------------------------------------------------
# Stage 1: rare-class set (computed from actual counts, not a hardcoded list)
# ---------------------------------------------------------------------------

def compute_rare_category_ids(data):
    total_class_instances = Counter(a["category_id"] for a in data["annotations"])
    rare_ids = {cid for cid, n in total_class_instances.items() if n < K_RARE_THRESHOLD}
    return rare_ids, total_class_instances


# ---------------------------------------------------------------------------
# Stage 2: foreground base geometry
# ---------------------------------------------------------------------------

def build_foreground_records(data, images_by_id, split_of, bucket_of, id_to_name):
    fg_records = []
    for a in sorted(data["annotations"], key=lambda a: a["id"]):
        image_id = a["image_id"]
        img = images_by_id[image_id]
        cx, cy, side = bbox_to_square(a["bbox"], CONTEXT_SCALE)
        split = split_of[image_id]
        bucket = bucket_of[image_id]
        pad_frac = square_pad_fraction(cx, cy, side, img["width"], img["height"])
        fg_records.append({
            "crop_id": f"fg_{a['id']}",
            "kind": "foreground",
            "annotation_id": a["id"],
            "category_id": a["category_id"],
            "category_name": id_to_name[a["category_id"]],
            "image_id": image_id,
            "source_filename": img["filename"],
            "image_width": img["width"],
            "image_height": img["height"],
            "split": split,
            "resolution_bucket": bucket,
            "context_scale": CONTEXT_SCALE,
            "base_square_cx": cx,
            "base_square_cy": cy,
            "base_square_side": side,
            "base_pad_fraction": pad_frac,
            "bg_max_iou": None,
            "bg_max_ioa": None,
            "bg_max_ios": None,
            "bg_fallback_used": None,
        })
    return fg_records


# ---------------------------------------------------------------------------
# Stage 3: reference pools for background sampling (relative side ratio,
# pad-fraction p95), split-scoped and resolution-bucket-scoped
# ---------------------------------------------------------------------------

def build_reference_pools(fg_records):
    ratio_pool = defaultdict(list)          # (bucket, split) -> [r, ...]
    ratio_pool_global = defaultdict(list)   # split -> [r, ...]
    pad_pool_global = defaultdict(list)     # split -> [base_pad_fraction, ...]

    for r in fg_records:
        if r["annotation_id"] in EXCLUDED_TRAIN_ANNOTATION_IDS:
            continue  # degenerate box, would corrupt the reference distributions
        ratio = r["base_square_side"] / math.sqrt(r["image_width"] * r["image_height"])
        ratio_pool[(r["resolution_bucket"], r["split"])].append(ratio)
        ratio_pool_global[r["split"]].append(ratio)
        pad_pool_global[r["split"]].append(r["base_pad_fraction"])

    pad_p95 = {split: float(np.percentile(vals, 95)) for split, vals in pad_pool_global.items()}
    return ratio_pool, ratio_pool_global, pad_p95, pad_pool_global


# ---------------------------------------------------------------------------
# Stage 3b: dominant-box exclusion for background eligibility
# ---------------------------------------------------------------------------

def compute_eligible_background_images(anns_by_image, images_by_id):
    n_max_ann_ok = 0
    eligible = []
    n_excluded_dominant = 0
    for img_id, anns in anns_by_image.items():
        if len(anns) > BG_MAX_ANNOTATIONS:
            continue
        n_max_ann_ok += 1
        img = images_by_id[img_id]
        img_area = img["width"] * img["height"]
        max_box_frac = max(a["bbox"][2] * a["bbox"][3] for a in anns) / img_area if img_area > 0 else 1.0
        if max_box_frac > BG_DOMINANT_BOX_FRACTION:
            n_excluded_dominant += 1
            continue
        eligible.append(img_id)
    eligible.sort()
    return eligible, n_max_ann_ok, n_excluded_dominant


# ---------------------------------------------------------------------------
# Stage 4: background generation (rejection sampling)
# ---------------------------------------------------------------------------

def generate_background_records(anns_by_image, images_by_id, split_of, bucket_of,
                                  ratio_pool, ratio_pool_global, pad_p95, n_foreground):
    eligible, n_max_ann_ok, n_excluded_dominant = compute_eligible_background_images(anns_by_image, images_by_id)
    log(f"Background-eligible images (<= {BG_MAX_ANNOTATIONS} annotations): {n_max_ann_ok}")
    log(f"  excluded for a dominant GT box (> {100*BG_DOMINANT_BOX_FRACTION:.0f}% of frame area): "
        f"{n_excluded_dominant}")
    log(f"  eligible after dominant-box exclusion: {len(eligible)}")

    rng_bg = random.Random(SEED_BACKGROUND)
    order = list(eligible)
    rng_bg.shuffle(order)

    bg_target = round(BG_FRACTION_OF_FOREGROUND * n_foreground)
    log(f"Background crop target: {bg_target} (20% of {n_foreground} foreground crops)")

    bg_records = []
    stats = {
        "ioa_rejected_would_pass_iou_count": 0,   # legacy/informational, vs LEGACY_IOU_ONLY_THRESHOLD
        "ios_rejected_would_pass_ioa_count": 0,   # candidates IoA alone would accept but IoS catches
        "pad_rejected_count": 0,
        "n_images_skipped_exhausted": 0,
        "n_fallback_used": 0,
        "n_excluded_dominant_box": n_excluded_dominant,
    }

    for image_id in order:
        if len(bg_records) >= bg_target:
            break
        img = images_by_id[image_id]
        w, h = img["width"], img["height"]
        gt_boxes = [a["bbox"] for a in anns_by_image[image_id]]
        split = split_of[image_id]
        bucket = bucket_of[image_id]

        pool = ratio_pool.get((bucket, split))
        fallback_used = pool is None or len(pool) < BG_SPARSE_POOL_MIN
        if fallback_used:
            pool = ratio_pool_global[split]
        pad_ceiling = pad_p95[split]

        accepted = None
        for _attempt in range(BG_MAX_ATTEMPTS_PER_IMAGE):
            r = rng_bg.choice(pool)
            side = r * math.sqrt(w * h)
            cx = rng_bg.uniform(0.0, w)
            cy = rng_bg.uniform(0.0, h)

            max_iou, max_ioa, max_ios = max_iou_ioa_ios((cx, cy, side), gt_boxes)
            if max_iou < LEGACY_IOU_ONLY_THRESHOLD and max_ioa >= LEGACY_IOU_ONLY_THRESHOLD:
                stats["ioa_rejected_would_pass_iou_count"] += 1
            if max_ioa < BG_IOA_THRESHOLD and max_ios >= BG_IOS_THRESHOLD:
                stats["ios_rejected_would_pass_ioa_count"] += 1
            if not (max_ioa < BG_IOA_THRESHOLD and max_ios < BG_IOS_THRESHOLD):
                continue

            pad_frac = square_pad_fraction(cx, cy, side, w, h)
            if pad_frac > pad_ceiling:
                stats["pad_rejected_count"] += 1
                continue

            accepted = (cx, cy, side, max_iou, max_ioa, max_ios, pad_frac)
            break

        if accepted is None:
            stats["n_images_skipped_exhausted"] += 1
            continue

        cx, cy, side, max_iou, max_ioa, max_ios, pad_frac = accepted
        if fallback_used:
            stats["n_fallback_used"] += 1

        bg_records.append({
            "crop_id": f"bg_{image_id}",
            "kind": "background",
            "annotation_id": None,
            "category_id": None,
            "category_name": None,
            "image_id": image_id,
            "source_filename": img["filename"],
            "image_width": w,
            "image_height": h,
            "split": split,
            "resolution_bucket": bucket,
            "context_scale": None,
            "base_square_cx": cx,
            "base_square_cy": cy,
            "base_square_side": side,
            "base_pad_fraction": pad_frac,
            "bg_max_iou": max_iou,
            "bg_max_ioa": max_ioa,
            "bg_max_ios": max_ios,
            "bg_fallback_used": fallback_used,
        })

    log(f"Background crops generated: {len(bg_records)} / target {bg_target}")
    log(f"  images skipped (attempt exhaustion): {stats['n_images_skipped_exhausted']}")
    log(f"  ioa_rejected_would_pass_iou_count (legacy, vs {LEGACY_IOU_ONLY_THRESHOLD}): "
        f"{stats['ioa_rejected_would_pass_iou_count']}")
    log(f"  ios_rejected_would_pass_ioa_count: {stats['ios_rejected_would_pass_ioa_count']}")
    log(f"  pad_rejected_count: {stats['pad_rejected_count']}")
    if bg_records:
        log(f"  fallback-pool used: {stats['n_fallback_used']} "
            f"({100*stats['n_fallback_used']/len(bg_records):.1f}%)")

    assert len(bg_records) >= BG_COUNT_FLOOR_FRACTION * bg_target, (
        f"background crop count {len(bg_records)} is far short of target {bg_target} "
        f"(floor {BG_COUNT_FLOOR_FRACTION*bg_target:.0f}) -- rejection criteria may be too strict "
        f"or the eligible-image pool too small")

    return bg_records, stats, bg_target


# ---------------------------------------------------------------------------
# Contamination audit of the previously-built manifest (if present): re-test
# its already-accepted background squares against the NEW, tighter rule,
# using their exact stored geometry -- this measures actual contamination,
# not an estimate.
# ---------------------------------------------------------------------------

def audit_legacy_contamination(anns_by_image, id_to_name):
    old_path = os.path.join(CONFIGS_DIR, "crop_manifest.parquet")
    if not os.path.exists(old_path):
        return None
    old_df = pd.read_parquet(old_path)
    if "kind" not in old_df.columns:
        return None
    old_bg = old_df[old_df["kind"] == "background"].drop_duplicates("crop_id")
    total = len(old_bg)
    if total == 0:
        return None

    contaminated = 0
    offender_counts = Counter()
    for row in old_bg.itertuples(index=False):
        gt_anns = anns_by_image.get(row.image_id, [])
        if not gt_anns:
            continue
        square = (float(row.base_square_cx), float(row.base_square_cy), float(row.base_square_side))
        max_ioa, max_ios = 0.0, 0.0
        best_box, best_score = None, -1.0
        for a in gt_anns:
            _iou, ioa, ios = square_gt_overlap(square, a["bbox"])
            max_ioa = max(max_ioa, ioa)
            max_ios = max(max_ios, ios)
            score = max(ioa, ios)
            if score > best_score:
                best_score = score
                best_box = a
        if max_ioa >= BG_IOA_THRESHOLD or max_ios >= BG_IOS_THRESHOLD:
            contaminated += 1
            if best_box is not None:
                offender_counts[id_to_name[best_box["category_id"]]] += 1

    return {
        "total": total,
        "contaminated": contaminated,
        "rate": contaminated / total if total else 0.0,
        "offender_counts": dict(offender_counts.most_common()),
    }


# ---------------------------------------------------------------------------
# Stage 5: per-class/split K + jitter profile
# ---------------------------------------------------------------------------

def foreground_k(category_id, split, rare_ids):
    if split == "val":
        return 1
    return K_RARE if category_id in rare_ids else K_COMMON


def background_k(split):
    return 1 if split == "val" else K_BACKGROUND_TRAIN


def jitter_profile_name(kind, category_id, rare_ids):
    if kind == "foreground" and category_id in rare_ids:
        return "wide"
    return "narrow"


# ---------------------------------------------------------------------------
# Stage 6: jitter generation + view expansion
# ---------------------------------------------------------------------------

def generate_views(fg_records, bg_records, rare_ids):
    rng_jitter = random.Random(SEED_JITTER)
    view_rows = []
    all_base_records = fg_records + bg_records  # fixed, deterministic order

    n_skipped_train_19903 = 0

    for base in all_base_records:
        kind = base["kind"]
        split = base["split"]
        k = foreground_k(base["category_id"], split, rare_ids) if kind == "foreground" else background_k(split)

        if (kind == "foreground" and base["annotation_id"] in EXCLUDED_TRAIN_ANNOTATION_IDS
                and split == "train"):
            n_skipped_train_19903 += 1
            continue

        profile_name = jitter_profile_name(kind, base["category_id"], rare_ids)
        profile = JITTER_PROFILES[profile_name]

        for view_idx in range(k):
            is_identity = view_idx == 0
            if is_identity:
                dx = dy = 0.0
                scale = 1.0
                flip = False
                brightness = contrast = saturation = 1.0
                dxdy_bound = 0.0
                scale_lo = scale_hi = 1.0
            else:
                dxdy_bound = profile["dxdy_bound"]
                scale_lo = profile["scale_lo"]
                scale_hi = profile["scale_hi"]
                dx = rng_jitter.uniform(-dxdy_bound, dxdy_bound)
                dy = rng_jitter.uniform(-dxdy_bound, dxdy_bound)
                scale = rng_jitter.uniform(scale_lo, scale_hi)
                flip = rng_jitter.random() < 0.5
                brightness = rng_jitter.uniform(PHOTOMETRIC_LO, PHOTOMETRIC_HI)
                contrast = rng_jitter.uniform(PHOTOMETRIC_LO, PHOTOMETRIC_HI)
                saturation = rng_jitter.uniform(PHOTOMETRIC_LO, PHOTOMETRIC_HI)

            cx, cy, side = apply_jitter(base["base_square_cx"], base["base_square_cy"],
                                         base["base_square_side"], dx, dy, scale)
            geom = square_pad_geometry(cx, cy, side, base["image_width"], base["image_height"])

            row = dict(base)
            row.update({
                "view_id": f"{base['crop_id']}__v{view_idx:03d}",
                "view_idx": view_idx,
                "k_total": k,
                "is_center_view": is_identity,
                "jitter_profile": profile_name,
                "jitter_dxdy_bound": dxdy_bound,
                "jitter_scale_lo": scale_lo,
                "jitter_scale_hi": scale_hi,
                "jitter_dx_frac": dx,
                "jitter_dy_frac": dy,
                "jitter_scale": scale,
                "jitter_flip": flip,
                "jitter_brightness": brightness,
                "jitter_contrast": contrast,
                "jitter_saturation": saturation,
                "square_cx": cx,
                "square_cy": cy,
                "square_side": side,
                "pad_left": geom["pad_left"],
                "pad_top": geom["pad_top"],
                "pad_right": geom["pad_right"],
                "pad_bottom": geom["pad_bottom"],
                "crop_size_px": CROP_SIZE,
            })
            view_rows.append(row)

    log(f"Skipped ann 19903 train-row emission: {n_skipped_train_19903} time(s)")
    return view_rows


# ---------------------------------------------------------------------------
# Stage 7: assemble + write
# ---------------------------------------------------------------------------

def assemble_dataframe(view_rows):
    df = pd.DataFrame(view_rows)

    df["annotation_id"] = df["annotation_id"].astype("Int64")
    df["category_id"] = df["category_id"].astype("Int64")
    df["category_name"] = df["category_name"].astype("string")
    df["context_scale"] = df["context_scale"].astype("float32")
    df["bg_max_iou"] = df["bg_max_iou"].astype("float32")
    df["bg_max_ioa"] = df["bg_max_ioa"].astype("float32")
    df["bg_max_ios"] = df["bg_max_ios"].astype("float32")
    df["bg_fallback_used"] = df["bg_fallback_used"].astype("boolean")

    df["kind"] = df["kind"].astype("category")
    df["split"] = df["split"].astype("category")
    df["jitter_profile"] = df["jitter_profile"].astype("category")
    df["image_id"] = df["image_id"].astype("string")
    df["source_filename"] = df["source_filename"].astype("string")
    df["crop_id"] = df["crop_id"].astype("string")
    df["view_id"] = df["view_id"].astype("string")

    df["image_width"] = df["image_width"].astype("int32")
    df["image_height"] = df["image_height"].astype("int32")
    df["resolution_bucket"] = df["resolution_bucket"].astype("int32")
    df["view_idx"] = df["view_idx"].astype("int16")
    df["k_total"] = df["k_total"].astype("int16")
    df["crop_size_px"] = df["crop_size_px"].astype("int16")

    float_cols = [
        "base_square_cx", "base_square_cy", "base_square_side", "base_pad_fraction",
        "jitter_dxdy_bound", "jitter_scale_lo", "jitter_scale_hi",
        "jitter_dx_frac", "jitter_dy_frac", "jitter_scale",
        "jitter_brightness", "jitter_contrast", "jitter_saturation",
        "square_cx", "square_cy", "square_side",
        "pad_left", "pad_top", "pad_right", "pad_bottom",
    ]
    for c in float_cols:
        df[c] = df[c].astype("float32")

    df["jitter_flip"] = df["jitter_flip"].astype(bool)
    df["is_center_view"] = df["is_center_view"].astype(bool)

    df = df[COLUMN_ORDER]
    df = df.sort_values(["kind", "crop_id", "view_idx"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Stage 8: report stats
# ---------------------------------------------------------------------------

def compute_report(df, rare_ids, id_to_name, bg_stats, bg_target):
    report = {}
    report["total_rows"] = len(df)
    report["split_kind_counts"] = {f"{k[0]}/{k[1]}": int(v) for k, v in
                                    df.groupby(["split", "kind"], observed=True).size().items()}

    fg = df[df["kind"] == "foreground"]
    per_class = []
    for cid in sorted(id_to_name):
        name = id_to_name[cid]
        sub = fg[fg["category_id"] == cid]
        for split in ["train", "val"]:
            ssub = sub[sub["split"] == split]
            per_class.append({
                "category_id": cid, "category_name": name, "split": split,
                "n_crops": int(ssub["crop_id"].nunique()), "n_views": int(len(ssub)),
                "is_rare": cid in rare_ids,
            })
    report["per_class"] = per_class

    n_bg_views = int((df["kind"] == "background").sum())
    n_total_views = len(df)
    report["view_fg_bg_ratio"] = {
        "n_foreground_views": n_total_views - n_bg_views,
        "n_background_views": n_bg_views,
        "background_fraction": n_bg_views / n_total_views if n_total_views else 0.0,
    }

    side = df["square_side"].astype("float64")
    intersect_w = (side - df["pad_left"].astype("float64") - df["pad_right"].astype("float64")).clip(lower=0)
    intersect_h = (side - df["pad_top"].astype("float64") - df["pad_bottom"].astype("float64")).clip(lower=0)
    pad_area_fraction = (1.0 - (intersect_w * intersect_h) / (side ** 2)).clip(lower=0, upper=1)
    report["view_pad_fraction_percentiles"] = percentiles(pad_area_fraction.tolist())
    n_padded = int((df[["pad_left", "pad_top", "pad_right", "pad_bottom"]] > 0).any(axis=1).sum())
    report["n_padded_views"] = n_padded
    report["pct_padded_views"] = 100.0 * n_padded / n_total_views if n_total_views else 0.0

    per_crop = df.drop_duplicates(subset="crop_id")
    base_pad_report = {}
    for split in ["train", "val"]:
        for kind in ["foreground", "background"]:
            vals = per_crop[(per_crop["split"] == split) & (per_crop["kind"] == kind)]["base_pad_fraction"].dropna().tolist()
            base_pad_report[f"{kind}_{split}"] = percentiles(vals)
    report["base_pad_fraction_by_kind_split"] = base_pad_report

    report["bg_stats"] = bg_stats
    report["bg_target"] = bg_target
    report["n_bg_crops"] = int((per_crop["kind"] == "background").sum())
    report["n_bg_fallback_used"] = int(per_crop.loc[per_crop["kind"] == "background", "bg_fallback_used"].sum())

    report["jitter_profile_counts"] = {str(k): int(v) for k, v in
                                        df.groupby("jitter_profile", observed=True).size().items()}
    report["n_center_views"] = int(df["is_center_view"].sum())
    report["n_crops_total"] = int(df["crop_id"].nunique())

    return report


# ---------------------------------------------------------------------------
# Stage 9: contact sheet (the only stage that reads pixels)
# ---------------------------------------------------------------------------

def make_contact_sheet(image_paths, captions, out_path, cols, tile_w, tile_h, font, caption_h=22, bg=(24, 24, 24)):
    n = len(image_paths)
    if n == 0:
        return
    rows = math.ceil(n / cols)
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + caption_h)), bg)
    draw = ImageDraw.Draw(sheet)
    for i, (p, cap) in enumerate(zip(image_paths, captions)):
        r, c = divmod(i, cols)
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((tile_w, tile_h), Image.LANCZOS)
            x0 = c * tile_w + (tile_w - im.width) // 2
            y0 = r * (tile_h + caption_h) + (tile_h - im.height) // 2
            sheet.paste(im, (x0, y0))
        cy = r * (tile_h + caption_h) + tile_h
        draw.text((c * tile_w + 4, cy + 2), cap, fill=(255, 255, 255), font=font)
    sheet.save(out_path, quality=88)


def render_contact_sheets(df, rare_ids):
    os.makedirs(CROPS_AUDIT_DIR, exist_ok=True)
    font_caption = ImageFont.truetype(FONT_PATH, 13)

    fg = df[df["kind"] == "foreground"]
    pool_fg = fg[~fg["category_id"].isin(rare_ids)]
    pool_rare = fg[fg["category_id"].isin(rare_ids)]
    pool_bg = df[df["kind"] == "background"]

    groups_sample = {
        "foreground": pool_fg.sample(n=min(CONTACT_SHEET_N_PER_GROUP, len(pool_fg)), random_state=SEED_JITTER),
        "rare": pool_rare.sample(n=min(CONTACT_SHEET_N_PER_GROUP, len(pool_rare)), random_state=SEED_JITTER),
        "background": pool_bg.sample(n=min(CONTACT_SHEET_N_BACKGROUND, len(pool_bg)), random_state=SEED_JITTER),
    }

    rendered = {}
    for group_name, sample in groups_sample.items():
        entries = []
        for _, row in sample.iterrows():
            image_path = os.path.join(IMAGES_DIR, row["source_filename"])
            arr = crop_square_to_tensor(
                image_path, float(row["square_cx"]), float(row["square_cy"]), float(row["square_side"]),
                flip=bool(row["jitter_flip"]),
                brightness=float(row["jitter_brightness"]), contrast=float(row["jitter_contrast"]),
                saturation=float(row["jitter_saturation"]),
            )
            out_path = os.path.join(CROPS_AUDIT_DIR, f"{row['view_id']}.jpg")
            Image.fromarray(arr).save(out_path, quality=90)
            if row["kind"] == "foreground":
                caption = f"{row['category_name']} ({row['split']})"
            else:
                caption = (f"bg ({row['split']}) ioa={row['bg_max_ioa']:.2f} "
                           f"ios={row['bg_max_ios']:.2f}")
            entries.append({"path": out_path, "caption": caption})
        rendered[group_name] = entries

    def sheet(entries, out_name, cols, tile):
        paths = [e["path"] for e in entries]
        captions = [e["caption"] for e in entries]
        make_contact_sheet(paths, captions, os.path.join(AUDIT_DIR, out_name), cols, tile, tile, font_caption)

    bg_entries = rendered["background"]
    overview_entries = rendered["foreground"] + rendered["rare"] + bg_entries[:CONTACT_SHEET_N_PER_GROUP]
    sheet(overview_entries, "crop_manifest_contact_sheet_overview.jpg", cols=10, tile=160)
    sheet(rendered["foreground"], "crop_manifest_contact_sheet_foreground.jpg", cols=5, tile=280)
    sheet(rendered["rare"], "crop_manifest_contact_sheet_rare.jpg", cols=5, tile=280)
    for i in range(CONTACT_SHEET_N_BACKGROUND_SHEETS):
        chunk = bg_entries[i * CONTACT_SHEET_N_PER_GROUP:(i + 1) * CONTACT_SHEET_N_PER_GROUP]
        sheet(chunk, f"crop_manifest_contact_sheet_background_{i+1}.jpg", cols=5, tile=280)
    log(f"Rendered {sum(len(v) for v in rendered.values())} audit crops + "
        f"{2 + 1 + CONTACT_SHEET_N_BACKGROUND_SHEETS} contact sheets to {AUDIT_DIR}")


# ---------------------------------------------------------------------------
# Stage 10: methodology doc
# ---------------------------------------------------------------------------

def fmt_pctl(p):
    if not p or p.get("median") is None:
        return "n/a"
    return (f"p5={p['p5']:.4f} p25={p['p25']:.4f} median={p['median']:.4f} "
            f"p75={p['p75']:.4f} p95={p['p95']:.4f}")


def write_methodology_doc(report, rare_ids, id_to_name, total_class_instances, bg_target, contamination):
    lines = []
    lines.append("# Crop manifest methodology\n")
    lines.append("Generated by `scripts/build_crop_manifest.py`. One row per (crop, jitter view); "
                  "no cropped JPEGs are written to disk except the 60-crop audit contact sheet below. "
                  "The crop function (expand-to-square, gray-pad, bilinear resize to "
                  f"{CROP_SIZE}x{CROP_SIZE}) is defined once in `src/crops.py` and reused by this "
                  "script's geometry helpers and by future training/inference code.\n")

    lines.append("## Shared crop function\n")
    lines.append(f"`src/crops.py::crop_square_to_tensor` -- context_scale={CONTEXT_SCALE}, "
                  f"crop_size={CROP_SIZE}, pad color = ImageNet mean (124, 116, 104). Crops from the "
                  "raw image (never a resized one); out-of-bounds regions are padded, never clamped or "
                  "stretched. Photometric jitter (brightness -> contrast -> saturation) is applied after "
                  "the horizontal flip and before the resize.\n")

    lines.append("## Foreground crops\n")
    lines.append(f"All {sum(total_class_instances.values())} annotations get a base crop. Annotation "
                  "19903 (bbox [120,0,2,1], min side 1px) is excluded from TRAIN row emission only -- "
                  "it is still emitted if its source image lands in val, and is excluded from the "
                  "reference pools used for background sampling regardless of split.\n")

    lines.append("## Background crops\n")
    lines.append(f"Source images: <= {BG_MAX_ANNOTATIONS} GT annotations (this excludes >20-annotation "
                  "images by construction, since 20 > 10), AND no single GT box covering more than "
                  f"{100*BG_DOMINANT_BOX_FRACTION:.0f}% of the frame area (dominant-box exclusion, see "
                  "below). One background crop is attempted per eligible source image (shuffled, seed "
                  f"{SEED_BACKGROUND}), up to {BG_MAX_ATTEMPTS_PER_IMAGE} rejection-sampling attempts "
                  f"each, target count {bg_target} (20% of foreground crops).\n")
    lines.append("**Acceptance criterion** (both required against every GT box in the source image; "
                  "IoU is computed and recorded but is reporting-only since IoU <= min(IoA, IoS) always):\n")
    lines.append(f"1. IoA (intersection_area / gt_box_area) < {BG_IOA_THRESHOLD} -- catches a large "
                  "square that fully contains a small GT box (a square many times the area of a small "
                  "debris item can score a near-zero IoU while still being a picture of that debris "
                  "item).\n"
                  f"2. IoS (intersection_area / square_area) < {BG_IOS_THRESHOLD} -- the inverse case: a "
                  "modest square sitting inside a much larger GT box. IoA alone doesn't catch this, "
                  "because it's normalized by the huge box's own area, so a small square fully inside a "
                  "huge box can still score IoA well under threshold while its own content is almost "
                  "entirely that box.\n"
                  "3. `pad_fraction` (fraction of the base square's area outside the image) does not "
                  "exceed the split-matched foreground p95 -- background boxes are centered uniformly "
                  "over the image (unlike foreground boxes, which are object-centered), so without this "
                  "rule they would be systematically more padded, letting a classifier learn "
                  "\"padding => background\" as a shortcut instead of learning actual content.\n")
    lines.append(f"**Dominant-box exclusion:** source images where a single GT box covers more than "
                  f"{100*BG_DOMINANT_BOX_FRACTION:.0f}% of frame area are dropped from eligibility "
                  "outright -- mostly redundant with the IoS check (a square inside such a box fails IoS "
                  "anyway), but avoids wasting rejection-sampling attempts on a cluttered scene, and such "
                  "scenes are more likely to contain unannotated debris outside the labeled box(es).\n")
    lines.append(f"**Side length** is sampled in resolution-normalized relative terms "
                  "(`r = side / sqrt(image_width * image_height)`) from the foreground `r` distribution, "
                  "split-scoped and resolution-bucket-scoped (falls back to the split-global `r` pool "
                  f"whenever the bucket-scoped pool has fewer than {BG_SPARSE_POOL_MIN} samples).\n")

    bg = report["bg_stats"]
    lines.append("**Results:**\n")
    lines.append(f"- background crops accepted: {report['n_bg_crops']} / target {bg_target}")
    lines.append(f"- eligible images excluded for a dominant GT box: {bg['n_excluded_dominant_box']}")
    lines.append(f"- images skipped (attempt exhaustion): {bg['n_images_skipped_exhausted']}")
    lines.append(f"- candidates that passed the legacy IoU-only rule (< {LEGACY_IOU_ONLY_THRESHOLD}) but "
                  f"failed IoA (`ioa_rejected_would_pass_iou_count`, informational): "
                  f"{bg['ioa_rejected_would_pass_iou_count']}")
    lines.append(f"- candidates that passed IoA < {BG_IOA_THRESHOLD} but failed IoS < {BG_IOS_THRESHOLD} "
                  f"(`ios_rejected_would_pass_ioa_count` -- this is the new fix's own work): "
                  f"{bg['ios_rejected_would_pass_ioa_count']}")
    lines.append(f"- candidates rejected by the pad-fraction rule alone (`pad_rejected_count`): "
                  f"{bg['pad_rejected_count']}")
    lines.append(f"- background crops that used the sparse-pool fallback: {report['n_bg_fallback_used']} "
                  f"({100*report['n_bg_fallback_used']/max(1,report['n_bg_crops']):.1f}%)\n")

    if contamination is not None:
        lines.append("## Contamination audit of the previous manifest\n")
        lines.append("The previously-built manifest's 6,438 accepted background squares were re-tested "
                      f"against the new rule (IoA < {BG_IOA_THRESHOLD} AND IoS < {BG_IOS_THRESHOLD}), "
                      "using their exact stored geometry -- this is the actual contamination rate of that "
                      "manifest, not an estimate.\n")
        lines.append(f"- previously accepted background crops: {contamination['total']}")
        lines.append(f"- would now be rejected: {contamination['contaminated']} "
                      f"({100*contamination['rate']:.2f}%)\n")
        lines.append("### Offending GT class (primary collision per rejected crop)\n")
        lines.append("| class | rejected crops colliding with it |")
        lines.append("|---|---:|")
        for name, count in contamination["offender_counts"].items():
            lines.append(f"| {name} | {count} |")
        lines.append("")

    lines.append("## K assignment (jitter views per crop)\n")
    rare_list = ", ".join(f"{id_to_name[c]}({total_class_instances[c]})" for c in sorted(rare_ids))
    lines.append(f"Rare classes (< {K_RARE_THRESHOLD} instances, computed from actual counts, get K={K_RARE}): "
                  f"{rare_list}\n")
    lines.append(f"- foreground, train, common class: K={K_COMMON}")
    lines.append(f"- foreground, train, rare class: K={K_RARE}")
    lines.append(f"- background, train: K={K_BACKGROUND_TRAIN}")
    lines.append("- any crop, val: K=1 (center, identity jitter)\n")
    ratio = report["view_fg_bg_ratio"]
    lines.append(f"**View-level foreground:background ratio** -- background is "
                  f"{100*ratio['background_fraction']:.2f}% of all {report['total_rows']} view rows "
                  f"({ratio['n_background_views']} background / {ratio['n_foreground_views']} foreground), "
                  f"raised from ~5% (K=4) by setting background K={K_BACKGROUND_TRAIN}.\n")

    lines.append("## Jitter parameters\n")
    lines.append("Every crop's `view_idx == 0` is an identity view (no jitter: dx=dy=0, scale=1, "
                  "flip=False, brightness=contrast=saturation=1.0), for train rows as well as val rows -- "
                  "this gives every crop a canonical un-jittered representation in the cache.\n")
    lines.append("| profile | applies to | dx,dy | scale | photometric (b/c/s) |")
    lines.append("|---|---|---|---|---|")
    lines.append(f"| narrow | common-class foreground (train), all background (train) | "
                  f"U(-0.08,0.08) | U(0.90,1.10) | U(0.85,1.15) each |")
    lines.append(f"| wide | rare-class foreground (train) only | U(-0.12,0.12) | U(0.85,1.30) | "
                  f"U(0.85,1.15) each |")
    lines.append(f"\nWide-profile floor is 0.85: `0.85 * context_scale({CONTEXT_SCALE}) "
                  f"= {0.85*CONTEXT_SCALE:.2f}`, keeping the object just inside the crop even at minimum "
                  "scale. Every row's actual draw bounds are stored (`jitter_dxdy_bound`, "
                  "`jitter_scale_lo/hi`), so the range used is auditable per row without a lookup table.\n")
    lines.append(f"Row counts by profile: {report['jitter_profile_counts']}. "
                  f"Center/identity views: {report['n_center_views']} (== total crop count "
                  f"{report['n_crops_total']}).\n")

    lines.append("## Padding\n")
    lines.append(f"View-level (post-jitter square) pad-area-fraction distribution: "
                  f"{fmt_pctl(report['view_pad_fraction_percentiles'])}. "
                  f"{report['n_padded_views']} / {report['total_rows']} rows "
                  f"({report['pct_padded_views']:.2f}%) have any padding.\n")

    lines.append("### Foreground vs. background base-square pad_fraction (per crop, split-scoped)\n")
    lines.append("| split | kind | distribution |")
    lines.append("|---|---|---|")
    bp = report["base_pad_fraction_by_kind_split"]
    flags = []
    for split in ["train", "val"]:
        for kind in ["foreground", "background"]:
            key = f"{kind}_{split}"
            lines.append(f"| {split} | {kind} | {fmt_pctl(bp[key])} |")
        fg_med = bp[f"foreground_{split}"].get("median")
        bg_med = bp[f"background_{split}"].get("median")
        if fg_med is not None and bg_med is not None and bg_med > fg_med + 0.05:
            flags.append(f"**{split}: accepted-background pad_fraction (median {bg_med:.4f}) is visibly "
                          f"heavier than foreground (median {fg_med:.4f})** despite the p95 acceptance "
                          "ceiling -- worth another look before training.")
    lines.append("")
    if flags:
        lines.append("### Distribution flags\n")
        for f in flags:
            lines.append(f"- {f}")
        lines.append("")
    else:
        lines.append("Foreground and background pad_fraction distributions are comparable at every split "
                      "(no flag raised).\n")

    lines.append("## Per-class crop and view counts\n")
    lines.append("| class | rare | split | crops | views |")
    lines.append("|---|:---:|---|---:|---:|")
    for row in report["per_class"]:
        lines.append(f"| {row['category_name']} | {'yes' if row['is_rare'] else ''} | {row['split']} | "
                      f"{row['n_crops']} | {row['n_views']} |")
    lines.append("")

    lines.append("## Split x kind row counts\n")
    for k, v in report["split_kind_counts"].items():
        lines.append(f"- {k}: {v}")
    lines.append(f"- total: {report['total_rows']}\n")

    lines.append("## Contact sheet\n")
    lines.append(f"{CONTACT_SHEET_N_PER_GROUP*2 + CONTACT_SHEET_N_BACKGROUND} crops rendered via "
                  "`src/crops.py::crop_square_to_tensor` (pixel-identical to what training will see) to "
                  "`docs/audit/crops/`, assembled into contact sheets in `docs/audit/`: 20 random "
                  f"foreground (excluding rare classes), 20 from the rare (K={K_RARE}) classes, and "
                  f"{CONTACT_SHEET_N_BACKGROUND} background split across "
                  f"{CONTACT_SHEET_N_BACKGROUND_SHEETS} sheets of {CONTACT_SHEET_N_PER_GROUP} -- "
                  "background is the one class that can silently poison the classifier, so it gets a "
                  "larger sample than 20 would show. The overview sheet uses the first 20 of the 60 "
                  "background crops alongside the foreground/rare samples.\n")

    lines.append("## Determinism\n")
    lines.append(f"- jitter seed: {SEED_JITTER} (`random.Random`, one instance, single pass over "
                  "foreground records ascending-annotation-id then background records in "
                  "shuffle-then-accept order; identity `view_idx==0` consumes no draw; each jittered "
                  "view draws dx, dy, scale, flip, brightness, contrast, saturation in that fixed order)")
    lines.append(f"- background rejection-sampling seed: {SEED_BACKGROUND} (separate `random.Random` "
                  "instance, exhausted before the jitter RNG is touched, so re-tuning background "
                  "parameters never perturbs foreground jitter reproducibility)\n")

    doc_path = os.path.join(DOCS_DIR, "crop-manifest-methodology.md")
    with open(doc_path, "w") as f:
        f.write("\n".join(lines))
    log(f"Wrote {doc_path}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CONFIGS_DIR, exist_ok=True)
    os.makedirs(CROPS_AUDIT_DIR, exist_ok=True)

    log("Loading train_label.json and split_assignment.csv...")
    data = load_data()
    images_by_id = {img["id"]: img for img in data["images"]}
    categories = sorted(data["categories"], key=lambda c: c["id"])
    id_to_name = {c["id"]: c["name"] for c in categories}
    split_of, bucket_of = load_split_assignment()

    missing = [img["id"] for img in data["images"] if img["id"] not in split_of]
    assert not missing, f"{len(missing)} images missing from split_assignment.csv"
    log(f"Loaded {len(data['images'])} images, {len(data['annotations'])} annotations, {len(categories)} categories")

    anns_by_image = build_anns_by_image(data)

    # --- Contamination audit of the manifest built in the previous run, against
    #     the new (tighter) rule, using its exact stored geometry -- must happen
    #     before we overwrite configs/crop_manifest.parquet below --- #
    log("Auditing previously-built manifest's background crops against the new IoA/IoS rule...")
    contamination = audit_legacy_contamination(anns_by_image, id_to_name)
    if contamination is not None:
        log(f"  previously accepted background crops: {contamination['total']}")
        log(f"  would now be rejected: {contamination['contaminated']} "
            f"({100*contamination['rate']:.2f}%)")
        log(f"  offending classes: {contamination['offender_counts']}")
    else:
        log("  no previous manifest found to audit")

    # clean stale audit artifacts before regenerating (filenames/contents may shift)
    if os.path.isdir(CROPS_AUDIT_DIR):
        for fname in os.listdir(CROPS_AUDIT_DIR):
            if fname.endswith(".jpg"):
                os.remove(os.path.join(CROPS_AUDIT_DIR, fname))
    old_bg_sheet = os.path.join(AUDIT_DIR, "crop_manifest_contact_sheet_background.jpg")
    if os.path.exists(old_bg_sheet):
        os.remove(old_bg_sheet)

    # --- Stage 1: rare-class set --- #
    rare_ids, total_class_instances = compute_rare_category_ids(data)
    log(f"Rare classes (< {K_RARE_THRESHOLD} instances, K={K_RARE}): "
        + ", ".join(f"{id_to_name[c]}({total_class_instances[c]})" for c in sorted(rare_ids)))

    # --- Stage 2: foreground base geometry --- #
    fg_records = build_foreground_records(data, images_by_id, split_of, bucket_of, id_to_name)
    log(f"Foreground base records: {len(fg_records)}")

    # --- Stage 3: reference pools (relative side ratio + pad fraction) --- #
    ratio_pool, ratio_pool_global, pad_p95, _fg_pad_pool_global = build_reference_pools(fg_records)
    log(f"Foreground base-square pad_fraction p95 by split: {pad_p95}")

    # --- Stage 4: background generation --- #
    bg_records, bg_stats, bg_target = generate_background_records(
        anns_by_image, images_by_id, split_of, bucket_of, ratio_pool, ratio_pool_global, pad_p95, len(fg_records))

    # --- Stage 5+6: jitter generation + view expansion --- #
    view_rows = generate_views(fg_records, bg_records, rare_ids)
    log(f"Total view rows: {len(view_rows)}")

    # --- Stage 7: assemble + write --- #
    df = assemble_dataframe(view_rows)
    parquet_path = os.path.join(CONFIGS_DIR, "crop_manifest.parquet")
    df.to_parquet(parquet_path, engine="pyarrow", index=False)
    log(f"Wrote {parquet_path} ({len(df)} rows)")

    sample_path = os.path.join(CONFIGS_DIR, "crop_manifest_sample.csv")
    df.sample(n=min(CSV_SAMPLE_ROWS, len(df)), random_state=SEED_JITTER).to_csv(sample_path, index=False)
    log(f"Wrote {sample_path} ({min(CSV_SAMPLE_ROWS, len(df))} rows)")

    # --- Stage 8: report --- #
    report = compute_report(df, rare_ids, id_to_name, bg_stats, bg_target)
    log(f"Total rows: {report['total_rows']}")
    log(f"Split x kind counts: {report['split_kind_counts']}")
    log(f"View-level fg:bg ratio: {report['view_fg_bg_ratio']}")
    log(f"Padded views: {report['n_padded_views']} ({report['pct_padded_views']:.2f}%)")

    # --- Stage 9: contact sheet --- #
    render_contact_sheets(df, rare_ids)

    # --- Stage 10: write doc --- #
    write_methodology_doc(report, rare_ids, id_to_name, total_class_instances, bg_target, contamination)

    # --- Stage 11: commit + push --- #
    log("Committing and pushing crop-manifest artifacts...")
    bg_sheet_files = " ".join(
        f"docs/audit/crop_manifest_contact_sheet_background_{i+1}.jpg"
        for i in range(CONTACT_SHEET_N_BACKGROUND_SHEETS)
    )
    files = ("configs/crop_manifest.parquet configs/crop_manifest_sample.csv "
             "src/crops.py src/__init__.py scripts/build_crop_manifest.py "
             "docs/crop-manifest-methodology.md docs/audit/crops "
             "docs/audit/crop_manifest_contact_sheet_overview.jpg "
             "docs/audit/crop_manifest_contact_sheet_foreground.jpg "
             "docs/audit/crop_manifest_contact_sheet_rare.jpg "
             f"{bg_sheet_files}")
    os.system(f'cd "{ROOT}" && git add -A -- docs/audit')
    os.system(f'cd "{ROOT}" && git add {files}')
    commit_msg = ("Tighten background acceptance (IoA+IoS+dominant-box exclusion), "
                  "60-crop background audit")
    ret = os.system(f'cd "{ROOT}" && git commit -m "{commit_msg}"')
    if ret != 0:
        log("git commit failed or nothing to commit; skipping push")
        return
    ret = os.system(f'cd "{ROOT}" && git push')
    if ret != 0:
        log("WARNING: git push failed")
    else:
        log("Pushed successfully.")


if __name__ == "__main__":
    main()
