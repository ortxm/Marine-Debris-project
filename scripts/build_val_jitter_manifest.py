"""
Build configs/val_jitter_manifest.parquet: for every val row in
configs/crop_manifest.parquet (4,831 foreground + 1,014 background), emit
K=7 views -- view 0 identity/control plus one view per target IoU band
([0.95,1.00] [0.85,0.95] [0.75,0.85] [0.65,0.75] [0.55,0.65] [0.45,0.55]) --
to measure how classifier accuracy degrades as detector box quality drops
below the perfectly-centered, un-jittered GT boxes every number in
docs/probe-results-2.md was measured on.

Foreground rows jitter the GT BOX (translate + scale), not the square:
perturb -> compute IoU(simulated, GT) -> build the crop square around the
SIMULATED box via src/crops.py at context_scale 1.15. Scale is drawn
log-uniformly over [0.4, 2.0] (not linear-uniform) so the accepted set at
each band isn't skewed toward shrink (object cut off) over expand (extra
background context) -- expand is specifically the failure mode the
mean-pool-vs-attention-pool hypothesis is about, so the sampling itself
must not bias that split.

Background rows have no GT box, so they get the SAME per-band translate/
scale draws foreground actually used (pooled from the accepted foreground
draws for that band, applied to the background's own square) rather than an
independent target -- but because a perturbed background square can drift
onto a real object, every perturbed background square is re-checked against
IoA<0.15 AND IoS<0.15 (the same acceptance rule background crops were
originally built under, scripts/build_crop_manifest.py) and redrawn on
failure, up to a fixed attempt cap; a row that exhausts the cap is emitted
anyway with contaminated=True rather than silently dropped, so the band
keeps full coverage and downstream evaluation can report background metrics
with and without contaminated rows.

Read-only against data/raw/, configs/crop_manifest.parquet,
configs/split_assignment.csv. Writes only configs/val_jitter_manifest.parquet
and docs/val-jitter-manifest-methodology.md.

Usage:
  /opt/miniforge3/envs/cv/bin/python scripts/build_val_jitter_manifest.py
"""
import json
import math
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.crops import CONTEXT_SCALE, bbox_to_square, square_pad_geometry  # noqa: E402
from scripts.build_crop_manifest import (  # noqa: E402
    build_anns_by_image, max_iou_ioa_ios, square_gt_overlap,
)

TRAIN_DIR = os.path.join(ROOT, "data", "raw", "train_dataset", "train_dataset")
LABEL_PATH = os.path.join(TRAIN_DIR, "train_label.json")
CONFIGS_DIR = os.path.join(ROOT, "configs")
DOCS_DIR = os.path.join(ROOT, "docs")
CROP_MANIFEST_PATH = os.path.join(CONFIGS_DIR, "crop_manifest.parquet")
OUT_PARQUET = os.path.join(CONFIGS_DIR, "val_jitter_manifest.parquet")
OUT_DOC = os.path.join(DOCS_DIR, "val-jitter-manifest-methodology.md")

SEED = 20260827

BANDS = [  # (band_idx, lo, hi)
    (1, 0.95, 1.00),
    (2, 0.85, 0.95),
    (3, 0.75, 0.85),
    (4, 0.65, 0.75),
    (5, 0.55, 0.65),
    (6, 0.45, 0.55),
]
K_TOTAL = 1 + len(BANDS)

FG_TRANSLATE_BOUND = 0.6     # dx,dy ~ U(-bound,bound) * box w,h
FG_SCALE_LO, FG_SCALE_HI = 0.4, 2.0   # log-uniform
# Rejection sampling against a fixed, band-independent proposal (as specified) makes
# band 1 ([0.95,1.00]) rare: an attempt-by-attempt loop needs ~14.6k draws on average
# and >20k for some boxes (measured directly on this dataset's GT boxes before settling
# on this design). The fix is NOT a narrower/per-band proposal range -- that would
# change what's being sampled. It's vectorizing the draw: FG_BATCH candidate
# perturbations are drawn and scored at once with numpy, so even a 14.6k-draw
# acceptance rate costs one cheap batched IoU computation, not 14.6k Python-loop
# iterations. FG_MAX_TOTAL_ATTEMPTS (20 batches = 4M draws) is >20x the worst observed
# requirement for band 1 on this dataset.
FG_BATCH = 200_000
FG_MAX_TOTAL_ATTEMPTS = 4_000_000

BG_IOA_THRESHOLD = 0.15
BG_IOS_THRESHOLD = 0.15
BG_CONTAM_MAX_ATTEMPTS = 50   # matches build_crop_manifest.py's BG_MAX_ATTEMPTS_PER_IMAGE


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def percentiles(values, ps=(0, 25, 50, 75, 100)):
    if not values:
        return {f"p{p}": None for p in ps}
    arr = np.asarray(values, dtype=np.float64)
    out = {}
    for p in ps:
        key = {0: "min", 100: "max", 50: "median"}.get(p, f"p{p}")
        out[key] = float(np.percentile(arr, p))
    return out


def perturb_box(gt_box, dx_frac, dy_frac, scale):
    """Pure, scalar. Reference implementation of the box perturbation --
    sample_band_for_box below implements the identical math vectorized over
    a batch of candidate draws; kept here for band-0 clarity and as the
    documented definition of the transform."""
    x, y, w, h = gt_box
    cx, cy = x + w / 2.0, y + h / 2.0
    new_cx = cx + dx_frac * w
    new_cy = cy + dy_frac * h
    new_w, new_h = w * scale, h * scale
    return (new_cx - new_w / 2.0, new_cy - new_h / 2.0, new_w, new_h)


def sample_band_for_box(gt_box, lo, hi, rng, batch=FG_BATCH, max_total=FG_MAX_TOTAL_ATTEMPTS):
    """Rejection-samples (dx_frac, dy_frac, scale) ~ (U(-0.6,0.6), U(-0.6,0.6),
    logU(0.4,2.0)) against gt_box, vectorized in batches, until
    IoU(perturb_box(gt_box, ...), gt_box) falls in [lo, hi]. Returns
    ((achieved_iou, dx_frac, dy_frac, scale, sim_box), total_attempts, accepted).
    On exhaustion (accepted=False), returns the closest-to-band-center draw
    seen across all batches as a best-effort fallback."""
    x, y, w, h = gt_box
    cx, cy = x + w / 2.0, y + h / 2.0
    al, at, ar, ab = x, y, x + w, y + h
    band_center = (lo + hi) / 2.0

    best = None
    total = 0
    while total < max_total:
        n = batch
        dxf = rng.uniform(-FG_TRANSLATE_BOUND, FG_TRANSLATE_BOUND, size=n)
        dyf = rng.uniform(-FG_TRANSLATE_BOUND, FG_TRANSLATE_BOUND, size=n)
        log_scale = rng.uniform(math.log(FG_SCALE_LO), math.log(FG_SCALE_HI), size=n)
        scale = np.exp(log_scale)
        ncx, ncy = cx + dxf * w, cy + dyf * h
        nw, nh = w * scale, h * scale
        bl, bt, br, bb = ncx - nw / 2.0, ncy - nh / 2.0, ncx + nw / 2.0, ncy + nh / 2.0
        ix = np.maximum(0.0, np.minimum(ar, br) - np.maximum(al, bl))
        iy = np.maximum(0.0, np.minimum(ab, bb) - np.maximum(at, bt))
        inter = ix * iy
        union = w * h + nw * nh - inter
        iou = np.where(union > 0, inter / union, 0.0)
        total += n

        mask = (iou >= lo) & (iou <= hi)
        if mask.any():
            i = int(np.argmax(mask))
            sim_box = (float(bl[i]), float(bt[i]), float(nw[i]), float(nh[i]))
            return (float(iou[i]), float(dxf[i]), float(dyf[i]), float(scale[i]), sim_box), total, True

        j = int(np.argmin(np.abs(iou - band_center)))
        cand_diff = abs(float(iou[j]) - band_center)
        if best is None or cand_diff < abs(best[0] - band_center):
            sim_box = (float(bl[j]), float(bt[j]), float(nw[j]), float(nh[j]))
            best = (float(iou[j]), float(dxf[j]), float(dyf[j]), float(scale[j]), sim_box)

    return best, total, False


# ---------------------------------------------------------------------------
# Stage 1: load val rows + GT bboxes
# ---------------------------------------------------------------------------

def load_val_rows():
    df = pd.read_parquet(CROP_MANIFEST_PATH)
    val = df[df["split"] == "val"].copy()
    fg = val[val["kind"] == "foreground"].sort_values("annotation_id").reset_index(drop=True)
    bg = val[val["kind"] == "background"].reset_index(drop=True)  # existing manifest order
    return fg, bg


def load_gt_bbox_by_annotation_id():
    with open(LABEL_PATH) as f:
        data = json.load(f)
    bbox_by_ann = {a["id"]: tuple(a["bbox"]) for a in data["annotations"]}
    anns_by_image = build_anns_by_image(data)
    return bbox_by_ann, anns_by_image


# ---------------------------------------------------------------------------
# Stage 2: foreground band generation
# ---------------------------------------------------------------------------

def generate_foreground_views(fg_df, bbox_by_ann, rng):
    rows = []
    band_pools = defaultdict(list)   # band_idx -> [(dx_frac, dy_frac, scale), ...]
    band_achieved_iou = defaultdict(list)
    band_attempts = defaultdict(list)
    n_widened = 0

    for r in fg_df.itertuples(index=False):
        ann_id = int(r.annotation_id)
        gt_box = bbox_by_ann[ann_id]
        gt_x, gt_y, gt_w, gt_h = gt_box

        # view 0: identity -- simulated box == GT box exactly
        cx0, cy0, side0 = bbox_to_square(gt_box, CONTEXT_SCALE)
        assert abs(cx0 - r.base_square_cx) < 1e-2 and abs(cy0 - r.base_square_cy) < 1e-2 \
            and abs(side0 - r.base_square_side) < 1e-2, (
            f"view0 square mismatch for {r.crop_id}: recomputed ({cx0},{cy0},{side0}) "
            f"vs manifest ({r.base_square_cx},{r.base_square_cy},{r.base_square_side})"
        )
        rows.append(_make_row(r, band_idx=0, lo=None, hi=None, achieved_iou=1.0,
                               cx=cx0, cy=cy0, side=side0,
                               gt_box=gt_box, sim_box=gt_box,
                               dx_frac=0.0, dy_frac=0.0, scale=1.0, n_attempts=0))

        for band_idx, lo, hi in BANDS:
            used, attempts, accepted = sample_band_for_box(gt_box, lo, hi, rng)
            if not accepted:
                n_widened += 1
                log(f"  WARNING: {r.crop_id} band {band_idx} never hit [{lo},{hi}] "
                    f"in {attempts} attempts; using closest achieved iou={used[0]:.4f}")

            iou, dxf, dyf, scale, sim_box = used
            cx, cy, side = bbox_to_square(sim_box, CONTEXT_SCALE)
            band_pools[band_idx].append((dxf, dyf, scale))
            band_achieved_iou[band_idx].append(iou)
            band_attempts[band_idx].append(attempts)
            rows.append(_make_row(r, band_idx=band_idx, lo=lo, hi=hi, achieved_iou=iou,
                                   cx=cx, cy=cy, side=side,
                                   gt_box=gt_box, sim_box=sim_box,
                                   dx_frac=dxf, dy_frac=dyf, scale=scale, n_attempts=attempts))

    return rows, band_pools, band_achieved_iou, band_attempts, n_widened


def _make_row(r, band_idx, lo, hi, achieved_iou, cx, cy, side, gt_box, sim_box,
              dx_frac, dy_frac, scale, n_attempts):
    geom = square_pad_geometry(cx, cy, side, r.image_width, r.image_height)
    gx, gy, gw, gh = gt_box
    sx, sy, sw, sh = sim_box
    return {
        "view_id": f"{r.crop_id}__b{band_idx}",
        "crop_id": r.crop_id,
        "orig_view_id": r.view_id,
        "kind": r.kind,
        "split": "val",
        "band_idx": band_idx,
        "k_total": K_TOTAL,
        "is_center_view": band_idx == 0,
        "image_id": r.image_id,
        "source_filename": r.source_filename,
        "image_width": r.image_width,
        "image_height": r.image_height,
        "resolution_bucket": r.resolution_bucket,
        "annotation_id": r.annotation_id,
        "category_id": r.category_id,
        "category_name": r.category_name,
        "context_scale": CONTEXT_SCALE,
        "target_iou_lo": lo,
        "target_iou_hi": hi,
        "achieved_iou": achieved_iou,
        "gt_bbox_x": gx, "gt_bbox_y": gy, "gt_bbox_w": gw, "gt_bbox_h": gh,
        "sim_bbox_x": sx, "sim_bbox_y": sy, "sim_bbox_w": sw, "sim_bbox_h": sh,
        "draw_dx_frac": dx_frac, "draw_dy_frac": dy_frac, "draw_scale": scale,
        "n_attempts": n_attempts,
        "square_cx": cx, "square_cy": cy, "square_side": side,
        "pad_left": geom["pad_left"], "pad_top": geom["pad_top"],
        "pad_right": geom["pad_right"], "pad_bottom": geom["pad_bottom"],
        "bg_ioa_max": None, "bg_ios_max": None, "contaminated": False,
        "jitter_flip": False, "jitter_brightness": 1.0,
        "jitter_contrast": 1.0, "jitter_saturation": 1.0,
        "crop_size_px": 448,  # informational; extraction renders at each backbone's own native res
    }


# ---------------------------------------------------------------------------
# Stage 3: background band generation (matched perturbation + contamination guard)
# ---------------------------------------------------------------------------

def generate_background_views(bg_df, anns_by_image, band_pools, rng):
    rows = []
    band_rejected = defaultdict(int)     # contamination-rejected draws, per band
    band_flagged = defaultdict(int)      # rows that exhausted attempts (contaminated=True)
    band_attempts = defaultdict(list)

    for r in bg_df.itertuples(index=False):
        base_cx, base_cy, base_side = r.base_square_cx, r.base_square_cy, r.base_square_side
        implied_box_dim = base_side / CONTEXT_SCALE
        gt_boxes = [a["bbox"] for a in anns_by_image.get(r.image_id, [])]

        # view 0: identity -- existing background square, unchanged
        geom0 = square_pad_geometry(base_cx, base_cy, base_side, r.image_width, r.image_height)
        rows.append(_make_bg_row(r, band_idx=0, cx=base_cx, cy=base_cy, side=base_side,
                                  geom=geom0, dx_frac=0.0, dy_frac=0.0, scale=1.0,
                                  ioa_max=r.bg_max_ioa, ios_max=r.bg_max_ios,
                                  contaminated=False, n_attempts=0))

        for band_idx, _lo, _hi in BANDS:
            pool = band_pools[band_idx]
            accepted = None
            attempts = 0
            last = None
            while attempts < BG_CONTAM_MAX_ATTEMPTS:
                attempts += 1
                dxf, dyf, scale = pool[int(rng.integers(0, len(pool)))]
                new_cx = base_cx + dxf * implied_box_dim
                new_cy = base_cy + dyf * implied_box_dim
                new_side = base_side * scale
                max_iou, max_ioa, max_ios = max_iou_ioa_ios((new_cx, new_cy, new_side), gt_boxes)
                last = (new_cx, new_cy, new_side, max_ioa, max_ios, dxf, dyf, scale)
                if max_ioa < BG_IOA_THRESHOLD and max_ios < BG_IOS_THRESHOLD:
                    accepted = last
                    break
                band_rejected[band_idx] += 1

            contaminated = accepted is None
            if contaminated:
                band_flagged[band_idx] += 1
            used = accepted if accepted is not None else last
            new_cx, new_cy, new_side, max_ioa, max_ios, dxf, dyf, scale = used
            band_attempts[band_idx].append(attempts)

            geom = square_pad_geometry(new_cx, new_cy, new_side, r.image_width, r.image_height)
            rows.append(_make_bg_row(r, band_idx=band_idx, cx=new_cx, cy=new_cy, side=new_side,
                                      geom=geom, dx_frac=dxf, dy_frac=dyf, scale=scale,
                                      ioa_max=max_ioa, ios_max=max_ios,
                                      contaminated=contaminated, n_attempts=attempts))

    return rows, band_rejected, band_flagged, band_attempts


def _make_bg_row(r, band_idx, cx, cy, side, geom, dx_frac, dy_frac, scale,
                  ioa_max, ios_max, contaminated, n_attempts):
    return {
        "view_id": f"{r.crop_id}__b{band_idx}",
        "crop_id": r.crop_id,
        "orig_view_id": r.view_id,
        "kind": r.kind,
        "split": "val",
        "band_idx": band_idx,
        "k_total": K_TOTAL,
        "is_center_view": band_idx == 0,
        "image_id": r.image_id,
        "source_filename": r.source_filename,
        "image_width": r.image_width,
        "image_height": r.image_height,
        "resolution_bucket": r.resolution_bucket,
        "annotation_id": None,
        "category_id": None,
        "category_name": None,
        "context_scale": None,
        "target_iou_lo": None, "target_iou_hi": None, "achieved_iou": None,
        "gt_bbox_x": None, "gt_bbox_y": None, "gt_bbox_w": None, "gt_bbox_h": None,
        "sim_bbox_x": None, "sim_bbox_y": None, "sim_bbox_w": None, "sim_bbox_h": None,
        "draw_dx_frac": dx_frac, "draw_dy_frac": dy_frac, "draw_scale": scale,
        "n_attempts": n_attempts,
        "square_cx": cx, "square_cy": cy, "square_side": side,
        "pad_left": geom["pad_left"], "pad_top": geom["pad_top"],
        "pad_right": geom["pad_right"], "pad_bottom": geom["pad_bottom"],
        "bg_ioa_max": float(ioa_max), "bg_ios_max": float(ios_max), "contaminated": bool(contaminated),
        "jitter_flip": False, "jitter_brightness": 1.0,
        "jitter_contrast": 1.0, "jitter_saturation": 1.0,
        "crop_size_px": 448,
    }


# ---------------------------------------------------------------------------
# Stage 4: assemble + write
# ---------------------------------------------------------------------------

COLUMN_ORDER = [
    "view_id", "crop_id", "orig_view_id", "kind", "split", "band_idx", "k_total",
    "is_center_view", "image_id", "source_filename", "image_width", "image_height",
    "resolution_bucket", "annotation_id", "category_id", "category_name", "context_scale",
    "target_iou_lo", "target_iou_hi", "achieved_iou",
    "gt_bbox_x", "gt_bbox_y", "gt_bbox_w", "gt_bbox_h",
    "sim_bbox_x", "sim_bbox_y", "sim_bbox_w", "sim_bbox_h",
    "draw_dx_frac", "draw_dy_frac", "draw_scale", "n_attempts",
    "square_cx", "square_cy", "square_side",
    "pad_left", "pad_top", "pad_right", "pad_bottom",
    "bg_ioa_max", "bg_ios_max", "contaminated",
    "jitter_flip", "jitter_brightness", "jitter_contrast", "jitter_saturation", "crop_size_px",
]


def assemble_dataframe(fg_rows, bg_rows):
    df = pd.DataFrame(fg_rows + bg_rows)
    df["annotation_id"] = df["annotation_id"].astype("Int64")
    df["category_id"] = df["category_id"].astype("Int64")
    df["category_name"] = df["category_name"].astype("string")
    df["kind"] = df["kind"].astype("category")
    df["split"] = df["split"].astype("category")
    df["image_id"] = df["image_id"].astype("string")
    df["source_filename"] = df["source_filename"].astype("string")
    df["crop_id"] = df["crop_id"].astype("string")
    df["view_id"] = df["view_id"].astype("string")
    df["orig_view_id"] = df["orig_view_id"].astype("string")

    df["image_width"] = df["image_width"].astype("int32")
    df["image_height"] = df["image_height"].astype("int32")
    df["resolution_bucket"] = df["resolution_bucket"].astype("int32")
    df["band_idx"] = df["band_idx"].astype("int16")
    df["k_total"] = df["k_total"].astype("int16")
    df["crop_size_px"] = df["crop_size_px"].astype("int16")
    df["n_attempts"] = df["n_attempts"].astype("int32")

    float_cols = [
        "context_scale", "target_iou_lo", "target_iou_hi", "achieved_iou",
        "gt_bbox_x", "gt_bbox_y", "gt_bbox_w", "gt_bbox_h",
        "sim_bbox_x", "sim_bbox_y", "sim_bbox_w", "sim_bbox_h",
        "draw_dx_frac", "draw_dy_frac", "draw_scale",
        "square_cx", "square_cy", "square_side",
        "pad_left", "pad_top", "pad_right", "pad_bottom",
        "bg_ioa_max", "bg_ios_max",
        "jitter_brightness", "jitter_contrast", "jitter_saturation",
    ]
    for c in float_cols:
        df[c] = df[c].astype("float32")

    df["jitter_flip"] = df["jitter_flip"].astype(bool)
    df["is_center_view"] = df["is_center_view"].astype(bool)
    df["contaminated"] = df["contaminated"].astype(bool)

    df = df[COLUMN_ORDER]
    df = df.sort_values(["kind", "crop_id", "band_idx"]).reset_index(drop=True)
    assert df["view_id"].is_unique
    return df


# ---------------------------------------------------------------------------
# Stage 5: report + methodology doc
# ---------------------------------------------------------------------------

def fmt_pctl(p):
    if not p or p.get("median") is None:
        return "n/a"
    return f"min={p['min']:.4f} p25={p['p25']:.4f} median={p['median']:.4f} p75={p['p75']:.4f} max={p['max']:.4f}"


def build_report(fg_band_iou, fg_band_scale_pools, fg_band_attempts,
                  bg_band_rejected, bg_band_flagged, bg_band_attempts, n_widened, n_fg, n_bg):
    report = {"n_fg": n_fg, "n_bg": n_bg, "n_widened_fg": n_widened, "bands": {}}
    for band_idx, lo, hi in BANDS:
        ious = fg_band_iou[band_idx]
        scales = [s for _, _, s in fg_band_scale_pools[band_idx]]
        n_shrink = sum(1 for s in scales if s < 1.0)
        n_expand = sum(1 for s in scales if s > 1.0)
        report["bands"][band_idx] = {
            "target": [lo, hi],
            "fg_achieved_iou_pctl": percentiles(ious),
            "fg_scale_pctl": percentiles(scales),
            "fg_n_shrink_scale_lt_1": n_shrink,
            "fg_n_expand_scale_gt_1": n_expand,
            "fg_attempts_pctl": percentiles(fg_band_attempts[band_idx]),
            "bg_contam_rejected_draws": bg_band_rejected[band_idx],
            "bg_contaminated_rows_flagged": bg_band_flagged[band_idx],
            "bg_attempts_pctl": percentiles(bg_band_attempts[band_idx]),
        }
    return report


def write_methodology_doc(report, n_total_rows):
    lines = []
    lines.append("# Val-jitter manifest methodology\n")
    lines.append("Generated by `scripts/build_val_jitter_manifest.py`. For every val row in "
                  "`configs/crop_manifest.parquet` (4,831 foreground + 1,014 background), emits "
                  f"K={K_TOTAL} views: view 0 (identity/control) plus one view per target IoU band. "
                  "Built to measure how classifier accuracy degrades as detector box quality drops "
                  "below the perfectly-centered, un-jittered GT boxes every number in "
                  "`docs/probe-results-2.md` was measured on. Manifest-only (no pixels written); "
                  f"extraction reuses `scripts/extract_features.py` unchanged via `--manifest`.\n")

    lines.append("## Foreground: jitters the box, not the square\n")
    lines.append(f"GT bbox comes from `data/raw/train_dataset/train_dataset/train_label.json`, "
                  "joined via `annotation_id`. View 0 = identity (simulated box == GT box, "
                  "`achieved_iou=1.0`); its square is asserted equal to the existing "
                  "`base_square_cx/cy/side` in `crop_manifest.parquet`. For bands 1-6, rejection-sample "
                  f"`dx ~ U(-{FG_TRANSLATE_BOUND},{FG_TRANSLATE_BOUND})*w`, "
                  f"`dy ~ U(-{FG_TRANSLATE_BOUND},{FG_TRANSLATE_BOUND})*h`, "
                  f"`scale` log-uniform over `[{FG_SCALE_LO},{FG_SCALE_HI}]` "
                  "(not linear-uniform -- linear-uniform is asymmetric in log space and would skew "
                  "the accepted set toward shrink or expand rather than sampling both perturbation "
                  "directions evenhandedly), applied to the GT box directly; accept when "
                  "IoU(simulated, GT) falls in the target band, else redraw. Draws are batched "
                  f"({FG_BATCH:,} candidates scored per numpy call, up to {FG_MAX_TOTAL_ATTEMPTS:,} "
                  "total) rather than drawn one at a time -- band 1 ([0.95,1.00]) needs ~14.6k draws "
                  "on average against this fixed proposal (measured directly on this dataset before "
                  "settling on this design), which is cheap as one batched IoU computation but "
                  "impractically slow as a Python-loop rejection sampler. "
                  "The crop square is then built from the simulated box the same way as view 0, via "
                  f"`src/crops.py::bbox_to_square` at context_scale {CONTEXT_SCALE}. Photometric "
                  "params (flip/brightness/contrast/saturation) stay at identity for every band -- "
                  "this run isolates box-quality degradation, not photometric robustness.\n")
    lines.append(f"Rows that never hit their band within {FG_MAX_TOTAL_ATTEMPTS:,} attempts "
                  f"(fell back to the closest-achieved draw): {report['n_widened_fg']} / "
                  f"{report['n_fg'] * len(BANDS)} (foreground rows x bands).\n")

    lines.append("## Background: matched perturbation + contamination guard\n")
    lines.append("Background rows have no GT box, so bands 1-6 reuse the accepted "
                  "`(dx/w, dy/h, scale)` triples foreground actually drew for that band (pooled, "
                  "drawn with replacement) -- same perturbation magnitudes real boxes in that band "
                  "received, applied to the background's own square. The translation fraction is "
                  "applied to the background's *implied box dimension* (`square_side / "
                  f"{CONTEXT_SCALE}`), not the square side itself, since `square_side = max(w,h) * "
                  f"{CONTEXT_SCALE}` already includes the context-scale expansion and applying a "
                  "box-relative fraction directly to the square would over-translate.\n")
    lines.append(f"Because this can move or grow a background square onto a real object, every "
                  f"perturbed background square is re-checked against IoA < {BG_IOA_THRESHOLD} AND "
                  f"IoS < {BG_IOS_THRESHOLD} (the same rule `build_crop_manifest.py` used to accept "
                  f"background crops originally, via its `max_iou_ioa_ios` helper) and redrawn from "
                  f"the pool on failure, up to {BG_CONTAM_MAX_ATTEMPTS} attempts. A row that exhausts "
                  "the cap is emitted anyway with `contaminated=True` (using its last attempted draw) "
                  "rather than dropped, so every band keeps full 1,014-row background coverage and "
                  "downstream evaluation can report background metrics with and without flagged "
                  "rows.\n")

    lines.append("## Per-band results\n")
    lines.append("| band | target IoU | fg achieved IoU | fg scale (shrink / expand) | "
                  "bg contam-rejected draws | bg rows flagged contaminated |")
    lines.append("|---|---|---|---|---:|---:|")
    for band_idx, lo, hi in BANDS:
        b = report["bands"][band_idx]
        lines.append(
            f"| {band_idx} | [{lo},{hi}] | {fmt_pctl(b['fg_achieved_iou_pctl'])} | "
            f"{fmt_pctl(b['fg_scale_pctl'])} ({b['fg_n_shrink_scale_lt_1']} / "
            f"{b['fg_n_expand_scale_gt_1']}) | {b['bg_contam_rejected_draws']} | "
            f"{b['bg_contaminated_rows_flagged']} / {report['n_bg']} |"
        )
    lines.append("")

    band_indices = sorted(report["bands"])
    rejected_series = [report["bands"][b]["bg_contam_rejected_draws"] for b in band_indices]
    flagged_series = [report["bands"][b]["bg_contaminated_rows_flagged"] for b in band_indices]
    total_flagged = sum(flagged_series)
    is_monotonic_nondecreasing = all(
        rejected_series[i] <= rejected_series[i + 1] for i in range(len(rejected_series) - 1)
    )
    if rejected_series[-1] > rejected_series[0] and is_monotonic_nondecreasing:
        trend = ("**Contamination-rejected draws climb steadily toward low-IoU bands** "
                  f"(band {band_indices[0]}: {rejected_series[0]} rejected draws -> band "
                  f"{band_indices[-1]}: {rejected_series[-1]}, monotonically non-decreasing "
                  "across every band in between) -- larger perturbations are more likely to drift a "
                  "background square onto a real object, which is itself a finding about how much "
                  "perturbation background can absorb before it stops being background.")
    elif rejected_series[-1] > rejected_series[0]:
        trend = ("**Contamination-rejected draws are higher at low-IoU bands overall** "
                  f"(band {band_indices[0]}: {rejected_series[0]} -> band {band_indices[-1]}: "
                  f"{rejected_series[-1]}), though not strictly monotonic band-to-band: "
                  f"{rejected_series}.")
    else:
        trend = f"No climb in contamination-rejected draws toward low-IoU bands: {rejected_series}."
    lines.append(f"{trend}")
    lines.append(f"Rows that exhausted the {BG_CONTAM_MAX_ATTEMPTS}-attempt cap and were emitted "
                 f"with `contaminated=True`: {total_flagged} total across all bands "
                 f"(per band: {dict(zip(band_indices, flagged_series))}).\n")

    lines.append("## Determinism\n")
    lines.append(f"- seed: {SEED} (`numpy.random.default_rng`, one instance, one continuous pass: "
                  "all foreground val rows ascending by `annotation_id`, bands 1-6 in order per row "
                  "-- identity band 0 draws nothing, and each band's rejection sampling draws a "
                  "variable number of batches -- then all background val rows in `crop_manifest`'s "
                  "existing order, bands 1-6 per row)")
    lines.append("- foreground bands are generated in full before any background row is processed, "
                  "since background band sampling depends on the completed foreground per-band pools\n")

    lines.append(f"## Row counts\n")
    lines.append(f"- foreground crops: {report['n_fg']} x {K_TOTAL} views")
    lines.append(f"- background crops: {report['n_bg']} x {K_TOTAL} views")
    lines.append(f"- total rows: {n_total_rows}\n")

    with open(OUT_DOC, "w") as f:
        f.write("\n".join(lines))
    log(f"Wrote {OUT_DOC}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    os.makedirs(CONFIGS_DIR, exist_ok=True)

    log("Loading val rows from crop_manifest.parquet...")
    fg_df, bg_df = load_val_rows()
    log(f"val foreground crops: {len(fg_df)}, val background crops: {len(bg_df)}")
    assert len(fg_df) == 4831 and len(bg_df) == 1014

    log("Loading GT bboxes from train_label.json...")
    bbox_by_ann, anns_by_image = load_gt_bbox_by_annotation_id()

    rng = np.random.default_rng(SEED)

    log("Generating foreground band views (jitters the box)...")
    t0 = time.time()
    fg_rows, band_pools, fg_band_iou, fg_band_attempts, n_widened = generate_foreground_views(
        fg_df, bbox_by_ann, rng)
    log(f"  {len(fg_rows)} foreground rows generated in {time.time()-t0:.1f}s")
    for band_idx, lo, hi in BANDS:
        log(f"  band {band_idx} [{lo},{hi}]: pool size {len(band_pools[band_idx])}, "
            f"achieved IoU {fmt_pctl(percentiles(fg_band_iou[band_idx]))}")

    log("Generating background band views (matched perturbation + contamination guard)...")
    t0 = time.time()
    bg_rows, bg_band_rejected, bg_band_flagged, bg_band_attempts = generate_background_views(
        bg_df, anns_by_image, band_pools, rng)
    log(f"  {len(bg_rows)} background rows generated in {time.time()-t0:.1f}s")
    for band_idx, lo, hi in BANDS:
        log(f"  band {band_idx}: contam-rejected draws={bg_band_rejected[band_idx]}, "
            f"rows flagged contaminated={bg_band_flagged[band_idx]}/{len(bg_df)}")

    log("Assembling dataframe...")
    df = assemble_dataframe(fg_rows, bg_rows)
    assert len(df) == (len(fg_df) + len(bg_df)) * K_TOTAL, f"unexpected row count {len(df)}"
    log(f"Total rows: {len(df)}")

    df.to_parquet(OUT_PARQUET, engine="pyarrow", index=False)
    log(f"Wrote {OUT_PARQUET} ({len(df)} rows)")

    report = build_report(fg_band_iou, band_pools, fg_band_attempts,
                           bg_band_rejected, bg_band_flagged, bg_band_attempts,
                           n_widened, len(fg_df), len(bg_df))
    write_methodology_doc(report, len(df))

    print("\n=== Summary ===")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
