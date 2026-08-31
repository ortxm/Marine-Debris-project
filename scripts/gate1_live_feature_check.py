"""
GATE 1 -- feature level. Live-extract siglip2_pooled features for 500 val
foreground crops (view_idx==0, identity jitter) via src/inference.py, join
to the cached rows of data/processed/features/ on view_id (via
src.emit.join_features_by_view_id -- NEVER positional), report cosine
similarity (median, min, count below 0.999).

Pass criterion: median >= 0.9999 and min >= 0.999 (session-3 Gate B
tolerances). Bit-identity is NOT expected or required.

Batch size is 32 (A8) -- the real inference operating condition, not the
296 features_valjitter/ was extracted at. A ~0.1% batch-composition drift
is expected and is inside tolerance; this gate does not chase bit-identity.

Boxes fed to src/inference.py are each crop's own GT bbox from
train_label.json (looked up by annotation_id), NOT the manifest's stored
square_cx/cy/side -- this exercises inference.py's real, arbitrary-box
entry point exactly as a detector would use it, not a manifest shortcut.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import run_inference_many, load_probe_checkpoint  # noqa: E402
from src.emit import join_features_by_view_id  # noqa: E402

CROP_MANIFEST = ROOT / "configs/crop_manifest.parquet"
FEATURES_DIR = ROOT / "data/processed/features"
IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"
TRAIN_LABEL_JSON = ROOT / "data/raw/train_dataset/train_dataset/train_label.json"
PROBE_CKPT = ROOT / "data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003.pt"

N_SAMPLE = 500
BATCH_SIZE = 32  # A8: the real inference operating condition
SEED = 20260827
MEDIAN_BAR = 0.9999
MIN_BAR = 0.999


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    log("loading crop manifest + train_label.json")
    cm = pd.read_parquet(
        CROP_MANIFEST,
        columns=["view_id", "kind", "split", "view_idx", "source_filename", "annotation_id"],
    )
    mask = (cm["split"] == "val") & (cm["kind"] == "foreground") & (cm["view_idx"] == 0)
    rows = cm[mask].reset_index(drop=True)
    log(f"val foreground view-0 rows available: {len(rows)}")

    sample = rows.sample(n=N_SAMPLE, random_state=SEED).reset_index(drop=True)

    with open(TRAIN_LABEL_JSON) as f:
        td = json.load(f)
    ann_bbox = {a["id"]: a["bbox"] for a in td["annotations"]}

    image_and_boxes = []
    for r in sample.itertuples(index=False):
        x, y, w, h = ann_bbox[int(r.annotation_id)]
        image_and_boxes.append((str(IMAGES_DIR / r.source_filename), x, y, w, h))

    probe = load_probe_checkpoint(PROBE_CKPT)
    log(f"probe loaded: rep={probe['rep']} preproc={probe['preproc']} cfg={probe['cfg_name']}")

    log(f"running live inference: {N_SAMPLE} boxes, batch_size={BATCH_SIZE}")
    t0 = time.time()
    logits, flags, timing = run_inference_many(image_and_boxes, probe, batch_size=BATCH_SIZE)
    log(f"done in {time.time()-t0:.1f}s -- {timing}")

    n_deg = sum(f["degenerate"] for f in flags)
    n_tiny = sum(f["tiny"] for f in flags)
    n_out = sum(f["fully_outside"] for f in flags)
    log(f"box-quality flags on this GT sample: degenerate={n_deg} tiny={n_tiny} fully_outside={n_out}")

    # ------------------------------------------------------------------
    # recover the RAW (pre-P2) live features for the cosine check -- Gate
    # 1 is a feature-level check, not a logit-level check, so we need the
    # fp16-cast pooled vector, not the probe's logits. Re-run the
    # extraction path's first two stages directly rather than duplicating
    # them; logits_from_raw_fp16 is skipped here on purpose.
    # ------------------------------------------------------------------
    from src.inference import crop_many, extract_siglip_pooled_fp16, SIGLIP_RES
    crops, _, _ = crop_many(image_and_boxes, output_size=SIGLIP_RES)
    live_raw = extract_siglip_pooled_fp16(crops, batch_size=BATCH_SIZE).astype(np.float32)

    log("joining cached features via features_index.parquet on view_id (never positional)")
    feat_idx = pd.read_parquet(FEATURES_DIR / "features_index.parquet")
    cached_arr = np.load(FEATURES_DIR / "features_siglip2_pooled.npy", mmap_mode="r")
    cached = join_features_by_view_id(sample[["view_id"]], feat_idx, cached_arr)

    a = live_raw / np.linalg.norm(live_raw, axis=1, keepdims=True)
    b = cached / np.linalg.norm(cached, axis=1, keepdims=True)
    cos = (a * b).sum(axis=1)

    median_cos = float(np.median(cos))
    min_cos = float(np.min(cos))
    below_999 = int((cos < 0.999).sum())

    print("\n=== GATE 1: feature-level cosine similarity (live vs cached) ===")
    print(f"n = {len(cos)}, batch_size = {BATCH_SIZE}")
    print(f"median = {median_cos:.10f}")
    print(f"min    = {min_cos:.10f}")
    print(f"count below 0.999 = {below_999}/{len(cos)}")

    passed = (median_cos >= MEDIAN_BAR) and (min_cos >= MIN_BAR)
    print(f"\nGATE 1: {'PASS' if passed else 'FAIL'}  "
          f"(bar: median>={MEDIAN_BAR}, min>={MIN_BAR})")

    if not passed:
        print("\nSTOP: Gate 1 FAILED -- do not proceed to Gate 2. Fault is in cropping, "
              "transform, or pooling.")
        sys.exit(1)

    return dict(median=median_cos, min=min_cos, below_999=below_999, n=len(cos),
                timing=timing, n_degenerate=n_deg, n_tiny=n_tiny, n_fully_outside=n_out)


if __name__ == "__main__":
    main()
