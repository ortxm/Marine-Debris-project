"""
cv env, GPU (small: 500 boxes). Verifies src/inference.py's streaming
run_inference_many refactor against the still-present, UNCHANGED
crop_many + extract_siglip_pooled_fp16 full-materialization path (the
"old path"), on the same 500 val boxes gate1_live_feature_check.py uses.
Confirms the memory-layout-only fix (streaming crop batches instead of
one upfront (N,512,512,3) allocation) didn't change results beyond
ordinary bf16-autocast batch-composition floating-point noise -- crop
geometry itself was already verified byte-identical CPU-side (real
images, shuffled input, forced small batch boundaries) before this
script was written; this checks the GPU forward-pass math too.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    run_inference_many, load_probe_checkpoint, crop_many,
    extract_siglip_pooled_fp16, logits_from_raw_fp16,
)

CROP_MANIFEST = ROOT / "configs/crop_manifest.parquet"
IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"
TRAIN_LABEL_JSON = ROOT / "data/raw/train_dataset/train_dataset/train_label.json"
PROBE_CKPT = ROOT / "data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003.pt"
OUT_LOG = ROOT / "docs/streaming-inference-verify.md"

N_SAMPLE = 500
BATCH_SIZE = 32
SEED = 20260827
TOLERANCE = 0.01  # bf16-autocast batch-composition noise budget on raw logit scale


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    log("loading crop manifest + train_label.json, sampling 500 val foreground view-0 boxes")
    cm = pd.read_parquet(
        CROP_MANIFEST, columns=["view_id", "kind", "split", "view_idx", "source_filename", "annotation_id"]
    )
    mask = (cm["split"] == "val") & (cm["kind"] == "foreground") & (cm["view_idx"] == 0)
    rows = cm[mask].reset_index(drop=True)
    sample = rows.sample(n=N_SAMPLE, random_state=SEED).reset_index(drop=True)

    with open(TRAIN_LABEL_JSON) as f:
        td = json.load(f)
    ann_bbox = {a["id"]: a["bbox"] for a in td["annotations"]}

    image_and_boxes = []
    for r in sample.itertuples(index=False):
        x, y, w, h = ann_bbox[int(r.annotation_id)]
        image_and_boxes.append((str(IMAGES_DIR / r.source_filename), x, y, w, h))

    probe = load_probe_checkpoint(PROBE_CKPT)
    log(f"probe: rep={probe['rep']} preproc={probe['preproc']} cfg={probe['cfg_name']}")

    log(f"OLD path (crop_many, full upfront materialization, UNCHANGED code): {N_SAMPLE} boxes")
    t0 = time.time()
    crops, flags_old, _ = crop_many(image_and_boxes)
    raw_fp16 = extract_siglip_pooled_fp16(crops, batch_size=BATCH_SIZE)
    logits_old = logits_from_raw_fp16(raw_fp16, probe)
    log(f"OLD path done in {time.time()-t0:.1f}s")

    log(f"NEW path (run_inference_many, streaming): {N_SAMPLE} boxes")
    t0 = time.time()
    logits_new, flags_new, timing = run_inference_many(image_and_boxes, probe, batch_size=BATCH_SIZE)
    log(f"NEW path done in {time.time()-t0:.1f}s -- {timing}")

    assert flags_old == flags_new, "clean_box flags differ between old and new paths -- geometry regression"

    diff = np.abs(logits_old - logits_new)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())

    print(f"\n=== streaming inference verification (N={N_SAMPLE}) ===")
    print(f"max abs logit diff:  {max_diff:.6f}")
    print(f"mean abs logit diff: {mean_diff:.6f}")
    passed = max_diff <= TOLERANCE
    print(f"tolerance: {TOLERANCE}  ->  {'PASS' if passed else 'FAIL'}")

    with open(OUT_LOG, "a") as f:
        f.write(
            f"\n---\n\n# Streaming run_inference_many verification\n\n"
            f"N={N_SAMPLE} val boxes, batch_size={BATCH_SIZE}. OLD = crop_many + "
            f"extract_siglip_pooled_fp16 (unchanged, full upfront materialization). "
            f"NEW = run_inference_many (streaming, memory-layout fix).\n\n"
            f"max abs logit diff = {max_diff:.6f}, mean = {mean_diff:.6f}.\n\n"
            f"**{'PASS' if passed else 'FAIL'}** (tolerance {TOLERANCE}).\n"
        )
    log(f"appended to {OUT_LOG}")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
