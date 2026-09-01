"""
cv env, GPU (small: 500 boxes). Verifies src/inference.py's streaming
run_inference_many refactor against the still-present, UNCHANGED
crop_many + extract_siglip_pooled_fp16 full-materialization path (the
"old path"), on the same 500 val boxes gate1_live_feature_check.py uses.

TF32: scripts/extract_features.py's run() (the pipeline that produced
every cached feature this project is calibrated against) calls
setup_tf32() unconditionally at the start -- it "forces TF32 on"
(torch.backends.cuda.matmul.allow_tf32=True, matmul.fp32_precision=
"tf32", same for cudnn). src/inference.py's load_siglip_model() does the
SAME thing on its first call (device=="cuda"), cached module-globally
after that -- so any SINGLE production entry point (gate1, gate2,
run_pipeline.py) is internally consistent and already matches the
canonical (forced-ON) setting; there is no train/live skew in
production. This script is the one place that exercises TWO different
entry points (crop_many+extract_siglip_pooled_fp16, then
run_inference_many) in ONE process, so it explicitly pins TF32 to that
same canonical forced-ON state up front, before EITHER path runs or
loads the model, and prints the actual backend state immediately before
and after each path's own GPU compute -- no more relying on caching
order to keep the two paths' precision consistent.

Reports, for the same 500 boxes:
  - max/mean abs logit diff (old vs new)
  - cosine similarity of the POOLED FEATURES (pre-probe, old vs new) --
    median and min. Session 2 calibration: bf16-vs-fp32 rounding gives
    cosine >= 0.9988; two jitter views of the SAME crop sit at 0.85-0.95.
    >= 0.999 here means this is a precision-level difference, not a
    geometry/alignment bug.
  - how many of the 500 have a different argmax REAL class (0-33) between
    paths, on raw logits (no tau/k/forced_group -- the emission-relevant
    argmax per src/emit.py's emit_for_rows).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    run_inference_many, load_probe_checkpoint, crop_many,
    extract_siglip_pooled_fp16, logits_from_raw_fp16, load_siglip_model,
    _crop_batches, SIGLIP_DIM, N_REAL_CLASSES, DEVICE,
)
from scripts.extract_features import setup_tf32  # noqa: E402

CROP_MANIFEST = ROOT / "configs/crop_manifest.parquet"
IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"
TRAIN_LABEL_JSON = ROOT / "data/raw/train_dataset/train_dataset/train_label.json"
PROBE_CKPT = ROOT / "data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003.pt"
OUT_LOG = ROOT / "docs/streaming-inference-verify.md"

N_SAMPLE = 500
BATCH_SIZE = 32
SEED = 20260827
TOLERANCE = 0.01  # bf16-autocast batch-composition noise budget on raw logit scale, TF32 now pinned


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tf32_state():
    return dict(
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        matmul_fp32_precision=torch.backends.cuda.matmul.fp32_precision,
        cudnn_fp32_precision=torch.backends.cudnn.fp32_precision,
    )


@torch.no_grad()
def extract_raw_streaming(image_and_boxes, batch_size, device):
    """Local re-implementation of run_inference_many's forward-pass loop,
    stopping short of the probe matmul so the raw pooled fp16 features
    (pre-probe) are directly comparable to the old path's raw_fp16 for the
    cosine check -- run_inference_many itself only returns logits. Not
    production code; diagnostic only, for this script."""
    model, mean, std = load_siglip_model(device)
    n = len(image_and_boxes)
    raw = np.empty((n, SIGLIP_DIM), dtype=np.float16)
    autocast_enabled = (device == "cuda")
    for positions, crops_chunk, flags_chunk in _crop_batches(image_and_boxes, batch_size):
        x = torch.from_numpy(crops_chunk).to(device).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - mean) / std
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=autocast_enabled):
            feats = model.forward_features(x)
            pooled = model.forward_head(feats, pre_logits=True)
        chunk = pooled.to(torch.float16).cpu().numpy()
        for local_i, pos in enumerate(positions):
            raw[pos] = chunk[local_i]
    return raw


def main():
    log("pinning TF32 to the canonical forced-ON state BEFORE either path runs or loads the model")
    setup_tf32()
    pinned = tf32_state()
    log(f"TF32 state pinned: {pinned}")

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

    log(f"TF32 before OLD path: {tf32_state()}")
    log(f"OLD path (crop_many, full upfront materialization, UNCHANGED code): {N_SAMPLE} boxes")
    t0 = time.time()
    crops, flags_old, _ = crop_many(image_and_boxes)
    raw_old = extract_siglip_pooled_fp16(crops, batch_size=BATCH_SIZE)
    logits_old = logits_from_raw_fp16(raw_old, probe)
    log(f"OLD path done in {time.time()-t0:.1f}s")
    log(f"TF32 after OLD path: {tf32_state()}")

    log(f"TF32 before NEW path: {tf32_state()}")
    log(f"NEW path (run_inference_many, streaming): {N_SAMPLE} boxes")
    t0 = time.time()
    logits_new, flags_new, timing = run_inference_many(image_and_boxes, probe, batch_size=BATCH_SIZE)
    log(f"NEW path done in {time.time()-t0:.1f}s -- {timing}")
    log(f"TF32 after NEW path: {tf32_state()}")

    log("extracting raw pooled features via the streaming path (diagnostic-only re-implementation) "
        "for the cosine check")
    raw_new = extract_raw_streaming(image_and_boxes, BATCH_SIZE, DEVICE)

    assert flags_old == flags_new, "clean_box flags differ between old and new paths -- geometry regression"

    diff = np.abs(logits_old - logits_new)
    max_diff = float(diff.max())
    mean_diff = float(diff.mean())

    a = raw_old.astype(np.float32)
    b = raw_new.astype(np.float32)
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    cos = (a * b).sum(axis=1)
    median_cos = float(np.median(cos))
    min_cos = float(np.min(cos))

    argmax_old = np.argmax(logits_old[:, :N_REAL_CLASSES], axis=1)
    argmax_new = np.argmax(logits_new[:, :N_REAL_CLASSES], axis=1)
    n_argmax_diff = int((argmax_old != argmax_new).sum())

    print(f"\n=== streaming inference verification (N={N_SAMPLE}) ===")
    print(f"TF32 pinned (both paths): {pinned}")
    print(f"max abs logit diff:  {max_diff:.6f}")
    print(f"mean abs logit diff: {mean_diff:.6f}")
    passed = max_diff <= TOLERANCE
    print(f"tolerance: {TOLERANCE}  ->  {'PASS' if passed else 'FAIL'}")
    print(f"\npooled-feature cosine similarity (old vs new): median={median_cos:.6f} min={min_cos:.6f}")
    print(f"  (calibration: bf16-vs-fp32 rounding >= 0.9988; two jitter views of the same crop: 0.85-0.95)")
    print(f"argmax real-class (0-{N_REAL_CLASSES-1}) differs on {n_argmax_diff}/{N_SAMPLE} boxes")

    with open(OUT_LOG, "a") as f:
        f.write(
            f"\n---\n\n# Streaming run_inference_many verification\n\n"
            f"N={N_SAMPLE} val boxes, batch_size={BATCH_SIZE}. TF32 explicitly pinned to "
            f"{pinned} before either path ran (matches scripts/extract_features.py's forced-ON "
            f"setting, which every cached feature in this project was computed under). OLD = "
            f"crop_many + extract_siglip_pooled_fp16 (unchanged). NEW = run_inference_many "
            f"(streaming).\n\n"
            f"max abs logit diff = {max_diff:.6f}, mean = {mean_diff:.6f} "
            f"(**{'PASS' if passed else 'FAIL'}**, tolerance {TOLERANCE}).\n\n"
            f"pooled-feature cosine: median={median_cos:.6f}, min={min_cos:.6f}.\n\n"
            f"argmax real-class differs on {n_argmax_diff}/{N_SAMPLE} boxes.\n"
        )
    log(f"appended to {OUT_LOG}")

    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
