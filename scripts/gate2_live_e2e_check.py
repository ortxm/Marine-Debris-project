"""
GATE 2 -- AP level, the real gate. Full live path end to end on val, using
GT boxes as the box source:

  raw image -> src/crops.py -> live extraction (src/inference.py) -> P2 ->
  probe -> src/emit.py -> src/submission.py::write_submission ->
  read_submission -> score_quiet (scripts/emit_and_score.py)

Scores the FILE WRITTEN TO DISK (read_submission re-parses it), not an
in-memory structure -- the point is to validate the artifact.

Runs both configs:
  k=3,  tau=0.50, forced_group={15,19,22,26,28,29}   expect 0.8495
  k=10, tau=0.00, forced_group={15,22,26,28}          expect 0.8595

Pass criterion: within 0.003 of each expected value. Also reports, per
config, per-class AP@50 deltas > 0.02 against a same-session CACHED-feature
run of the identical (tau, k, forced_group, probe weights) -- this is the
richest per-class comparison available (docs/e2e-results.md's own table
only reports the two aggregate mAP_all numbers, not a full 34-class
breakdown for these exact configs), and isolates whether any discrepancy
comes from the live feature path specifically vs. emission/scoring.

A6: reports end-to-end throughput (boxes/s) and per-image decode cost.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference import run_inference_many, load_probe_checkpoint  # noqa: E402
from src.emit import compute_class_priors, emit_for_rows  # noqa: E402
from src.submission import write_submission, read_submission  # noqa: E402
from scripts.evaluate import load_val_gt  # noqa: E402
from scripts.emit_and_score import (  # noqa: E402
    gt_bbox_lookup, compute_probe_logits_for_rows,
    emit_predictions as cached_emit_predictions, score_quiet, get_category_names,
)

CROP_MANIFEST_PATH = ROOT / "configs/crop_manifest.parquet"
IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"
PROBE_CKPT = ROOT / "data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003.pt"
SCRATCH = Path(
    "/tmp/claude-0/-root-project/b20f1405-e22a-4bd9-a68d-e2f9139ea95b/scratchpad"
)
SCRATCH.mkdir(parents=True, exist_ok=True)

TOLERANCE = 0.003
PER_CLASS_FLAG = 0.02

CONFIGS = [
    dict(name="k3", k=3, tau=0.50, forced_group={15, 19, 22, 26, 28, 29}, expected=0.8495),
    dict(name="k10", k=10, tau=0.00, forced_group={15, 22, 26, 28}, expected=0.8595),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_oracle_rows_with_path():
    """Same rows as scripts/emit_and_score.py::load_oracle_rows() (val
    foreground view-0, one row per val instance) plus source_filename --
    needed here to open the raw image file, which the cached-feature-only
    path never needed."""
    ann_bbox = gt_bbox_lookup()
    cm = pd.read_parquet(
        CROP_MANIFEST_PATH,
        columns=["view_id", "split", "kind", "view_idx", "annotation_id",
                 "image_id", "category_id", "source_filename"],
    )
    rows = cm[
        (cm["split"] == "val") & (cm["kind"] == "foreground") & (cm["view_idx"] == 0)
    ].reset_index(drop=True)
    bboxes = np.array([ann_bbox[int(a)] for a in rows["annotation_id"]], dtype=np.float64)
    return rows.assign(
        bbox_x=bboxes[:, 0], bbox_y=bboxes[:, 1], bbox_w=bboxes[:, 2], bbox_h=bboxes[:, 3],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=32,
                     help="explicit GPU batch size for live extraction (default 32)")
    args = ap.parse_args()

    log("loading val GT + oracle rows (GT boxes as the box source)")
    gt_dict = load_val_gt()
    rows = load_oracle_rows_with_path()
    name_by_id = get_category_names()
    _, log_priors_view, _ = compute_class_priors(CROP_MANIFEST_PATH, level="view")
    probe = load_probe_checkpoint(PROBE_CKPT)
    log(f"probe: rep={probe['rep']} preproc={probe['preproc']} cfg={probe['cfg_name']}")
    log(f"val foreground instances (oracle boxes): {len(rows)}")

    image_and_boxes = [
        (str(IMAGES_DIR / r.source_filename), r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h)
        for r in rows.itertuples(index=False)
    ]

    log(f"running LIVE inference: {len(image_and_boxes)} boxes, batch_size={args.batch_size}")
    t0 = time.time()
    live_logits, flags, timing = run_inference_many(
        image_and_boxes, probe, batch_size=args.batch_size)
    log(f"live inference done in {time.time()-t0:.1f}s")

    n_deg = sum(f["degenerate"] for f in flags)
    n_tiny = sum(f["tiny"] for f in flags)
    n_out = sum(f["fully_outside"] for f in flags)

    print("\n=== A6: end-to-end throughput ===")
    print(f"boxes: {timing['n_boxes'] if 'n_boxes' in timing else len(image_and_boxes)}  "
          f"images decoded: {timing['n_images']}")
    print(f"decode (image open+convert only): {timing['decode_s']:.1f}s total, "
          f"{timing['decode_s_per_image']*1000:.1f} ms/image")
    print(f"crop+resize (per box):            {timing['crop_resize_s']:.1f}s total")
    print(f"GPU extract (bf16 fwd, batch={args.batch_size}): {timing['extract_wall_s']:.1f}s total")
    print(f"probe (CPU matmul):               {timing['probe_wall_s']:.2f}s total")
    print(f"END-TO-END: {timing['total_wall_s']:.1f}s -> "
          f"{timing['boxes_per_s_total']:.2f} boxes/s")
    print(f"\nbox-quality flags on GT boxes: degenerate={n_deg} tiny={n_tiny} "
          f"fully_outside={n_out} (GT boxes are well-formed; expect ~0 here -- "
          f"this is the A4 policy check running against clean input)")

    results = {}
    for cfg in CONFIGS:
        print(f"\n{'='*70}\nCONFIG [{cfg['name']}]  k={cfg['k']} tau={cfg['tau']} "
              f"forced_group={sorted(cfg['forced_group'])}\n{'='*70}")

        # ---- LIVE path: emit -> write_submission -> read_submission -> score_quiet ----
        per_row_dets, p_bg = emit_for_rows(
            live_logits, cfg["tau"], cfg["k"], 0.0, cfg["forced_group"], log_priors_view)
        detections = []
        for r, dets in zip(rows.itertuples(index=False), per_row_dets):
            for cat, score in dets:
                detections.append(dict(
                    image_filename=r.source_filename, label_id=cat,
                    x=float(r.bbox_x), y=float(r.bbox_y),
                    w=float(r.bbox_w), h=float(r.bbox_h), confidence=score,
                ))
        sub_path = SCRATCH / f"gate2_submission_{cfg['name']}.csv"
        cap_stats = write_submission(detections, sub_path)
        loaded = read_submission(sub_path)
        live_res = score_quiet(gt_dict, loaded)

        # ---- cached-feature reference run, SAME (tau,k,forced_group,probe) ----
        cached_logits = compute_probe_logits_for_rows(probe, rows)
        cached_preds, cached_cap, _ = cached_emit_predictions(
            cached_logits, rows, cfg["tau"], cfg["k"], 0.0, cfg["forced_group"], log_priors_view)
        cached_res = score_quiet(gt_dict, cached_preds)

        dev = live_res["mAP_all"] - cfg["expected"]
        passed = abs(dev) <= TOLERANCE

        print(f"submission written: {sub_path}")
        print(f"cap stats: n_images={cap_stats['n_images']} "
              f"n_images_capped={cap_stats['n_images_capped']} "
              f"max_pre_cap_detections_per_image={cap_stats['max_pre_cap_detections_per_image']}")
        print(f"missing classes: {cap_stats['missing_classes']} "
              f"(cost {cap_stats['missing_class_cost_pts']:.2f} pts)")
        print(f"\nlive AP@50               = {live_res['mAP_all']:.4f}")
        print(f"cached-feature AP@50 (same session, same tau/k/group) = {cached_res['mAP_all']:.4f}")
        print(f"docs/e2e-results.md expected = {cfg['expected']:.4f}")
        print(f"signed deviation (live vs docs) = {dev:+.4f}  "
              f"{'PASS' if passed else 'FAIL'} (tol={TOLERANCE})")

        print(f"\nper-class AP@50 delta (live - cached, this session), |delta| > {PER_CLASS_FLAG}:")
        moved_any = False
        for cat_id in sorted(name_by_id):
            live_ap = live_res["ap_per_class"].get(cat_id, -1.0)
            cached_ap = cached_res["ap_per_class"].get(cat_id, -1.0)
            if live_ap < 0 or cached_ap < 0:
                continue
            delta = live_ap - cached_ap
            if abs(delta) > PER_CLASS_FLAG:
                moved_any = True
                print(f"  {cat_id:>3} {name_by_id[cat_id]:<34} "
                      f"live={live_ap:.4f} cached={cached_ap:.4f} delta={delta:+.4f}")
        if not moved_any:
            print("  (none)")

        results[cfg["name"]] = dict(
            live_ap50=live_res["mAP_all"], cached_ap50=cached_res["mAP_all"],
            expected=cfg["expected"], signed_deviation=dev, passed=passed,
            cap_stats=cap_stats,
        )

    all_pass = all(r["passed"] for r in results.values())
    print(f"\n{'='*70}\nGATE 2 OVERALL: {'PASS' if all_pass else 'FAIL'}\n{'='*70}")
    if not all_pass:
        print("If Gate 1 passed but this fails: fault is in emission, the CSV round-trip, "
              "or scoring -- not the features.")
        sys.exit(1)
    return results


if __name__ == "__main__":
    main()
