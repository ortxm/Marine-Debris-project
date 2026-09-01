"""
cv env, GPU (frozen SigLIP2 forward pass only -- no training).

boxes parquet -> src/inference.py (live crop + SigLIP2 + P2 probe) ->
src/emit.py (tau/k/forced_group emission) -> src/submission.py
(write_submission/read_submission) -> scripts.evaluate.score_quiet
(val split only; AP@50, the competition metric -- score_quiet is the
ONLY quiet-scoring entry point in this project and NEVER exposes
evaluate.report()'s default AP@[.50:.95] keys, see
scripts/emit_and_score.py's PRIMARY_METRIC block).

Same live-path call sequence scripts/gate2_live_e2e_check.py already
verified (image path -> run_inference_many -> emit_for_rows ->
write_submission -> read_submission -> score_quiet, -0.0007 deviation
from the cached-feature reference), generalized from oracle/GT boxes to
an arbitrary DETECTOR boxes parquet (image_filename,x,y,w,h,objectness --
scripts/eval_detector.py's / scripts/zeroshot_baseline.py's schema) and
driven by a list of configs instead of one hardcoded (tau,k,forced_group)
pair.

Per config: filter the boxes parquet to objectness >= threshold
(optionally then top-N per image by objectness -- e.g. the N=100/k=1
detection-budget operating point from docs/detector-zeroshot.md) ->
emit_for_rows(..., p_objectness=the detector's own objectness), which
folds detector confidence into the ranking score the 100-detections-per-
image cap sorts on (beta=0.0 throughout, matching every existing
oracle-box config in docs/e2e-results.md -- no new hyperparameter
introduced) -> write_submission -> (val) read_submission -> score_quiet,
or (test) leave submission.csv on disk, no scoring (test has no GT).

Multiple --configs run in ONE process, sharing the classifier: the
probe/SigLIP2 model load once (src/inference.py's module-level
_model_cache), and the classifier's forward pass itself runs ONCE too --
over the boxes parquet filtered to the MINIMUM threshold across all
configs (a superset of every config's own box set, since a higher
threshold's surviving boxes are a strict subset) -- then each config
re-filters that SAME precomputed logits array by its own
threshold/top-N/tau/k. No config triggers a second classifier pass.
"""
import argparse
import json
import shutil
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
from scripts.emit_and_score import score_quiet  # noqa: E402

CROP_MANIFEST_PATH = ROOT / "configs/crop_manifest.parquet"
VAL_IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"  # val is a subset of this dir
TEST_IMAGES_DIR = ROOT / "data/raw/test_dataset/prelim test set"
PROBE_CKPT = ROOT / "data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003.pt"

VAL_SUBMISSION_DIR = ROOT / "logs/run_pipeline"
TEST_SUBMISSION_DIR = ROOT / "docs"
REPORT_PATH = ROOT / "docs/pipeline-results.md"

BETA = 0.0  # matches every oracle-box config in docs/e2e-results.md; no new hyperparameter


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def images_dir_for_split(split):
    return VAL_IMAGES_DIR if split == "val" else TEST_IMAGES_DIR


def run_configs(boxes_parquet, configs, split, batch_size):
    boxes_df = pd.read_parquet(boxes_parquet)
    log(f"loaded {boxes_parquet}: {len(boxes_df)} boxes over {boxes_df.image_filename.nunique()} images")

    min_thr = min(c["threshold"] for c in configs)
    base_df = boxes_df[boxes_df.objectness >= min_thr].reset_index(drop=True)
    log(f"base set (objectness >= min threshold {min_thr}): {len(base_df)} boxes "
        f"(shared classifier pass for all {len(configs)} config(s))")

    # rank within image by objectness desc, for configs using top_n_per_image -- computed once
    # on base_df; valid for every config since a stricter threshold's surviving rows are always
    # a subset of base_df's own top-ranked rows.
    base_df["_rank_in_image"] = (
        base_df.groupby("image_filename")["objectness"].rank(method="first", ascending=False)
    )

    img_dir = images_dir_for_split(split)
    image_and_boxes = [
        (str(img_dir / r.image_filename), r.x, r.y, r.w, r.h)
        for r in base_df.itertuples(index=False)
    ]

    probe = load_probe_checkpoint(PROBE_CKPT)
    log(f"probe: rep={probe['rep']} preproc={probe['preproc']} cfg={probe['cfg_name']}")
    _, log_priors_view, _ = compute_class_priors(CROP_MANIFEST_PATH, level="view")

    log(f"running LIVE classifier inference ONCE: {len(image_and_boxes)} boxes, batch_size={batch_size}")
    t0 = time.time()
    logits, flags, timing = run_inference_many(image_and_boxes, probe, batch_size=batch_size)
    log(f"classifier inference done in {time.time()-t0:.1f}s "
        f"({timing['boxes_per_s_total']:.1f} boxes/s end-to-end)")

    gt_dict = load_val_gt() if split == "val" else None

    submission_dir = VAL_SUBMISSION_DIR if split == "val" else TEST_SUBMISSION_DIR
    submission_dir.mkdir(parents=True, exist_ok=True)

    report_lines = [f"\n---\n\n# run_pipeline.py: {boxes_parquet}, split={split}, "
                     f"{len(configs)} config(s), classifier run once over {len(base_df)} boxes\n\n"]
    if split == "val":
        report_lines.append("| config | thr | k | tau | forced_group | note | AP@50 | mean det/img (post-cap) | "
                             "max pre-cap det/img | n_images_capped |\n"
                             "|---|---|---|---|---|---|---|---|---|---|\n")
    else:
        report_lines.append("| config | thr | k | tau | forced_group | note | mean det/img (post-cap) | "
                             "max pre-cap det/img | n_images_capped | submission path |\n"
                             "|---|---|---|---|---|---|---|---|---|---|\n")

    results = {}
    for cfg in configs:
        name = cfg["name"]
        thr = cfg["threshold"]
        k = cfg["k"]
        tau = cfg["tau"]
        forced_group = set(cfg["forced_group"])
        top_n = cfg.get("top_n_per_image")
        note = cfg.get("note", "")

        mask = base_df["objectness"] >= thr
        if top_n is not None:
            mask &= base_df["_rank_in_image"] <= top_n
        sub_df = base_df[mask]
        sub_logits = logits[mask.to_numpy()]
        sub_objectness = sub_df.objectness.to_numpy()

        log(f"[{name}] thr={thr} k={k} tau={tau} forced_group={sorted(forced_group)} "
            f"top_n_per_image={top_n}: {len(sub_df)} boxes -> emit")

        per_row_dets, p_bg = emit_for_rows(
            sub_logits, tau, k, BETA, forced_group, log_priors_view, p_objectness=sub_objectness
        )
        detections = []
        for r, dets in zip(sub_df.itertuples(index=False), per_row_dets):
            for cat, score in dets:
                detections.append(dict(
                    image_filename=r.image_filename, label_id=cat,
                    x=float(r.x), y=float(r.y), w=float(r.w), h=float(r.h), confidence=score,
                ))

        if split == "val":
            sub_path = submission_dir / f"val_submission_{name}.csv"
        else:
            sub_path = submission_dir / f"submission_{name}.csv"
        cap_stats = write_submission(detections, sub_path)
        mean_det_per_img = cap_stats["total_rows_written"] / cap_stats["n_images"] if cap_stats["n_images"] else 0.0

        if split == "val":
            loaded = read_submission(sub_path)
            res = score_quiet(gt_dict, loaded)
            ap50 = res["mAP_all"]
            log(f"[{name}] AP@50={ap50:.4f} mean_det/img={mean_det_per_img:.2f} "
                f"max_pre_cap={cap_stats['max_pre_cap_detections_per_image']} "
                f"n_images_capped={cap_stats['n_images_capped']}")
            report_lines.append(
                f"| {name} | {thr} | {k} | {tau} | {sorted(forced_group)} | {note} | "
                f"{ap50:.4f} | {mean_det_per_img:.2f} | {cap_stats['max_pre_cap_detections_per_image']} | "
                f"{cap_stats['n_images_capped']} |\n"
            )
            results[name] = dict(ap50=ap50, cap_stats=cap_stats, submission_path=str(sub_path))
        else:
            log(f"[{name}] test submission written: {sub_path} "
                f"mean_det/img={mean_det_per_img:.2f} "
                f"max_pre_cap={cap_stats['max_pre_cap_detections_per_image']} "
                f"n_images_capped={cap_stats['n_images_capped']}")
            report_lines.append(
                f"| {name} | {thr} | {k} | {tau} | {sorted(forced_group)} | {note} | "
                f"{mean_det_per_img:.2f} | {cap_stats['max_pre_cap_detections_per_image']} | "
                f"{cap_stats['n_images_capped']} | {sub_path} |\n"
            )
            results[name] = dict(cap_stats=cap_stats, submission_path=str(sub_path))

    if split == "test" and len(configs) == 1:
        canonical = TEST_SUBMISSION_DIR / "submission.csv"
        shutil.copyfile(results[configs[0]["name"]]["submission_path"], canonical)
        log(f"single test config -- also copied to canonical {canonical}")
        report_lines.append(f"\nSingle test config: also copied to canonical `{canonical}`.\n")

    with open(REPORT_PATH, "a") as f:
        f.writelines(report_lines)
    log(f"appended results to {REPORT_PATH}")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes-parquet", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--configs", required=True,
                     help='JSON list, e.g. \'[{"name":"c1","threshold":0.05,"k":3,"tau":0.5,'
                          '"forced_group":[15,19,22,26,28,29]}]\'. Optional per-config '
                          '"top_n_per_image" and "note" keys.')
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    configs = json.loads(args.configs)
    run_configs(args.boxes_parquet, configs, args.split, args.batch_size)


if __name__ == "__main__":
    main()
