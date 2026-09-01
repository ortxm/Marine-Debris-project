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

A config's "k" field is either a fixed int (global k, unchanged
behavior) or the string "auto": per-image k against the 100-cap,
k_img = clip(floor(K_IMG_CAP / n_boxes_in_image), K_IMG_MIN, K_IMG_MAX)
-- a sparse image gets a bigger k instead of wasting cap headroom, a
dense image gets k=1 instead of hard-truncating at the cap. Computed
per DISTINCT k_img value present (<= K_IMG_MAX - K_IMG_MIN + 1 groups)
via that many separate emit_for_rows calls, one per group, on that
group's own row subset -- the per-box emission math itself is
unchanged, unmodified in src/emit.py; this is an orchestration-only
addition here.

Classifier logits are cached to data/processed/logits_cache/ per pass
(keyed by boxes parquet name + the pass's min threshold + its top_n, if
any; validated against a content hash + row count of the pass's exact
base box set before being trusted) -- an emission-only change (new tau/
k/forced_group/top_n on an ALREADY-COMPUTED box selection) reuses the
cached logits instead of re-running the classifier.

Multiple --configs run in ONE process, and the probe/SigLIP2 model load
ONCE for the whole process regardless (src/inference.py's module-level
_model_cache) -- but the classifier's forward pass runs in TWO TIERS, not
one shared pass over every config's box needs:

  1. One shared pass for every config WITHOUT top_n_per_image, over boxes
     >= the MINIMUM plain threshold among them (a superset of each such
     config's own box set, since a higher threshold's survivors are a
     strict subset -- each config then re-filters this one precomputed
     logits array by its own threshold/tau/k).
  2. A SEPARATE pass, on its own, for each config WITH top_n_per_image.
     A per-image top-N selection at a low threshold is NOT a subset of a
     higher plain threshold's box set in general (a few images can have
     more than N boxes scoring above that higher threshold -- verified
     against this run's own boxes_checkpoint_best_ema.parquet: 1,643 of
     30,848 thr>=0.05 boxes, across 48 images, fall outside that image's
     own top-100 rank at thr>=0.01), so folding it into tier 1's shared
     base would inflate tier 1's pass back up for every config in it,
     not just the top-N one. Isolating it means tier 1 stays cheap
     (thr>=0.05: 30,848 boxes here) and tier 2 pays only what its own
     config(s) actually need (top-100/image @ thr>=0.01: 180,339 boxes
     here) instead of the old single-pass full thr=0.01 set this
     replaced (343,569 boxes -- also the one that OOM'd host RAM in
     src/inference.py's old full-materialization crop path).
"""
import argparse
import hashlib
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
from scripts.extract_features import setup_tf32  # noqa: E402

CROP_MANIFEST_PATH = ROOT / "configs/crop_manifest.parquet"
VAL_IMAGES_DIR = ROOT / "data/raw/train_dataset/train_dataset/images"  # val is a subset of this dir
TEST_IMAGES_DIR = ROOT / "data/raw/test_dataset/prelim test set"
PROBE_CKPT = ROOT / "data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003.pt"

VAL_SUBMISSION_DIR = ROOT / "logs/run_pipeline"
TEST_SUBMISSION_DIR = ROOT / "docs"
REPORT_PATH = ROOT / "docs/pipeline-results.md"
LOGITS_CACHE_DIR = ROOT / "data/processed/logits_cache"

BETA = 0.0  # matches every oracle-box config in docs/e2e-results.md; no new hyperparameter

# Per-image k allocation ("k": "auto" in a config): k_img = clip(floor(cap / n_boxes_in_image),
# k_min, k_max), against the SAME 100-detections-per-image cap write_submission enforces. A
# sparse image (few boxes) gets a bigger k instead of wasting cap headroom; a dense image gets
# k=1 instead of truncating hard at the cap.
K_IMG_CAP = 100
K_IMG_MIN = 1
K_IMG_MAX = 10


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def images_dir_for_split(split):
    return VAL_IMAGES_DIR if split == "val" else TEST_IMAGES_DIR


def group_configs_into_passes(configs):
    """All configs WITHOUT top_n_per_image share one pass (tier 1). Each
    config WITH top_n_per_image gets its own separate pass (tier 2) --
    see the module docstring for why these aren't merged. Returns a list
    of (pass_label, configs_sublist) tuples, tier 1 first (if non-empty)."""
    plain = [c for c in configs if c.get("top_n_per_image") is None]
    topn = [c for c in configs if c.get("top_n_per_image") is not None]
    passes = []
    if plain:
        passes.append(("shared (plain threshold)", plain))
    for c in topn:
        passes.append((f"separate (top_n_per_image={c['top_n_per_image']}, config={c['name']})", [c]))
    return passes


def select_base_for_pass(boxes_df, configs):
    """The box set a pass's classifier run needs: objectness >= the
    minimum threshold among its configs, additionally restricted to each
    image's top-N rank when every config in the pass shares the same
    top_n_per_image (true by construction here -- group_configs_into_passes
    never mixes a top-N config with anything else). Returns (base_df,
    min_thr, top_n) -- min_thr/top_n identify the pass for logits caching."""
    min_thr = min(c["threshold"] for c in configs)
    base_df = boxes_df[boxes_df.objectness >= min_thr].reset_index(drop=True)
    top_ns = {c.get("top_n_per_image") for c in configs}
    top_n = None
    if len(top_ns) == 1 and next(iter(top_ns)) is not None:
        top_n = next(iter(top_ns))
        base_df["_rank_in_image"] = (
            base_df.groupby("image_filename")["objectness"].rank(method="first", ascending=False)
        )
        base_df = base_df[base_df["_rank_in_image"] <= top_n].reset_index(drop=True)
    else:
        base_df["_rank_in_image"] = (
            base_df.groupby("image_filename")["objectness"].rank(method="first", ascending=False)
        )
    return base_df, min_thr, top_n


def base_df_fingerprint(base_df):
    """Content hash of the columns that determine what the classifier actually sees (not
    _rank_in_image, which is derived) -- used to validate a logits cache hit."""
    cols = base_df[["image_filename", "x", "y", "w", "h", "objectness"]]
    h = pd.util.hash_pandas_object(cols, index=False).values
    return hashlib.sha256(h.tobytes()).hexdigest()


def logits_cache_paths(boxes_parquet, min_thr, top_n):
    key = f"{Path(boxes_parquet).stem}__thr{min_thr}"
    if top_n is not None:
        key += f"_top{top_n}"
    return LOGITS_CACHE_DIR / f"{key}.npy", LOGITS_CACHE_DIR / f"{key}.json"


def load_logits_cache(boxes_parquet, base_df, min_thr, top_n):
    """Returns cached logits (aligned to base_df's row order) if a cache file exists AND its
    stored fingerprint/row-count match base_df exactly, else None."""
    npy_path, meta_path = logits_cache_paths(boxes_parquet, min_thr, top_n)
    if not (npy_path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    if meta.get("n_rows") != len(base_df) or meta.get("fingerprint") != base_df_fingerprint(base_df):
        log(f"logits cache at {npy_path} exists but does not match this base set (stale) -- "
            f"recomputing")
        return None
    log(f"reusing cached logits: {npy_path} ({meta['n_rows']} boxes, fingerprint match, "
        f"cached {meta.get('created', '?')})")
    return np.load(npy_path)


def save_logits_cache(boxes_parquet, base_df, min_thr, top_n, logits):
    LOGITS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    npy_path, meta_path = logits_cache_paths(boxes_parquet, min_thr, top_n)
    np.save(npy_path, logits)
    meta_path.write_text(json.dumps(dict(
        fingerprint=base_df_fingerprint(base_df), n_rows=len(base_df),
        boxes_parquet=str(boxes_parquet), min_thr=min_thr, top_n=top_n,
        created=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )))
    log(f"cached logits to {npy_path} for reuse by future emission-only reruns on this box set")


def compute_k_img(sub_df, cap=K_IMG_CAP, k_min=K_IMG_MIN, k_max=K_IMG_MAX):
    """k_img = clip(floor(cap / n_boxes_in_image), k_min, k_max), per image, broadcast onto
    every row of that image. n_boxes_in_image is sub_df's OWN post-threshold/top-N box count --
    what actually competes for the cap at this config's operating point, not the pass's shared
    (lower-threshold) base set."""
    n_boxes_per_image = sub_df.groupby("image_filename")["image_filename"].transform("size")
    return (cap // n_boxes_per_image).clip(lower=k_min, upper=k_max).astype(int)


def run_configs(boxes_parquet, configs, split, batch_size):
    # Explicit and defensive, not just relying on load_siglip_model()'s implicit first-call
    # side effect: forces TF32 on (torch.backends.cuda.matmul.allow_tf32=True, fp32_precision=
    # "tf32", same for cudnn) BEFORE any GPU work in this process. This is the SAME setting
    # scripts/extract_features.py's run() forces unconditionally -- every cached feature this
    # project's gates and priors are calibrated against was computed under it. Idempotent, so
    # calling it here even though load_siglip_model() would do it anyway on first use costs
    # nothing and makes the precision setting visible in this script rather than an implicit
    # side effect two imports away (see scripts/verify_streaming_inference.py's investigation:
    # this project's own two-different-entry-points-in-one-process case is where a TF32-state
    # mismatch actually surfaced).
    setup_tf32()

    boxes_df = pd.read_parquet(boxes_parquet)
    log(f"loaded {boxes_parquet}: {len(boxes_df)} boxes over {boxes_df.image_filename.nunique()} images")

    img_dir = images_dir_for_split(split)
    probe = load_probe_checkpoint(PROBE_CKPT)
    log(f"probe: rep={probe['rep']} preproc={probe['preproc']} cfg={probe['cfg_name']}")
    _, log_priors_view, _ = compute_class_priors(CROP_MANIFEST_PATH, level="view")
    gt_dict = load_val_gt() if split == "val" else None

    submission_dir = VAL_SUBMISSION_DIR if split == "val" else TEST_SUBMISSION_DIR
    submission_dir.mkdir(parents=True, exist_ok=True)

    passes = group_configs_into_passes(configs)
    log(f"{len(configs)} config(s) split into {len(passes)} classifier pass(es): "
        f"{[(label, [c['name'] for c in cfgs]) for label, cfgs in passes]}")

    report_lines = [f"\n---\n\n# run_pipeline.py: {boxes_parquet}, split={split}, "
                     f"{len(configs)} config(s) in {len(passes)} pass(es)\n\n"]
    if split == "val":
        report_lines.append("| config | pass boxes | thr | k | tau | forced_group | note | AP@50 | "
                             "mean det/img (post-cap) | max pre-cap det/img | n_images_capped |\n"
                             "|---|---|---|---|---|---|---|---|---|---|---|\n")
    else:
        report_lines.append("| config | pass boxes | thr | k | tau | forced_group | note | "
                             "mean det/img (post-cap) | max pre-cap det/img | n_images_capped | "
                             "submission path |\n"
                             "|---|---|---|---|---|---|---|---|---|---|---|\n")

    results = {}
    for pass_label, pass_configs in passes:
        base_df, min_thr, top_n = select_base_for_pass(boxes_df, pass_configs)
        log(f"pass [{pass_label}]: {len(base_df)} boxes "
            f"({[c['name'] for c in pass_configs]})")

        logits = load_logits_cache(boxes_parquet, base_df, min_thr, top_n)
        if logits is None:
            image_and_boxes = [
                (str(img_dir / r.image_filename), r.x, r.y, r.w, r.h)
                for r in base_df.itertuples(index=False)
            ]
            log(f"running LIVE classifier inference for this pass: {len(image_and_boxes)} boxes, "
                f"batch_size={batch_size}")
            t0 = time.time()
            logits, flags, timing = run_inference_many(image_and_boxes, probe, batch_size=batch_size)
            log(f"pass done in {time.time()-t0:.1f}s ({timing['boxes_per_s_total']:.1f} boxes/s end-to-end)")
            save_logits_cache(boxes_parquet, base_df, min_thr, top_n, logits)

        results.update(run_configs_in_pass(
            pass_configs, base_df, logits, len(base_df), split, submission_dir,
            log_priors_view, gt_dict, report_lines,
        ))

    if split == "test" and len(configs) == 1:
        canonical = TEST_SUBMISSION_DIR / "submission.csv"
        shutil.copyfile(results[configs[0]["name"]]["submission_path"], canonical)
        log(f"single test config -- also copied to canonical {canonical}")
        report_lines.append(f"\nSingle test config: also copied to canonical `{canonical}`.\n")

    with open(REPORT_PATH, "a") as f:
        f.writelines(report_lines)
    log(f"appended results to {REPORT_PATH}")

    return results


def run_configs_in_pass(configs, base_df, logits, pass_box_count, split, submission_dir,
                         log_priors_view, gt_dict, report_lines):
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
        sub_df = base_df[mask].reset_index(drop=True)
        sub_logits = logits[mask.to_numpy()]
        sub_objectness = sub_df.objectness.to_numpy()

        log(f"[{name}] thr={thr} k={k} tau={tau} forced_group={sorted(forced_group)} "
            f"top_n_per_image={top_n}: {len(sub_df)} boxes -> emit")

        detections = []
        per_image_k_dist = None
        if k == "auto":
            # Per-image k against the 100-cap, not one global k -- see module docstring.
            # emit_for_rows takes one scalar k per call, so group rows by their image's own
            # k_img value (<= K_IMG_MAX-1 = 9 distinct groups) and call it once per group; the
            # per-box geometry/emission math is otherwise IDENTICAL, unchanged.
            k_img = compute_k_img(sub_df)
            per_image_k_dist = (
                sub_df.assign(_k=k_img).groupby("_k")["image_filename"].nunique().sort_index()
            )
            log(f"[{name}] k_img distribution (images per k value): {dict(per_image_k_dist)}")
            for k_val in sorted(k_img.unique()):
                group_mask = (k_img == k_val).to_numpy()
                g_df = sub_df[group_mask]
                g_logits = sub_logits[group_mask]
                g_objectness = sub_objectness[group_mask]
                per_row_dets, _ = emit_for_rows(
                    g_logits, tau, int(k_val), BETA, forced_group, log_priors_view,
                    p_objectness=g_objectness,
                )
                for r, dets in zip(g_df.itertuples(index=False), per_row_dets):
                    for cat, score in dets:
                        detections.append(dict(
                            image_filename=r.image_filename, label_id=cat,
                            x=float(r.x), y=float(r.y), w=float(r.w), h=float(r.h), confidence=score,
                        ))
        else:
            per_row_dets, p_bg = emit_for_rows(
                sub_logits, tau, k, BETA, forced_group, log_priors_view, p_objectness=sub_objectness
            )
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
                f"| {name} | {pass_box_count} | {thr} | {k} | {tau} | {sorted(forced_group)} | {note} | "
                f"{ap50:.4f} | {mean_det_per_img:.2f} | {cap_stats['max_pre_cap_detections_per_image']} | "
                f"{cap_stats['n_images_capped']} |\n"
            )
            if per_image_k_dist is not None:
                report_lines.append(f"  - `{name}` k_img distribution (images per k value): "
                                     f"{dict(per_image_k_dist)}\n")
            results[name] = dict(ap50=ap50, cap_stats=cap_stats, submission_path=str(sub_path),
                                  k_img_distribution=(dict(per_image_k_dist) if per_image_k_dist is not None else None))
        else:
            log(f"[{name}] test submission written: {sub_path} "
                f"mean_det/img={mean_det_per_img:.2f} "
                f"max_pre_cap={cap_stats['max_pre_cap_detections_per_image']} "
                f"n_images_capped={cap_stats['n_images_capped']}")
            report_lines.append(
                f"| {name} | {pass_box_count} | {thr} | {k} | {tau} | {sorted(forced_group)} | {note} | "
                f"{mean_det_per_img:.2f} | {cap_stats['max_pre_cap_detections_per_image']} | "
                f"{cap_stats['n_images_capped']} | {sub_path} |\n"
            )
            results[name] = dict(cap_stats=cap_stats, submission_path=str(sub_path))

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes-parquet", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--configs", required=True,
                     help='JSON list, e.g. \'[{"name":"c1","threshold":0.05,"k":3,"tau":0.5,'
                          '"forced_group":[15,19,22,26,28,29]}]\'. "k" may also be the string '
                          '"auto" for per-image k against the 100-cap (see module docstring). '
                          'Optional per-config "top_n_per_image" and "note" keys.')
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    configs = json.loads(args.configs)
    run_configs(args.boxes_parquet, configs, args.split, args.batch_size)


if __name__ == "__main__":
    main()
