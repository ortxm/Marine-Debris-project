"""
End-to-end emission + scoring for the marine-debris probe. Turns cached
probe logits into COCO-format predictions via src/emit.py, and scores them
against scripts/evaluate.py's val ground truth (built fresh from
train_label.json + split_assignment.csv every time -- this script never
recomputes or caches its own copy of val GT).

CPU-only. No training, no feature extraction -- everything here reads
already-cached features (data/processed/features*, joined by view_id, never
positionally) and already-checkpointed probes
(data/processed/gate_a_probes/*.pt).

Currently implements Part 0 (orientation gates) only:
  - prior vectors (view-level and crop-level), for comparison
  - Gate 0c: synthetic oracle predictions (val GT boxes, correct label,
    score=1.0), routed through src/emit.py's write_predictions, must score
    34-class macro mAP == 1.0000
  - Gate 0d: probe reproduction on val view-0 features, must reproduce
    docs/probe-results-2.md's F1(>=20) numbers within 0.001
Part 2 (oracle-box sweep), Part 3 (jitter-band curve), and Part 4
(confusion matrix) are not implemented yet -- this file stops after gates
0c/0d and reports results for review before continuing.
"""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import emit  # noqa: E402
from src.feature_preprocessing import apply_preprocessing  # noqa: E402
from scripts.evaluate import load_val_gt, report as evaluate_report  # noqa: E402

FEATURES_DIR = ROOT / "data/processed/features"
CROP_MANIFEST_PATH = ROOT / "configs/crop_manifest.parquet"
TRAIN_LABEL_JSON = ROOT / "data/raw/train_dataset/train_dataset/train_label.json"
GATE_A_PROBES_DIR = ROOT / "data/processed/gate_a_probes"
SCRATCH = Path(
    "/tmp/claude-0/-root-project/2bda78e0-80b3-446b-981a-9dd10d55839b/scratchpad"
)
SCRATCH.mkdir(parents=True, exist_ok=True)

PROBE_CHECKPOINTS = {
    "siglip2_pooled__P2": GATE_A_PROBES_DIR / "siglip2_pooled__P2__lr0.0003.pt",
    "siglip2_meanpool__P3": GATE_A_PROBES_DIR / "siglip2_meanpool__P3__lr0.001.pt",
}
EXPECTED_F1_GE20 = {
    "siglip2_pooled__P2": 0.8163,
    "siglip2_meanpool__P3": 0.8242,
}
GATE_0D_TOLERANCE = 0.001

RECOMMENDED_PROBE = "siglip2_pooled__P2"
FORCED_GROUPS = {
    "none": set(),
    "old_4": {15, 22, 26, 28},
    "new_6": {15, 22, 26, 28, 29, 19},
}
K_SATURATION_THRESHOLD = 0.0005  # marginal AP@50 (mAP_all) gain below this = saturated


def load_probe(cfg_name):
    ckpt = torch.load(PROBE_CHECKPOINTS[cfg_name], map_location="cpu", weights_only=False)
    W = ckpt["state_dict"]["weight"].numpy().astype(np.float32)  # (35, dim)
    b = ckpt["state_dict"]["bias"].numpy().astype(np.float32)    # (35,)
    return dict(rep=ckpt["rep"], preproc=ckpt["preproc"], W=W, b=b, cfg_name=cfg_name)


def compute_logits(probe, raw_features):
    """raw_features: (N, dim_raw) RAW cached features for probe['rep'].
    Applies the frozen preprocessing (never refit) then the linear probe.
    Returns (N, 35) float32 logits. CPU-only."""
    X = torch.from_numpy(np.asarray(raw_features, dtype=np.float32))
    Xp = apply_preprocessing(probe["preproc"], probe["rep"], X, device="cpu").numpy()
    return Xp @ probe["W"].T + probe["b"][None, :]


def load_val_view0_rows_and_logits(probe, kind=None):
    """Runs `probe` on val view-0 (identity) rows of
    data/processed/features/. Returns (rows_df, logits) row-aligned, joined
    by view_id via src.emit.join_features_by_view_id (never positional).

    kind=None (default) includes BOTH foreground and background val rows --
    this matches what scripts/gate_a_retrain.py and train_linear_probes_v2.py
    actually evaluated against (their val_mask has no kind filter), so
    background rows are in scope as potential false-positive sources
    lowering precision on real classes. Pass kind="foreground" only for
    call sites that explicitly want foreground-only (e.g. Part 2's
    oracle-box run, which never emits a background-derived detection)."""
    cm = pd.read_parquet(CROP_MANIFEST_PATH)
    mask = (cm["split"] == "val") & (cm["view_idx"] == 0)
    if kind is not None:
        mask &= (cm["kind"] == kind)
    rows = cm[mask].reset_index(drop=True)

    feat_idx = pd.read_parquet(FEATURES_DIR / "features_index.parquet")
    raw = np.load(FEATURES_DIR / f"features_{probe['rep']}.npy", mmap_mode="r")
    X = emit.join_features_by_view_id(rows, feat_idx, raw)
    logits = compute_logits(probe, X)
    return rows, logits


def gt_bbox_lookup(train_label_json_path=TRAIN_LABEL_JSON):
    with open(train_label_json_path) as f:
        d = json.load(f)
    return {a["id"]: a["bbox"] for a in d["annotations"]}


def report_priors():
    print("\n=== Priors: view-level (used for tau) vs crop-level (comparison only) ===")
    priors_view, log_priors_view, counts_view = emit.compute_class_priors(
        CROP_MANIFEST_PATH, level="view"
    )
    priors_crop, log_priors_crop, counts_crop = emit.compute_class_priors(
        CROP_MANIFEST_PATH, level="crop"
    )

    cm = pd.read_parquet(CROP_MANIFEST_PATH, columns=["category_id", "category_name"])
    name_by_id = (
        cm.dropna(subset=["category_id"])
        .drop_duplicates(subset="category_id")
        .set_index("category_id")["category_name"]
        .to_dict()
    )

    header = (f"{'id':>3} {'class':<34} {'crop_n':>7} {'view_n':>8} "
              f"{'prior_crop':>10} {'prior_view':>10} {'view/plastic_bottle':>20}")
    print(header)
    view_ratio_to_pb = counts_view / counts_view[0]
    for c in range(emit.N_REAL_CLASSES):
        print(f"{c:>3} {name_by_id[c]:<34} {int(counts_crop[c]):>7} {int(counts_view[c]):>8} "
              f"{priors_crop[c]:>10.6f} {priors_view[c]:>10.6f} {view_ratio_to_pb[c]:>20.4f}")

    # aluminum_packaging (rarest) called out explicitly per the correction
    alu = 32
    pb = 0
    crop_ratio = counts_crop[pb] / counts_crop[alu]
    view_ratio = counts_view[pb] / counts_view[alu]
    print(f"\naluminum_packaging:plastic_bottle -- crop-level {crop_ratio:.1f}:1, "
          f"view-level {view_ratio:.1f}:1")
    return dict(priors_view=priors_view, log_priors_view=log_priors_view, counts_view=counts_view,
                priors_crop=priors_crop, log_priors_crop=log_priors_crop, counts_crop=counts_crop)


def gate_0c(gt_dict):
    print("\n=== Gate 0c: oracle GT-as-predictions, routed through emit.write_predictions ===")
    ann_bbox = gt_bbox_lookup()
    cm = pd.read_parquet(
        CROP_MANIFEST_PATH,
        columns=["split", "kind", "view_idx", "annotation_id", "image_id", "category_id"],
    )
    rows = cm[(cm["split"] == "val") & (cm["kind"] == "foreground") & (cm["view_idx"] == 0)]

    per_image_counts = rows.groupby("image_id").size()
    print(f"val foreground instances: {len(rows)}; max GT instances in one val image: "
          f"{per_image_counts.max()} (100-cap cannot bind for this gate if <= 100)")

    predictions = []
    for r in rows.itertuples(index=False):
        x, y, w, h = ann_bbox[int(r.annotation_id)]
        predictions.append({
            "image_id": r.image_id, "category_id": int(r.category_id),
            "bbox": [float(x), float(y), float(w), float(h)], "score": 1.0,
        })

    out_path = SCRATCH / "gate_0c_predictions.json"
    emit.write_predictions(predictions, out_path)
    with open(out_path) as f:
        loaded = json.load(f)

    result = evaluate_report(gt_dict, loaded, title="Gate 0c (library call)", show_iou50=True)

    print("\n--- cross-check: same predictions file through evaluate.py's CLI (--iou50-only) ---")
    cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts/evaluate.py"),
         "--predictions", str(out_path), "--iou50-only"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    if cli.returncode != 0:
        print("CLI FAILED, stderr tail:", cli.stderr[-500:])
    cli_ap5095, cli_ap50 = None, None
    for line in cli.stdout.splitlines():
        if line.startswith("macro mAP (all"):
            cli_ap5095 = float(line.split(":")[-1].strip())
        if line.startswith("macro AP@50"):
            cli_ap50 = float(line.split(":")[-1].strip())
    agree_ap5095 = cli_ap5095 is not None and abs(cli_ap5095 - result["macro_map_all"]) < 1e-6
    agree_ap50 = cli_ap50 is not None and abs(cli_ap50 - result["macro_ap50_all"]) < 1e-6
    print(f"AP@[.50:.95]: CLI={cli_ap5095}  library={result['macro_map_all']:.4f}  agree={agree_ap5095}")
    print(f"AP@50       : CLI={cli_ap50}  library={result['macro_ap50_all']:.4f}  agree={agree_ap50}")

    # this session's own bug: everything up to and including the original
    # Part 3 report read macro_map_all (AP@[.50:.95], evaluate.py's default)
    # under the belief it was the competition metric. The competition
    # metric is AP@50 (macro_ap50_all). On EXACT oracle boxes (IoU=1.0 for
    # every prediction against its own GT box) the two must coincide --
    # confirmed here, not assumed, since Part 2/3 do NOT use exact boxes
    # everywhere (val-jitter's perturbed boxes are not IoU=1.0) and must
    # never be assumed equal there.
    equal_5095_and_50 = abs(result["macro_map_all"] - result["macro_ap50_all"]) < 1e-6
    print(f"AP@[.50:.95] == AP@50 on this exact-box gate: {equal_5095_and_50} "
          f"(expected True; oracle boxes are IoU=1.0 so all 10 thresholds pass identically)")

    passed = (abs(result["macro_ap50_all"] - 1.0) < 1e-6 and agree_ap5095 and agree_ap50
              and equal_5095_and_50)
    print(f"\nGATE 0c: {'PASS' if passed else 'FAIL'}  "
          f"(competition metric AP@50 = {result['macro_ap50_all']:.4f})")
    return result, passed


def gate_0d():
    print("\n=== Gate 0d: probe reproduction on val view-0 features ===")
    results = {}
    all_pass = True
    for cfg_name in PROBE_CHECKPOINTS:
        probe = load_probe(cfg_name)
        rows, logits = load_val_view0_rows_and_logits(probe, kind=None)
        y = np.where(
            rows["kind"].to_numpy() == "foreground",
            rows["category_id"].fillna(-1).astype(int).to_numpy(),
            emit.BACKGROUND_INDEX,
        ).astype(int)
        pred = logits.argmax(axis=1)

        val_counts = np.bincount(y, minlength=emit.N_CLASSES)
        classes_ge20 = np.where(val_counts[:emit.N_REAL_CLASSES] >= 20)[0]
        f1_ge20 = f1_score(y, pred, average="macro", labels=list(classes_ge20))

        expected = EXPECTED_F1_GE20[cfg_name]
        dev = f1_ge20 - expected
        passed = abs(dev) <= GATE_0D_TOLERANCE
        all_pass = all_pass and passed
        print(f"  {cfg_name:24s} rep={probe['rep']:16s} preproc={probe['preproc']}  "
              f"F1(>=20)={f1_ge20:.4f}  vs docs={expected:.4f}  signed_dev={dev:+.4f}  "
              f"{'PASS' if passed else 'FAIL'} (tol={GATE_0D_TOLERANCE})")
        results[cfg_name] = dict(f1_ge20=f1_ge20, expected=expected, signed_deviation=dev,
                                  passed=passed)

    print(f"\nGATE 0d: {'PASS' if all_pass else 'FAIL'}")
    return results, all_pass


def get_category_names():
    cm = pd.read_parquet(CROP_MANIFEST_PATH, columns=["category_id", "category_name"])
    return (
        cm.dropna(subset=["category_id"])
        .drop_duplicates(subset="category_id")
        .set_index("category_id")["category_name"]
        .to_dict()
    )


def load_oracle_rows():
    """Val foreground view-0 rows (crop_manifest) with each row's original
    GT bbox attached from train_label.json via annotation_id -- these are
    the oracle detection boxes for Part 2. One row per val instance
    (4,831), foreground only: a perfect detector emits no spurious boxes,
    so background never enters Part 2 -- it enters Part 3, where the
    jitter manifest supplies a per-band background square instead."""
    ann_bbox = gt_bbox_lookup()
    cm = pd.read_parquet(
        CROP_MANIFEST_PATH,
        columns=["view_id", "split", "kind", "view_idx", "annotation_id",
                 "image_id", "category_id"],
    )
    rows = cm[
        (cm["split"] == "val") & (cm["kind"] == "foreground") & (cm["view_idx"] == 0)
    ].reset_index(drop=True)
    bboxes = np.array([ann_bbox[int(a)] for a in rows["annotation_id"]], dtype=np.float64)
    rows = rows.assign(
        bbox_x=bboxes[:, 0], bbox_y=bboxes[:, 1], bbox_w=bboxes[:, 2], bbox_h=bboxes[:, 3],
    )
    return rows


def compute_probe_logits_for_rows(probe, rows):
    """rows must have a 'view_id' column; features are joined by view_id
    against the SAME features directory the row's split/kind imply
    (data/processed/features/ for the main crop_manifest -- this is not
    reused for the val-jitter manifest in Part 3, which has its own
    features directory and its own call site)."""
    feat_idx = pd.read_parquet(FEATURES_DIR / "features_index.parquet")
    raw = np.load(FEATURES_DIR / f"features_{probe['rep']}.npy", mmap_mode="r")
    X = emit.join_features_by_view_id(rows, feat_idx, raw)
    return compute_logits(probe, X)


def emit_predictions(logits, rows, tau, k, beta, forced_group, log_priors, cap=100):
    per_row_dets, p_bg = emit.emit_for_rows(logits, tau, k, beta, forced_group, log_priors)
    image_ids = rows["image_id"].tolist()
    bboxes = list(zip(rows["bbox_x"], rows["bbox_y"], rows["bbox_w"], rows["bbox_h"]))
    predictions, cap_stats = emit.assemble_and_cap(image_ids, bboxes, per_row_dets, cap=cap)
    return predictions, cap_stats, p_bg


PRIMARY_METRIC = "AP@50"  # the competition metric (IoU=0.50 flat). evaluate.py's
# DEFAULT return keys (macro_map_all / macro_map_selection / ap_per_class) are
# AP@[.50:.95] -- NOT the competition metric -- regardless of whether
# show_iou50 was passed. The AP@50-only keys (macro_ap50_all /
# macro_ap50_selection / ap50_per_class) are computed unconditionally by
# evaluate.report() and are what every call site in this file must read.
# score_quiet is the ONLY quiet-scoring entry point specifically so this
# can't be gotten wrong twice: it renames the AP@50 keys to mAP_all /
# mAP_selection / ap_per_class, and NEVER exposes the AP@[.50:.95] keys
# under those names.


def score_quiet(gt_dict, predictions):
    """Scores via evaluate.report() and returns the COMPETITION metric,
    AP@50 (IoU=0.50 only). Swallows the per-class table print (used for
    sweep stages where printing 34 rows per configuration would bury the
    signal), but never swallows which threshold set produced the numbers:
    every caller receives a dict tagged metric='AP@50', and this function
    hard-fails if evaluate.report() ever stops returning the AP@50 keys."""
    raw = evaluate_report(gt_dict, predictions, stream=io.StringIO(), show_iou50=False)
    for key in ("macro_ap50_all", "macro_ap50_selection", "ap50_per_class"):
        if key not in raw:
            raise KeyError(
                f"{key!r} missing from evaluate.report()'s result -- "
                f"cannot compute the competition metric (AP@50)"
            )
    return {
        "metric": PRIMARY_METRIC,
        "mAP_all": raw["macro_ap50_all"],
        "mAP_selection": raw["macro_ap50_selection"],
        "ap_per_class": raw["ap50_per_class"],
        "n_zero_pred_classes": raw["n_zero_pred_classes"],
        "_ap50_95_all_FOR_GATE_0C_CROSSCHECK_ONLY": raw["macro_map_all"],
        "_ap50_95_selection_FOR_GATE_0C_CROSSCHECK_ONLY": raw["macro_map_selection"],
    }


def run_part2(gt_dict):
    print("\n" + "=" * 70)
    print("PART 2 -- ORACLE-BOX RUN")
    print(f"METRIC: {PRIMARY_METRIC} (IoU=0.50 only, the competition metric) -- "
          f"via score_quiet(), never evaluate.py's default AP@[.50:.95]")
    print("=" * 70)

    _, log_priors_view, _ = emit.compute_class_priors(CROP_MANIFEST_PATH, level="view")
    name_by_id = get_category_names()
    rows = load_oracle_rows()

    per_img = rows.groupby("image_id").size()
    print(f"\noracle boxes: {len(rows)} val foreground instances "
          f"(perfect detector -> no spurious/background boxes)")
    print(f"GT instances per val image: median={per_img.median():.1f}  max={int(per_img.max())}  "
          f"n_images_with_>33_instances={int((per_img > 33).sum())}  "
          f"(independently verified against train_label.json directly -- see chat)")

    probe_recommended = load_probe(RECOMMENDED_PROBE)
    logits_recommended = compute_probe_logits_for_rows(probe_recommended, rows)
    print(f"\nstages 2a-2c use {RECOMMENDED_PROBE} only; 2d runs both probes")

    # ------------------------------------------------------------------
    # 2a: k sweep -- report the full marginal curve, not just the winner
    # ------------------------------------------------------------------
    print("\n--- 2a: k sweep (beta=0, tau=0, forced_group=none), cap=100/image ---")
    k_values = [1, 2, 3, 5, 10, 20]
    a_results = {}
    prev_map = None
    print(f"{'k':>3} {'mAP_all(AP50)':>13} {'AP50:95':>9} {'moved?':>7} {'delta':>9} "
          f"{'mAP_sel':>9} {'n_zero_pred':>11} "
          f"{'imgs_capped':>11} {'mean_discard/capped_img':>24} {'max_precap/img':>15}")
    for k in k_values:
        preds, cap_stats, _ = emit_predictions(
            logits_recommended, rows, tau=0.0, k=k, beta=0.0,
            forced_group=set(), log_priors=log_priors_view,
        )
        res = score_quiet(gt_dict, preds)
        delta = res["mAP_all"] - prev_map if prev_map is not None else float("nan")
        mean_discard = (cap_stats["n_detections_dropped"] / cap_stats["n_images_capped"]
                         if cap_stats["n_images_capped"] else 0.0)
        # oracle boxes are IoU=1.0 for every correctly-placed detection, so
        # AP@50 and AP@[.50:.95] should coincide here (Correction item 2) --
        # confirmed per-k, not assumed once, since overlapping GT boxes in
        # the same image could in principle make a wrong-category detection
        # match a DIFFERENT nearby GT box at some thresholds but not others.
        ap5095 = res["_ap50_95_all_FOR_GATE_0C_CROSSCHECK_ONLY"]
        moved = abs(res["mAP_all"] - ap5095) > 1e-6
        print(f"{k:>3} {res['mAP_all']:>13.4f} {ap5095:>9.4f} {'YES' if moved else 'no':>7} "
              f"{delta:>+9.4f} {res['mAP_selection']:>9.4f} "
              f"{res['n_zero_pred_classes']:>11} {cap_stats['n_images_capped']:>11} "
              f"{mean_discard:>24.2f} {cap_stats['max_pre_cap_detections_per_image']:>15}")
        a_results[k] = dict(result=res, cap_stats=cap_stats)
        prev_map = res["mAP_all"]

    chosen_k = k_values[0]
    for i in range(1, len(k_values)):
        prev_k, cur_k = k_values[i - 1], k_values[i]
        gain = a_results[cur_k]["result"]["mAP_all"] - a_results[prev_k]["result"]["mAP_all"]
        if gain >= K_SATURATION_THRESHOLD:
            chosen_k = cur_k
        else:
            break
    print(f"\nchosen k = {chosen_k}  (saturation rule: smallest k such that every larger tested k "
          f"gains < {K_SATURATION_THRESHOLD} macro_mAP_all over its predecessor)")
    print("cap-binding forward-looking note: on oracle boxes the cap barely binds (median 1 "
          "GT instance/image), but max_pre_cap/image scales ~linearly with k here -- once a real "
          "detector emits many boxes/image, that same k multiplies against ALL of them, so this "
          "column is the number to watch, not the images_capped column, which is near-zero here "
          "by construction.")

    print(f"\nNOTE (superseding this run's original 2b-2d): k is not a free parameter once a real "
          f"detector is in front of the cap -- at k=10 tau and forced_group are being tested where "
          f"they have nothing left to promote (top-10 already contains it), which reads as 'no "
          f"effect' but is actually 'not tested at the k where these techniques are designed to "
          f"operate (k=1-3)'. See run_part2_kcoupled() for the corrected sweep across k in "
          f"{{1,2,3,10}}.")

    return dict(rows=rows, name_by_id=name_by_id, log_priors_view=log_priors_view,
                probe_recommended=probe_recommended, logits_recommended=logits_recommended,
                a_results=a_results, chosen_k_2a=chosen_k)


RARE_CLASSES = [16, 17, 18, 23, 30, 31, 32, 33]  # the 8 K=64 rare classes
WHITE_FOAM_CLASSES = sorted({15, 19, 22, 26, 28, 29})
KCOUPLED_K_VALUES = [1, 2, 3, 10]
TAU_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]


def run_part2_kcoupled(gt_dict, rows, name_by_id, log_priors_view):
    """Reruns 2b (tau) and 2c (forced_group) at k in {1,2,3,10} instead of
    only at the oracle-picked k=10 -- at k=10, median-1-instance oracle
    boxes mean top-10 already contains whatever tau/forced-emission would
    promote, so the original run couldn't distinguish 'no effect' from
    'no room left to have an effect'. tau and forced_group are selected
    independently PER k (each k's own best tau, then that k's own best
    forced_group at that tau) -- they are not globally fixed."""
    print("\n" + "=" * 70)
    print(f"METRIC: {PRIMARY_METRIC} (IoU=0.50 only, the competition metric)")
    print("PART 2 RERUN -- tau and forced_group are coupled to k")
    print("=" * 70)

    probes = {name: load_probe(name) for name in PROBE_CHECKPOINTS}
    logits_by_probe = {name: compute_probe_logits_for_rows(p, rows) for name, p in probes.items()}

    # ------------------------------------------------------------------
    # 2b rerun: tau sweep at each k (recommended probe, forced_group=none)
    # ------------------------------------------------------------------
    print(f"\n--- 2b rerun: tau sweep at k in {KCOUPLED_K_VALUES} "
          f"({RECOMMENDED_PROBE}, forced_group=none) ---")
    tau_results = {}
    for k in KCOUPLED_K_VALUES:
        tau_results[k] = {}
        row_str = f"  k={k:<2}"
        for tau in TAU_VALUES:
            preds, _, _ = emit_predictions(
                logits_by_probe[RECOMMENDED_PROBE], rows, tau=tau, k=k, beta=0.0,
                forced_group=set(), log_priors=log_priors_view,
            )
            res = score_quiet(gt_dict, preds)
            tau_results[k][tau] = res
            row_str += f"  tau={tau:.2f}:{res['mAP_all']:.4f}"
        print(row_str)

    best_tau_by_k = {k: max(TAU_VALUES, key=lambda t: tau_results[k][t]["mAP_all"])
                      for k in KCOUPLED_K_VALUES}
    print(f"\nbest tau per k: {best_tau_by_k}")

    print(f"\nper-class AP delta (k's own best tau vs tau=0) for the 8 rare (K=64) classes:")
    header = f"{'id':>3} {'class':<28}" + "".join(f" {'k='+str(k):>10}" for k in KCOUPLED_K_VALUES)
    print(header)
    for c in RARE_CLASSES:
        row = f"{c:>3} {name_by_id[c]:<28}"
        for k in KCOUPLED_K_VALUES:
            bt = best_tau_by_k[k]
            ap0 = tau_results[k][0.0]["ap_per_class"].get(c, -1.0)
            apb = tau_results[k][bt]["ap_per_class"].get(c, -1.0)
            row += f" {apb - ap0:>+10.4f}"
        print(row)

    # ------------------------------------------------------------------
    # 2c rerun: forced_group sweep at each k, at that k's own best tau
    # ------------------------------------------------------------------
    print(f"\n--- 2c rerun: forced_group at k in {KCOUPLED_K_VALUES}, each k's own best tau ---")
    forced_results = {}
    for k in KCOUPLED_K_VALUES:
        bt = best_tau_by_k[k]
        forced_results[k] = {}
        row_str = f"  k={k:<2} tau={bt:.2f}"
        for name, group in FORCED_GROUPS.items():
            preds, _, _ = emit_predictions(
                logits_by_probe[RECOMMENDED_PROBE], rows, tau=bt, k=k, beta=0.0,
                forced_group=group, log_priors=log_priors_view,
            )
            res = score_quiet(gt_dict, preds)
            forced_results[k][name] = res
            row_str += f"  {name}:{res['mAP_all']:.4f}"
        print(row_str)

    best_group_by_k = {k: max(FORCED_GROUPS, key=lambda n: forced_results[k][n]["mAP_all"])
                        for k in KCOUPLED_K_VALUES}
    print(f"\nbest forced_group per k: {best_group_by_k}")

    print(f"\nper-class AP delta (k's chosen group vs none) for the six white-foam classes:")
    header = f"{'id':>3} {'class':<24}" + "".join(f" {'k='+str(k):>10}" for k in KCOUPLED_K_VALUES)
    print(header)
    for c in WHITE_FOAM_CLASSES:
        row = f"{c:>3} {name_by_id[c]:<24}"
        for k in KCOUPLED_K_VALUES:
            g = best_group_by_k[k]
            ap_none = forced_results[k]["none"]["ap_per_class"].get(c, -1.0)
            ap_g = forced_results[k][g]["ap_per_class"].get(c, -1.0)
            row += f" {ap_g - ap_none:>+10.4f}"
        print(row)

    # ------------------------------------------------------------------
    # 3: both probes at each k, at that k's chosen (tau, forced_group)
    # ------------------------------------------------------------------
    print(f"\n--- final table: (k, probe) at each k's chosen (tau, forced_group) ---")
    print(f"{'k':>3} {'probe':<24} {'tau':>5} {'forced_group':<10} {'mAP_all(AP50)':>13} "
          f"{'AP50:95':>9} {'moved?':>7} {'mAP_sel':>9}")
    final = {}
    for k in KCOUPLED_K_VALUES:
        bt = best_tau_by_k[k]
        bg_name = best_group_by_k[k]
        bg = FORCED_GROUPS[bg_name]
        for probe_name in PROBE_CHECKPOINTS:
            preds, cap_stats, _ = emit_predictions(
                logits_by_probe[probe_name], rows, tau=bt, k=k, beta=0.0,
                forced_group=bg, log_priors=log_priors_view,
            )
            res = score_quiet(gt_dict, preds)
            final[(k, probe_name)] = dict(result=res, cap_stats=cap_stats,
                                           tau=bt, forced_group=bg_name)
            ap5095 = res["_ap50_95_all_FOR_GATE_0C_CROSSCHECK_ONLY"]
            moved = abs(res["mAP_all"] - ap5095) > 1e-6
            print(f"{k:>3} {probe_name:<24} {bt:>5.2f} {bg_name:<10} "
                  f"{res['mAP_all']:>13.4f} {ap5095:>9.4f} {'YES' if moved else 'no':>7} "
                  f"{res['mAP_selection']:>9.4f}")

    return dict(best_tau_by_k=best_tau_by_k, best_group_by_k=best_group_by_k, final=final,
                logits_by_probe=logits_by_probe)


VALJITTER_FEATURES_DIR = ROOT / "data/processed/features_valjitter"
VALJITTER_MANIFEST_PATH = ROOT / "configs/val_jitter_manifest.parquet"
DIAGNOSTIC_BAND = 6  # sub-0.5-IoU: false positives regardless of predicted class, never tune on it
BETA_SWEEP_BANDS = (4, 5, 6)
BETA_VALUES = (0.0, 0.5, 1.0)


def build_band_rows(vj_full, band_idx):
    """rows for one band (1-6) of val_jitter_manifest, BOTH kinds, with a
    bbox_x/y/w/h column set per src.emit's conventions: foreground uses
    the band's PERTURBED box (sim_bbox_*); background has no real bbox, so
    uses emit.background_box_from_square on the crop's own square
    (Correction 4: box_side = square_side / context_scale, not the full
    padded square)."""
    rows = vj_full[vj_full["band_idx"] == band_idx].reset_index(drop=True)
    is_fg = (rows["kind"] == "foreground").to_numpy()

    bbox_x = np.empty(len(rows)); bbox_y = np.empty(len(rows))
    bbox_w = np.empty(len(rows)); bbox_h = np.empty(len(rows))

    fg_idx = np.where(is_fg)[0]
    bbox_x[fg_idx] = rows["sim_bbox_x"].to_numpy()[fg_idx]
    bbox_y[fg_idx] = rows["sim_bbox_y"].to_numpy()[fg_idx]
    bbox_w[fg_idx] = rows["sim_bbox_w"].to_numpy()[fg_idx]
    bbox_h[fg_idx] = rows["sim_bbox_h"].to_numpy()[fg_idx]

    bg_idx = np.where(~is_fg)[0]
    cx = rows["square_cx"].to_numpy()[bg_idx].astype(np.float64)
    cy = rows["square_cy"].to_numpy()[bg_idx].astype(np.float64)
    side = rows["square_side"].to_numpy()[bg_idx].astype(np.float64)
    bx, by, bw, bh = emit.background_box_from_square(cx, cy, side)
    bbox_x[bg_idx] = bx; bbox_y[bg_idx] = by; bbox_w[bg_idx] = bw; bbox_h[bg_idx] = bh

    return rows.assign(bbox_x=bbox_x, bbox_y=bbox_y, bbox_w=bbox_w, bbox_h=bbox_h)


def compute_probe_logits_for_valjitter_rows(probe, rows, feat_idx_cache, raw_cache):
    key = probe["rep"]
    if key not in raw_cache:
        raw_cache[key] = np.load(VALJITTER_FEATURES_DIR / f"features_{key}.npy", mmap_mode="r")
    X = emit.join_features_by_view_id(rows, feat_idx_cache, raw_cache[key])
    return compute_logits(probe, X)


def score_band(gt_dict, probe, rows, tau, k, beta, forced_group, log_priors,
               feat_idx_cache, raw_cache, include_background=True):
    if not include_background:
        rows = rows[rows["kind"] == "foreground"].reset_index(drop=True)
    logits = compute_probe_logits_for_valjitter_rows(probe, rows, feat_idx_cache, raw_cache)
    preds, cap_stats, p_bg = emit_predictions(logits, rows, tau, k, beta, forced_group, log_priors)
    res = score_quiet(gt_dict, preds)
    mean_achieved_iou = rows.loc[rows["kind"] == "foreground", "achieved_iou"].mean()
    return res, cap_stats, mean_achieved_iou


def run_part3(gt_dict, probe_names, kcoupled, log_priors_view):
    """kcoupled: the dict returned by run_part2_kcoupled -- supplies each
    k's chosen (tau, forced_group), tuned on oracle boxes in Part 2, and
    carried over unchanged here (not re-tuned per probe)."""
    print("\n" + "=" * 70)
    print("PART 3 -- JITTER-BAND CURVE")
    print(f"METRIC: {PRIMARY_METRIC} (IoU=0.50 only, the competition metric) -- "
          f"a box below IoU 0.5 scores as a false positive regardless of predicted class; "
          f"a box AT OR ABOVE IoU 0.5 scores as a full match at this metric regardless of "
          f"how much higher its IoU is (unlike AP@[.50:.95], which partially credits IoU "
          f"above 0.5 too). Bands 1-5 target IoU lower bounds of 0.95/0.85/0.75/0.65/0.55 -- "
          f"all >= 0.5 by construction -- only band 6 ([0.45,0.55]) straddles the 0.5 "
          f"threshold row-by-row. Expected shape under AP@50: roughly flat across bands 1-5, "
          f"collapsing only at band 6.")
    print("=" * 70)

    vj_full = pd.read_parquet(VALJITTER_MANIFEST_PATH)
    feat_idx_cache = pd.read_parquet(VALJITTER_FEATURES_DIR / "features_index.parquet")
    raw_cache = {}
    band_rows = {b: build_band_rows(vj_full, b) for b in range(1, 7)}

    probes = {name: load_probe(name) for name in probe_names}
    best_tau_by_k = kcoupled["best_tau_by_k"]
    best_group_by_k = kcoupled["best_group_by_k"]

    band_results = {}  # (probe, k, band, with_bg) -> (res, cap_stats, mean_iou)
    for probe_name in probe_names:
        probe = probes[probe_name]
        for k in (3, 10):
            tau = best_tau_by_k[k]
            forced_group = FORCED_GROUPS[best_group_by_k[k]]
            print(f"\n--- {probe_name}, k={k} (tau={tau}, forced_group={best_group_by_k[k]}), "
                  f"beta=0 ---")
            print(f"{'band':>4} {'mean_iou':>9} {'mAP_all(+bg)':>13} {'mAP_all(-bg)':>13} "
                  f"{'imgs_capped(+bg)':>17}")
            for band in range(1, 7):
                res_with, cap_with, mean_iou = score_band(
                    gt_dict, probe, band_rows[band], tau, k, 0.0, forced_group, log_priors_view,
                    feat_idx_cache, raw_cache, include_background=True)
                res_without, cap_without, _ = score_band(
                    gt_dict, probe, band_rows[band], tau, k, 0.0, forced_group, log_priors_view,
                    feat_idx_cache, raw_cache, include_background=False)
                tag = "  (diagnostic, IoU<0.5)" if band == DIAGNOSTIC_BAND else ""
                print(f"{band:>4} {mean_iou:>9.4f} {res_with['mAP_all']:>13.4f} "
                      f"{res_without['mAP_all']:>13.4f} {cap_with['n_images_capped']:>17}{tag}")
                band_results[(probe_name, k, band, True)] = (res_with, cap_with, mean_iou)
                band_results[(probe_name, k, band, False)] = (res_without, cap_without, mean_iou)

    # ------------------------------------------------------------------
    # does k interact with box quality, now that localization noise (the
    # AP@[.50:.95] bug) is removed? A constant k10-k3 delta across bands
    # means k is set purely by the detection cap; a delta that GROWS as
    # IoU falls means extra hypotheses buy more when the crop is worse.
    # ------------------------------------------------------------------
    print("\n--- k=10 minus k=3, per band, per probe (+bg) ---")
    print(f"{'probe':<24} " + " ".join(f"band{b}" for b in range(1, 7)))
    for probe_name in probe_names:
        deltas = [band_results[(probe_name, 10, b, True)][0]["mAP_all"]
                  - band_results[(probe_name, 3, b, True)][0]["mAP_all"] for b in range(1, 7)]
        print(f"{probe_name:<24} " + " ".join(f"{d:+.4f}" for d in deltas))

    # ------------------------------------------------------------------
    # pooled minus meanpool, per band, per k -- the comparison that
    # decides whether pooled's expand-only low-IoU robustness argument
    # (session 3) actually pays off once localization noise is removed
    # and low-IoU bands are worth full (not near-zero) weight.
    # ------------------------------------------------------------------
    if "siglip2_pooled__P2" in probe_names and "siglip2_meanpool__P3" in probe_names:
        print("\n--- siglip2_pooled__P2 MINUS siglip2_meanpool__P3, per band, per k (+bg) ---")
        print("(positive = pooled leads; negative = meanpool leads)")
        for k in (3, 10):
            deltas = [band_results[("siglip2_pooled__P2", k, b, True)][0]["mAP_all"]
                      - band_results[("siglip2_meanpool__P3", k, b, True)][0]["mAP_all"]
                      for b in range(1, 7)]
            print(f"k={k:<3} " + " ".join(f"band{b}:{d:+.4f}" for b, d in zip(range(1, 7), deltas)))
    else:
        print(f"\nonly {probe_names} ran in Part 3 -- pooled-vs-meanpool per-band "
              f"comparison skipped (need both probes)")

    # ------------------------------------------------------------------
    # beta sweep on bands 4-6 only, WITH background rows (that's where the
    # (1-p_bg)**beta multiplier actually has something to act on)
    # ------------------------------------------------------------------
    beta_results = {}  # (probe, k) -> {band: {beta: res}}
    tau_recheck = {}
    for probe_name in probe_names:
        probe = probes[probe_name]
        for k in (3, 10):
            tau = best_tau_by_k[k]
            forced_group = FORCED_GROUPS[best_group_by_k[k]]
            print(f"\n--- beta sweep, {probe_name}, k={k}, tau={tau}, "
                  f"forced_group={best_group_by_k[k]}, bands {BETA_SWEEP_BANDS} (band {DIAGNOSTIC_BAND} diagnostic) ---")
            beta_results[(probe_name, k)] = {}
            per_beta_avg = {}
            for beta in BETA_VALUES:
                row_str = f"  beta={beta:.1f}"
                per_band = {}
                for band in BETA_SWEEP_BANDS:
                    res, _, _ = score_band(gt_dict, probe, band_rows[band], tau, k, beta,
                                            forced_group, log_priors_view, feat_idx_cache, raw_cache,
                                            include_background=True)
                    per_band[band] = res["mAP_all"]
                    row_str += f"  band{band}:{res['mAP_all']:.4f}"
                beta_results[(probe_name, k)][beta] = per_band
                tunable_avg = (per_band[4] + per_band[5]) / 2.0  # exclude diagnostic band 6 from selection
                per_beta_avg[beta] = tunable_avg
                row_str += f"  (avg bands 4-5={tunable_avg:.4f})"
                print(row_str)
            chosen_beta = max(BETA_VALUES, key=lambda b: per_beta_avg[b])
            print(f"  chosen beta = {chosen_beta} (best avg macro_mAP_all over bands 4-5, "
                  f"band {DIAGNOSTIC_BAND} excluded from selection)")

            # tau recheck at chosen beta: the two tau values adjacent to
            # this k's previously-chosen tau, re-evaluated at chosen_beta
            tau_idx = TAU_VALUES.index(tau)
            neighbors = [TAU_VALUES[i] for i in (tau_idx - 1, tau_idx + 1) if 0 <= i < len(TAU_VALUES)]
            print(f"  tau recheck at beta={chosen_beta}: previous tau={tau}, neighbors={neighbors}")
            recheck_scores = {tau: per_beta_avg[chosen_beta]}
            for nb in neighbors:
                row_avgs = []
                for band in (4, 5):
                    res, _, _ = score_band(gt_dict, probe, band_rows[band], nb, k, chosen_beta,
                                            forced_group, log_priors_view, feat_idx_cache, raw_cache,
                                            include_background=True)
                    row_avgs.append(res["mAP_all"])
                recheck_scores[nb] = sum(row_avgs) / len(row_avgs)
            best_after_recheck = max(recheck_scores, key=lambda t: recheck_scores[t])
            moved = best_after_recheck != tau
            print(f"  recheck scores (avg bands 4-5): {recheck_scores}")
            print(f"  optimum {'MOVED to tau=' + str(best_after_recheck) if moved else 'did NOT move'} "
                  f"after fixing beta={chosen_beta}")
            tau_recheck[(probe_name, k)] = dict(chosen_beta=chosen_beta, neighbors=neighbors,
                                                 recheck_scores=recheck_scores, moved=moved,
                                                 best_after_recheck=best_after_recheck)

    return dict(band_results=band_results, beta_results=beta_results, tau_recheck=tau_recheck)


def main():
    print("Loading val GT via scripts/evaluate.py::load_val_gt ...")
    gt_dict = load_val_gt()
    print(f"val subset: {len(gt_dict['images'])} images, "
          f"{len(gt_dict['annotations'])} annotations, {len(gt_dict['categories'])} classes")

    priors = report_priors()

    res_0c, pass_0c = gate_0c(gt_dict)
    res_0d, pass_0d = gate_0d()

    print("\n" + "=" * 70)
    print(f"Gate 0c: {'PASS' if pass_0c else 'FAIL'}  (AP@50={res_0c['macro_ap50_all']:.4f})")
    print(f"Gate 0d: {'PASS' if pass_0d else 'FAIL'}")
    for cfg_name, r in res_0d.items():
        print(f"  {cfg_name}: F1(>=20)={r['f1_ge20']:.4f} signed_dev={r['signed_deviation']:+.4f}")

    if not (pass_0c and pass_0d):
        print("\nSTOP: a Part 0 gate FAILED. Not proceeding to Part 2.")
        sys.exit(1)

    part2 = run_part2(gt_dict)
    kcoupled = run_part2_kcoupled(gt_dict, part2["rows"], part2["name_by_id"], part2["log_priors_view"])

    # decide which probe(s) Part 3 runs: siglip2_pooled__P2 unless the
    # rerun shows meanpool leading at a LOW k (1, 2, or 3) -- the whole
    # point of the rerun is that low-k is where the pooled-vs-meanpool
    # top-3 argument is actually exercised, not averaged away at k=10.
    low_k_meanpool_leads = any(
        kcoupled["final"][(k, "siglip2_meanpool__P3")]["result"]["mAP_all"]
        > kcoupled["final"][(k, "siglip2_pooled__P2")]["result"]["mAP_all"]
        for k in (1, 2, 3)
    )
    if low_k_meanpool_leads:
        part3_probes = ["siglip2_pooled__P2", "siglip2_meanpool__P3"]
        print("\nPart 2 rerun shows siglip2_meanpool__P3 leading at some low k -- "
              "running Part 3 for BOTH probes.")
    else:
        part3_probes = ["siglip2_pooled__P2"]
        print("\nPart 2 rerun confirms siglip2_pooled__P2 at low k -- "
              "running Part 3 for siglip2_pooled__P2 only.")

    part3 = run_part3(gt_dict, part3_probes, kcoupled, part2["log_priors_view"])

    print("\nPart 3 complete. Stopping here per session instructions (Part 4 not yet implemented).")
    return dict(part2=part2, kcoupled=kcoupled, part3=part3)


if __name__ == "__main__":
    main()
