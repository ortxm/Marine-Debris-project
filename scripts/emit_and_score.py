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
K_SATURATION_THRESHOLD = 0.0005  # marginal macro_map_all gain below this = saturated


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

    result = evaluate_report(gt_dict, loaded, title="Gate 0c (library call)", show_iou50=False)

    print("\n--- cross-check: same predictions file through evaluate.py's CLI ---")
    cli = subprocess.run(
        [sys.executable, str(ROOT / "scripts/evaluate.py"),
         "--predictions", str(out_path)],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    print(cli.stdout[-1500:])
    if cli.returncode != 0:
        print("CLI STDERR:", cli.stderr[-1500:])
    cli_macro = None
    for line in cli.stdout.splitlines():
        if line.startswith("macro mAP (all"):
            cli_macro = float(line.split(":")[-1].strip())
    agree = cli_macro is not None and abs(cli_macro - result["macro_map_all"]) < 1e-6
    print(f"CLI macro_map_all={cli_macro}  library macro_map_all={result['macro_map_all']}  "
          f"agree={agree}")

    passed = abs(result["macro_map_all"] - 1.0) < 1e-6 and agree
    print(f"\nGATE 0c: {'PASS' if passed else 'FAIL'}")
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


def score_quiet(gt_dict, predictions):
    """Scores via the same evaluate.report() path as everything else, but
    swallows the per-class table -- used for sweep stages where printing
    34 rows per configuration would bury the signal."""
    return evaluate_report(gt_dict, predictions, stream=io.StringIO(), show_iou50=False)


def run_part2(gt_dict):
    print("\n" + "=" * 70)
    print("PART 2 -- ORACLE-BOX RUN")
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
    print(f"{'k':>3} {'mAP_all':>9} {'delta':>9} {'mAP_sel':>9} {'n_zero_pred':>11} "
          f"{'imgs_capped':>11} {'mean_discard/capped_img':>24} {'max_precap/img':>15}")
    for k in k_values:
        preds, cap_stats, _ = emit_predictions(
            logits_recommended, rows, tau=0.0, k=k, beta=0.0,
            forced_group=set(), log_priors=log_priors_view,
        )
        res = score_quiet(gt_dict, preds)
        delta = res["macro_map_all"] - prev_map if prev_map is not None else float("nan")
        mean_discard = (cap_stats["n_detections_dropped"] / cap_stats["n_images_capped"]
                         if cap_stats["n_images_capped"] else 0.0)
        print(f"{k:>3} {res['macro_map_all']:>9.4f} {delta:>+9.4f} {res['macro_map_selection']:>9.4f} "
              f"{res['n_zero_pred_classes']:>11} {cap_stats['n_images_capped']:>11} "
              f"{mean_discard:>24.2f} {cap_stats['max_pre_cap_detections_per_image']:>15}")
        a_results[k] = dict(result=res, cap_stats=cap_stats)
        prev_map = res["macro_map_all"]

    chosen_k = k_values[0]
    for i in range(1, len(k_values)):
        prev_k, cur_k = k_values[i - 1], k_values[i]
        gain = a_results[cur_k]["result"]["macro_map_all"] - a_results[prev_k]["result"]["macro_map_all"]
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

    # ------------------------------------------------------------------
    # 2b: tau sweep at chosen k
    # ------------------------------------------------------------------
    print(f"\n--- 2b: tau sweep at k={chosen_k} (beta=0, forced_group=none, view-level priors) ---")
    tau_values = [0.0, 0.25, 0.5, 0.75, 1.0]
    b_results = {}
    print(f"{'tau':>5} {'mAP_all':>9} {'mAP_sel':>9} {'n_zero_pred':>11}")
    for tau in tau_values:
        preds, cap_stats, _ = emit_predictions(
            logits_recommended, rows, tau=tau, k=chosen_k, beta=0.0,
            forced_group=set(), log_priors=log_priors_view,
        )
        res = score_quiet(gt_dict, preds)
        print(f"{tau:>5.2f} {res['macro_map_all']:>9.4f} {res['macro_map_selection']:>9.4f} "
              f"{res['n_zero_pred_classes']:>11}")
        b_results[tau] = res
    chosen_tau = max(tau_values, key=lambda t: b_results[t]["macro_map_all"])
    print(f"\nchosen tau = {chosen_tau}  (best macro_mAP_all)")

    # ------------------------------------------------------------------
    # 2c: forced group at chosen (k, tau)
    # ------------------------------------------------------------------
    print(f"\n--- 2c: forced_group at k={chosen_k}, tau={chosen_tau} (beta=0) ---")
    affected = sorted({15, 22, 26, 28, 29, 19})
    c_results = {}
    for name, group in FORCED_GROUPS.items():
        preds, cap_stats, _ = emit_predictions(
            logits_recommended, rows, tau=chosen_tau, k=chosen_k, beta=0.0,
            forced_group=group, log_priors=log_priors_view,
        )
        res = score_quiet(gt_dict, preds)
        c_results[name] = dict(result=res, cap_stats=cap_stats)
        print(f"{name:>8} group={sorted(group) if group else '{}'}  "
              f"mAP_all={res['macro_map_all']:.4f}  mAP_sel={res['macro_map_selection']:.4f}  "
              f"imgs_capped={cap_stats['n_images_capped']}")

    print("\nper-class AP delta for the six white-foam-group classes (vs forced_group=none):")
    print(f"{'id':>3} {'class':<24} {'AP_none':>9} {'AP_old4':>9} {'AP_new6':>9} "
          f"{'d_old4':>8} {'d_new6':>8}")
    for c in affected:
        ap_none = c_results["none"]["result"]["ap_per_class"].get(c, -1.0)
        ap_old = c_results["old_4"]["result"]["ap_per_class"].get(c, -1.0)
        ap_new = c_results["new_6"]["result"]["ap_per_class"].get(c, -1.0)
        print(f"{c:>3} {name_by_id[c]:<24} {ap_none:>9.4f} {ap_old:>9.4f} {ap_new:>9.4f} "
              f"{ap_old - ap_none:>+8.4f} {ap_new - ap_none:>+8.4f}")

    chosen_group_name = max(c_results, key=lambda n: c_results[n]["result"]["macro_map_all"])
    chosen_group = FORCED_GROUPS[chosen_group_name]
    print(f"\nchosen forced_group = {chosen_group_name} {sorted(chosen_group)}  (best macro_mAP_all)")

    # ------------------------------------------------------------------
    # 2d: final config, both probes, full per-class table
    # ------------------------------------------------------------------
    print(f"\n--- 2d: final config (k={chosen_k}, tau={chosen_tau}, "
          f"forced_group={chosen_group_name}) on both probes ---")
    final_results = {}
    for cfg_name in PROBE_CHECKPOINTS:
        if cfg_name == RECOMMENDED_PROBE:
            p, lg = probe_recommended, logits_recommended
        else:
            p = load_probe(cfg_name)
            lg = compute_probe_logits_for_rows(p, rows)
        preds, cap_stats, _ = emit_predictions(
            lg, rows, tau=chosen_tau, k=chosen_k, beta=0.0,
            forced_group=chosen_group, log_priors=log_priors_view,
        )
        res = evaluate_report(gt_dict, preds, title=f"Part 2d final: {cfg_name}",
                               stream=sys.stdout, show_iou50=False)
        final_results[cfg_name] = dict(result=res, cap_stats=cap_stats)
        print(f"cap stats for {cfg_name}: {cap_stats}")

    return dict(k=chosen_k, tau=chosen_tau, forced_group=chosen_group_name,
                a=a_results, b=b_results, c=c_results, d=final_results)


def main():
    print("Loading val GT via scripts/evaluate.py::load_val_gt ...")
    gt_dict = load_val_gt()
    print(f"val subset: {len(gt_dict['images'])} images, "
          f"{len(gt_dict['annotations'])} annotations, {len(gt_dict['categories'])} classes")

    priors = report_priors()

    res_0c, pass_0c = gate_0c(gt_dict)
    res_0d, pass_0d = gate_0d()

    print("\n" + "=" * 70)
    print(f"Gate 0c: {'PASS' if pass_0c else 'FAIL'}  (macro_map_all={res_0c['macro_map_all']:.4f})")
    print(f"Gate 0d: {'PASS' if pass_0d else 'FAIL'}")
    for cfg_name, r in res_0d.items():
        print(f"  {cfg_name}: F1(>=20)={r['f1_ge20']:.4f} signed_dev={r['signed_deviation']:+.4f}")

    if not (pass_0c and pass_0d):
        print("\nSTOP: a Part 0 gate FAILED. Not proceeding to Part 2.")
        sys.exit(1)

    part2 = run_part2(gt_dict)

    print("\nPart 2 complete. Stopping here per session instructions "
          "(Part 3/4 not yet implemented).")
    return part2


if __name__ == "__main__":
    main()
