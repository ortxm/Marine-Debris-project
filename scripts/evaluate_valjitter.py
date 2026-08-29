"""
Phase 1d -- full val-jitter robustness evaluation.

Uses the frozen Gate A probes (data/processed/gate_a_probes/*.pt) UNCHANGED
-- trained on jittered TRAIN views, never retrained on jittered val (that
would be leakage). Runs each probe once over all 40915 val-jitter rows
(identity band 0 + bands 1-6), preprocessed with the same frozen
configs/feature_preprocessing.npz stats Gate A used.

For each config, reports (all bullets stratified 3 ways: pooled,
shrink-only draw_scale<1, expand-only draw_scale>1 -- identity/band 0 has
no shrink/expand split, it's the un-jittered control):
  - macro F1(>=20) per band, as a curve
  - macro top-3 (background logit excluded before ranking) per band
  - per-class F1 at band 5 ([0.55,0.65]) vs identity, sorted by degradation
  - background precision/recall per band, with and without contaminated=True
    rows excluded (the manifest records 0 contaminated rows across every
    band, so these two numbers are expected to be identical -- reported
    anyway, per spec, rather than assumed)
  - white-foam-group top-1/top-3 per band, CORRECTED membership
    {15,19,22,26,28,29}

Band [0.45,0.55] (band 6) is diagnostic only (sub-0.5-IoU boxes score as
false positives regardless of predicted class) -- kept for the trend, not
used for config choice.

Read-only on data/raw/, configs/*, data/processed/features_valjitter/,
data/processed/gate_a_probes/. Writes
data/processed/valjitter_eval_results.json (gitignored, not committed).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_preprocessing import apply_preprocessing  # noqa: E402

VJ_DIR = ROOT / "data/processed/features_valjitter"
GATE_A_DIR = ROOT / "data/processed/gate_a_probes"
ORIG_FEATURES_DIR = ROOT / "data/processed/features"
OUT_JSON = ROOT / "data/processed/valjitter_eval_results.json"

N_REAL_CLASSES = 34
BACKGROUND_LABEL = 34
N_CLASSES = 35

GATE_A_CHECKPOINTS = {
    "siglip2_pooled__P2": "siglip2_pooled__P2__lr0.0003.pt",
    "siglip2_meanpool__P3": "siglip2_meanpool__P3__lr0.001.pt",
    "eva02_meanpool__P4": "eva02_meanpool__P4__lr0.0003.pt",
}

WHITE_FOAM_GROUP = {15, 19, 22, 26, 28, 29}  # fishing_buoy_float, other, foam_buoy_float,
                                              # anthropogenic_fragment, soft_float, foam_container

BAND_LABELS = {
    0: "identity", 1: "[0.95,1.0]", 2: "[0.85,0.95]", 3: "[0.75,0.85]",
    4: "[0.65,0.75]", 5: "[0.55,0.65]", 6: "[0.45,0.55]",
}


def log(msg):
    print(msg, flush=True)


def macro_f1_ge20(y_true, y_pred, classes_ge20):
    return float(f1_score(y_true, y_pred, average="macro", labels=list(classes_ge20)))


def macro_top3_excl_bg(logits_real34, y_true, is_fg, classes_ge20):
    """top-3 among the 34 real classes (background logit excluded from
    ranking), hit-rate averaged per class over classes_ge20, evaluated only
    on rows whose TRUE label is a real class (background has no top-3
    membership concept)."""
    fg_mask = is_fg
    if fg_mask.sum() == 0:
        return float("nan")
    top3 = logits_real34[fg_mask].topk(3, dim=1).indices.numpy()
    y_fg = y_true[fg_mask]
    hit = (top3 == y_fg[:, None]).any(axis=1)
    per_class = []
    for c in classes_ge20:
        m = y_fg == c
        if m.sum() > 0:
            per_class.append(hit[m].mean())
    return float(np.mean(per_class)) if per_class else float("nan")


def per_class_f1(y_true, y_pred, classes):
    """per-class F1, NaN for classes absent from y_true in this subset."""
    out = {}
    f1s = f1_score(y_true, y_pred, average=None, labels=list(classes), zero_division=0)
    for c, f1 in zip(classes, f1s):
        out[int(c)] = float(f1) if (y_true == c).sum() > 0 else float("nan")
    return out


def bg_precision_recall(y_true, y_pred):
    if len(y_true) == 0:
        return float("nan"), float("nan")
    p = precision_score(y_true == BACKGROUND_LABEL, y_pred == BACKGROUND_LABEL, zero_division=0)
    r = recall_score(y_true == BACKGROUND_LABEL, y_pred == BACKGROUND_LABEL, zero_division=0)
    return float(p), float(r)


def white_foam_metrics(y_true, y_pred_top1, logits_real34, is_fg):
    group_mask = np.isin(y_true, list(WHITE_FOAM_GROUP)) & is_fg
    if group_mask.sum() == 0:
        return float("nan"), float("nan"), 0
    top1_hit = np.isin(y_pred_top1[group_mask], list(WHITE_FOAM_GROUP)).mean()
    top3 = logits_real34[group_mask].topk(3, dim=1).indices.numpy()
    top3_hit = np.array([np.isin(row, list(WHITE_FOAM_GROUP)).any() for row in top3]).mean()
    return float(top1_hit), float(top3_hit), int(group_mask.sum())


def band_stratum_metrics(y_true, y_pred, logits_real34, is_fg, contaminated,
                          classes_ge20):
    f1 = macro_f1_ge20(y_true, y_pred, classes_ge20)
    top3 = macro_top3_excl_bg(logits_real34, y_true, is_fg, classes_ge20)
    bg_p, bg_r = bg_precision_recall(y_true, y_pred)
    non_contam = ~contaminated
    bg_p_nc, bg_r_nc = bg_precision_recall(y_true[non_contam], y_pred[non_contam])
    wf_top1, wf_top3, wf_n = white_foam_metrics(y_true, y_pred, logits_real34, is_fg)
    return dict(
        n=len(y_true), n_fg=int(is_fg.sum()), n_bg=int((~is_fg).sum()),
        n_contaminated=int(contaminated.sum()),
        f1_ge20=f1, macro_top3_ge20=top3,
        bg_precision=bg_p, bg_recall=bg_r,
        bg_precision_noncontam=bg_p_nc, bg_recall_noncontam=bg_r_nc,
        white_foam_top1=wf_top1, white_foam_top3=wf_top3, white_foam_n=wf_n,
    )


def main():
    log("loading manifest + feature index")
    manifest = pd.read_parquet(ROOT / "configs/val_jitter_manifest.parquet")
    fi_vj = pd.read_parquet(VJ_DIR / "features_index.parquet").reset_index()
    fi_vj = fi_vj.rename(columns={"index": "vj_row"})
    df = manifest.merge(fi_vj[["view_id", "vj_row"]], on="view_id", how="inner")
    assert len(df) == 40915
    df = df.sort_values("vj_row").reset_index(drop=True)

    is_fg_all = (df["kind"].values == "foreground")
    y_true_all = np.where(is_fg_all, df["category_id"].fillna(-1).astype(int).values,
                           BACKGROUND_LABEL).astype(np.int64)
    contaminated_all = df["contaminated"].fillna(False).values.astype(bool)
    draw_scale_all = df["draw_scale"].values
    band_idx_all = df["band_idx"].values
    vj_row_all = df["vj_row"].values

    # classes_ge20 -- fixed, defined from the ORIGINAL val class distribution
    # (same population as this manifest's identity band, just recomputed
    # from the source-of-truth original index for consistency with Gate A)
    fi_orig = pd.read_parquet(ORIG_FEATURES_DIR / "features_index.parquet")
    val_orig = fi_orig[fi_orig["split"] == "val"]
    label_orig = np.where(val_orig["kind"].values == "foreground",
                           val_orig["category_id"].fillna(-1).astype(int).values,
                           BACKGROUND_LABEL).astype(np.int64)
    val_class_counts = np.bincount(label_orig, minlength=N_CLASSES)
    classes_ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]
    log(f"classes_ge20 (n={len(classes_ge20)}): {list(classes_ge20)}")

    all_results = {}
    per_class_degradation = {}

    for cfg_name, ckpt_file in GATE_A_CHECKPOINTS.items():
        log(f"\n=== {cfg_name} ===")
        ckpt = torch.load(GATE_A_DIR / ckpt_file, map_location="cpu")
        rep, preproc = ckpt["rep"], ckpt["preproc"]

        X_raw = np.load(VJ_DIR / f"features_{rep}.npy", mmap_mode="r")[vj_row_all]
        X_raw_t = torch.from_numpy(np.asarray(X_raw, dtype=np.float32))
        X_proc = apply_preprocessing(preproc, rep, X_raw_t, device="cpu")

        model = nn.Linear(X_proc.shape[1], N_CLASSES)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(X_proc)
        logits_real34 = logits[:, :N_REAL_CLASSES]
        pred_top1_all = logits.argmax(dim=1).numpy()

        cfg_results = {}
        for band in range(7):
            band_mask = band_idx_all == band
            strata = {"pooled": np.ones(band_mask.sum(), dtype=bool)}
            if band != 0:
                scale_b = draw_scale_all[band_mask]
                strata["shrink"] = scale_b < 1.0
                strata["expand"] = scale_b > 1.0

            y_b = y_true_all[band_mask]
            pred_b = pred_top1_all[band_mask]
            logits_b = logits_real34[band_mask]
            is_fg_b = is_fg_all[band_mask]
            contam_b = contaminated_all[band_mask]

            band_out = {}
            for stratum_name, smask in strata.items():
                band_out[stratum_name] = band_stratum_metrics(
                    y_b[smask], pred_b[smask], logits_b[smask], is_fg_b[smask],
                    contam_b[smask], classes_ge20)
            cfg_results[band] = band_out

            f1p = band_out["pooled"]["f1_ge20"]
            log(f"  band {band} ({BAND_LABELS[band]:12s}) pooled F1(>=20)={f1p:.4f}"
                + (f"  shrink={band_out['shrink']['f1_ge20']:.4f} "
                   f"expand={band_out['expand']['f1_ge20']:.4f}" if band != 0 else ""))

        all_results[cfg_name] = cfg_results

        # per-class F1: band 5 (pooled/shrink/expand) vs identity, sorted by degradation
        id_mask = band_idx_all == 0
        y_id, pred_id = y_true_all[id_mask], pred_top1_all[id_mask]
        f1_id = per_class_f1(y_id, pred_id, range(N_REAL_CLASSES))

        deg_by_stratum = {}
        b5_mask = band_idx_all == 5
        y_b5, pred_b5 = y_true_all[b5_mask], pred_top1_all[b5_mask]
        scale_b5 = draw_scale_all[b5_mask]
        for stratum_name, smask in {
            "pooled": np.ones(b5_mask.sum(), dtype=bool),
            "shrink": scale_b5 < 1.0, "expand": scale_b5 > 1.0,
        }.items():
            f1_b5 = per_class_f1(y_b5[smask], pred_b5[smask], range(N_REAL_CLASSES))
            deg = {c: (f1_id[c] - f1_b5[c]) for c in range(N_REAL_CLASSES)
                   if not (np.isnan(f1_id[c]) or np.isnan(f1_b5[c]))}
            deg_sorted = sorted(deg.items(), key=lambda kv: kv[1], reverse=True)
            deg_by_stratum[stratum_name] = dict(
                f1_identity=f1_id, f1_band5=f1_b5,
                degradation_sorted=[(int(c), float(d)) for c, d in deg_sorted],
            )
        per_class_degradation[cfg_name] = deg_by_stratum

        log(f"  top-5 degrading classes at band5 [0.55,0.65] pooled vs identity:")
        for c, d in deg_by_stratum["pooled"]["degradation_sorted"][:5]:
            log(f"    class {c}: id={f1_id[c]:.4f} band5={deg_by_stratum['pooled']['f1_band5'][c]:.4f} degrad={d:+.4f}")

        del X_proc, X_raw_t, logits

    out = dict(
        classes_ge20=[int(c) for c in classes_ge20],
        band_labels=BAND_LABELS,
        results=all_results,
        per_class_degradation=per_class_degradation,
    )
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    log(f"\nWrote full results to {OUT_JSON}")


if __name__ == "__main__":
    main()
