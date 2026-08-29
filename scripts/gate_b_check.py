"""
Gate B -- extraction equivalence, as a TOLERANCE gate (see the Request-I
brief / docs/val-jitter-manifest-methodology.md). Bit-identity is NOT the
bar: the val-jitter manifest groups images differently from
crop_manifest.parquet, so batch composition differs from the original
features/ run throughout, and the earlier smoke test already showed ~0.1%
drift from batch composition alone.

Two independent checks, run in order:

1. FEATURE-LEVEL cosine similarity (the sensitive test). For each of the
   four representations, view-0 (identity) rows of
   data/processed/features_valjitter/ are matched by crop_id against the
   corresponding val rows of data/processed/features/ (both keyed 1:1 --
   verified 5845/5845 crop_ids match exactly). Reports cosine similarity
   min/p1/median/count-below-0.999.
   PASS: median >= 0.9999 AND min >= 0.999.
   eva02_pooled is a raw CLS-token slice (no token-dimension reduction);
   the other three all reduce over 1024 patch tokens (mean/mean/attention-
   weighted mean). If eva02_pooled is not the tightest of the four, that
   contradicts the batch-shape-sensitive-reduction explanation for the
   ~0.1% drift and needs investigating, not just noting.

2. F1 corroboration (NOT independent -- the feature cosine gate above is
   the real test). Loads the three Gate A checkpoints
   (data/processed/gate_a_probes/*.pt, frozen, not retrained) and runs
   them on the SAME view-0 rows used above (preprocessed with the same
   frozen configs/feature_preprocessing.npz stats Gate A used), comparing
   macro F1(>=20) against each config's own Gate A number. Expect
   agreement within ~0.002; flag anything above 0.005.

Read-only on data/raw/, configs/*, data/processed/features/,
data/processed/features_valjitter/, data/processed/gate_a_probes/.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
ORIG_DIR = ROOT / "data/processed/features"
VJ_DIR = ROOT / "data/processed/features_valjitter"
GATE_A_DIR = ROOT / "data/processed/gate_a_probes"

REPS = ["eva02_pooled", "eva02_meanpool", "siglip2_pooled", "siglip2_meanpool"]
N_REAL_CLASSES = 34
BACKGROUND_LABEL = 34
N_CLASSES = 35

GATE_A_CHECKPOINTS = {
    "siglip2_pooled__P2": "siglip2_pooled__P2__lr0.0003.pt",
    "siglip2_meanpool__P3": "siglip2_meanpool__P3__lr0.001.pt",
    "eva02_meanpool__P4": "eva02_meanpool__P4__lr0.0003.pt",
}

F1_WARN = 0.002
F1_FLAG = 0.005


def cosine_sim_report(name, X_a, X_b):
    a = X_a.astype(np.float64)
    b = X_b.astype(np.float64)
    num = (a * b).sum(axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = num / np.clip(denom, 1e-12, None)
    below = int((cos < 0.999).sum())
    n_bitwise_exact = int((a == b).all(axis=1).sum())
    stats = dict(
        min=float(cos.min()), p1=float(np.percentile(cos, 1)),
        median=float(np.median(cos)), n_below_0999=below, n=len(cos),
        n_bitwise_exact=n_bitwise_exact,
    )
    passed = stats["median"] >= 0.9999 and stats["min"] >= 0.999
    # print at 10dp -- 6dp rounds both EVA representations to 1.000000 and
    # hides whether they're actually tied at bit-identity or merely close
    print(f"  {name:20s} min={stats['min']:.10f} p1={stats['p1']:.10f} "
          f"median={stats['median']:.10f} below_0.999={below}/{len(cos)} "
          f"bitwise_exact={n_bitwise_exact}/{len(cos)} -> {'PASS' if passed else 'FAIL'}")
    stats["pass"] = passed
    return stats


def main():
    print("=== Gate B, part 1: feature-level cosine similarity (view-0 vs original val) ===")

    fi_orig = pd.read_parquet(ORIG_DIR / "features_index.parquet")
    val_orig = fi_orig[fi_orig["split"] == "val"].reset_index()  # keep original row position
    val_orig = val_orig.rename(columns={"index": "orig_row"})

    fi_vj = pd.read_parquet(VJ_DIR / "features_index.parquet").reset_index()
    fi_vj = fi_vj.rename(columns={"index": "vj_row"})
    manifest = pd.read_parquet(ROOT / "configs/val_jitter_manifest.parquet")
    identity_view_ids = set(manifest.loc[manifest["is_center_view"], "view_id"])
    vj_identity = fi_vj[fi_vj["view_id"].isin(identity_view_ids)]

    merged = val_orig[["crop_id", "orig_row"]].merge(
        vj_identity[["crop_id", "vj_row"]], on="crop_id", how="inner")
    assert len(merged) == 5845, f"expected 5845 matched crop_ids, got {len(merged)}"
    assert merged["crop_id"].is_unique
    print(f"matched {len(merged)} crop_ids (5845 expected) between original val and "
          f"val-jitter identity views\n")

    orig_rows = merged["orig_row"].to_numpy()
    vj_rows = merged["vj_row"].to_numpy()

    cosine_results = {}
    for rep in REPS:
        X_orig = np.load(ORIG_DIR / f"features_{rep}.npy", mmap_mode="r")[orig_rows]
        X_vj = np.load(VJ_DIR / f"features_{rep}.npy", mmap_mode="r")[vj_rows]
        cosine_results[rep] = cosine_sim_report(rep, X_orig, X_vj)

    # "tighter" ranked by (min cosine sim, n_bitwise_exact) -- median alone is
    # useless here since 3 of 4 reps round to 1.000000 at reasonable precision
    order = sorted(REPS, key=lambda r: (cosine_results[r]["min"], cosine_results[r]["n_bitwise_exact"]))
    eva_pooled_strictly_tighter = all(
        cosine_results["eva02_pooled"]["min"] > cosine_results[r]["min"]
        for r in REPS if r != "eva02_pooled"
    )
    eva_meanpool_tied_with_pooled = (
        cosine_results["eva02_meanpool"]["n_bitwise_exact"] == 5845
        and cosine_results["eva02_pooled"]["n_bitwise_exact"] == 5845
    )
    print(f"\n  ranked loosest -> tightest by min cosine sim: {order}")
    print(f"  eva02_pooled strictly tighter than ALL other three (incl. eva02_meanpool): "
          f"{eva_pooled_strictly_tighter}")
    if eva_meanpool_tied_with_pooled:
        print("  *** eva02_pooled and eva02_meanpool are TIED -- both bit-identical, "
              "5845/5845 rows. eva02_pooled is NOT strictly tighter than eva02_meanpool. "
              "This is a partial contradiction of the pure 'reduction-over-tokens causes "
              "drift' explanation: eva02_meanpool also reduces over 1024 patch tokens yet "
              "shows ZERO drift, same as the no-reduction CLS-token eva02_pooled. The drift "
              "instead tracks BACKBONE (SigLIP: siglip2_pooled 9/5845 and siglip2_meanpool "
              "5/5845 rows non-exact; EVA: 0/5845 for both) rather than pooling mechanism -- "
              "worth investigating as a SigLIP-specific (not reduction-specific) "
              "batch-shape sensitivity, not just noting. ***")
    eva_pooled_tightest = eva_pooled_strictly_tighter  # kept for gate_b_results.json key name

    all_feature_pass = all(r["pass"] for r in cosine_results.values())
    print(f"\n  Gate B part 1 (feature-level): {'PASS' if all_feature_pass else 'FAIL'}")

    print("\n=== Gate B, part 2: F1 corroboration on view-0, using frozen Gate A probes ===")
    import sys
    sys.path.insert(0, str(ROOT))
    from src.feature_preprocessing import apply_preprocessing  # noqa: E402

    with open(GATE_A_DIR / "gate_a_results.json") as f:
        gate_a = json.load(f)

    label_orig = np.where(
        val_orig["kind"].values == "foreground",
        val_orig["category_id"].fillna(-1).astype(int).values,
        BACKGROUND_LABEL,
    ).astype(np.int64)
    val_class_counts = np.bincount(label_orig, minlength=N_CLASSES)
    classes_ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]

    # labels in merged (crop_id) order, from the ORIGINAL val index (ground truth)
    orig_row_to_label = dict(zip(val_orig["orig_row"], label_orig))
    y_matched = np.array([orig_row_to_label[r] for r in orig_rows], dtype=np.int64)

    f1_results = {}
    all_f1_pass = True
    for cfg_name, ckpt_file in GATE_A_CHECKPOINTS.items():
        ckpt = torch.load(GATE_A_DIR / ckpt_file, map_location="cpu")
        rep, preproc = ckpt["rep"], ckpt["preproc"]
        X_raw = np.load(VJ_DIR / f"features_{rep}.npy", mmap_mode="r")[vj_rows]
        X_raw_t = torch.from_numpy(np.asarray(X_raw, dtype=np.float32))
        X_proc = apply_preprocessing(preproc, rep, X_raw_t, device="cpu")

        d_in = X_proc.shape[1]
        model = nn.Linear(d_in, N_CLASSES)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(X_proc)
        pred = logits.argmax(dim=1).numpy()
        f1_view0 = f1_score(y_matched, pred, average="macro", labels=list(classes_ge20))

        gate_a_f1 = gate_a[cfg_name]["best_f1_ge20"]
        diff = abs(f1_view0 - gate_a_f1)
        flag = "" if diff <= F1_WARN else (" [FLAG > 0.005]" if diff > F1_FLAG else " [above 0.002, below 0.005]")
        print(f"  {cfg_name:24s} view0_F1(>=20)={f1_view0:.4f} vs gate_a_F1={gate_a_f1:.4f} "
              f"diff={diff:.4f}{flag}")
        f1_results[cfg_name] = dict(view0_f1_ge20=f1_view0, gate_a_f1_ge20=gate_a_f1,
                                     diff=diff, within_0002=diff <= F1_WARN,
                                     above_0005=diff > F1_FLAG)
        all_f1_pass = all_f1_pass and diff <= F1_FLAG

    print(f"\n  Gate B part 2 (F1 corroboration, corroborative only): "
          f"{'no flags above 0.005' if all_f1_pass else 'FLAGGED'}")

    out = dict(
        cosine_results=cosine_results,
        eva_pooled_tightest=eva_pooled_tightest,
        feature_level_pass=all_feature_pass,
        f1_results=f1_results,
        n_matched=len(merged),
    )
    with open(GATE_A_DIR.parent / "gate_b_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== Gate B overall: {'PASS' if all_feature_pass else 'FAIL (feature-level gate is the stop condition)'} ===")
    if not all_feature_pass:
        import sys as _sys
        _sys.exit(1)


if __name__ == "__main__":
    main()
