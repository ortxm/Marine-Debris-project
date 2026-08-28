"""
One-shot fit of the frozen feature-preprocessing statistics used by the
backbone bake-off (docs/probe-results-2.md P0-P4 recipe). Fits TRAIN-only
mean/std/PCA-components for each of the 4 cached raw representations and
writes them to configs/feature_preprocessing.npz, so no downstream script
(training or inference) ever refits these inline -- same rationale as
src/crops.py owning the one crop definition. See
src/feature_preprocessing.py for the loader that applies these frozen
stats; see scripts/verify_feature_preprocessing.py for the independent
reimplementation check against train_linear_probes_v2.py's inline math.

Recipe (identical to docs/probe-results-2.md):
  x0 = L2-normalize(raw)
  mean  = mean_train(x0)                      -- shared centering, P1/P2/P3/P4
  std   = std_train(x0), clamp_min 1e-8        -- P2 only
  pca896_components  = top-896 eigenvectors of cov(x0_train)   -- P4, all 4 reps
  pca1024_components = top-1024 eigenvectors of cov(x0_train)  -- P3, SigLIP only
                        (EVA is already 1024-d; PCA-to-1024 would be a
                        near-no-op rotation, so probe-results-2.md never ran
                        it for EVA either)

Usage:
  /opt/miniforge3/envs/cv/bin/python scripts/fit_feature_preprocessing.py
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FEATURES_DIR = os.path.join(ROOT, "data", "processed", "features")
OUT_NPZ = os.path.join(ROOT, "configs", "feature_preprocessing.npz")
OUT_META = os.path.join(ROOT, "configs", "feature_preprocessing_meta.json")

SEED = 20260827
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

REPRESENTATIONS = ["eva02_pooled", "eva02_meanpool", "siglip2_pooled", "siglip2_meanpool"]
SIGLIP_REPS = {"siglip2_pooled", "siglip2_meanpool"}
PCA896_RANK = 896
PCA1024_RANK = 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def l2norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def fit_pca_torch(X_train_gpu, n_components):
    mean = X_train_gpu.mean(dim=0, keepdim=True)
    Xc = X_train_gpu - mean
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    components = eigvecs[:, order[:n_components]]
    del Xc, cov, eigvals, eigvecs
    return mean, components


def load_train_features(rep, train_mask):
    arr = np.load(os.path.join(FEATURES_DIR, f"features_{rep}.npy"), mmap_mode="r")
    sub = np.asarray(arr[train_mask], dtype=np.float32)
    return torch.from_numpy(sub)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    log(f"device={DEVICE}")
    index_path = os.path.join(FEATURES_DIR, "features_index.parquet")
    log(f"loading {index_path}")
    idx = pd.read_parquet(index_path)
    assert len(idx) == 569797, f"unexpected row count {len(idx)}"
    train_mask = (idx["split"].values == "train")
    n_train = int(train_mask.sum())
    log(f"train rows: {n_train}")

    index_sha256 = sha256_file(index_path)

    npz_arrays = {}
    fit_report = {}

    for rep in REPRESENTATIONS:
        log(f"=== {rep} ===")
        X_train_raw = load_train_features(rep, train_mask)
        x0_train = l2norm(X_train_raw).to(DEVICE)
        del X_train_raw

        mean = x0_train.mean(dim=0, keepdim=True)
        std = x0_train.std(dim=0, keepdim=True).clamp_min(1e-8)

        centered_mean_abs_max = (x0_train - mean).mean(dim=0).abs().max().item()
        log(f"  x0 dim={x0_train.shape[1]} n_train={x0_train.shape[0]} "
            f"post-center mean abs max (should be ~0): {centered_mean_abs_max:.2e}")

        npz_arrays[f"{rep}_mean"] = mean.squeeze(0).cpu().numpy().astype(np.float32)
        npz_arrays[f"{rep}_std"] = std.squeeze(0).cpu().numpy().astype(np.float32)

        rep_report = {
            "dim": int(x0_train.shape[1]),
            "n_train": int(x0_train.shape[0]),
            "post_center_mean_abs_max": centered_mean_abs_max,
        }

        # P4: rank-896 PCA, all four representations
        mean_p4, comps_p4 = fit_pca_torch(x0_train, PCA896_RANK)
        assert torch.allclose(mean_p4.squeeze(0), mean.squeeze(0), atol=1e-4), \
            "PCA-fit mean should equal the shared centering mean"
        orth_err_p4 = (comps_p4.T @ comps_p4 - torch.eye(PCA896_RANK, device=DEVICE)).abs().max().item()
        log(f"  P4 (rank {PCA896_RANK}) orthonormality max abs err: {orth_err_p4:.2e}")
        assert orth_err_p4 < 1e-3, f"P4 components not orthonormal for {rep}: {orth_err_p4}"
        npz_arrays[f"{rep}_pca896_components"] = comps_p4.cpu().numpy().astype(np.float32)
        rep_report["pca896_orthonormality_max_abs_err"] = orth_err_p4
        del mean_p4, comps_p4

        # P3: rank-1024 PCA, SigLIP representations only (EVA already 1024-d)
        if rep in SIGLIP_REPS:
            mean_p3, comps_p3 = fit_pca_torch(x0_train, PCA1024_RANK)
            assert torch.allclose(mean_p3.squeeze(0), mean.squeeze(0), atol=1e-4)
            orth_err_p3 = (comps_p3.T @ comps_p3 - torch.eye(PCA1024_RANK, device=DEVICE)).abs().max().item()
            log(f"  P3 (rank {PCA1024_RANK}) orthonormality max abs err: {orth_err_p3:.2e}")
            assert orth_err_p3 < 1e-3, f"P3 components not orthonormal for {rep}: {orth_err_p3}"
            npz_arrays[f"{rep}_pca1024_components"] = comps_p3.cpu().numpy().astype(np.float32)
            rep_report["pca1024_orthonormality_max_abs_err"] = orth_err_p3
            del mean_p3, comps_p3
        else:
            log("  P3: skipped (already 1024-d)")
            rep_report["pca1024_orthonormality_max_abs_err"] = None

        fit_report[rep] = rep_report
        del x0_train, mean, std
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    log(f"writing {OUT_NPZ}")
    np.savez(OUT_NPZ, **npz_arrays)

    meta = {
        "fit_script": "scripts/fit_feature_preprocessing.py",
        "source_features_dir": os.path.relpath(FEATURES_DIR, ROOT),
        "source_features_index_sha256": index_sha256,
        "n_train_rows": n_train,
        "seed": SEED,
        "representations": REPRESENTATIONS,
        "siglip_reps_pca1024": sorted(SIGLIP_REPS),
        "pca896_rank": PCA896_RANK,
        "pca1024_rank": PCA1024_RANK,
        "formula": {
            "x0": "L2-normalize(raw)",
            "mean": "mean_train(x0)",
            "std": "std_train(x0).clamp_min(1e-8)",
            "P0": "x0",
            "P1": "L2renorm(x0 - mean)",
            "P2": "L2renorm((x0 - mean) / std)",
            "P3": "L2renorm(PCA_project(x0, rank=1024))  # SigLIP reps only",
            "P4": "L2renorm(PCA_project(x0, rank=896))",
        },
        "per_representation": fit_report,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)
    log(f"wrote {OUT_META}")
    log("done")


if __name__ == "__main__":
    main()
