"""
Independent-reimplementation check for configs/feature_preprocessing.npz /
src/feature_preprocessing.py.

train_linear_probes_v2.py can't just be imported (its top-level code runs
the full 18-config sweep on import), so this script inlines a VERBATIM COPY
of its three pure preprocessing functions (l2norm, fit_pca_torch,
apply_preprocessing -- train_linear_probes_v2.py:74-123 as of the commit
that produced docs/probe-results-2.md), kept ONLY for this A/B comparison.
It draws 5,000 random train rows + 5,000 random val rows per
representation, computes every applicable P0-P4 cell two ways -- once via
src/feature_preprocessing.apply_preprocessing (the frozen npz), once via
the inlined original (refit on the fly, exactly as train_linear_probes_v2.py
does) -- and reports max-abs-diff per (representation, preproc) cell. This
is the check that closes the "two implementations of preprocessing" hazard
by verification rather than by editing the already-reported script.

Usage:
  /opt/miniforge3/envs/cv/bin/python scripts/verify_feature_preprocessing.py
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.feature_preprocessing import (  # noqa: E402
    REPRESENTATIONS, SIGLIP_REPS, apply_preprocessing as frozen_apply_preprocessing,
    load_feature_preprocessing,
)

SEED = 20260827
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES_DIR = os.path.join(ROOT, "data", "processed", "features")
N_SAMPLE_TRAIN = 5000
N_SAMPLE_VAL = 5000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# VERBATIM COPY of train_linear_probes_v2.py:74-123 (l2norm, fit_pca_torch,
# apply_preprocessing) -- kept ONLY as an independent reimplementation for
# this A/B check. Do not use elsewhere; import src/feature_preprocessing.py
# for anything else.
# --------------------------------------------------------------------------

def _orig_l2norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def _orig_fit_pca_torch(X_train_gpu, n_components):
    mean = X_train_gpu.mean(dim=0, keepdim=True)
    Xc = X_train_gpu - mean
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    components = eigvecs[:, order[:n_components]]
    del Xc, cov, eigvals, eigvecs
    return mean, components


def _orig_apply_preprocessing(preproc, X_train_raw, X_val_raw):
    """Returns (X_train_out, X_val_out) as CPU float32 tensors."""
    x0_train = _orig_l2norm(X_train_raw).to(DEVICE)
    x0_val = _orig_l2norm(X_val_raw).to(DEVICE)

    if preproc == "P0":
        out_train, out_val = x0_train, x0_val
    elif preproc == "P1":
        mean = x0_train.mean(dim=0, keepdim=True)
        out_train = _orig_l2norm(x0_train - mean)
        out_val = _orig_l2norm(x0_val - mean)
    elif preproc == "P2":
        mean = x0_train.mean(dim=0, keepdim=True)
        std = x0_train.std(dim=0, keepdim=True).clamp_min(1e-8)
        out_train = _orig_l2norm((x0_train - mean) / std)
        out_val = _orig_l2norm((x0_val - mean) / std)
    elif preproc in ("P3", "P4"):
        rank = 1024 if preproc == "P3" else 896
        mean, components = _orig_fit_pca_torch(x0_train, rank)
        out_train = _orig_l2norm((x0_train - mean) @ components)
        out_val = _orig_l2norm((x0_val - mean) @ components)
    else:
        raise ValueError(preproc)

    out_train_cpu = out_train.cpu()
    out_val_cpu = out_val.cpu()
    del x0_train, x0_val, out_train, out_val
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    return out_train_cpu, out_val_cpu


# --------------------------------------------------------------------------


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    log(f"device={DEVICE}")
    idx = pd.read_parquet(os.path.join(FEATURES_DIR, "features_index.parquet"))
    assert len(idx) == 569797
    train_mask = (idx["split"].values == "train")
    val_mask = (idx["split"].values == "val")
    train_pos = np.where(train_mask)[0]
    val_pos = np.where(val_mask)[0]

    sample_train_pos = np.sort(rng.choice(train_pos, size=N_SAMPLE_TRAIN, replace=False))
    sample_val_pos = np.sort(rng.choice(val_pos, size=N_SAMPLE_VAL, replace=False))
    log(f"sampled {len(sample_train_pos)} train rows, {len(sample_val_pos)} val rows per representation")

    stats = load_feature_preprocessing()

    results = []
    for rep in REPRESENTATIONS:
        arr = np.load(os.path.join(FEATURES_DIR, f"features_{rep}.npy"), mmap_mode="r")
        # NOTE: fit_pca_torch / mean / std must be refit on the FULL train
        # set (not the 5k sample) to match what actually produced
        # docs/probe-results-2.md and configs/feature_preprocessing.npz --
        # only the *comparison* points (train/val rows fed through both
        # paths) are subsampled, for speed.
        X_train_full_raw = torch.from_numpy(np.asarray(arr[train_mask], dtype=np.float32))
        X_val_sample_raw = torch.from_numpy(np.asarray(arr[sample_val_pos], dtype=np.float32))
        # map sample_train_pos (global row indices) -> row indices within
        # the train-only array X_train_full_raw
        train_pos_to_local = {p: i for i, p in enumerate(train_pos)}
        local_train_sample_idx = np.array([train_pos_to_local[p] for p in sample_train_pos])

        preproc_codes = ["P0", "P1", "P2", "P4"] + (["P3"] if rep in SIGLIP_REPS else [])
        for preproc in preproc_codes:
            out_train_full, out_val_full = _orig_apply_preprocessing(preproc, X_train_full_raw, X_val_sample_raw)
            orig_train_sample = out_train_full[local_train_sample_idx]
            orig_val_sample = out_val_full

            frozen_train_sample = frozen_apply_preprocessing(
                preproc, rep, X_train_full_raw[local_train_sample_idx], stats=stats, device=DEVICE
            ).cpu()
            frozen_val_sample = frozen_apply_preprocessing(
                preproc, rep, X_val_sample_raw, stats=stats, device=DEVICE
            ).cpu()

            diff_train = (orig_train_sample - frozen_train_sample).abs().max().item()
            diff_val = (orig_val_sample - frozen_val_sample).abs().max().item()
            max_diff = max(diff_train, diff_val)
            status = "OK" if max_diff < 1e-4 else "FAIL"
            log(f"  [{rep:16s} {preproc}] max_abs_diff train={diff_train:.2e} val={diff_val:.2e} -> {status}")
            results.append(dict(rep=rep, preproc=preproc, diff_train=diff_train,
                                 diff_val=diff_val, max_diff=max_diff, status=status))
            del out_train_full, out_val_full

        del X_train_full_raw, X_val_sample_raw
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    print("\n=== Summary (max abs diff per rep/preproc cell) ===")
    print(f"{'rep':18s} {'preproc':6s} {'max_diff':>12s}  status")
    for r in results:
        print(f"{r['rep']:18s} {r['preproc']:6s} {r['max_diff']:12.2e}  {r['status']}")

    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    print(f"\n{len(results)} cells checked, {n_fail} FAIL")
    if n_fail:
        raise SystemExit(
            f"{n_fail} cell(s) exceed float-noise tolerance -- the frozen artifact "
            "does not represent what produced docs/probe-results-2.md."
        )
    print("All cells at float-noise level. Frozen loader verified against the inline original.")


if __name__ == "__main__":
    main()
