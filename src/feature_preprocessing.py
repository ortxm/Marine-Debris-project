"""
Loader for the frozen feature-preprocessing statistics
(configs/feature_preprocessing.npz), fit once by
scripts/fit_feature_preprocessing.py from TRAIN-only rows of
data/processed/features/. This module owns the ONE definition of how a raw
cached backbone feature becomes a preprocessed (P0-P4) probe input; both
training and inference code should import apply_preprocessing from here
rather than recomputing mean/std/PCA inline -- the same rationale as
src/crops.py owning the one crop definition. Recomputing these statistics
on a different path (e.g. from a jittered/val-only feature set) would fit
on one distribution and apply to another, producing silent train/test
skew.

P0-P4 definitions (identical to docs/probe-results-2.md):
  x0 = L2-normalize(raw)
  P0: x0
  P1: L2renorm(x0 - mean)
  P2: L2renorm((x0 - mean) / std)
  P3: L2renorm(PCA_project(x0, rank=1024))  -- SigLIP representations only
  P4: L2renorm(PCA_project(x0, rank=896))
mean/std/PCA components are the frozen TRAIN statistics loaded from the npz
-- this module never calls .mean()/.std()/eigh() itself.
"""
import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_PREPROCESSING_PATH = os.path.join(ROOT, "configs", "feature_preprocessing.npz")

REPRESENTATIONS = ["eva02_pooled", "eva02_meanpool", "siglip2_pooled", "siglip2_meanpool"]
SIGLIP_REPS = {"siglip2_pooled", "siglip2_meanpool"}
PREPROC_CODES = ("P0", "P1", "P2", "P3", "P4")

_cache = {}


def l2norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def load_feature_preprocessing(path=FEATURE_PREPROCESSING_PATH):
    """Loads configs/feature_preprocessing.npz into a dict of CPU float32
    torch tensors, keyed '{rep}_mean' / '{rep}_std' /
    '{rep}_pca896_components' / '{rep}_pca1024_components' (the last only
    present for SIGLIP_REPS). Cached per path -- the npz is read once."""
    if path in _cache:
        return _cache[path]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found -- run scripts/fit_feature_preprocessing.py first."
        )
    raw = np.load(path)
    stats = {k: torch.from_numpy(np.asarray(raw[k], dtype=np.float32)) for k in raw.files}
    _cache[path] = stats
    return stats


def apply_preprocessing(preproc, rep, X_raw, stats=None, device=None):
    """X_raw: (N, dim) float tensor of RAW (unnormalized) cached features
    for representation `rep`. Returns the P0-P4-preprocessed tensor on the
    same device as X_raw (or `device` if given), using ONLY the frozen
    train statistics -- no fitting happens here.
    """
    if preproc not in PREPROC_CODES:
        raise ValueError(f"unknown preproc code: {preproc!r}")
    if rep not in REPRESENTATIONS:
        raise ValueError(f"unknown representation: {rep!r}")
    if preproc == "P3" and rep not in SIGLIP_REPS:
        raise ValueError(
            f"P3 (rank-1024 PCA) was only fit for {sorted(SIGLIP_REPS)}; "
            f"{rep!r} is already 1024-d and has no P3 stats (see docs/probe-results-2.md)."
        )

    stats = stats if stats is not None else load_feature_preprocessing()
    dev = device if device is not None else X_raw.device
    x0 = l2norm(X_raw.to(dev, dtype=torch.float32))

    if preproc == "P0":
        return x0

    mean = stats[f"{rep}_mean"].to(dev).unsqueeze(0)
    if preproc == "P1":
        return l2norm(x0 - mean)
    if preproc == "P2":
        std = stats[f"{rep}_std"].to(dev).unsqueeze(0)
        return l2norm((x0 - mean) / std)
    if preproc == "P3":
        components = stats[f"{rep}_pca1024_components"].to(dev)
        return l2norm((x0 - mean) @ components)
    if preproc == "P4":
        components = stats[f"{rep}_pca896_components"].to(dev)
        return l2norm((x0 - mean) @ components)
    raise AssertionError("unreachable")
