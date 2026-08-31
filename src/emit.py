"""
Emission: turns per-box 35-way probe logits into zero or more scored
COCO-format detections. Shared by every inference/scoring script in this
project (scripts/emit_and_score.py and any future inference code) -- ONE
implementation, on the same footing as src/crops.py and
src/feature_preprocessing.py.

Background (index 34) is a RANKING MULTIPLIER, (1 - P(background)), never a
gate: a high P(background) never deletes a detection, it only pushes it
down the per-image score ranking, where the per-image cap can then drop it
for real. Nothing in this module deletes a detection for being
low-confidence.

Pipeline per candidate box (see emit_for_rows):
  1. logit adjustment: logit_c -= tau * log(prior_c), REAL classes only
     (index 34's background logit is never touched by tau).
  2. softmax over all 35 logits.
  3. top-k of the 34 real classes by probability.
  4. if the argmax real class is in `forced_group`, add the remaining
     group members as additional detections (deduped against top-k).
  5. score = p_class * (1 - p_background) ** beta.
Ranking + the 100-detections-per-image cap (step 6) is cross-row (needs
every box in an image at once), so it lives in assemble_and_cap, not here.
"""
import json

import numpy as np
import pandas as pd

from src.crops import CONTEXT_SCALE

N_REAL_CLASSES = 34
BACKGROUND_INDEX = 34
N_CLASSES = 35


def compute_class_priors(crop_manifest_path, split="train", level="view"):
    """Returns (priors, log_priors, counts), each a length-34 np.ndarray
    indexed by category_id (0-33), computed from TRAIN rows of
    crop_manifest.parquet only (never val, never train+val).

    level="view" (use this for logit adjustment): counts ROWS of
      crop_manifest, i.e. one count per jitter VIEW. The K=16/K=64 view
      multiplier is part of crop_manifest's design specifically to correct
      class imbalance (see docs/crop-manifest-methodology.md's "K
      assignment" section: the 8 rare classes get K=64, everything else
      K=16) -- and the linear probes were trained by iterating view rows,
      not deduplicated crops, so the view-level distribution is the prior
      the model actually absorbed during training. This is the vector
      logit adjustment (tau) must be swept against.

    level="crop": counts DISTINCT crop_id (one row per annotation),
      ignoring the K multiplier entirely. Reported for comparison only --
      it describes the RAW annotation imbalance, not what the model saw.
      Sweeping tau against this over-corrects the 8 rare (K=64) classes,
      since K already cancelled roughly three quarters of their crop-level
      imbalance in log terms before the probe ever trained.
    """
    if level not in ("view", "crop"):
        raise ValueError(f"level must be 'view' or 'crop', got {level!r}")
    df = pd.read_parquet(
        crop_manifest_path, columns=["crop_id", "category_id", "split", "kind"]
    )
    df = df[(df["split"] == split) & (df["kind"] == "foreground")]
    if level == "crop":
        df = df.drop_duplicates(subset="crop_id")

    counts = df.groupby("category_id").size().reindex(range(N_REAL_CLASSES), fill_value=0)
    counts = counts.to_numpy().astype(np.float64)
    zero_classes = np.where(counts == 0)[0]
    if zero_classes.size:
        raise ValueError(
            f"zero {level}-level {split} count for category_id(s) {zero_classes.tolist()} "
            "-- logit adjustment would divide by zero in log-space"
        )
    priors = counts / counts.sum()
    log_priors = np.log(priors)
    return priors, log_priors, counts


def softmax(logits, axis=-1):
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def adjust_logits(logits35, tau, log_priors):
    """Subtracts tau * log(prior_c) from the 34 real-class logits only;
    the background logit (index 34) is left untouched. No-op (returns the
    same array, no copy) when tau == 0."""
    if tau == 0:
        return logits35
    adj = logits35.copy()
    adj[:, :N_REAL_CLASSES] = adj[:, :N_REAL_CLASSES] - tau * log_priors[None, :]
    return adj


def emit_for_rows(logits35, tau, k, beta, forced_group, log_priors, p_objectness=None):
    """logits35: (N, 35) raw probe logits, one row per candidate box.
    forced_group: a set of category_ids (possibly empty) -- pass an empty
    set (not None) to disable forced-group emission.

    p_objectness: optional (N,) array of per-box detector confidence in
      [0, 1], multiplied into score alongside p_class and
      (1 - p_bg) ** beta. Defaults to 1.0 for every row when omitted
      (None) -- this pipeline has no detector wired in yet, and every
      existing call site (oracle-box and val-jitter runs) omits this
      argument, so their scores are unaffected: multiplying by an
      all-ones array is a no-op. Added as a hook for a future detector to
      supply its own per-box confidence without restructuring this
      function's signature or any existing caller.

    Returns (per_row_dets, p_background):
      per_row_dets -- list of length N; each element is a list of
        (category_id: int, score: float) tuples, 1 to k+len(forced_group)
        entries (k if the argmax isn't in forced_group and every top-k
        class is already an emitted category), zero-copy dedup via the
        argmax check in step 4.
      p_background -- (N,) array of P(background) per row, exposed for the
        caller to report (e.g. background precision/recall in Part 3).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if logits35.shape[1] != N_CLASSES:
        raise ValueError(f"expected {N_CLASSES}-way logits, got shape {logits35.shape}")

    if p_objectness is None:
        p_obj = np.ones(logits35.shape[0], dtype=np.float64)
    else:
        p_obj = np.asarray(p_objectness, dtype=np.float64)
        if p_obj.shape[0] != logits35.shape[0]:
            raise ValueError(
                f"p_objectness length {p_obj.shape[0]} != logits35 rows {logits35.shape[0]}"
            )

    adj = adjust_logits(logits35, tau, log_priors)
    probs = softmax(adj, axis=1)
    p_bg = probs[:, BACKGROUND_INDEX]
    p_real = probs[:, :N_REAL_CLASSES]

    order = np.argsort(-p_real, axis=1)
    topk = order[:, :k]

    per_row_dets = []
    for i in range(logits35.shape[0]):
        cats = topk[i].tolist()  # already unique, argsort has no ties in practice
        argmax_cat = cats[0]
        if forced_group and argmax_cat in forced_group:
            existing = set(cats)
            for c in forced_group:
                if c not in existing:
                    cats.append(c)
                    existing.add(c)
        mult = (1.0 - p_bg[i]) ** beta * p_obj[i]
        per_row_dets.append([(int(c), float(p_real[i, c] * mult)) for c in cats])

    return per_row_dets, p_bg


def background_box_from_square(cx, cy, side, context_scale=CONTEXT_SCALE):
    """Box convention for a background crop's synthetic detection box
    (Part 3 -- background has no real bbox, but stands in for a detector
    false positive). The implied box is square_side / context_scale,
    centered on the square -- matches the val-jitter manifest's own
    convention (docs/val-jitter-manifest-methodology.md: background
    perturbation is applied to 'the background's implied box dimension
    (square_side / 1.15), not the square side itself'). A translation bug
    on exactly this point was already fixed once in that build; use this
    helper rather than re-deriving it so the same convention holds
    everywhere a background square needs to look like a box.

    Returns (x, y, w, h) in COCO top-left convention.
    """
    box_side = side / context_scale
    return (cx - box_side / 2.0, cy - box_side / 2.0, box_side, box_side)


def join_features_by_view_id(manifest_df, features_index_df, features_array):
    """The one blessed join for pulling cached features into a manifest's
    row order. features_index.parquet's row order is image-grouped, NOT
    manifest order -- a positional join silently pulls the wrong row's
    features with no error (see CLAUDE.md-adjacent session instructions).
    This builds view_id -> row-position from features_index_df, then
    reindexes explicitly.

    manifest_df: any DataFrame with a 'view_id' column, in the row order
      the caller wants features returned in.
    features_index_df: the features_index.parquet for the SAME features
      directory as features_array (caller's responsibility to pass a
      matching pair -- this function has no way to detect a mismatched
      pair).
    features_array: (M, dim) array or memmap; row i corresponds to row i
      of features_index_df.

    Returns an (N, dim) float32 np.ndarray, one row per manifest_df row,
    in manifest_df's order.
    """
    if not features_index_df["view_id"].is_unique:
        raise ValueError("features_index_df['view_id'] is not unique -- cannot join safely")
    pos_by_view_id = pd.Series(
        np.arange(len(features_index_df)), index=features_index_df["view_id"].values
    )
    view_ids = manifest_df["view_id"]
    missing = view_ids[~view_ids.isin(pos_by_view_id.index)]
    if len(missing):
        raise ValueError(
            f"{len(missing)} view_id(s) in manifest_df not found in features_index_df, "
            f"e.g. {missing.head(5).tolist()}"
        )
    positions = pos_by_view_id.loc[view_ids].to_numpy()
    return np.asarray(features_array[positions], dtype=np.float32)


def assemble_and_cap(image_ids, bboxes, per_row_dets, cap=100):
    """Merges (image_id, bbox, [(category_id, score), ...]) rows into
    COCO-format prediction dicts, groups by image_id, sorts each image's
    detections by score descending, and truncates to `cap` PER IMAGE --
    never per box, never per class (step 6 of the emission spec).

    image_ids: length-N sequence of image_id (str).
    bboxes: length-N sequence of (x, y, w, h).
    per_row_dets: output of emit_for_rows -- length-N list of
      list[(category_id, score)].

    Returns (predictions, cap_stats). cap_stats reports how often and how
    hard the cap actually binds, since that's a required Part-1 metric.
    """
    if not (len(image_ids) == len(bboxes) == len(per_row_dets)):
        raise ValueError("image_ids, bboxes, per_row_dets must have equal length")

    by_image = {}
    for img_id, box, dets in zip(image_ids, bboxes, per_row_dets):
        x, y, w, h = box
        bucket = by_image.setdefault(img_id, [])
        for cat, score in dets:
            bucket.append({
                "image_id": img_id, "category_id": cat,
                "bbox": [float(x), float(y), float(w), float(h)],
                "score": score,
            })

    predictions = []
    n_images_capped = 0
    n_detections_dropped = 0
    pre_cap_counts = []
    for img_id, dets in by_image.items():
        pre_cap_counts.append(len(dets))
        dets.sort(key=lambda d: d["score"], reverse=True)
        if len(dets) > cap:
            n_images_capped += 1
            n_detections_dropped += len(dets) - cap
        predictions.extend(dets[:cap])

    cap_stats = {
        "cap": cap,
        "n_images": len(by_image),
        "n_images_capped": n_images_capped,
        "n_detections_dropped": n_detections_dropped,
        "max_pre_cap_detections_per_image": max(pre_cap_counts) if pre_cap_counts else 0,
        "total_predictions": len(predictions),
    }
    return predictions, cap_stats


def write_predictions(predictions, path):
    """The one writer -- used by the Part 0c synthetic oracle gate AND
    every real emission downstream, so the gate actually exercises the
    exact path Part 2+ writes through."""
    with open(path, "w") as f:
        json.dump(predictions, f)
