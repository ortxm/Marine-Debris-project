"""
Part 5 -- paired bootstrap on the oracle-box run: draws ONE set of
resampled val image ids per resample and scores BOTH probes against it,
so the quantity reported is the CI of the DIFFERENCE
mAP(meanpool) - mAP(pooled), not two independent (and looser) CIs that
would overlap and resolve nothing.

Run at k=3 and k=10, each at that k's chosen (tau, forced_group) from
scripts/emit_and_score.py's run_part2_kcoupled() table:
  k=3  : tau=0.50, forced_group={15,22,26,28,29,19}
  k=10 : tau=0.00, forced_group={15,22,26,28}

CPU-only. Predictions/GT for the full (unresampled) val set are computed
ONCE per (k, probe) -- the bootstrap loop only resamples which images
enter the scored set, it never re-emits or retrains anything.

Mechanics: pycocotools' COCOeval cannot sanely score a duplicated
image_id (a resample draws the same image multiple times), so each
resample assigns every drawn image slot a fresh synthetic integer id
0..N-1 and remaps that slot's GT annotations and both probes'
predictions to it. This is the standard image-level bootstrap for
detection metrics generalized from the classification-level bootstrap
already used elsewhere in this project (scripts/analyze_probe_results.py,
scripts/bootstrap_probe_results_v2.py), which resample by source image
for the same reason: val instances within one image are correlated, not
i.i.d.

Outputs printed to stdout and saved to
data/processed/paired_bootstrap_part5.json (gitignored, data/ -- the
write-up in docs/e2e-results.md carries the numbers that matter).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.emit_and_score import (  # noqa: E402
    PROBE_CHECKPOINTS, load_probe, load_oracle_rows, compute_probe_logits_for_rows,
    emit_predictions, score_quiet,
)
from src import emit  # noqa: E402
from scripts.evaluate import load_val_gt  # noqa: E402

SEED = 20260827
N_RESAMPLES = 200

# k's chosen (tau, forced_group), from the already-established Part 2 rerun table.
CHOSEN = {
    3: dict(tau=0.50, forced_group={15, 22, 26, 28, 29, 19}),
    10: dict(tau=0.00, forced_group={15, 22, 26, 28}),
}


def build_resample_index(rng, image_ids):
    n = len(image_ids)
    sampled = rng.integers(0, n, size=n)
    return np.asarray(image_ids)[sampled]  # length-n array of ORIGINAL image ids, in draw order


def group_by_image_id(items, key="image_id"):
    out = {}
    for it in items:
        out.setdefault(it[key], []).append(it)
    return out


def score_one_resample(sampled_orig_ids, anns_by_image, preds_by_image_per_probe, categories):
    images = [{"id": i} for i in range(len(sampled_orig_ids))]
    annotations = []
    ann_id = 0
    preds_per_probe = {name: [] for name in preds_by_image_per_probe}
    for new_id, orig_id in enumerate(sampled_orig_ids):
        for a in anns_by_image.get(orig_id, []):
            na = dict(a)
            na["id"] = ann_id
            na["image_id"] = new_id
            annotations.append(na)
            ann_id += 1
        for name, by_image in preds_by_image_per_probe.items():
            for p in by_image.get(orig_id, []):
                np_ = dict(p)
                np_["image_id"] = new_id
                preds_per_probe[name].append(np_)

    gt = {"images": images, "annotations": annotations, "categories": categories}
    return {name: score_quiet(gt, preds_per_probe[name])["mAP_all"] for name in preds_per_probe}


def run_k(k, gt_dict, rows, log_priors_view, probes):
    tau, forced_group = CHOSEN[k]["tau"], CHOSEN[k]["forced_group"]
    print(f"\n--- k={k}  tau={tau}  forced_group={sorted(forced_group)} ---")

    preds_full = {}
    point = {}
    for name, probe in probes.items():
        logits = compute_probe_logits_for_rows(probe, rows)
        preds, cap_stats, _ = emit_predictions(
            logits, rows, tau=tau, k=k, beta=0.0, forced_group=forced_group,
            log_priors=log_priors_view,
        )
        preds_full[name] = preds
        point[name] = score_quiet(gt_dict, preds)["mAP_all"]
        print(f"  {name:24s} full-val AP@50 = {point[name]:.4f}")

    anns_by_image = group_by_image_id(gt_dict["annotations"])
    preds_by_image_per_probe = {name: group_by_image_id(p) for name, p in preds_full.items()}
    image_ids = [im["id"] for im in gt_dict["images"]]
    categories = gt_dict["categories"]

    rng = np.random.default_rng(SEED)
    boot = {name: np.empty(N_RESAMPLES) for name in probes}
    boot_diff = np.empty(N_RESAMPLES)

    t0 = time.time()
    for b in range(N_RESAMPLES):
        sampled_orig_ids = build_resample_index(rng, image_ids)
        scores = score_one_resample(sampled_orig_ids, anns_by_image, preds_by_image_per_probe, categories)
        for name in probes:
            boot[name][b] = scores[name]
        boot_diff[b] = scores["siglip2_meanpool__P3"] - scores["siglip2_pooled__P2"]
    dt = time.time() - t0
    print(f"  ({N_RESAMPLES} resamples in {dt:.1f}s)")

    ci_diff = np.percentile(boot_diff, [2.5, 97.5])
    point_diff = point["siglip2_meanpool__P3"] - point["siglip2_pooled__P2"]
    excludes_zero = bool(ci_diff[0] > 0 or ci_diff[1] < 0)

    print(f"  point diff (meanpool - pooled) = {point_diff:+.4f}")
    print(f"  95% CI of diff (paired, {N_RESAMPLES} resamples) = "
          f"[{ci_diff[0]:+.4f}, {ci_diff[1]:+.4f}]")
    print(f"  CI excludes zero: {excludes_zero}")

    for name in probes:
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        print(f"  [individual, for reference only] {name:24s} point={point[name]:.4f} "
              f"CI=[{lo:.4f}, {hi:.4f}]")

    return dict(
        tau=tau, forced_group=sorted(forced_group),
        point={name: point[name] for name in probes},
        point_diff=point_diff,
        ci_diff=[float(ci_diff[0]), float(ci_diff[1])],
        excludes_zero=excludes_zero,
        individual_ci={name: [float(x) for x in np.percentile(boot[name], [2.5, 97.5])]
                        for name in probes},
        n_resamples=N_RESAMPLES, seed=SEED, time_s=dt,
    )


def main():
    print("Loading val GT and oracle-box rows ...")
    gt_dict = load_val_gt()
    rows = load_oracle_rows()
    _, log_priors_view, _ = emit.compute_class_priors(ROOT / "configs/crop_manifest.parquet", level="view")
    probes = {name: load_probe(name) for name in PROBE_CHECKPOINTS}

    results = {}
    for k in (3, 10):
        results[k] = run_k(k, gt_dict, rows, log_priors_view, probes)

    out_path = ROOT / "data/processed/paired_bootstrap_part5.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
