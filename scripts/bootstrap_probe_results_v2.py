"""Bootstrap 95% CIs (resampled by source image) for all 18 v2 configs."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

SCRATCH = Path("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad")
STATE = np.load(SCRATCH / "probe_state_v2.npz", allow_pickle=True)
META = json.load(open(SCRATCH / "probe_meta_v2.json"))

SEED = META["seed"]
N_BOOTSTRAP = 1000
CONFIGS = META["configs"]

y_val = STATE["y_val"]
val_source_filename = STATE["val_source_filename"]
classes_ge20 = STATE["classes_ge20"]

pred_by_config = {c: STATE[f"logits__{c}"].argmax(axis=1) for c in CONFIGS}

unique_images, inverse = np.unique(val_source_filename, return_inverse=True)
image_to_rows = {i: np.where(inverse == i)[0] for i in range(len(unique_images))}
n_images = len(unique_images)

rng = np.random.default_rng(SEED)
boot_f1 = {c: np.empty(N_BOOTSTRAP) for c in CONFIGS}

for b in range(N_BOOTSTRAP):
    sampled_image_idx = rng.integers(0, n_images, size=n_images)
    rows = np.concatenate([image_to_rows[i] for i in sampled_image_idx])
    yt = y_val[rows]
    for c in CONFIGS:
        yp = pred_by_config[c][rows]
        boot_f1[c][b] = f1_score(yt, yp, average="macro", labels=list(classes_ge20))

ci = {}
point = {}
for c in CONFIGS:
    lo, hi = np.percentile(boot_f1[c], [2.5, 97.5])
    ci[c] = (float(lo), float(hi))
    point[c] = float(f1_score(y_val, pred_by_config[c], average="macro", labels=list(classes_ge20)))

ranked = sorted(CONFIGS, key=lambda c: point[c], reverse=True)
print("Bootstrap 95% CI (macro F1, >=20-instance classes), resampled by source image, all 18 configs:")
for c in ranked:
    print(f"  {c:32s} point={point[c]:.4f} CI=[{ci[c][0]:.4f}, {ci[c][1]:.4f}]")


def overlap(a, b):
    return not (ci[a][0] > ci[b][1] or ci[b][0] > ci[a][1])


top1_cfg, top2_cfg = ranked[0], ranked[1]
print(f"\nTop two overall ({top1_cfg} vs {top2_cfg}): overlap = {overlap(top1_cfg, top2_cfg)}")

# decomposition-relevant pairs
pairs_of_interest = [
    ("eva02_meanpool__P1", "siglip2_meanpool__P3"),   # (b)
    ("eva02_meanpool__P4", "siglip2_pooled__P4"),      # (d) worst-siglip-P4 vs best-eva-P4
    ("eva02_meanpool__P4", "siglip2_meanpool__P4"),    # (d) best-eva-P4 vs best-siglip-P4
]
print("\nDecomposition-relevant pairwise overlaps:")
for a, b in pairs_of_interest:
    print(f"  {a} (F1={point[a]:.4f}, CI={ci[a]}) vs {b} (F1={point[b]:.4f}, CI={ci[b]}): "
          f"overlap = {overlap(a, b)}")

out = dict(
    point=point, ci={c: list(ci[c]) for c in CONFIGS}, ranked=ranked,
    top1_cfg=top1_cfg, top2_cfg=top2_cfg, top2_overlap=overlap(top1_cfg, top2_cfg),
    pairwise={f"{a}__vs__{b}": overlap(a, b) for a, b in pairs_of_interest},
)
with open(SCRATCH / "bootstrap_v2.json", "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved bootstrap_v2.json")
