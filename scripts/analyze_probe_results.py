"""
Second stage: bootstrap CIs, confusion matrix, group analyses, report writing.
Consumes state saved by scripts/train_linear_probes.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

SCRATCH = Path("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad")
STATE = np.load(SCRATCH / "probe_state.npz", allow_pickle=True)
with open(SCRATCH / "probe_meta.json") as f:
    META = json.load(f)

SEED = META["seed"]
N_REAL = 34
BG = 34
N_CLASSES = 35
N_BOOTSTRAP = META["n_bootstrap"]

y_val = STATE["y_val"]
val_source_filename = STATE["val_source_filename"]
val_class_counts = STATE["val_class_counts"]
classes_ge20 = STATE["classes_ge20"]
class_names = META["class_names"]

CONFIG_ORDER = ["eva02_pooled", "eva02_meanpool", "siglip2_pooled", "siglip2_meanpool",
                "siglip2_pooled_pca1024", "siglip2_meanpool_pca1024"]

logits_by_config = {c: STATE[f"logits__{c}"] for c in CONFIG_ORDER}
pred_by_config = {c: logits_by_config[c].argmax(axis=1) for c in CONFIG_ORDER}

# ---------------------------------------------------------------------------
# Bootstrap CIs, resampled by source image
# ---------------------------------------------------------------------------
unique_images, inverse = np.unique(val_source_filename, return_inverse=True)
image_to_rows = {i: np.where(inverse == i)[0] for i in range(len(unique_images))}
n_images = len(unique_images)

rng = np.random.default_rng(SEED)
boot_f1 = {c: np.empty(N_BOOTSTRAP) for c in CONFIG_ORDER}

for b in range(N_BOOTSTRAP):
    sampled_image_idx = rng.integers(0, n_images, size=n_images)
    rows = np.concatenate([image_to_rows[i] for i in sampled_image_idx])
    yt = y_val[rows]
    for c in CONFIG_ORDER:
        yp = pred_by_config[c][rows]
        boot_f1[c][b] = f1_score(yt, yp, average="macro", labels=list(classes_ge20))

ci = {}
point = {}
for c in CONFIG_ORDER:
    lo, hi = np.percentile(boot_f1[c], [2.5, 97.5])
    ci[c] = (float(lo), float(hi))
    point[c] = float(f1_score(y_val, pred_by_config[c], average="macro", labels=list(classes_ge20)))

ranked = sorted(CONFIG_ORDER, key=lambda c: point[c], reverse=True)
top1_cfg, top2_cfg = ranked[0], ranked[1]
overlap = not (ci[top1_cfg][0] > ci[top2_cfg][1] or ci[top2_cfg][0] > ci[top1_cfg][1])

print("Bootstrap 95% CI (macro F1, >=20-instance classes), resampled by source image:")
for c in ranked:
    print(f"  {c:32s} point={point[c]:.4f} CI=[{ci[c][0]:.4f}, {ci[c][1]:.4f}]")
print(f"\nTop two configs: {top1_cfg} vs {top2_cfg} -> overlap = {overlap}")

# ---------------------------------------------------------------------------
# Best overall config -> confusion matrix + group analyses
# ---------------------------------------------------------------------------
best_cfg = top1_cfg
best_pred = pred_by_config[best_cfg]
best_logits = logits_by_config[best_cfg]
best_logits_real = best_logits[:, :N_REAL]
best_top3_34real = np.argsort(-best_logits_real, axis=1)[:, :3]

real_mask = y_val < N_REAL
cm = np.zeros((N_REAL, N_REAL), dtype=np.int64)
for t, p in zip(y_val[real_mask], best_pred[real_mask]):
    if p < N_REAL:
        cm[t, p] += 1

pred_bg_count_per_class = np.zeros(N_REAL, dtype=np.int64)
for t, p in zip(y_val[real_mask], best_pred[real_mask]):
    if p == BG:
        pred_bg_count_per_class[t] += 1

cm_df = pd.DataFrame(cm, index=class_names[:N_REAL], columns=class_names[:N_REAL])
cm_df.to_csv(Path("docs/audit/confusion_matrix_34x34_raw.csv"))

row_sums = cm.sum(axis=1, keepdims=True)
cm_row_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums != 0)
cm_row_norm_df = pd.DataFrame(cm_row_norm, index=class_names[:N_REAL], columns=class_names[:N_REAL])
cm_row_norm_df.to_csv(Path("docs/audit/confusion_matrix_34x34_row_normalized.csv"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(16, 14))
im = ax.imshow(cm_row_norm, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(N_REAL))
ax.set_yticks(range(N_REAL))
ax.set_xticklabels(class_names[:N_REAL], rotation=90, fontsize=6)
ax.set_yticklabels(class_names[:N_REAL], fontsize=6)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
ax.set_title(f"Row-normalized confusion matrix (34 real classes) -- best config: {best_cfg}")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
fig.savefig("docs/audit/confusion_matrix_34x34_row_normalized.png", dpi=150)
plt.close(fig)


def group_analysis(group, name):
    group = list(group)
    mask = np.isin(y_val, group)
    n = mask.sum()
    yt = y_val[mask]
    yp = best_pred[mask]
    top3r = best_top3_34real[mask]

    correct = (yp == yt)
    wrong = ~correct
    internal = wrong & np.isin(yp, group)
    external = wrong & ~np.isin(yp, group) & (yp != BG)
    to_bg = wrong & (yp == BG)
    n_wrong = wrong.sum()

    top1_acc = correct.mean()
    top3_recall = np.array([yt[i] in top3r[i] for i in range(n)]).mean()

    return dict(
        name=name, group=group, n=int(n),
        top1_acc=float(top1_acc),
        top3_recall_34real=float(top3_recall),
        n_wrong=int(n_wrong),
        internal_error_frac=float(internal.sum() / n_wrong) if n_wrong else float("nan"),
        external_error_frac=float(external.sum() / n_wrong) if n_wrong else float("nan"),
        to_background_frac=float(to_bg.sum() / n_wrong) if n_wrong else float("nan"),
    )


WHITE_FOAM = [15, 22, 26, 28]
BOTTLE = [0, 2, 3]
CONTAINER = [27, 29, 30, 31]

white_foam_res = group_analysis(WHITE_FOAM, "white_foam")
bottle_res = group_analysis(BOTTLE, "bottle")
container_res = group_analysis(CONTAINER, "container")


def pair_confusion(a, b):
    mask_a = y_val == a
    mask_b = y_val == b
    a_to_b = ((best_pred[mask_a] == b).sum(), mask_a.sum())
    b_to_a = ((best_pred[mask_b] == a).sum(), mask_b.sum())
    return dict(a=a, b=b, a_name=class_names[a], b_name=class_names[b],
                a_to_b_count=int(a_to_b[0]), a_total=int(a_to_b[1]),
                b_to_a_count=int(b_to_a[0]), b_total=int(b_to_a[1]))


fg_vs_ftb = pair_confusion(16, 33)       # fishing_gear vs fish_trap_and_bait
nfpc_vs_ftb = pair_confusion(31, 33)     # non_food_plastic_container vs fish_trap_and_bait

zero_correct = [class_names[c] for c in range(N_REAL) if cm[c, c] == 0]

bg_mask_true = (y_val == BG)
bg_mask_pred = (best_pred == BG)
bg_precision = float(((best_pred == BG) & (y_val == BG)).sum() / max(bg_mask_pred.sum(), 1))
bg_recall = float(((best_pred == BG) & (y_val == BG)).sum() / max(bg_mask_true.sum(), 1))

print(f"\nBest overall config: {best_cfg}")
print(f"Zero-correct-prediction classes ({len(zero_correct)}): {zero_correct}")
print(f"Background precision={bg_precision:.4f} recall={bg_recall:.4f}")
print(f"White foam group: {white_foam_res}")
print(f"Bottle group: {bottle_res}")
print(f"Container group: {container_res}")
print(f"fishing_gear<->fish_trap_and_bait: {fg_vs_ftb}")
print(f"non_food_plastic_container<->fish_trap_and_bait: {nfpc_vs_ftb}")

out = dict(
    boot_ci={c: dict(point=point[c], ci_lo=ci[c][0], ci_hi=ci[c][1]) for c in CONFIG_ORDER},
    top1_cfg=top1_cfg, top2_cfg=top2_cfg, overlap=bool(overlap),
    best_cfg=best_cfg,
    zero_correct=zero_correct,
    bg_precision=bg_precision, bg_recall=bg_recall,
    white_foam=white_foam_res, bottle=bottle_res, container=container_res,
    fg_vs_ftb=fg_vs_ftb, nfpc_vs_ftb=nfpc_vs_ftb,
    pred_bg_count_per_class={class_names[i]: int(pred_bg_count_per_class[i]) for i in range(N_REAL)},
)
with open(SCRATCH / "analysis_out.json", "w") as f:
    json.dump(out, f, indent=2)

print("\nSaved analysis_out.json, confusion_matrix_34x34_raw.csv, "
      "confusion_matrix_34x34_row_normalized.csv/.png")
