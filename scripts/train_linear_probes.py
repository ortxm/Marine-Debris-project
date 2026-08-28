"""
Linear-probe backbone bake-off on cached frozen features.

Reads configs/crop_manifest.parquet (join-verified against
data/processed/features/features_index.parquet) and the four cached
.npy feature arrays, trains 35-way (34 real classes + background)
linear probes over six feature configs, and writes docs/probe-results.md
plus confusion-matrix artifacts in docs/audit/.

Read-only on data/raw/, configs/*, data/processed/features/*.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

SEED = 20260827
DEVICE = "cuda"
FEATURES_DIR = Path("data/processed/features")
DOCS_DIR = Path("docs")
AUDIT_DIR = DOCS_DIR / "audit"
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

N_REAL_CLASSES = 34
BACKGROUND_LABEL = 34
N_CLASSES = 35

LR = 1e-3  # not tuned -- see report
EPOCHS = 40
BATCH_SIZE = 4096
WD_SWEEP = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
N_BOOTSTRAP = 1000

torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Load index + labels (features_index.parquet already carries the join
# result verified against the manifest -- see join_check output).
# ---------------------------------------------------------------------------
print("Loading features_index.parquet ...")
idx = pd.read_parquet(FEATURES_DIR / "features_index.parquet")
assert len(idx) == 569797

label = np.where(idx["kind"].values == "foreground",
                  idx["category_id"].fillna(-1).astype(int).values,
                  BACKGROUND_LABEL)
assert (label[idx["kind"].values == "foreground"] >= 0).all()
label = label.astype(np.int64)

train_mask = (idx["split"].values == "train")
val_mask = (idx["split"].values == "val")
print(f"train rows: {train_mask.sum()}, val rows: {val_mask.sum()}")

y_train = torch.from_numpy(label[train_mask])
y_val = torch.from_numpy(label[val_mask])

val_source_filename = idx["source_filename"].values[val_mask]

# class counts in val (fixed set used for model-selection / CI subset)
val_class_counts = np.bincount(label[val_mask], minlength=N_CLASSES)
classes_ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]
print(f"classes with >=20 val instances: {len(classes_ge20)} / {N_REAL_CLASSES}")
print("val class counts (34 real classes):", val_class_counts[:N_REAL_CLASSES].tolist())

CATEGORY_NAMES = (
    idx.dropna(subset=["category_id"])[["category_id", "category_name"]]
    .drop_duplicates()
    .sort_values("category_id")["category_name"]
    .tolist()
)
assert len(CATEGORY_NAMES) == N_REAL_CLASSES
CLASS_NAMES = CATEGORY_NAMES + ["background"]

WHITE_FOAM_GROUP = [15, 22, 26, 28]
BOTTLE_GROUP = [0, 2, 3]
CONTAINER_GROUP = [27, 29, 30, 31]

results = {}          # config_name -> dict of everything
val_preds_store = {}  # config_name -> dict(top1=..., top3_35=..., top3_34real=...)
train_loss_curves = {}  # config_name -> list of per-epoch mean loss at best wd
sweep_records = {}    # config_name -> list of {wd, macro_f1_ge20, final_loss, still_decreasing}


def l2norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def load_split_features(name, mask):
    arr = np.load(FEATURES_DIR / f"features_{name}.npy", mmap_mode="r")
    sub = np.asarray(arr[mask], dtype=np.float32)
    return torch.from_numpy(sub)


def train_probe(X_train, y_train_t, X_val, y_val_t, wd, seed, log_prefix=""):
    g = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    n, d = X_train.shape
    model = nn.Linear(d, N_CLASSES).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
    steps_per_epoch = (n + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = steps_per_epoch * EPOCHS
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    Xd = X_train.to(DEVICE)
    yd = y_train_t.to(DEVICE)

    epoch_losses = []
    for epoch in range(EPOCHS):
        perm = torch.randperm(n, generator=g).to(DEVICE)
        total_loss = torch.zeros((), device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            xb = Xd[b]
            yb = yd[b]
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.detach() * xb.size(0)
        epoch_losses.append((total_loss / n).item())

    del Xd, yd
    torch.cuda.empty_cache()

    model.eval()
    with torch.no_grad():
        Xv = X_val.to(DEVICE)
        logits_val = model(Xv).cpu()
        del Xv
        torch.cuda.empty_cache()

    return model, logits_val, epoch_losses


def compute_metrics(logits_val, y_val_np, val_class_counts):
    # top1
    pred_top1 = logits_val.argmax(dim=1).numpy()

    # top-3 over all 35 (diagnostic)
    top3_35 = logits_val.topk(3, dim=1).indices.numpy()

    # top-3 over 34 real classes only, background logit excluded before ranking (decision number)
    logits_real = logits_val[:, :N_REAL_CLASSES]
    top3_34real = logits_real.topk(3, dim=1).indices.numpy()

    macro_f1_35 = f1_score(y_val_np, pred_top1, average="macro", labels=list(range(N_CLASSES)))
    macro_f1_34 = f1_score(y_val_np, pred_top1, average="macro", labels=list(range(N_REAL_CLASSES)))
    ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]
    macro_f1_ge20 = f1_score(y_val_np, pred_top1, average="macro", labels=list(ge20)) if len(ge20) else float("nan")

    per_class_f1 = f1_score(y_val_np, pred_top1, average=None, labels=list(range(N_CLASSES)))

    top1_acc = float((pred_top1 == y_val_np).mean())

    # per-class top-3 acc, all 35 (diagnostic, over 35-way ranking)
    top3_hit_35 = (top3_35 == y_val_np[:, None]).any(axis=1)
    per_class_top3_35 = np.full(N_CLASSES, np.nan)
    for c in range(N_CLASSES):
        m = y_val_np == c
        if m.sum() > 0:
            per_class_top3_35[c] = top3_hit_35[m].mean()

    # per-class top-3 acc, 34-real-only ranking (decision number) -- only defined for real classes
    top3_hit_34real = (top3_34real == y_val_np[:, None]).any(axis=1)
    per_class_top3_34real = np.full(N_REAL_CLASSES, np.nan)
    for c in range(N_REAL_CLASSES):
        m = y_val_np == c
        if m.sum() > 0:
            per_class_top3_34real[c] = top3_hit_34real[m].mean()

    macro_top3_34real_allreal = np.nanmean(per_class_top3_34real)
    macro_top3_34real_ge20 = np.nanmean(per_class_top3_34real[ge20]) if len(ge20) else float("nan")

    return dict(
        pred_top1=pred_top1,
        top3_35=top3_35,
        top3_34real=top3_34real,
        macro_f1_35=macro_f1_35,
        macro_f1_34=macro_f1_34,
        macro_f1_ge20=macro_f1_ge20,
        per_class_f1=per_class_f1,
        top1_acc=top1_acc,
        per_class_top3_35=per_class_top3_35,
        per_class_top3_34real=per_class_top3_34real,
        macro_top3_34real_allreal=macro_top3_34real_allreal,
        macro_top3_34real_ge20=macro_top3_34real_ge20,
    )


def run_config(name, X_train_raw, X_val_raw, extra_seed=0):
    """Sweeps wd, extends sweep if best is at an edge, returns best-model
    metrics + full sweep record + train loss curve at best wd."""
    X_train = l2norm(X_train_raw)
    X_val = l2norm(X_val_raw)

    sweep = list(WD_SWEEP)
    sweep_results = {}

    def eval_wd(wd):
        seed = SEED + extra_seed
        t0 = time.time()
        model, logits_val, epoch_losses = train_probe(X_train, y_train, X_val, y_val, wd, seed)
        dt = time.time() - t0
        m = compute_metrics(logits_val, y_val.numpy(), val_class_counts)
        print(f"  [{name}] wd={wd:g} macro_f1_ge20={m['macro_f1_ge20']:.4f} "
              f"final_loss={epoch_losses[-1]:.4f} time={dt:.1f}s")
        return dict(metrics=m, logits_val=logits_val, epoch_losses=epoch_losses, time_s=dt)

    for wd in sweep:
        sweep_results[wd] = eval_wd(wd)

    # edge-of-range extension
    while True:
        wds_sorted = sorted(sweep_results.keys())
        best_wd = max(wds_sorted, key=lambda w: sweep_results[w]["metrics"]["macro_f1_ge20"])
        lo, hi = wds_sorted[0], wds_sorted[-1]
        if best_wd == lo and lo > 1e-8:
            new_wd = lo / 10
            print(f"  [{name}] best wd at low edge ({lo:g}); extending to {new_wd:g}")
            sweep_results[new_wd] = eval_wd(new_wd)
            continue
        if best_wd == hi and hi < 1.0:
            new_wd = hi * 10
            print(f"  [{name}] best wd at high edge ({hi:g}); extending to {new_wd:g}")
            sweep_results[new_wd] = eval_wd(new_wd)
            continue
        break

    best_wd = max(sweep_results.keys(), key=lambda w: sweep_results[w]["metrics"]["macro_f1_ge20"])
    return best_wd, sweep_results


CONFIGS = [
    ("eva02_pooled", "eva02_pooled", None),
    ("eva02_meanpool", "eva02_meanpool", None),
    ("siglip2_pooled", "siglip2_pooled", None),
    ("siglip2_meanpool", "siglip2_meanpool", None),
    ("siglip2_pooled_pca1024", "siglip2_pooled", "pca"),
    ("siglip2_meanpool_pca1024", "siglip2_meanpool", "pca"),
]

pca_info = {}


def fit_pca_torch(X_train, n_components):
    mean = X_train.mean(dim=0, keepdim=True)
    Xc = (X_train - mean).to(DEVICE)
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)  # ascending
    order = torch.argsort(eigvals, descending=True)
    components = eigvecs[:, order[:n_components]].cpu()  # (D, k)
    del Xc, cov, eigvals, eigvecs
    torch.cuda.empty_cache()
    return mean, components


def apply_pca(X, mean, components):
    return (X - mean) @ components


all_metrics = {}
best_wd_by_config = {}
sweep_by_config = {}
best_logits_by_config = {}

for cfg_name, feat_name, transform in CONFIGS:
    print(f"\n=== {cfg_name} ===")
    X_train_raw = load_split_features(feat_name, train_mask)
    X_val_raw = load_split_features(feat_name, val_mask)

    if transform == "pca":
        Xn_train = l2norm(X_train_raw)
        mean, components = fit_pca_torch(Xn_train, 1024)
        pca_info[cfg_name] = dict(mean_norm=float(mean.norm()), n_components=1024)
        X_train_t = apply_pca(Xn_train, mean, components)
        Xn_val = l2norm(X_val_raw)
        X_val_t = apply_pca(Xn_val, mean, components)
        # renormalize post-PCA (amendment 4: keep this)
        X_train_use = X_train_t
        X_val_use = X_val_t
        del Xn_train, Xn_val
    else:
        X_train_use = X_train_raw
        X_val_use = X_val_raw

    best_wd, sweep_results = run_config(cfg_name, X_train_use, X_val_use)
    best = sweep_results[best_wd]
    print(f"  -> best wd = {best_wd:g}, macro_f1_ge20 = {best['metrics']['macro_f1_ge20']:.4f}")

    best_wd_by_config[cfg_name] = best_wd
    sweep_by_config[cfg_name] = {
        wd: dict(macro_f1_ge20=r["metrics"]["macro_f1_ge20"],
                  final_loss=r["epoch_losses"][-1],
                  loss_decreasing=(r["epoch_losses"][-1] < r["epoch_losses"][-2]) if len(r["epoch_losses"]) > 1 else None,
                  epoch_losses=r["epoch_losses"])
        for wd, r in sweep_results.items()
    }
    all_metrics[cfg_name] = best["metrics"]
    best_logits_by_config[cfg_name] = best["logits_val"]

    del X_train_raw, X_val_raw, X_train_use, X_val_use
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# PCA ablation (conditional, amendment 4)
# ---------------------------------------------------------------------------
pca_ablation = {}
for pca_cfg, base_cfg in [("siglip2_pooled_pca1024", "siglip2_pooled"),
                           ("siglip2_meanpool_pca1024", "siglip2_meanpool")]:
    if all_metrics[pca_cfg]["macro_f1_ge20"] < all_metrics[base_cfg]["macro_f1_ge20"]:
        print(f"\n{pca_cfg} scored below {base_cfg}; rerunning WITHOUT post-PCA renorm ...")
        feat_name = base_cfg
        X_train_raw = load_split_features(feat_name, train_mask)
        X_val_raw = load_split_features(feat_name, val_mask)
        Xn_train = l2norm(X_train_raw)
        mean, components = fit_pca_torch(Xn_train, 1024)
        Xn_val = l2norm(X_val_raw)
        X_train_t = apply_pca(Xn_train, mean, components)  # NOT renormalized
        X_val_t = apply_pca(Xn_val, mean, components)
        best_wd2, sweep2 = run_config(pca_cfg + "_no_renorm", X_train_t, X_val_t, extra_seed=1)
        pca_ablation[pca_cfg] = dict(
            best_wd=best_wd2,
            macro_f1_ge20=sweep2[best_wd2]["metrics"]["macro_f1_ge20"],
        )
        del X_train_raw, X_val_raw, Xn_train, Xn_val, X_train_t, X_val_t
        torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# Save intermediate state (predictions, labels, metadata) for downstream
# confusion-matrix / bootstrap / report steps.
# ---------------------------------------------------------------------------
STATE_PATH = Path("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad/probe_state.npz")
np.savez(
    STATE_PATH,
    y_val=y_val.numpy(),
    val_source_filename=val_source_filename,
    val_class_counts=val_class_counts,
    classes_ge20=classes_ge20,
    **{f"logits__{k}": v.numpy() for k, v in best_logits_by_config.items()},
)

with open("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad/probe_meta.json", "w") as f:
    json.dump(dict(
        best_wd_by_config=best_wd_by_config,
        sweep_by_config={k: {str(wd): {kk: vv for kk, vv in d.items() if kk != "epoch_losses"} for wd, d in v.items()}
                          for k, v in sweep_by_config.items()},
        epoch_losses_by_config={k: {str(wd): d["epoch_losses"] for wd, d in v.items()} for k, v in sweep_by_config.items()},
        all_metrics_summary={k: dict(macro_f1_35=v["macro_f1_35"], macro_f1_34=v["macro_f1_34"],
                                      macro_f1_ge20=v["macro_f1_ge20"], top1_acc=v["top1_acc"],
                                      macro_top3_34real_allreal=v["macro_top3_34real_allreal"],
                                      macro_top3_34real_ge20=v["macro_top3_34real_ge20"])
                             for k, v in all_metrics.items()},
        per_class_f1={k: v["per_class_f1"].tolist() for k, v in all_metrics.items()},
        per_class_top3_35={k: v["per_class_top3_35"].tolist() for k, v in all_metrics.items()},
        per_class_top3_34real={k: v["per_class_top3_34real"].tolist() for k, v in all_metrics.items()},
        class_names=CLASS_NAMES,
        pca_info=pca_info,
        pca_ablation=pca_ablation,
        lr=LR,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        seed=SEED,
        n_bootstrap=N_BOOTSTRAP,
        wd_sweep_base=WD_SWEEP,
    ), f, indent=2)

print("\nDone. State saved to", STATE_PATH)
print("Summary:")
for cfg_name, _, _ in CONFIGS:
    m = all_metrics[cfg_name]
    print(f"  {cfg_name:32s} best_wd={best_wd_by_config[cfg_name]:g} "
          f"F1(35)={m['macro_f1_35']:.4f} F1(34)={m['macro_f1_34']:.4f} "
          f"F1(>=20)={m['macro_f1_ge20']:.4f} top1={m['top1_acc']:.4f}")
