"""
Backbone bake-off v2: decompose the PCA confound from the v1 run
(docs/probe-results.md). Same probe/task/split as v1; the only variable is
the preprocessing applied to each of the 4 raw representations.

x0 = L2-normalize(raw)
P0: x0                                                    [reproduces v1 configs 1-4]
P1: L2renorm(x0 - mean_train(x0))
P2: L2renorm((x0 - mean_train(x0)) / std_train(x0))
P3: L2renorm(PCA_project(x0, rank=1024))   -- SigLIP only, rerun fresh
P4: L2renorm(PCA_project(x0, rank=896))    -- all 4 representations, matched rank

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
SCRATCH = Path("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad")

N_REAL_CLASSES = 34
BACKGROUND_LABEL = 34
N_CLASSES = 35

LR = 1e-3
EPOCHS = 40
BATCH_SIZE = 4096
WD_SWEEP = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

torch.manual_seed(SEED)
np.random.seed(SEED)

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

y_train = torch.from_numpy(label[train_mask])
y_val = torch.from_numpy(label[val_mask])
y_val_np = y_val.numpy()

val_source_filename = idx["source_filename"].values[val_mask]

val_class_counts = np.bincount(label[val_mask], minlength=N_CLASSES)
classes_ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]

CATEGORY_NAMES = (
    idx.dropna(subset=["category_id"])[["category_id", "category_name"]]
    .drop_duplicates()
    .sort_values("category_id")["category_name"]
    .tolist()
)
CLASS_NAMES = CATEGORY_NAMES + ["background"]


def l2norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def load_split_features(name, mask):
    arr = np.load(FEATURES_DIR / f"features_{name}.npy", mmap_mode="r")
    sub = np.asarray(arr[mask], dtype=np.float32)
    return torch.from_numpy(sub)


def fit_pca_torch(X_train_gpu, n_components):
    mean = X_train_gpu.mean(dim=0, keepdim=True)
    Xc = X_train_gpu - mean
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    components = eigvecs[:, order[:n_components]]
    del Xc, cov, eigvals, eigvecs
    return mean, components


def apply_preprocessing(preproc, X_train_raw, X_val_raw):
    """Returns (X_train_out, X_val_out) as CPU float32 tensors."""
    x0_train = l2norm(X_train_raw).to(DEVICE)
    x0_val = l2norm(X_val_raw).to(DEVICE)

    if preproc == "P0":
        out_train, out_val = x0_train, x0_val
    elif preproc == "P1":
        mean = x0_train.mean(dim=0, keepdim=True)
        out_train = l2norm(x0_train - mean)
        out_val = l2norm(x0_val - mean)
    elif preproc == "P2":
        mean = x0_train.mean(dim=0, keepdim=True)
        std = x0_train.std(dim=0, keepdim=True).clamp_min(1e-8)
        out_train = l2norm((x0_train - mean) / std)
        out_val = l2norm((x0_val - mean) / std)
    elif preproc in ("P3", "P4"):
        rank = 1024 if preproc == "P3" else 896
        mean, components = fit_pca_torch(x0_train, rank)
        out_train = l2norm((x0_train - mean) @ components)
        out_val = l2norm((x0_val - mean) @ components)
    else:
        raise ValueError(preproc)

    out_train_cpu = out_train.cpu()
    out_val_cpu = out_val.cpu()
    del x0_train, x0_val, out_train, out_val
    torch.cuda.empty_cache()
    return out_train_cpu, out_val_cpu


def train_probe(X_train, y_train_t, X_val, y_val_t, wd, lr, epochs, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    torch.manual_seed(seed)
    n, d = X_train.shape
    model = nn.Linear(d, N_CLASSES).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps_per_epoch = (n + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = steps_per_epoch * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    Xd = X_train.to(DEVICE)
    yd = y_train_t.to(DEVICE)

    epoch_losses = []
    for epoch in range(epochs):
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


def compute_metrics(logits_val, y_val_np):
    pred_top1 = logits_val.argmax(dim=1).numpy()
    logits_real = logits_val[:, :N_REAL_CLASSES]
    top3_34real = logits_real.topk(3, dim=1).indices.numpy()

    macro_f1_35 = f1_score(y_val_np, pred_top1, average="macro", labels=list(range(N_CLASSES)))
    macro_f1_34 = f1_score(y_val_np, pred_top1, average="macro", labels=list(range(N_REAL_CLASSES)))
    macro_f1_ge20 = f1_score(y_val_np, pred_top1, average="macro", labels=list(classes_ge20))
    top1_acc = float((pred_top1 == y_val_np).mean())

    top3_hit = (top3_34real == y_val_np[:, None]).any(axis=1)
    per_class_top3 = np.full(N_REAL_CLASSES, np.nan)
    for c in range(N_REAL_CLASSES):
        m = y_val_np == c
        if m.sum() > 0:
            per_class_top3[c] = top3_hit[m].mean()
    macro_top3_34real_allreal = float(np.nanmean(per_class_top3))
    macro_top3_34real_ge20 = float(np.nanmean(per_class_top3[classes_ge20]))

    return dict(pred_top1=pred_top1, macro_f1_35=macro_f1_35, macro_f1_34=macro_f1_34,
                macro_f1_ge20=macro_f1_ge20, top1_acc=top1_acc,
                macro_top3_34real_allreal=macro_top3_34real_allreal,
                macro_top3_34real_ge20=macro_top3_34real_ge20)


def run_sweep(name, X_train, X_val, lr=LR, epochs=EPOCHS, wd_sweep=None, extra_seed=0):
    wd_sweep = list(wd_sweep or WD_SWEEP)
    sweep_results = {}

    def eval_wd(wd):
        seed = SEED + extra_seed
        t0 = time.time()
        model, logits_val, epoch_losses = train_probe(X_train, y_train, X_val, y_val, wd, lr, epochs, seed)
        dt = time.time() - t0
        m = compute_metrics(logits_val, y_val_np)
        print(f"  [{name}] wd={wd:g} lr={lr:g} epochs={epochs} "
              f"F1(>=20)={m['macro_f1_ge20']:.4f} final_loss={epoch_losses[-1]:.4f} time={dt:.1f}s")
        return dict(metrics=m, logits_val=logits_val, epoch_losses=epoch_losses, time_s=dt)

    for wd in wd_sweep:
        sweep_results[wd] = eval_wd(wd)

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


REPRESENTATIONS = ["eva02_pooled", "eva02_meanpool", "siglip2_pooled", "siglip2_meanpool"]
PREPROC_ALL = ["P0", "P1", "P2", "P4"]

configs = []  # list of (cfg_name, rep, preproc)
for rep in REPRESENTATIONS:
    for p in PREPROC_ALL:
        configs.append((f"{rep}__{p}", rep, p))
for rep in ["siglip2_pooled", "siglip2_meanpool"]:
    configs.append((f"{rep}__P3", rep, "P3"))

assert len(configs) == 18

results = {}
best_wd_by_config = {}
sweep_by_config = {}
best_logits_by_config = {}

for cfg_name, rep, preproc in configs:
    print(f"\n=== {cfg_name} ===")
    X_train_raw = load_split_features(rep, train_mask)
    X_val_raw = load_split_features(rep, val_mask)
    X_train, X_val = apply_preprocessing(preproc, X_train_raw, X_val_raw)
    del X_train_raw, X_val_raw

    best_wd, sweep_results = run_sweep(cfg_name, X_train, X_val)
    best = sweep_results[best_wd]
    print(f"  -> best wd = {best_wd:g}, F1(>=20) = {best['metrics']['macro_f1_ge20']:.4f}")

    best_wd_by_config[cfg_name] = best_wd
    sweep_by_config[cfg_name] = {
        wd: dict(macro_f1_ge20=r["metrics"]["macro_f1_ge20"],
                  final_loss=r["epoch_losses"][-1],
                  loss_decreasing=(r["epoch_losses"][-1] < r["epoch_losses"][-2]) if len(r["epoch_losses"]) > 1 else None)
        for wd, r in sweep_results.items()
    }
    results[cfg_name] = best["metrics"]
    best_logits_by_config[cfg_name] = best["logits_val"]

    del X_train, X_val
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# Save state
# ---------------------------------------------------------------------------
STATE_PATH = SCRATCH / "probe_state_v2.npz"
np.savez(
    STATE_PATH,
    y_val=y_val_np,
    val_source_filename=val_source_filename,
    val_class_counts=val_class_counts,
    classes_ge20=classes_ge20,
    **{f"logits__{k}": v.numpy() for k, v in best_logits_by_config.items()},
)

with open(SCRATCH / "probe_meta_v2.json", "w") as f:
    json.dump(dict(
        best_wd_by_config=best_wd_by_config,
        sweep_by_config={k: {str(wd): d for wd, d in v.items()} for k, v in sweep_by_config.items()},
        results_summary={k: {kk: vv for kk, vv in v.items() if kk != "pred_top1"} for k, v in results.items()},
        class_names=CLASS_NAMES,
        lr=LR, epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED,
        wd_sweep_base=WD_SWEEP,
        representations=REPRESENTATIONS,
        preproc_all=PREPROC_ALL,
        configs=[c[0] for c in configs],
    ), f, indent=2)

print("\n=== 18-config summary (sorted by F1(>=20)) ===")
for cfg_name in sorted(results, key=lambda c: results[c]["macro_f1_ge20"], reverse=True):
    m = results[cfg_name]
    print(f"  {cfg_name:32s} best_wd={best_wd_by_config[cfg_name]:g} F1(>=20)={m['macro_f1_ge20']:.4f}")

print("\nDone. State saved to", STATE_PATH)
