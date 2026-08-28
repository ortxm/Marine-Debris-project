"""200-epoch x lr-sweep convergence check for the top-3 configs from the v2 grid."""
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
N_CLASSES = 35
BACKGROUND_LABEL = 34
BATCH_SIZE = 4096
LRS = [3e-4, 1e-3, 3e-3]
EPOCHS = 200

META = json.load(open(SCRATCH / "probe_meta_v2.json"))
best_wd_by_config = META["best_wd_by_config"]

TOP3 = ["siglip2_pooled__P2", "siglip2_meanpool__P3", "siglip2_pooled__P1"]
REP_PREPROC = {c: (c.split("__")[0], c.split("__")[1]) for c in TOP3}
print("Top-3 configs under test:", REP_PREPROC)

torch.manual_seed(SEED)
np.random.seed(SEED)

idx = pd.read_parquet(FEATURES_DIR / "features_index.parquet")
label = np.where(idx["kind"].values == "foreground",
                  idx["category_id"].fillna(-1).astype(int).values, BACKGROUND_LABEL).astype(np.int64)
train_mask = (idx["split"].values == "train")
val_mask = (idx["split"].values == "val")
y_train = torch.from_numpy(label[train_mask])
y_val = torch.from_numpy(label[val_mask])
y_val_np = y_val.numpy()
val_class_counts = np.bincount(label[val_mask], minlength=N_CLASSES)
classes_ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]


def l2norm(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)


def load_split_features(name, mask):
    arr = np.load(FEATURES_DIR / f"features_{name}.npy", mmap_mode="r")
    return torch.from_numpy(np.asarray(arr[mask], dtype=np.float32))


def fit_pca_torch(X_train_gpu, n_components):
    mean = X_train_gpu.mean(dim=0, keepdim=True)
    Xc = X_train_gpu - mean
    cov = (Xc.T @ Xc) / (Xc.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    order = torch.argsort(eigvals, descending=True)
    components = eigvecs[:, order[:n_components]]
    return mean, components


def apply_preprocessing(preproc, X_train_raw, X_val_raw):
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
    out_train_cpu, out_val_cpu = out_train.cpu(), out_val.cpu()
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_epoch * epochs)
    Xd = X_train.to(DEVICE)
    yd = y_train_t.to(DEVICE)
    epoch_losses = []
    for epoch in range(epochs):
        perm = torch.randperm(n, generator=g).to(DEVICE)
        total_loss = torch.zeros((), device=DEVICE)
        for i in range(0, n, BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            xb, yb = Xd[b], yd[b]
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
    return logits_val, epoch_losses


def compute_f1_ge20(logits_val):
    pred = logits_val.argmax(dim=1).numpy()
    return f1_score(y_val_np, pred, average="macro", labels=list(classes_ge20))


results = {}
for cfg in TOP3:
    rep, preproc = REP_PREPROC[cfg]
    print(f"\n=== {cfg} (rep={rep}, preproc={preproc}) ===")
    X_train_raw = load_split_features(rep, train_mask)
    X_val_raw = load_split_features(rep, val_mask)
    X_train, X_val = apply_preprocessing(preproc, X_train_raw, X_val_raw)
    del X_train_raw, X_val_raw

    wd = best_wd_by_config[cfg]
    results[cfg] = {}
    for lr in LRS:
        t0 = time.time()
        logits_val, epoch_losses = train_probe(X_train, y_train, X_val, y_val, wd, lr, EPOCHS, SEED)
        dt = time.time() - t0
        f1 = compute_f1_ge20(logits_val)
        decreasing = epoch_losses[-1] < epoch_losses[-2]
        print(f"  lr={lr:g} wd={wd:g} epochs={EPOCHS} F1(>=20)={f1:.4f} "
              f"final_loss={epoch_losses[-1]:.4f} decreasing_at_end={decreasing} time={dt:.1f}s")
        results[cfg][lr] = dict(f1_ge20=f1, final_loss=epoch_losses[-1],
                                 loss_decreasing=decreasing, wd=wd)
    del X_train, X_val
    torch.cuda.empty_cache()

with open(SCRATCH / "convergence_v2.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n=== Convergence-check summary ===")
baseline_order = TOP3  # 40-epoch/lr=1e-3 ranking, by construction (sorted desc)
for cfg in TOP3:
    best_lr = max(results[cfg], key=lambda lr: results[cfg][lr]["f1_ge20"])
    print(f"  {cfg:32s} best-at-200ep: lr={best_lr:g} F1(>=20)={results[cfg][best_lr]['f1_ge20']:.4f}")

# check ranking stability at each lr against the 40-epoch baseline order
for lr in LRS:
    order_at_lr = sorted(TOP3, key=lambda c: results[c][lr]["f1_ge20"], reverse=True)
    stable = order_at_lr == baseline_order
    print(f"  lr={lr:g}: ranking={order_at_lr} stable_vs_baseline={stable}")

print("\nSaved convergence_v2.json")
