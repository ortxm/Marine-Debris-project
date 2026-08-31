"""
Part 6 (appendix, strictly separated from the main result) -- convergence
budget probe. Session 3 left "siglip2_meanpool__P3 never converged at 200
epochs" open on the assumption that a longer budget was expensive;
gate_a_retrain.py takes 12.3s for this config, so it isn't.

Retrains siglip2_meanpool__P3 at 400, 800, 1600 epochs (lr=1e-3, wd=1e-5),
and siglip2_pooled__P2 at 400 epochs only (lr=3e-4, wd=1e-5) as a
reference to confirm it is genuinely converged rather than merely slower.
Same seed, same training code path as scripts/gate_a_retrain.py (copied
verbatim, only EPOCHS varies) -- each epoch budget is an independent
from-scratch training run (fresh cosine schedule over that budget), not a
continuation of the 200-epoch run.

GPU (the only Part-6 GPU use in this session; everything else is
CPU-only). Reads configs/feature_preprocessing.npz via
src/feature_preprocessing.py (frozen, never refit) and
data/processed/features/ (cached, no extraction).

Checkpoints saved under NEW distinct names -- the existing 200-epoch
checkpoints (siglip2_meanpool__P3__lr0.001.pt,
siglip2_pooled__P2__lr0.0003.pt), which every number in Parts 2-5 depends
on, are never touched:
  data/processed/gate_a_probes/siglip2_meanpool__P3__lr0.001__ep{400,800,1600}.pt
  data/processed/gate_a_probes/siglip2_pooled__P2__lr0.0003__ep400.pt

Does NOT re-run Parts 2-4 against these checkpoints and does NOT change
the recommendation on their basis -- this only answers: how much F1 is
left on the table at longer budgets, and is the probe's capacity (as
opposed to the head architecture) the binding constraint.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_preprocessing import apply_preprocessing  # noqa: E402

SEED = 20260827
DEVICE = "cuda"
FEATURES_DIR = ROOT / "data/processed/features"
OUT_DIR = ROOT / "data/processed/gate_a_probes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_REAL_CLASSES = 34
BACKGROUND_LABEL = 34
N_CLASSES = 35
BATCH_SIZE = 4096

RUNS = [
    dict(cfg_name="siglip2_meanpool__P3", rep="siglip2_meanpool", preproc="P3",
         wd=1e-5, lr=1e-3, epochs=400),
    dict(cfg_name="siglip2_meanpool__P3", rep="siglip2_meanpool", preproc="P3",
         wd=1e-5, lr=1e-3, epochs=800),
    dict(cfg_name="siglip2_meanpool__P3", rep="siglip2_meanpool", preproc="P3",
         wd=1e-5, lr=1e-3, epochs=1600),
    dict(cfg_name="siglip2_pooled__P2", rep="siglip2_pooled", preproc="P2",
         wd=1e-5, lr=3e-4, epochs=400),
]

# reference points already established (200 epochs, docs/probe-results-2.md /
# gate_a_results.json), printed alongside for the "how much left on the
# table" comparison -- not reproduced, not touched.
REFERENCE_200EP = {
    "siglip2_meanpool__P3": dict(f1_ge20=0.8242, final_loss=0.2467, decreasing_at_end=True),
    "siglip2_pooled__P2": dict(f1_ge20=0.8163, final_loss=0.3920, decreasing_at_end=False),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_split_features(rep, mask):
    arr = np.load(FEATURES_DIR / f"features_{rep}.npy", mmap_mode="r")
    return torch.from_numpy(np.asarray(arr[mask], dtype=np.float32))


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

    return model, logits_val, epoch_losses


def main():
    log("loading features_index.parquet")
    idx = pd.read_parquet(FEATURES_DIR / "features_index.parquet")
    assert len(idx) == 569797

    label = np.where(idx["kind"].values == "foreground",
                      idx["category_id"].fillna(-1).astype(int).values,
                      BACKGROUND_LABEL).astype(np.int64)
    train_mask = (idx["split"].values == "train")
    val_mask = (idx["split"].values == "val")

    y_train = torch.from_numpy(label[train_mask])
    y_val_np = label[val_mask]
    val_class_counts = np.bincount(label[val_mask], minlength=N_CLASSES)
    classes_ge20 = np.where(val_class_counts[:N_REAL_CLASSES] >= 20)[0]

    # cache preprocessed features per (rep, preproc) so repeated epoch
    # budgets for the same config don't redo preprocessing each time
    feat_cache = {}
    results = []

    for spec in RUNS:
        cfg_name, rep, preproc, wd, lr, epochs = (
            spec["cfg_name"], spec["rep"], spec["preproc"], spec["wd"], spec["lr"], spec["epochs"])
        log(f"=== {cfg_name} epochs={epochs} (rep={rep} preproc={preproc} wd={wd:g} lr={lr:g}) ===")

        key = (rep, preproc)
        if key not in feat_cache:
            X_train_raw = load_split_features(rep, train_mask)
            X_val_raw = load_split_features(rep, val_mask)
            X_train = apply_preprocessing(preproc, rep, X_train_raw, device=DEVICE).cpu()
            X_val = apply_preprocessing(preproc, rep, X_val_raw, device=DEVICE).cpu()
            del X_train_raw, X_val_raw
            torch.cuda.empty_cache()
            feat_cache[key] = (X_train, X_val)
        X_train, X_val = feat_cache[key]

        t0 = time.time()
        model, logits_val, epoch_losses = train_probe(
            X_train, y_train, X_val, torch.from_numpy(y_val_np), wd, lr, epochs, SEED)
        dt = time.time() - t0

        pred = logits_val.argmax(dim=1).numpy()
        f1 = f1_score(y_val_np, pred, average="macro", labels=list(classes_ge20))
        decreasing = epoch_losses[-1] < epoch_losses[-2]

        ref = REFERENCE_200EP[cfg_name]
        log(f"  F1(>=20)={f1:.4f} (200ep ref={ref['f1_ge20']:.4f}, delta={f1 - ref['f1_ge20']:+.4f})  "
            f"final_loss={epoch_losses[-1]:.4f} (200ep ref={ref['final_loss']:.4f})  "
            f"decreasing_at_end={decreasing} (200ep ref={ref['decreasing_at_end']})  time={dt:.1f}s")

        ckpt_path = OUT_DIR / f"{cfg_name}__lr{lr:g}__ep{epochs}.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "cfg_name": cfg_name, "rep": rep, "preproc": preproc,
            "wd": wd, "lr": lr, "epochs": epochs, "seed": SEED,
            "f1_ge20": f1, "final_loss": epoch_losses[-1],
        }, ckpt_path)

        results.append(dict(
            cfg_name=cfg_name, rep=rep, preproc=preproc, wd=wd, lr=lr, epochs=epochs,
            f1_ge20=float(f1), final_loss=epoch_losses[-1], decreasing_at_end=bool(decreasing),
            time_s=dt, checkpoint=str(ckpt_path.relative_to(ROOT)),
            reference_200ep=ref,
        ))

    for key, (X_train, X_val) in feat_cache.items():
        del X_train, X_val
    torch.cuda.empty_cache()

    out_path = OUT_DIR / "convergence_budget_part6_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Part 6 summary ===")
    for r in results:
        print(f"  {r['cfg_name']:24s} epochs={r['epochs']:<5} F1(>=20)={r['f1_ge20']:.4f}  "
              f"final_loss={r['final_loss']:.4f}  decreasing_at_end={r['decreasing_at_end']}  "
              f"time={r['time_s']:.1f}s")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
