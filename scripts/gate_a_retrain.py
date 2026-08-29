"""
Gate A -- retrain reproduction, for the val-jitter robustness run
(see docs/val-jitter-manifest-methodology.md and the Request-I brief).

No probe state dicts survive from Request H, so the three configs under
test for jitter robustness must be retrained from scratch on the ORIGINAL
(un-jittered) data/processed/features/, using the hyperparameters already
recorded in docs/probe-results-2.md. This gate exists to isolate one
question before any jittered data is touched: is the retrain deterministic
enough to trust as a baseline? It uses only data that already existed
before this session (data/processed/features/, configs/feature_preprocessing.npz)
-- no dependency on features_valjitter/.

PREPROCESSING: loads the FROZEN train statistics from
configs/feature_preprocessing.npz via src/feature_preprocessing.py. Never
refits mean, std, or PCA components here.

Configs (rep, preproc, wd, lr(s)) -- wd values are each config's own
40-epoch-grid best from docs/probe-results-2.md; lr values are each
config's own best-at-200-epochs from the same doc, EXCEPT eva02_meanpool__P4,
which was never part of that 200-epoch convergence check and has no
established best lr -- swept here over [3e-4, 1e-3, 3e-3], all three
reported, nothing picked silently.

  siglip2_pooled__P2    wd=1e-5  lr=3e-4            (expected F1(>=20)=0.8163)
  siglip2_meanpool__P3  wd=1e-5  lr=1e-3             (expected F1(>=20)=0.8242)
  eva02_meanpool__P4    wd=1e-2  lr in {3e-4,1e-3,3e-3}  (no prior 200ep number)

Outputs:
  data/processed/gate_a_probes/<cfg>__lr<lr>.pt        state_dict per run
  data/processed/gate_a_probes/gate_a_results.json     full metrics + repro check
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
EPOCHS = 200
REPRO_TOLERANCE = 0.002  # same bar Gate B uses for its own agreement check

CONFIGS = {
    "siglip2_pooled__P2": dict(
        rep="siglip2_pooled", preproc="P2", wd=1e-5, lrs=[3e-4], expected_f1=0.8163),
    "siglip2_meanpool__P3": dict(
        rep="siglip2_meanpool", preproc="P3", wd=1e-5, lrs=[1e-3], expected_f1=0.8242),
    "eva02_meanpool__P4": dict(
        rep="eva02_meanpool", preproc="P4", wd=1e-2, lrs=[3e-4, 1e-3, 3e-3], expected_f1=None),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_split_features(rep, mask):
    arr = np.load(FEATURES_DIR / f"features_{rep}.npy", mmap_mode="r")
    sub = np.asarray(arr[mask], dtype=np.float32)
    return torch.from_numpy(sub)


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


def compute_f1_ge20(logits_val, y_val_np, classes_ge20):
    pred = logits_val.argmax(dim=1).numpy()
    return f1_score(y_val_np, pred, average="macro", labels=list(classes_ge20))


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

    results = {}
    all_pass = True

    for cfg_name, spec in CONFIGS.items():
        rep, preproc, wd = spec["rep"], spec["preproc"], spec["wd"]
        log(f"=== {cfg_name} (rep={rep} preproc={preproc} wd={wd:g}) ===")

        X_train_raw = load_split_features(rep, train_mask)
        X_val_raw = load_split_features(rep, val_mask)
        # frozen train statistics only -- apply_preprocessing never fits here
        X_train = apply_preprocessing(preproc, rep, X_train_raw, device=DEVICE).cpu()
        X_val = apply_preprocessing(preproc, rep, X_val_raw, device=DEVICE).cpu()
        del X_train_raw, X_val_raw
        torch.cuda.empty_cache()

        cfg_results = {}
        for lr in spec["lrs"]:
            t0 = time.time()
            model, logits_val, epoch_losses = train_probe(
                X_train, y_train, X_val, torch.from_numpy(y_val_np), wd, lr, EPOCHS, SEED)
            dt = time.time() - t0
            f1 = compute_f1_ge20(logits_val, y_val_np, classes_ge20)
            decreasing = epoch_losses[-1] < epoch_losses[-2]
            log(f"  lr={lr:g} wd={wd:g} epochs={EPOCHS} F1(>=20)={f1:.4f} "
                f"final_loss={epoch_losses[-1]:.4f} decreasing_at_end={decreasing} time={dt:.1f}s")

            ckpt_path = OUT_DIR / f"{cfg_name}__lr{lr:g}.pt"
            torch.save({
                "state_dict": model.state_dict(),
                "cfg_name": cfg_name, "rep": rep, "preproc": preproc,
                "wd": wd, "lr": lr, "epochs": EPOCHS, "seed": SEED,
                "f1_ge20": f1, "final_loss": epoch_losses[-1],
            }, ckpt_path)

            cfg_results[lr] = dict(f1_ge20=f1, final_loss=epoch_losses[-1],
                                    loss_decreasing=decreasing, time_s=dt,
                                    checkpoint=str(ckpt_path.relative_to(ROOT)))

        best_lr = max(cfg_results, key=lambda lr: cfg_results[lr]["f1_ge20"])
        best_f1 = cfg_results[best_lr]["f1_ge20"]
        expected = spec["expected_f1"]
        repro_pass = None
        if expected is not None:
            diff = abs(best_f1 - expected)
            repro_pass = diff <= REPRO_TOLERANCE
            all_pass = all_pass and repro_pass
            log(f"  REPRODUCTION CHECK: got {best_f1:.4f} vs expected {expected:.4f} "
                f"(diff={diff:.4f}, tol={REPRO_TOLERANCE}) -> {'PASS' if repro_pass else 'FAIL'}")
        else:
            log(f"  no prior 200-epoch number for {cfg_name} -- nothing to reproduce, "
                f"selected best lr={best_lr:g} F1(>=20)={best_f1:.4f} for downstream use")

        results[cfg_name] = dict(
            rep=rep, preproc=preproc, wd=wd,
            lr_sweep=cfg_results, best_lr=best_lr, best_f1_ge20=best_f1,
            expected_f1_ge20=expected, repro_pass=repro_pass,
        )

        del X_train, X_val
        torch.cuda.empty_cache()

    with open(OUT_DIR / "gate_a_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Gate A summary ===")
    for cfg_name, r in results.items():
        flag = "" if r["repro_pass"] is None else (" [PASS]" if r["repro_pass"] else " [FAIL]")
        print(f"  {cfg_name:24s} best_lr={r['best_lr']:g} F1(>=20)={r['best_f1_ge20']:.4f}"
              f"{flag}")

    if not all_pass:
        print("\nSTOP: at least one reproduction check FAILED -- retrain is not "
              "deterministic within tolerance, nothing downstream is comparable.")
        sys.exit(1)

    print("\nGate A PASSED for all configs with a prior 200-epoch number. "
          "Checkpoints + results.json written to", OUT_DIR)


if __name__ == "__main__":
    main()
