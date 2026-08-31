"""
Part 4 -- confusion matrices for BOTH probes (siglip2_pooled__P2,
siglip2_meanpool__P3) at 200 epochs on val view-0 (identity crops).
CPU-only, reads already-cached features and already-checkpointed probes
via scripts/emit_and_score.py's helpers -- no training, no extraction.

Argmax is taken over all 35 classes (34 real + background), background
included in the denominator for every rate reported here (recall,
foreground->background fraction, etc.) -- matches gate 0d's definition of
F1(>=20) exactly, so these matrices are consistent with the number already
gated in this session.

Writes, without touching the existing siglip2_meanpool_pca1024/40-epoch
matrix:
  docs/audit/confusion_matrix_34x34_v2_{pooled,meanpool}_raw.csv
  docs/audit/confusion_matrix_34x34_v2_{pooled,meanpool}_row_normalized.csv
  docs/audit/confusion_matrix_34x34_v2_{pooled,meanpool}_row_normalized.png

Also re-checks five specific findings from the OLD matrix
(siglip2_meanpool_pca1024 @ 40 epochs, docs/probe-results.md-era config,
not the config used anywhere else in this project) against BOTH current
probes, and states explicitly where the two probes agree or disagree with
each other and with the old numbers.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.emit_and_score import (  # noqa: E402
    PROBE_CHECKPOINTS, load_probe, load_val_view0_rows_and_logits, get_category_names,
)
from src import emit  # noqa: E402

AUDIT_DIR = ROOT / "docs/audit"
N_REAL = emit.N_REAL_CLASSES
BG = emit.BACKGROUND_INDEX

# short tag used in output filenames, per probe cfg_name
FILE_TAG = {
    "siglip2_pooled__P2": "pooled",
    "siglip2_meanpool__P3": "meanpool",
}

# Old (siglip2_meanpool_pca1024 @ 40 epochs) findings, for the confirm/refute
# comparison -- transcribed from the session brief, not recomputed here.
OLD = dict(
    anthro_frag_sink_count=245, anthro_frag_sink_total=730,
    foam_buoy_to_anthro_count=89, foam_buoy_to_anthro_frac=0.27,
    foam_container_recall=0.426,
    fg_ftb_zero=True, nfpc_ftb_zero=True,
    fg_to_bg_count=188, fg_to_bg_total=4831, fg_to_bg_frac=188 / 4831,
)

FISHING_GEAR = 16
FISH_TRAP_AND_BAIT = 33
NON_FOOD_PLASTIC_CONTAINER = 31
FOAM_BUOY_FLOAT = 22
ANTHROPOGENIC_FRAGMENT = 26
FOAM_CONTAINER = 29


def build_confusion(y, pred, n_real=N_REAL, bg=BG):
    """Returns (cm_real[n_real,n_real], bg_col[n_real]) -- cm_real[t,p] counts
    only (true real, pred real) pairs; bg_col[t] counts (true real t, pred
    background). Rows where true label is background are excluded from both
    (matches analyze_probe_results.py's real_mask convention)."""
    real_mask = y < n_real
    cm = np.zeros((n_real, n_real), dtype=np.int64)
    bg_col = np.zeros(n_real, dtype=np.int64)
    for t, p in zip(y[real_mask], pred[real_mask]):
        if p < n_real:
            cm[t, p] += 1
        elif p == bg:
            bg_col[t] += 1
    return cm, bg_col


def per_class_recall_all35(y, pred, n_real=N_REAL):
    """recall_c = P(pred == c | true == c), denominator = ALL true instances
    of class c regardless of what they were predicted as (real or bg)."""
    recall = np.full(n_real, np.nan)
    for c in range(n_real):
        mask = y == c
        n = mask.sum()
        if n:
            recall[c] = (pred[mask] == c).sum() / n
    return recall


def analyze_one_probe(cfg_name, class_names):
    print("\n" + "=" * 70)
    print(f"PROBE: {cfg_name}")
    print("=" * 70)

    probe = load_probe(cfg_name)
    rows, logits = load_val_view0_rows_and_logits(probe, kind=None)
    y = np.where(
        rows["kind"].to_numpy() == "foreground",
        rows["category_id"].fillna(-1).astype(int).to_numpy(),
        emit.BACKGROUND_INDEX,
    ).astype(int)
    pred = logits.argmax(axis=1)

    cm, bg_col = build_confusion(y, pred)
    tag = FILE_TAG[cfg_name]

    names = [class_names[c] for c in range(N_REAL)]
    cm_df = pd.DataFrame(cm, index=names, columns=names)
    cm_df.to_csv(AUDIT_DIR / f"confusion_matrix_34x34_v2_{tag}_raw.csv")

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_row_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=np.float64),
                             where=row_sums != 0)
    cm_row_norm_df = pd.DataFrame(cm_row_norm, index=names, columns=names)
    cm_row_norm_df.to_csv(AUDIT_DIR / f"confusion_matrix_34x34_v2_{tag}_row_normalized.csv")

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm_row_norm, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(N_REAL))
    ax.set_yticks(range(N_REAL))
    ax.set_xticklabels(names, rotation=90, fontsize=6)
    ax.set_yticklabels(names, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Row-normalized confusion matrix (34 real classes) -- {cfg_name} @ 200 epochs")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(AUDIT_DIR / f"confusion_matrix_34x34_v2_{tag}_row_normalized.png", dpi=150)
    plt.close(fig)
    print(f"wrote confusion_matrix_34x34_v2_{tag}_{{raw,row_normalized}}.csv + .png")

    # ---- five specific checks -------------------------------------------
    total_offdiag_errors = int(cm.sum() - np.trace(cm))
    anthro_col_errors = int(cm[:, ANTHROPOGENIC_FRAGMENT].sum() - cm[ANTHROPOGENIC_FRAGMENT, ANTHROPOGENIC_FRAGMENT])
    anthro_frac = anthro_col_errors / total_offdiag_errors if total_offdiag_errors else float("nan")

    foam_buoy_to_anthro = int(cm[FOAM_BUOY_FLOAT, ANTHROPOGENIC_FRAGMENT])
    foam_buoy_total = int((y == FOAM_BUOY_FLOAT).sum())
    foam_buoy_to_anthro_frac = foam_buoy_to_anthro / foam_buoy_total if foam_buoy_total else float("nan")
    foam_buoy_row_argmax_cell = int(np.argmax(cm[FOAM_BUOY_FLOAT]))
    cm_offdiag = cm.copy()
    np.fill_diagonal(cm_offdiag, 0)
    is_single_largest_cell_overall = bool(cm[FOAM_BUOY_FLOAT, ANTHROPOGENIC_FRAGMENT] == cm_offdiag.max())

    recall = per_class_recall_all35(y, pred)
    worst_class = int(np.nanargmin(recall))
    foam_container_recall = float(recall[FOAM_CONTAINER])
    is_foam_container_worst = worst_class == FOAM_CONTAINER

    fg_ftb = (int(cm[FISHING_GEAR, FISH_TRAP_AND_BAIT]), int(cm[FISH_TRAP_AND_BAIT, FISHING_GEAR]))
    nfpc_ftb = (int(cm[NON_FOOD_PLASTIC_CONTAINER, FISH_TRAP_AND_BAIT]),
                int(cm[FISH_TRAP_AND_BAIT, NON_FOOD_PLASTIC_CONTAINER]))

    fg_total = int((y < N_REAL).sum())
    fg_to_bg_total_count = int(bg_col.sum())
    fg_to_bg_frac = fg_to_bg_total_count / fg_total if fg_total else float("nan")
    fg_to_bg_frac_per_class = np.divide(
        bg_col, cm.sum(axis=1) + bg_col,
        out=np.full(N_REAL, np.nan), where=(cm.sum(axis=1) + bg_col) != 0,
    )
    worst_bg_classes = np.argsort(-np.nan_to_num(fg_to_bg_frac_per_class))[:5]

    print(f"\n(1) anthropogenic_fragment sink: {anthro_col_errors} / {total_offdiag_errors} "
          f"= {anthro_frac:.3f} of all real->real error "
          f"(old: 245/730 = {245/730:.3f})")
    print(f"(2) foam_buoy_float -> anthropogenic_fragment: {foam_buoy_to_anthro} "
          f"({foam_buoy_to_anthro_frac:.3f} = {foam_buoy_to_anthro_frac:.1%} of foam_buoy_float's "
          f"{foam_buoy_total} val instances); is this the single largest off-diagonal cell "
          f"overall? {is_single_largest_cell_overall} "
          f"(foam_buoy_float's own row-argmax cell is predicted class {foam_buoy_row_argmax_cell} "
          f"= {names[foam_buoy_row_argmax_cell]}) "
          f"(old: 89, 27%)")
    print(f"(3) worst class by recall: {names[worst_class]} (id={worst_class}) recall={recall[worst_class]:.4f}  "
          f"foam_container recall={foam_container_recall:.4f}  is_foam_container_worst={is_foam_container_worst} "
          f"(old: foam_container 0.426)")
    print(f"(4) fishing_gear<->fish_trap_and_bait confusions: {fg_ftb} (old: (0,0))  "
          f"non_food_plastic_container<->fish_trap_and_bait: {nfpc_ftb} (old: (0,0))")
    print(f"(5) foreground instances predicted background: {fg_to_bg_total_count}/{fg_total} "
          f"= {fg_to_bg_frac:.4f} ({fg_to_bg_frac:.1%})  (old: 188/4831 = {188/4831:.1%})")
    print(f"    worst 5 classes by (fraction of that class's instances predicted background):")
    for c in worst_bg_classes:
        print(f"      {names[c]:<28} {fg_to_bg_frac_per_class[c]:.3f}  "
              f"({int(bg_col[c])}/{int(cm.sum(axis=1)[c] + bg_col[c])})")

    return dict(
        cfg_name=cfg_name, cm=cm, bg_col=bg_col, recall=recall,
        anthro_frac=anthro_frac, anthro_col_errors=anthro_col_errors,
        total_offdiag_errors=total_offdiag_errors,
        foam_buoy_to_anthro=foam_buoy_to_anthro, foam_buoy_total=foam_buoy_total,
        foam_buoy_to_anthro_frac=foam_buoy_to_anthro_frac,
        is_single_largest_cell_overall=is_single_largest_cell_overall,
        worst_class=worst_class, worst_class_name=names[worst_class],
        foam_container_recall=foam_container_recall, is_foam_container_worst=is_foam_container_worst,
        fg_ftb=fg_ftb, nfpc_ftb=nfpc_ftb,
        fg_to_bg_total_count=fg_to_bg_total_count, fg_total=fg_total, fg_to_bg_frac=fg_to_bg_frac,
        worst_bg_classes=[(names[c], float(fg_to_bg_frac_per_class[c])) for c in worst_bg_classes],
    )


def main():
    class_names = get_category_names()
    results = {}
    for cfg_name in PROBE_CHECKPOINTS:
        results[cfg_name] = analyze_one_probe(cfg_name, class_names)

    print("\n" + "=" * 70)
    print("BETWEEN-PROBE COMPARISON (pooled vs meanpool), old-matrix findings re-checked")
    print("=" * 70)
    p = results["siglip2_pooled__P2"]
    m = results["siglip2_meanpool__P3"]

    def flag(a, b, tol=0.02):
        return "SAME (within noise)" if abs(a - b) <= tol else "DIFFERS"

    print(f"(1) anthro-frag sink share      : pooled={p['anthro_frac']:.3f}  meanpool={m['anthro_frac']:.3f}  "
          f"old=0.336  -> {flag(p['anthro_frac'], m['anthro_frac'])}")
    print(f"(2) foam_buoy->anthro-frag frac : pooled={p['foam_buoy_to_anthro_frac']:.3f}  "
          f"meanpool={m['foam_buoy_to_anthro_frac']:.3f}  old=0.27  -> "
          f"{flag(p['foam_buoy_to_anthro_frac'], m['foam_buoy_to_anthro_frac'])}  "
          f"single-largest-cell: pooled={p['is_single_largest_cell_overall']} "
          f"meanpool={m['is_single_largest_cell_overall']}")
    print(f"(3) foam_container recall       : pooled={p['foam_container_recall']:.4f}  "
          f"meanpool={m['foam_container_recall']:.4f}  old=0.426  worst-class: "
          f"pooled={p['worst_class_name']}  meanpool={m['worst_class_name']}")
    print(f"(4) fg<->ftb                    : pooled={p['fg_ftb']}  meanpool={m['fg_ftb']}  old=(0,0)")
    print(f"    nfpc<->ftb                   : pooled={p['nfpc_ftb']}  meanpool={m['nfpc_ftb']}  old=(0,0)")
    print(f"(5) fg->bg fraction              : pooled={p['fg_to_bg_frac']:.4f}  "
          f"meanpool={m['fg_to_bg_frac']:.4f}  old=0.0389")


if __name__ == "__main__":
    main()
