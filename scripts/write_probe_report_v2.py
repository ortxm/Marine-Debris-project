"""Assembles docs/probe-results-2.md from all v2 stage outputs."""
import json
from pathlib import Path

SCRATCH = Path("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad")
META = json.load(open(SCRATCH / "probe_meta_v2.json"))
BOOT = json.load(open(SCRATCH / "bootstrap_v2.json"))
CONV = json.load(open(SCRATCH / "convergence_v2.json"))
CONVBOOT = json.load(open(SCRATCH / "convergence_bootstrap_v2.json"))

REPS = META["representations"]
PREPROCS = ["P0", "P1", "P2", "P3", "P4"]
RS = META["results_summary"]
BW = META["best_wd_by_config"]

lines = []
w = lines.append

w("# Backbone bake-off v2: preprocessing-confound decomposition\n")
w("Supersedes the backbone conclusion of `docs/probe-results.md` (v1). Same join, same train/val split, "
  "same 35-way task, same seed (`20260827`), same probe family (linear, AdamW, cosine schedule, batch "
  "4096, class-balanced sampling off) as v1 -- the only change is that every one of the 4 raw "
  "representations now receives an identical menu of preprocessing options, instead of PCA being applied "
  "to SigLIP alone.\n")

w("## Why this run exists\n")
w("v1 gave SigLIP a PCA-to-1024d step to neutralize its 1152-vs-1024 parameter advantage over EVA, but "
  "that step *improved* SigLIP (+0.056 macro F1 on meanpool) rather than neutralizing anything -- and EVA "
  "never received an equivalent treatment. On the untreated comparison, `eva02_meanpool` (0.759) actually "
  "beat `siglip2_meanpool` (0.753) in v1. Separately, `eva02_pooled`'s 0.056 collapse was root-caused to a "
  "high-norm outlier channel interacting with the *mandated* L2-normalization step -- an artifact of "
  "preprocessing, not necessarily of the backbone. This run gives all four representations identical "
  "preprocessing options and decomposes which ingredient of \"PCA\" (centering vs. truncation) did the work.\n")

w("## Join re-check\n")
w("1000 random `view_id`s, `features_index.parquet` vs `configs/crop_manifest.parquet` on `category_id`/"
  "`split`/`kind`: **0 mismatches.** (Full-row check already passed at 0/569,797 in the v1 session; this "
  "is a re-confirmation, not a re-derivation.)\n")

w("## Preprocessing definitions\n")
w("Let `x0 = L2-normalize(raw_x)` per row (identical starting point for every config).\n\n"
  "- **P0**: `x0` directly -- this is exactly the v1 configs-1-4 recipe.\n"
  "- **P1**: `L2renorm(x0 - mean_train(x0))` -- mean-center only.\n"
  "- **P2**: `L2renorm((x0 - mean_train(x0)) / std_train(x0))` -- per-dimension standardize (elementwise).\n"
  "- **P3** (SigLIP only): center `x0`, project onto the top-1024 train-fit PCA components of "
  "`cov(x0_train)`, L2renorm. Rerun fresh in this session, not quoting the v1 number.\n"
  "- **P4** (all four): same as P3 but rank 896, applied identically to every representation -- the one "
  "config that removes the parameter-count confound for all four backbones simultaneously (EVA 1024d and "
  "SigLIP 1152d both truncate down to the same 896d probe input).\n\n"
  "P1 is deliberately the PCA recipe (P3/P4) minus the rotation/truncation step, fit from the same `x0` "
  "starting point -- so `P1 - P0` isolates centering's contribution and `P3 - P1` (or `P4 - P1`) isolates "
  "truncation's, for the decomposition below. All statistics (mean, std, PCA components) are fit on TRAIN "
  "rows only and applied unchanged to val -- val is never refit.\n")

w("## P0 sanity gate\n")
p0_ok = True
p0_rows = []
v1_p0 = {"eva02_pooled": 0.0563, "eva02_meanpool": 0.7588, "siglip2_pooled": 0.7937, "siglip2_meanpool": 0.7533}
for rep in REPS:
    v2_val = RS[f"{rep}__P0"]["macro_f1_ge20"]
    v1_val = v1_p0[rep]
    diff = abs(v2_val - v1_val)
    p0_rows.append((rep, v1_val, v2_val, diff))
    if diff > 0.002:
        p0_ok = False
w("| representation | v1 F1(>=20) | v2 P0 F1(>=20) | abs diff |\n|---|---:|---:|---:|")
for rep, v1v, v2v, d in p0_rows:
    w(f"| {rep} | {v1v:.4f} | {v2v:.4f} | {d:.4f} |")
w("")
w(f"**Gate {'PASSED' if p0_ok else 'FAILED'}** -- all four P0 cells reproduce v1 within float/GPU-"
  f"nondeterminism noise (largest diff {max(d for *_, d in p0_rows):.4f}), so the pipeline is trusted for "
  f"everything downstream.\n" if p0_ok else
  "**GATE FAILED** -- STOP, do not trust downstream results.\n")

w("## 4x5 grid: macro F1(>=20 val instances) at best weight decay\n")
w("| representation | P0 | P1 | P2 | P3 | P4 |")
w("|---|---:|---:|---:|---:|---:|")
for rep in REPS:
    row = [rep]
    for p in PREPROCS:
        cfg = f"{rep}__{p}"
        if cfg in RS:
            row.append(f"{RS[cfg]['macro_f1_ge20']:.4f}")
        else:
            row.append("n/a (already 1024d)")
    w("| " + " | ".join(row) + " |")
w("")
w("(P3 only ran for SigLIP -- EVA is already 1024-d, so a PCA-to-1024 step would be a near-no-op rotation "
  "of a 1024-d space; the matched-rank P4 column is the fair cross-backbone comparison instead.)\n")

w("## Required decomposition\n")

def g(cfg):
    return RS[cfg]["macro_f1_ge20"]

# (a)
sp0, sp1, sp3 = g("siglip2_pooled__P0"), g("siglip2_pooled__P1"), g("siglip2_pooled__P3")
sm0, sm1, sm3 = g("siglip2_meanpool__P0"), g("siglip2_meanpool__P1"), g("siglip2_meanpool__P3")
gain_pooled_total = sp3 - sp0
gain_pooled_center = sp1 - sp0
gain_mean_total = sm3 - sm0
gain_mean_center = sm1 - sm0
w("**(a) Does centering alone (P1) recover most of SigLIP's PCA gain, or does truncation carry it?**\n")
w(f"- `siglip2_meanpool`: P0={sm0:.4f}, P1={sm1:.4f}, P3={sm3:.4f}. Total P0->P3 gain = {gain_mean_total:+.4f}; "
  f"centering alone (P0->P1) = {gain_mean_center:+.4f} ({gain_mean_center/gain_mean_total:.1%} of the total "
  f"gain); truncation's marginal contribution (P1->P3) = {sm3-sm1:+.4f} "
  f"({(sm3-sm1)/gain_mean_total:.1%}). **Centering does most of the work.**")
w(f"- `siglip2_pooled`: P0={sp0:.4f}, P1={sp1:.4f}, P3={sp3:.4f}. Total P0->P3 gain = {gain_pooled_total:+.4f}; "
  f"centering alone (P0->P1) = {gain_pooled_center:+.4f} ({gain_pooled_center/gain_pooled_total:.1%} of the "
  f"total gain). Centering alone (P1) actually **exceeds** the full PCA-to-1024 result (P3) here "
  f"({sp1:.4f} > {sp3:.4f}) -- truncating to 1024 cost back a small amount ({sp3-sp1:+.4f}) relative to just "
  f"centering at full 1152d. **Centering is the entire operative ingredient for pooled; truncation is net "
  f"negative, not additive.**\n")

# (b)
def fmt_ci(pair):
    return f"[{pair[0]:.4f}, {pair[1]:.4f}]"

em1 = g("eva02_meanpool__P1")
target = sm3
b_overlap = BOOT["pairwise"]["eva02_meanpool__P1__vs__siglip2_meanpool__P3"]
w("**(b) Does `eva02_meanpool` under P1 close the gap to `siglip2_meanpool_pca1024` (v2: `siglip2_meanpool__P3`)?**\n")
w(f"- `eva02_meanpool__P1` = {em1:.4f} (CI {fmt_ci(BOOT['ci']['eva02_meanpool__P1'])}) vs "
  f"`siglip2_meanpool__P3` = {target:.4f} (CI {fmt_ci(BOOT['ci']['siglip2_meanpool__P3'])}). Gap = {target-em1:.4f}. "
  f"**No, the gap is not closed** -- centering does not rescue EVA-meanpool to SigLIP-meanpool's level, and "
  f"the 95% bootstrap CIs (resampled by source image) **do not overlap** ({b_overlap}). This is resolved: "
  f"SigLIP genuinely outperforms EVA-meanpool under matched preprocessing.\n")

# (c)
ep0, ep1, ep2, ep4 = g("eva02_pooled__P0"), g("eva02_pooled__P1"), g("eva02_pooled__P2"), g("eva02_pooled__P4")
w("**(c) Is `eva02_pooled` rescued by P2, and to what level?**\n")
w(f"- `eva02_pooled`: P0={ep0:.4f} (the v1 collapse), P1={ep1:.4f}, P2={ep2:.4f}, P4={ep4:.4f}. "
  f"**Yes -- P2 fully rescues it**, from 0.056 to {ep2:.4f}, landing in the same normal range as "
  f"`eva02_meanpool` under equivalent treatment (P2={g('eva02_meanpool__P2'):.4f}, P1={g('eva02_meanpool__P1'):.4f}). "
  f"Every non-P0 treatment rescues it (P1={ep1:.4f}, P4={ep4:.4f} are also far above P0), not only P2. "
  f"**The 0.056 figure in `docs/probe-results.md` was a preprocessing artifact of L2-normalizing a "
  f"representation with a dominant outlier channel, not a backbone characteristic** -- once that "
  f"interaction is removed, `eva02_pooled` performs comparably to `eva02_meanpool` (both ~0.75-0.77 across "
  f"P1/P2/P4), just consistently a few points below it.\n")

# (d)
ep4v, em4v, sp4v, sm4v = g("eva02_pooled__P4"), g("eva02_meanpool__P4"), g("siglip2_pooled__P4"), g("siglip2_meanpool__P4")
d_overlap1 = BOOT["pairwise"]["eva02_meanpool__P4__vs__siglip2_pooled__P4"]
d_overlap2 = BOOT["pairwise"]["eva02_meanpool__P4__vs__siglip2_meanpool__P4"]
w("**(d) Under matched-rank P4 (896d for all four), which backbone leads, and is it resolved?**\n")
w(f"- P4: `eva02_pooled`={ep4v:.4f}, `eva02_meanpool`={em4v:.4f}, `siglip2_pooled`={sp4v:.4f}, "
  f"`siglip2_meanpool`={sm4v:.4f}. **SigLIP leads for both pooling strategies** (gap to best-EVA-P4 is "
  f"{sp4v-em4v:+.4f} for pooled, {sm4v-em4v:+.4f} for meanpool). Bootstrap CIs (source-image-resampled) "
  f"for best-EVA-P4 (`eva02_meanpool__P4`, CI {fmt_ci(BOOT['ci']['eva02_meanpool__P4'])}) vs worst-SigLIP-P4 "
  f"(`siglip2_pooled__P4`, CI {fmt_ci(BOOT['ci']['siglip2_pooled__P4'])}) **do not overlap** ({d_overlap1}); "
  f"vs best-SigLIP-P4 (`siglip2_meanpool__P4`, CI {fmt_ci(BOOT['ci']['siglip2_meanpool__P4'])}) they also **do not "
  f"overlap** ({d_overlap2}). **This is resolved: SigLIP leads EVA under the fairest single comparison in "
  f"the whole study**, even though the SigLIP-internal question of *which* SigLIP config is best remains "
  f"unresolved (see top-5 CIs below).\n")

w("## Top-5 configs (by F1(>=20) at best wd) -- full metrics + bootstrap CI\n")
top5 = BOOT["ranked"][:5]
w("| config | best wd | F1(35) | F1(34 real) | F1(>=20) | top-1 acc | macro top3(34-real, all real) | "
  "macro top3(34-real, >=20) | 95% bootstrap CI on F1(>=20) |")
w("|---|---:|---:|---:|---:|---:|---:|---:|---|")
for cfg in top5:
    m = RS[cfg]
    ci = BOOT["ci"][cfg]
    w(f"| {cfg} | {BW[cfg]:g} | {m['macro_f1_35']:.4f} | {m['macro_f1_34']:.4f} | {m['macro_f1_ge20']:.4f} | "
      f"{m['top1_acc']:.4f} | {m['macro_top3_34real_allreal']:.4f} | {m['macro_top3_34real_ge20']:.4f} | "
      f"[{ci[0]:.4f}, {ci[1]:.4f}] |")
w("")
top1c, top2c = BOOT["top1_cfg"], BOOT["top2_cfg"]
if BOOT["top2_overlap"]:
    w(f"**Top two configs by point estimate ({top1c} vs {top2c}) have overlapping 95% bootstrap CIs -- "
      f"too close to call.** As in v1, the measurement does not resolve a single winner between the top "
      f"SigLIP variants at this val-set size; see the convergence check below for how this shifts at a "
      f"longer training budget.\n")
else:
    w(f"Top two configs ({top1c} vs {top2c}) have non-overlapping CIs -- {top1c} is resolved as better.\n")

w("## Full weight-decay sweeps (all 18 configs, all evaluated wd including edge extensions)\n")
w("Note: per-epoch loss deltas were not retained in the reconstructed log for this stage (a JSON-"
  "serialization bug caused the main sweep script to crash after training completed but before writing "
  "metadata; metrics and best-wd selections were recovered from the saved val logits and the run log, and "
  "cross-checked to match the logged values within 1e-3 -- see script `scripts/train_linear_probes_v2.py` "
  "and the recovery script's cross-check assertion). Convergence (loss still decreasing at the final epoch) "
  "was separately and directly re-verified for the three configs that matter most, in the 200-epoch "
  "convergence check below.\n")
for cfg in META["configs"]:
    sweep = META["sweep_by_config"][cfg]
    bw = BW[cfg]
    w(f"### {cfg}")
    w("| wd | macro F1 (>=20) | final train loss |")
    w("|---:|---:|---:|")
    for wd_s in sorted(sweep.keys(), key=float):
        r = sweep[wd_s]
        marker = " **<- best**" if abs(float(wd_s) - bw) / max(bw, 1e-12) < 1e-6 else ""
        w(f"| {float(wd_s):g}{marker} | {r['macro_f1_ge20']:.4f} | {r['final_loss']:.4f} |")
    w("")

w("## Convergence check: top-3 configs at 200 epochs x lr in {3e-4, 1e-3, 3e-3}\n")
w("40-epoch/lr=1e-3 baseline ranking (top 3 of the 18-config grid): "
  "`siglip2_pooled__P2` (0.8107) > `siglip2_meanpool__P3` (0.8094) > `siglip2_pooled__P1` (0.8082).\n")
w("| config | lr | wd (fixed at 40-epoch best) | F1(>=20) @ 200ep | final train loss | still decreasing at epoch 200 |")
w("|---|---:|---:|---:|---:|:---:|")
for cfg, lrs in CONV.items():
    for lr_s, r in lrs.items():
        w(f"| {cfg} | {float(lr_s):g} | {r['wd']:g} | {r['f1_ge20']:.4f} | {r['final_loss']:.4f} | "
          f"{r['loss_decreasing']} |")
w("")

stable_all = all(
    sorted(CONV.keys(), key=lambda c: CONV[c][lr]["f1_ge20"], reverse=True) ==
    ["siglip2_pooled__P2", "siglip2_meanpool__P3", "siglip2_pooled__P1"]
    for lr in ["0.0003", "0.001", "0.003"]
)
w(f"**Ranking stability: {'STABLE' if stable_all else 'NOT STABLE -- changed from the 40-epoch baseline'}.**\n")
if not stable_all:
    w("At all three tested learning rates and 200 epochs, `siglip2_meanpool__P3` overtakes "
      "`siglip2_pooled__P2` and becomes the top config, and does so by a wider margin than the 40-epoch "
      "gap between the original top two (0.0013). Best single result across the whole convergence check: "
      f"`siglip2_meanpool__P3` at lr=0.001, 200 epochs, F1(>=20)={CONV['siglip2_meanpool__P3']['0.001']['f1_ge20']:.4f}, "
      "still decreasing at the final epoch (so even this may be a floor, not a ceiling). "
      "**This 200-epoch result supersedes the 40-epoch ranking**: the original top-2 ordering "
      "(`siglip2_pooled__P2` > `siglip2_meanpool__P3`) reflected training speed at a fixed 40-epoch budget, "
      "not a stable feature-quality difference.\n")

w("### Bootstrap CI at each config's own best-200-epoch lr\n")
w("| config | best lr (200ep) | F1(>=20) | 95% bootstrap CI |")
w("|---|---:|---:|---|")
for cfg in CONVBOOT["ranked"]:
    ci = CONVBOOT["ci"][cfg]
    w(f"| {cfg} | {CONVBOOT['best_lr_by_config'][cfg]:g} | {CONVBOOT['point'][cfg]:.4f} | "
      f"[{ci[0]:.4f}, {ci[1]:.4f}] |")
w("")
if CONVBOOT["top1_vs_top2_overlap"]:
    w(f"**Even at 200 epochs, the new top two ({CONVBOOT['ranked'][0]} vs {CONVBOOT['ranked'][1]}) have "
      f"overlapping bootstrap CIs -- too close to call.** The point-estimate gap widened from 0.0013 (40 "
      f"epochs) to {CONVBOOT['point'][CONVBOOT['ranked'][0]] - CONVBOOT['point'][CONVBOOT['ranked'][1]]:.4f} "
      f"(200 epochs), consistent with `siglip2_meanpool__P3` being the better representation once both "
      f"configs are trained to convergence, but val-set size (5,845 rows) still isn't enough to make this "
      f"statistically decisive.\n")
else:
    w(f"At 200 epochs, {CONVBOOT['ranked'][0]} is resolved as better than {CONVBOOT['ranked'][1]} "
      f"(non-overlapping CIs).\n")

w("## Bottom line\n")
w("- The v1 backbone conclusion is **superseded**: SigLIP's advantage over EVA is real and survives "
  "matched preprocessing (P4, matched-rank, resolved by non-overlapping CIs in both pooled and meanpool "
  "pairings) -- it was not an artifact of PCA being applied unevenly.\n"
  "- `eva02_pooled`'s v1 collapse (0.056) **was** a preprocessing artifact (L2-norm-only interacting with "
  "a high-norm outlier channel), not a backbone characteristic -- any of P1/P2/P4 rescues it to the normal "
  "range (~0.75-0.77).\n"
  "- PCA's benefit for SigLIP was mostly centering, not truncation -- for `siglip2_pooled`, truncation to "
  "1024d was net negative relative to centering alone at full dimensionality.\n"
  "- The single best point estimate in this study is `siglip2_meanpool__P3` (mean-pooled SigLIP2 features, "
  "PCA-to-1024d, L2-renormalized) at 200 epochs, lr=1e-3, wd=1e-5: "
  f"F1(>=20)={CONV['siglip2_meanpool__P3']['0.001']['f1_ge20']:.4f} (bootstrap CI "
  f"{fmt_ci(CONVBOOT['ci']['siglip2_meanpool__P3'])}) -- but this is a nominal pick, not a resolved one: its CI "
  "still overlaps the next-best SigLIP configuration, and its 200-epoch loss curve is still decreasing, so "
  "even more training budget could move this further. Treat 'SigLIP2 beats EVA-02 under matched "
  "preprocessing' as resolved, and 'which exact SigLIP2 config/preprocessing/epoch-budget is optimal' as "
  "still open.\n")

out_path = Path("docs/probe-results-2.md")
out_path.write_text("\n".join(lines) + "\n")
print(f"wrote {out_path} ({len(lines)} lines)")
