"""Assembles docs/probe-results.md from the state saved by
scripts/train_linear_probes.py and scripts/analyze_probe_results.py."""
import json
from pathlib import Path

SCRATCH = Path("/tmp/claude-0/-root-project/76538321-61d0-40c1-88f2-3532efd3b177/scratchpad")
META = json.load(open(SCRATCH / "probe_meta.json"))
ANALYSIS = json.load(open(SCRATCH / "analysis_out.json"))

CONFIG_ORDER = ["eva02_pooled", "eva02_meanpool", "siglip2_pooled", "siglip2_meanpool",
                "siglip2_pooled_pca1024", "siglip2_meanpool_pca1024"]
CLASS_NAMES = META["class_names"]
N_REAL = 34

lines = []
w = lines.append

w("# Linear-probe backbone bake-off on cached frozen features\n")
w(f"Seed `{META['seed']}` used for all RNG (probe init/shuffling, PCA-free -- PCA is deterministic "
  f"eigendecomposition, bootstrap resampling). Learning rate `{META['lr']}` was **not tuned** -- "
  f"fixed across every config/wd combination; only weight decay was swept. AdamW, cosine LR decay, "
  f"batch size {META['batch_size']}, {META['epochs']} epochs, no class-balanced sampling.\n")

w("## Data / join\n")
w("- `features_index.parquet` merged against `configs/crop_manifest.parquet` on `view_id`, "
  "all 569,797 rows compared on `category_id`, `split`, `kind`: **0 mismatches on all three columns.**\n"
  "- Train: 563,952 rows (all K jittered views). Val: 5,845 rows (4,831 foreground + 1,014 background, "
  "K=1 identity view per crop).\n"
  "- Labels: `category_id` (0-33) for foreground rows, class 34 = background, for real 35-way classification.\n")

w("## Class balance caveat\n")
w("`Class-balanced sampling OFF` (as specified) is **not** the natural class distribution -- the crop "
  "manifest's K assignment already applies a 4x partial rebalancing to the 8 rare classes at the view level "
  "(e.g. `aluminum_packaging:plastic_bottle` is 1:480 by annotation instance but 1:120 by train view row, "
  "640 vs 76,720 rows). This does not change the *independent* sample count -- aluminum_packaging still comes "
  "from only 10 distinct train crops, all its 640 train rows are jittered views of those same 10 objects.\n")

w("## PCA methodology\n")
w("PCA fit via covariance eigendecomposition on **L2-normalized train rows only** (mean + eigenvectors both "
  "computed from train); the same train mean and train components are applied to transform val -- val is "
  "never refit. Output is L2-renormalized post-PCA so weight decay bites comparably across all 6 configs "
  "(configs 3/4 are L2-normalized 1152-d vectors; configs 5/6 are L2-normalized 1024-d PCA projections).\n")
if ANALYSIS.get("pca_ablation"):
    w(f"PCA ablation triggered: {json.dumps(META.get('pca_ablation', {}))}\n")
else:
    w("PCA-ablation condition (configs 5/6 scoring below their 1152-d counterparts 3/4) was **not** triggered "
      "-- both PCA configs scored at or above their un-reduced counterparts, so the un-renormalized ablation "
      "was skipped as specified.\n")

w("## eva02_pooled: known-bad config, root-caused\n")
w("`eva02_pooled` collapses to macro F1 (>=20-instance classes) of **0.056** (near-chance), stable across "
  "the weight-decay range 1e-9 to 1e-1 -- this is not a regularization-strength story. Diagnosis: dimension "
  "170 of the raw pooled EVA-02 feature carries a mean absolute value of ~938 versus a per-dimension median "
  "of ~6.0 (pooled norm mean ~1018, dominated almost entirely by dims 170 and 308 -- 90% of a sampled "
  "instance's L2 energy sits in its top-5 dimensions). This is the known ViT high-norm \"register\"/outlier-"
  "channel phenomenon in large pretrained ViT CLS-token outputs. After L2-normalization (required so "
  "regularization strength is comparable across backbones), the informative signal in the remaining ~1020 "
  "dimensions is compressed to near-negligible magnitude relative to this one artifact channel, and the "
  "linear probe cannot recover class signal from it. `eva02_meanpool` (averaged over 1024 patch tokens, not "
  "the CLS/pooled output) does not have this problem -- the same dims 170/308 are only ~5% of that "
  "representation's energy -- and scores a normal 0.759. This is reported as a genuine backbone/pooling-"
  "strategy characteristic, not a feature-extraction bug (no changes were made to the cached features per "
  "session scope).\n")

w("## Six-config summary\n")
w("| config | best wd | F1(35) | F1(34 real) | F1(>=20 val, model-selection) | top-1 acc | macro top3(34-real ranking, 34 real) | macro top3(34-real ranking, >=20) | bootstrap 95% CI on F1(>=20) |")
w("|---|---:|---:|---:|---:|---:|---:|---:|---|")
for c in CONFIG_ORDER:
    m = META["all_metrics_summary"][c]
    bw = META["best_wd_by_config"][c]
    ci = ANALYSIS["boot_ci"][c]
    w(f"| {c} | {bw:g} | {m['macro_f1_35']:.4f} | {m['macro_f1_34']:.4f} | {m['macro_f1_ge20']:.4f} | "
      f"{m['top1_acc']:.4f} | {m['macro_top3_34real_allreal']:.4f} | {m['macro_top3_34real_ge20']:.4f} | "
      f"[{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}] |")
w("")

top1c, top2c = ANALYSIS["top1_cfg"], ANALYSIS["top2_cfg"]
if ANALYSIS["overlap"]:
    w(f"**Top two configs by point estimate ({top1c} vs {top2c}) have overlapping 95% bootstrap CIs "
      f"(resampled by source image, 1000 draws) -- too close to call.** The bake-off does not resolve a "
      f"single winner between these two on this val set; treat {top1c} as the nominal pick only because a "
      f"decision must be made, not because the measurement supports it at this sample size.\n")
else:
    w(f"Top two configs ({top1c} vs {top2c}) have **non-overlapping** 95% bootstrap CIs -- {top1c} is "
      f"resolved as better by this measurement.\n")

w("Note: top-3 columns above are the **decision number** (background logit excluded before ranking, "
  "see Top-3 methodology below) restricted to real classes.\n")

w("## Top-3 methodology (important: two different numbers)\n")
w("Two top-3 rankings are reported and must not be mixed:\n\n"
  "- **(a) top-3 over all 35 logits** -- diagnostic only. If background occupies a top-3 slot for a "
  "real-class instance, this understates recoverable recall, because the submission never emits "
  "background as a detection.\n"
  "- **(b) top-3 over the 34 real-class logits, background excluded before ranking** -- this is the "
  "reported decision number, used for every per-class top-3 figure and every group analysis below.\n")

w("## Weight-decay sweeps (full, all evaluated values including edge extensions)\n")
for c in CONFIG_ORDER:
    sweep = META["sweep_by_config"][c]
    bw = META["best_wd_by_config"][c]
    base_lo, base_hi = min(META["wd_sweep_base"]), max(META["wd_sweep_base"])
    at_edge = (bw <= base_lo or bw >= base_hi)
    w(f"### {c}")
    w("| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |")
    w("|---:|---:|---:|:---:|")
    for wd_s in sorted(sweep.keys(), key=float):
        r = sweep[wd_s]
        marker = " **<- best**" if abs(float(wd_s) - bw) / max(bw, 1e-12) < 1e-6 else ""
        w(f"| {float(wd_s):g}{marker} | {r['macro_f1_ge20']:.4f} | {r['final_loss']:.4f} | "
          f"{r['loss_decreasing']} |")
    note = (f"Best wd ({bw:g}) required extending the base sweep [{base_lo:g}, {base_hi:g}] "
            f"in the direction it hit the edge; extension performed and re-evaluated (see rows above)."
            if any(float(k) not in META["wd_sweep_base"] for k in sweep.keys())
            else f"Best wd ({bw:g}) is interior to the base sweep [{base_lo:g}, {base_hi:g}]; no extension needed.")
    w(note + "\n")

w("## Per-class F1 (all 35 classes, ascending) -- per config\n")
for c in CONFIG_ORDER:
    f1s = META["per_class_f1"][c]
    order = sorted(range(35), key=lambda i: f1s[i])
    w(f"### {c}")
    w("| class | F1 |")
    w("|---|---:|")
    for i in order:
        w(f"| {CLASS_NAMES[i]} | {f1s[i]:.4f} |")
    w("")

w("## Per-class top-3 -- (a) diagnostic, all-35 ranking\n")
for c in CONFIG_ORDER:
    t3 = META["per_class_top3_35"][c]
    w(f"### {c}")
    w("| class | top-3 acc (35-way ranking) |")
    w("|---|---:|")
    for i in range(35):
        v = t3[i]
        w(f"| {CLASS_NAMES[i]} | {'n/a' if v != v else f'{v:.4f}'} |")
    w("")

w("## Per-class top-3 -- (b) decision number, 34-real ranking (background excluded before ranking)\n")
for c in CONFIG_ORDER:
    t3 = META["per_class_top3_34real"][c]
    w(f"### {c}")
    w("| class | top-3 acc (34-real ranking) |")
    w("|---|---:|")
    for i in range(N_REAL):
        v = t3[i]
        w(f"| {CLASS_NAMES[i]} | {'n/a' if v != v else f'{v:.4f}'} |")
    w("")

best_cfg = ANALYSIS["best_cfg"]
w(f"## Confusion matrix and group analyses -- best config: `{best_cfg}`\n")
w("Full 34x34 (real classes only) confusion matrix saved to:\n"
  "- `docs/audit/confusion_matrix_34x34_raw.csv` (raw counts)\n"
  "- `docs/audit/confusion_matrix_34x34_row_normalized.csv` (row-normalized, i.e. normalized by true class)\n"
  "- `docs/audit/confusion_matrix_34x34_row_normalized.png` (row-normalized heatmap -- row-normalized so "
  "rare-class rows stay legible against high-count classes)\n\n"
  "The 34x34 matrix counts only (true real, predicted real) pairs; predictions that fall on background for "
  "a real-class instance are excluded from the matrix cells (that flow is exactly what background recall/"
  "precision below captures) but are tallied per-class in `pred_bg_count_per_class` in the raw JSON.\n")

w(f"**Background** (class 34): precision = {ANALYSIS['bg_precision']:.4f}, "
  f"recall = {ANALYSIS['bg_recall']:.4f}. Recall is high and precision is somewhat lower than recall, "
  f"consistent with some real-object rows being swallowed into the background prediction "
  f"(suppression), though not runaway -- precision is still >0.8.\n")

zc = ANALYSIS["zero_correct"]
w(f"**Classes with zero correct top-1 predictions:** {len(zc)} / 34 "
  f"({'none' if not zc else ', '.join(zc)}). Each such class is worth 2.94 points of the final metric.\n")


def group_block(title, key):
    g = ANALYSIS[key]
    w(f"### {title} (classes: {', '.join(CLASS_NAMES[i] for i in g['group'])})")
    w(f"- n = {g['n']}, top-1 accuracy = {g['top1_acc']:.4f}, "
      f"top-3 recall (34-real ranking, decision number) = {g['top3_recall_34real']:.4f}")
    w(f"- of {g['n_wrong']} misclassified instances: "
      f"internal-to-group = {g['internal_error_frac']:.4f}, "
      f"external-to-group (real class) = {g['external_error_frac']:.4f}, "
      f"to-background = {g['to_background_frac']:.4f}")
    w("")


group_block("White foam group", "white_foam")
w("For the white foam group specifically: internal-to-group error is "
  f"{ANALYSIS['white_foam']['internal_error_frac']:.1%} of its total error "
  f"({'majority' if ANALYSIS['white_foam']['internal_error_frac'] > 0.5 else 'not a majority'} internal). "
  + ("This points to the ceiling here being label noise/inherent visual ambiguity among these four classes "
     "rather than backbone capability -- better features are unlikely to move this number much."
     if ANALYSIS['white_foam']['internal_error_frac'] > 0.5 else
     "External error is not negligible here, so the ceiling is not purely internal-group ambiguity; some "
     "of this may still be recoverable with a better backbone/head.")
  + f" Top-1 accuracy is {ANALYSIS['white_foam']['top1_acc']:.4f} vs top-3 (34-real) recall "
    f"{ANALYSIS['white_foam']['top3_recall_34real']:.4f} -- "
  + ("a large gap, meaning forced whole-group emission would recover most of the group's loss."
     if ANALYSIS['white_foam']['top3_recall_34real'] - ANALYSIS['white_foam']['top1_acc'] > 0.1
     else "a modest gap.")
  + "\n")

group_block("Bottle group", "bottle")
group_block("Container group", "container")

fg = ANALYSIS["fg_vs_ftb"]
w(f"### fishing_gear vs fish_trap_and_bait\n"
  f"- fishing_gear -> fish_trap_and_bait: {fg['a_to_b_count']} / {fg['a_total']}\n"
  f"- fish_trap_and_bait -> fishing_gear: {fg['b_to_a_count']} / {fg['b_total']}\n")

nf = ANALYSIS["nfpc_vs_ftb"]
w(f"### non_food_plastic_container vs fish_trap_and_bait\n"
  f"- non_food_plastic_container -> fish_trap_and_bait: {nf['a_to_b_count']} / {nf['a_total']}\n"
  f"- fish_trap_and_bait -> non_food_plastic_container: {nf['b_to_a_count']} / {nf['b_total']}\n")

out_path = Path("docs/probe-results.md")
out_path.write_text("\n".join(lines) + "\n")
print(f"wrote {out_path} ({len(lines)} lines)")
