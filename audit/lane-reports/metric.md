# Audit lane: metric

> Dispatched as a fresh `general-purpose` agent (the custom `audit-metric`
> agent type was not hot-loaded this session). Findings below are verbatim
> from the agent's final report. This lane wrote no files (read-only
> investigation).

# Audit findings: is every AP number in this repo AP@50?

**No.** `scripts/evaluate.py`'s default output/return path is AP@[.50:.95], not AP@50, and its bare `--predictions` CLI mode (no `--iou50-only`) prints it under labels that just say "AP"/"macro mAP" with no threshold qualifier at all. The project's own safety net (`score_quiet()`) exists specifically because this was gotten wrong once (see `scripts/emit_and_score.py:200-208`, a comment admitting a prior session read the wrong key). Details below.

## 1. Keys returned by `report()` (`scripts/evaluate.py:175-265`)

Returned dict, built at lines 257-265:

| key | line computed | metric |
|---|---|---|
| `macro_map_all` | `evaluate.py:219` | **AP@[.50:.95]** (all 34 classes, 101-pt interp, avg over 10 IoU thresholds) |
| `macro_map_selection` | `evaluate.py:225` | **AP@[.50:.95]** (classes with ≥20 val instances, `SELECTION_MIN_INSTANCES` at `evaluate.py:55`) |
| `macro_ap50_all` | `evaluate.py:221` | **AP@50** (IoU=0.50 only; all 34 classes) |
| `macro_ap50_selection` | `evaluate.py:227` | **AP@50** (IoU=0.50 only; ≥20-instance classes) |
| `n_zero_pred_classes` | `evaluate.py:229` | not an AP metric (a count) |
| `ap_per_class` | `evaluate.py:158` (source of `ap_per_class` computed inside `evaluate()`) | **AP@[.50:.95]** per category_id |
| `ap50_per_class` | `evaluate.py:162` | **AP@50** per category_id |

Both `macro_*_all/selection` pairs and both per-class dicts are computed **unconditionally** (regardless of `show_iou50`); `show_iou50` (`--iou50-only`) only controls whether the AP@50 columns/lines are *printed*, not whether they're computed or returned (confirmed by the comment at `emit_and_score.py:304-313`).

## 2. Every call site computing/printing an AP/mAP number

- **`scripts/evaluate.py:350-351`** (`main()`) — calls `report(gt_dict, predictions, ..., show_iou50=args.iou50_only)`. Default `--iou50-only` is off, so by default this prints only the `macro_map_all`/`ap_per_class` (**AP@[.50:.95]**) values, under bare labels "AP" (row header, `evaluate.py:205`) and "macro mAP" (`evaluate.py:236`) — no "@[.50:.95]" qualifier appears in the printed text itself.
- **`scripts/evaluate.py:283-317`** (`run_self_check()`) — same default: reads/prints `res["macro_map_all"]` (AP@[.50:.95]) at lines 289, 298-299, 306-307, again under bare "macro mAP" wording, unless `--iou50-only` is passed through.
- **`scripts/emit_and_score.py:316-338`** (`score_quiet()`) — the project's designated safe entry point. Calls `evaluate_report(...)` (`emit_and_score.py:323`) and explicitly re-keys only the AP@50 fields (`macro_ap50_all`→`mAP_all`, `macro_ap50_selection`→`mAP_selection`, `ap50_per_class`→`ap_per_class`), tagging the result `metric: "AP@50"` (`emit_and_score.py:331`). It also carries the AP@[.50:.95] numbers under keys explicitly named `_ap50_95_all_FOR_GATE_0C_CROSSCHECK_ONLY` / `_ap50_95_selection_FOR_GATE_0C_CROSSCHECK_ONLY` (`emit_and_score.py:336-337`) so they can never be mistaken for the competition metric.
- **`scripts/emit_and_score.py:179-215`** (`gate_0c()`) — calls `evaluate_report()` **directly**, bypassing `score_quiet()` (see §3). Reads `result["macro_map_all"]` (AP@[.50:.95], lines 195/197) and `result["macro_ap50_all"]` (AP@50, lines 196/198/208/209/212/215) side by side for a cross-check; both are correctly labeled in the print statements (`"AP@[.50:.95]:"` / `"AP@50 :"` at 197-198, `"competition metric AP@50 ="` at 215).
- **`scripts/emit_and_score.py:750`** (`main()`) — prints `res_0c['macro_ap50_all']`, labeled `"(AP@50=...)"`.
- Every downstream numeric AP use in `emit_and_score.py` (`run_part2`, `run_part2_kcoupled`, `run_part3`, `score_band`) reads `res["mAP_all"]` / `res["mAP_selection"]` / `res["ap_per_class"]` from `score_quiet()`'s return dict (e.g. lines 378-394, 460-462, 495-497, 532-539, 595-597) — all AP@50, all going through `score_quiet()`.
- **`scripts/gate2_live_e2e_check.py:150,156,158,167-190`** — `live_res`/`cached_res` from `score_quiet()` (AP@50), read as `mAP_all`/`ap_per_class`, printed explicitly as `"live AP@50 ="`/`"cached-feature AP@50"` (lines 167-168) and stored as `live_ap50`/`cached_ap50` (line 189).
- **`scripts/paired_bootstrap_part5.py:91,107-108,122,140`** — `score_quiet(...)["mAP_all"]` (AP@50) via `score_one_resample()` and `run_k()`; printed as `"full-val AP@50 ="` (line 108).
- **`scripts/run_pipeline.py:362-376`** — `res = score_quiet(gt_dict, loaded)`; `ap50 = res["mAP_all"]` (line 363), printed/logged as `"AP@50={ap50:.4f}"` (line 364) and written into the `docs/pipeline-results.md` table under an explicit `AP@50` column header (`run_pipeline.py:247`), and stored as `results[name]["ap50"]` (line 375).
- **`scripts/sweep_zeroshot_threshold.py:45-51,238-246`** — `FINAL_PAIRS` hardcodes AP@50 values *copied from elsewhere* (comment: "measured elsewhere -- docs/e2e-results.md"), not computed in this file. Printed as `oracle_ap={oracle_ap:.4f}` (line 242, no explicit "AP@50" substring in that particular print, though the preceding table header at line 236 and the surrounding prose do say "oracle AP@50").
- **`scripts/eval_detector.py`** — despite docstring mentions of "val/mAP_50" and "oracle-AP@50" (lines 24, 37), this script never actually computes AP/COCOeval; it only computes **recall@IoU0.5** (`recall_at()`, `eval_detector.py:190-222`) and per-class recall (`per_class_recall()`, `eval_detector.py:225-238`). No AP number is produced here — the docstring references are to numbers computed elsewhere.
- All other `AP`/`mAP` hits found by grep (`extract_features.py`, `preflight_backbone_check.py`, `train_detector.py`, `zeroshot_baseline.py` argparse variables named `ap`, `src/inference.py`/`src/extract_features.py` mentions of SigLIP2's "MAP" attention-pool head, `profile_dataset.py`'s "mAP" in prose) are false positives — no AP/mAP metric is computed there.
- **`scripts/confusion_matrices_part4.py`**, **`scripts/verify_streaming_inference.py`**, **`scripts/evaluate_valjitter.py`**: no AP computation (recall/F1/confusion-matrix/IoU-jitter only, despite `verify_streaming_inference.py:55,234` referencing "AP@50 resolution limit" in prose/comments).

## 3. Code paths that produce an AP number without going through `score_quiet()`

Only one, and it's a deliberate cross-check, not an accident:

- **`scripts/emit_and_score.py:179`** — `gate_0c()` calls `evaluate_report(gt_dict, loaded, ..., show_iou50=True)` directly, bypassing `score_quiet()`. It reads both `macro_map_all` (AP@[.50:.95]) and `macro_ap50_all` (AP@50) off the raw dict (lines 195-198) specifically to prove the two coincide on exact oracle boxes (IoU=1.0) before trusting `score_quiet()` downstream. Both values are clearly labeled in every print statement, so this bypass does not create a mislabeled-AP risk.
- **`scripts/evaluate.py:350-351` / `283-317`** — the CLI's own `main()`/`run_self_check()` obviously don't go through `score_quiet()` (they're what `score_quiet()` wraps), and by default (no `--iou50-only`) they surface **AP@[.50:.95]** under bare "AP"/"macro mAP" labels — this is the one path in the repo where an "AP" number is neither AP@50 nor explicitly marked otherwise in its own printed output.

## 4. AP numbers written to a file without an explicit AP@50 label

- **`scripts/paired_bootstrap_part5.py:166-169`** — `json.dump(results, f, indent=2)` writes `data/processed/paired_bootstrap_part5.json`. The `results` dict (built in `run_k()`, lines 143-152) contains `point` (dict of AP@50 point estimates), `point_diff`, `ci_diff`, `individual_ci` — all AP@50 values (since they all trace back to `score_quiet()["mAP_all"]`, line 107/125) — but **none of the JSON keys or values contain the string "AP" or "AP@50"** anywhere in the written file itself; the metric identity is only recoverable by reading the script's source/comments, not from the file's own contents.
- **`scripts/run_pipeline.py`**: AP values reaching disk are always explicitly labeled — the `docs/pipeline-results.md` table header contains an `AP@50` column (`run_pipeline.py:247`), and `LOGITS_CACHE_DIR` metadata (`run_pipeline.py:194-203`) contains no AP numbers at all (just fingerprints/thresholds).
- **`scripts/sweep_zeroshot_threshold.py`**: writes `docs/detector-zeroshot.md` with an explicit `oracle AP@50` table header (line 236) — labeled.
- **`src/submission.py`**: no AP numbers are ever written to the submission CSV (`write_submission`, lines 22-94) or read back (`read_submission`, lines 97-114) — only detections/boxes; the `AP=0.0` phrase at line 67 is a console print, not written to any file.
- No other script in `scripts/` or `src/` writes an AP number to disk (confirmed via `json.dump`/`to_json`/`pickle.dump`/`open(...,'w')` grep across the AP-touching files).
