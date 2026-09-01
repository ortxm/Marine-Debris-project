# Audit lane: codepath

> Dispatched as a fresh `general-purpose` agent (the custom `audit-codepath`
> agent type was not hot-loaded this session). Findings below are verbatim
> from the agent's final report. This lane wrote no files (read-only
> investigation).

Good — no reimplementation. I now have a complete picture. Compiling final findings.

## Findings

### 1. Crop geometry outside src/crops.py
**No second implementation found.** Every file that computes square/crop geometry (`src/inference.py`, `src/emit.py`, `scripts/build_crop_manifest.py`, `scripts/extract_features.py`, `scripts/preflight_backbone_check.py`, `scripts/build_val_jitter_manifest.py`) imports `bbox_to_square`, `crop_square_from_image`, `crop_square_to_tensor`, `square_pad_geometry`, `square_pad_fraction`, or `CONTEXT_SCALE` from `src/crops.py` rather than recomputing them. `src/emit.py:160-174` (`background_box_from_square`) does an *inverse* computation (`box_side = side / context_scale`) using the imported `CONTEXT_SCALE`, not a redefinition of the forward crop rule. Resize/`Image.new` calls found elsewhere (`scripts/build_crop_manifest.py:672`, `scripts/profile_dataset_2.py:634-636,656`) are unrelated contact-sheet/thumbnail rendering, not training/inference crop geometry.

### 2. `.mean()` / `.std()` / `.eigh()` / `PCA(` on features outside `scripts/fit_feature_preprocessing.py`
**Second implementations found — 4 verbatim duplicates of `fit_pca_torch`:**
- `scripts/fit_feature_preprocessing.py:67-75` — canonical `fit_pca_torch` (mean, `Xc.T@Xc/(N-1)`, `torch.linalg.eigh`).
- `scripts/train_linear_probes.py:254-263` — duplicate `fit_pca_torch`; also `.mean()` at 255, `torch.linalg.eigh` at 258.
- `scripts/train_linear_probes_v2.py:84-92` — duplicate `fit_pca_torch`; also standalone `.mean()`/`.std()` at 103, 107-108 (P1/P2 preprocessing, not routed through `src/feature_preprocessing.py`).
- `scripts/convergence_check_v2.py:56-63` — duplicate `fit_pca_torch`; standalone `.mean()`/`.std()` at 72, 76-77.
- `scripts/verify_feature_preprocessing.py:59-67` (`_orig_fit_pca_torch`) plus `.mean()`/`.std()` at 78, 82-83 — this one is self-documented at lines 1-16 as an intentional "VERBATIM COPY" of `train_linear_probes_v2.py`'s functions, kept for an A/B cross-check against `src/feature_preprocessing.py`. Still a literal second implementation, just a deliberately-labeled one.

No `sklearn.decomposition.PCA` usage anywhere in the repo. `src/feature_preprocessing.py:22` explicitly states "this module never calls .mean()/.std()/eigh() itself" — confirmed true; it only loads frozen stats from `configs/feature_preprocessing.npz`.

### 3. Positional (not view_id) joins of feature arrays to the manifest
**No violation found.** The canonical join path is `src/emit.py:178-210` (`join_features_by_view_id`), used correctly by `scripts/emit_and_score.py:106,292,585`, `scripts/gate1_live_feature_check.py:99`. Places that instead do `arr[mask]`/`arr[train_mask]` directly against `features_{name}.npy` (`scripts/fit_feature_preprocessing.py:79-81`, `train_linear_probes.py:96`, `train_linear_probes_v2.py:79`, `convergence_check_v2.py:52`, `gate_a_retrain.py:108`, `convergence_budget_part6.py:84`, `verify_feature_preprocessing.py:125`) all derive the boolean mask directly from `features_index.parquet` itself (`idx["split"].values==...`), which is 1:1 row-order-aligned with the `.npy` files by construction (established in `scripts/extract_features.py:210-220`, `build_full_index_df`) — this is not a join against a separate manifest, so it doesn't match the described anti-pattern. `scripts/extract_features.py:164,217` (`df.iloc[positions]`) is the code that *establishes* that row order, not a downstream join. `scripts/gate_b_check.py:100` and `scripts/evaluate_valjitter.py:146` use explicit `.merge(..., on="view_id")`.

### 4. `extract_features.py` invocations missing `--batch-size 296`
**No CLI/subprocess invocation of `scripts/extract_features.py` exists anywhere in the repo** (checked all `*.sh`, the only Makefile-less repo, and all `subprocess`/`Popen`/`os.system` call sites). `scripts/run_pipeline.py:93` and `scripts/verify_streaming_inference.py:75` only `import setup_tf32` from it — not a re-run of extraction. `scripts/run_full_pipeline.sh` never calls `extract_features.py` at all (it calls `eval_detector.py` and `run_pipeline.py`, using cached features via `src/inference.py`'s live-crop path instead). `296` appears only in a comment at `scripts/gate1_live_feature_check.py:12` noting that's the batch size the canonical `features_valjitter/` extraction used, for context — not as an invocation argument. So: cannot find any invocation to check compliance against; none exists in-repo.

### 5. Seed literals that are not 20260827
- `scripts/profile_dataset.py:35` — `RNG_SEED = 42` (used at lines 428, 883 via `random.Random(RNG_SEED)`).
- `scripts/profile_dataset_2.py:44` — `RNG_SEED = 42` (used at line 689 via `random.Random(RNG_SEED)`).
- `scripts/train_linear_probes.py:209` — `seed = SEED + extra_seed`, called with `extra_seed=1` at line 329 (`run_config(pca_cfg + "_no_renorm", ..., extra_seed=1)`), producing an effective seed of **20260828**, not 20260827.
- `scripts/train_linear_probes_v2.py:199` — same `seed = SEED + extra_seed` pattern (default `extra_seed=0`; grep didn't find a nonzero call site in this file, only the pattern definition — flagged for completeness since the mechanism exists).

All other `SEED`/`manual_seed`/`np.random.seed`/`random_state` literals found (`build_split.py:50`, `build_val_jitter_manifest.py:64`, `gate1_live_feature_check.py:42`, `paired_bootstrap_part5.py:49`, `gate_a_retrain.py:70`, `fit_feature_preprocessing.py:42`, `convergence_check_v2.py:13`, `step5a_crop_geometry_check.py:27`, `verify_streaming_inference.py:85`, `verify_feature_preprocessing.py:37`, `convergence_budget_part6.py:48`, `build_crop_manifest.py:74` as `SEED_JITTER`) are all `20260827`.

### 6. Writers to `configs/split_assignment.csv`
**Single writer, no second implementation.** Only `scripts/build_split.py:528-547` opens and writes `csv_path = .../split_assignment.csv`. All other references (`build_crop_manifest.py:71,139`, `eval_detector.py:77`, `evaluate.py:54`, `step5a_crop_geometry_check.py:23`, `build_rfdetr_dataset.py:14,21`, `build_val_jitter_manifest.py:32`) are read-only.

### Bonus (outside the 6 bullets, but relevant to "is there a second implementation of anything")
A trivial CSV-loader (`csv.DictReader` loop building `image_id -> split` dict) is duplicated 3x rather than shared: `scripts/build_crop_manifest.py:139-145` (`load_split_assignment`), `scripts/build_rfdetr_dataset.py:21-27` (`load_split_assignment`, same name, separate definition), and inline at `scripts/eval_detector.py:119`. Low-risk (both loaders read the same two columns identically) but is a literal second (third) implementation of split-CSV parsing that a shared helper doesn't cover.
