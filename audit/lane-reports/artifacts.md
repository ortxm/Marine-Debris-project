# Audit lane: artifacts

> Dispatched as a fresh `general-purpose` agent (the custom `audit-artifacts`
> agent type was not hot-loaded this session). Findings below are verbatim
> from the agent's final report. Full machine-readable facts are in
> `audit/derived_facts.json`.

Good — only `audit/derived_facts.json` was written by me; `audit/lane-reports/` (other auditors' output) was left untouched, and I never opened it.

## Audit Report

All facts were recomputed directly from primary artifacts (`configs/`, `data/processed/`, `data/raw/train_dataset/train_dataset/train_label.json`) using `/opt/miniforge3/envs/cv/bin/python`. Full results written to `/root/project/audit/derived_facts.json` (25 top-level keys). No docs/, handoff/, probe-results/, e2e-results/, dataset-profile/, split-methodology/, crop-manifest-methodology, or audit/lane-reports files were opened.

### configs/split_assignment.csv
- sha256: `f9c1789e3a507ab03d595f313c2bfdbd3e1f99e606f180cebb9831a5055f0452`
- Row count: 15,127 (12,785 train / 2,342 val)
- Group intersection between train/val group_key sets: **0** (groups are cleanly assigned to one split)
- Per-class instance counts: computed by joining `train_label.json` annotations (32,189 total, all 34 categories) to split via `image_id`→`source_image_id`; 0 unmapped annotations. Full per-class train/val/total table is in the JSON (e.g. `plastic_bottle`: 4795/846/5641; `aluminum_packaging`: 10/3/13).
- Val fraction by image: 0.15482 (2342/15127)
- Val fraction by instance: 0.15008 (4831/32189)
- Min val instances over all 34 classes: **3** (`aluminum_packaging`)
- Max group_size: **54**
- Non-singleton groups: **489** (verified `group_size` column matches actual per-group row counts exactly, 0 mismatches)

### configs/crop_manifest.parquet
- Total rows: 569,797
- Rows per (split, kind): train/background=86,784, train/foreground=477,168, val/background=1,014, val/foreground=4,831
- Per-class crop and view counts: computed (full table in JSON); e.g. `plastic_bottle`: 5,641 crops / 77,566 views
- Classes with K=64 (train, foreground): 8 classes — `aluminum_packaging`(10), `cigarette_pack`(118), `fish_trap_and_bait`(129), `fishing_gear`(144), `non_food_plastic_container`(53), `non_pet_food_container`(122), `syringe_needle`(95), `toothbrush`(151) — instance counts exactly match the rare-class train counts from the annotation join above. All other classes use K=16.
- view_idx==0 rows: 38,626; unique crop_id count: 38,626 — **equal**, and identical to `is_center_view==True` count.

### data/processed/features/
All four arrays: shape/dtype confirmed via `np.load(mmap_mode='r')`, processed in 20,000-row chunks (cast to float32) for NaN/Inf/zero-norm/row-norm stats — 0 NaNs, 0 Infs, 0 zero-norm rows in all four:
- `features_eva02_meanpool.npy`: (569797, 1024) float16, 1,166,944,384 bytes on disk (128B npy header over 1,166,944,256 array bytes); row-norm mean=106.42, std=15.49
- `features_eva02_pooled.npy`: (569797, 1024) float16, same size; row-norm mean=1013.71, std=23.44
- `features_siglip2_meanpool.npy`: (569797, 1152) float16, 1,312,812,416 bytes; row-norm mean=23.54, std=0.977
- `features_siglip2_pooled.npy`: (569797, 1152) float16, same size; row-norm mean=16.81, std=1.046

`features_index.parquet`: 569,797 rows. `view_id` is bijective with the manifest (both unique, identical sets, equal cardinality).

**Row order**: empirically NOT the raw manifest file order, and NOT a global sort by (kind, crop_id, view_idx). It exactly matches: manifest grouped by `image_id` in order of first appearance, with `kind`=background rows preceding foreground rows within each image, crops ordered by first appearance within the image, and `view_idx` ascending within each crop. Verified as an exact elementwise match over all 569,797 rows against this reconstructed ordering.

### configs/feature_preprocessing.npz
14 keys: mean/std/pca896_components for eva02_pooled, eva02_meanpool; mean/std/pca896_components/pca1024_components for siglip2_pooled, siglip2_meanpool. PCA ranks (from `components` array shape[1]): eva02_pooled=896, eva02_meanpool=896, siglip2_pooled=896 and 1024 (two ranks), siglip2_meanpool=896 and 1024 (two ranks). (siglip reps have both pca896 and pca1024 variants; eva02 reps only pca896.)

### configs/val_jitter_manifest.parquet
- Rows: 40,915 (33,817 foreground + 7,098 background)
- Views per crop: uniformly **7** for every one of the 5,845 unique crops (4,831 foreground + 1,014 background — matches val instance/background counts above exactly)
- Per-band achieved-IoU (foreground only; background rows have IoU=NaN, no GT): band 0: [1.0, 1.0]; band 1: [0.950, 0.997]; band 2: [0.850, 0.950]; band 3: [0.750, 0.850]; band 4: [0.650, 0.750]; band 5: [0.550, 0.650]; band 6: [0.450, 0.550] — each band has 4,831 rows.
- Contaminated rows flagged: **0** (both foreground and background)

### data/processed/gate_a_probes/
9 checkpoint (`.pt`) files exist, each a dict with `state_dict`, `cfg_name`, `rep`, `preproc`, `wd`, `lr`, `epochs`, `seed`, `f1_ge20`, `final_loss`:
- `eva02_meanpool__P4__lr{0.0003,0.001,0.003}.pt` — rep=eva02_meanpool, preproc=P4, wd=0.01, epochs=200, weight shape [35,896]
- `siglip2_meanpool__P3__lr0.001.pt` (+ `__ep400`, `__ep800`, `__ep1600` variants) — rep=siglip2_meanpool, preproc=P3, wd=1e-05, weight shape [35,1024]
- `siglip2_pooled__P2__lr0.0003.pt` (+ `__ep400` variant) — rep=siglip2_pooled, preproc=P2, wd=1e-05, weight shape [35,1152]

All checkpoints use seed=20260827; linear head output dim=35 (34 classes + presumably a background/other logit). Full per-checkpoint lr/epochs/f1_ge20/final_loss values are in the JSON.

**No checks required stopping** (nothing exceeded a few minutes; feature array scans were chunked and completed quickly).
