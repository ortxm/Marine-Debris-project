# Marine Debris Detection

A two-stage pipeline that detects and classifies marine/beach litter in
images: an RF-DETR object detector proposes boxes, then a frozen-backbone
classifier (EVA-02-L/14 or SigLIP2-So400m + a trained linear probe) assigns
each box one of 34 litter categories. Ships a COCO-style prediction CSV for
a debris-detection competition.

## Data

- `data/raw/` is immutable, read-only ground truth. Never edit it; write
  derived data elsewhere (`data/processed/`, `configs/`).
- `data/raw/train_dataset/train_dataset/` — 15,127 training images
  (`images/`), COCO-style bbox annotations in `train_label.json`
  (no segmentation masks), 32,189 annotations across 34 categories:

  `aluminum_packaging`, `anthropogenic_fragment`, `cigarette_butt`,
  `cigarette_pack`, `cup`, `disposable_food_container`,
  `disposable_tableware`, `drink_carton`, `fish_trap_and_bait`,
  `fishing_buoy_float`, `fishing_gear`, `fishing_net_rope`,
  `foam_buoy_float`, `foam_container`, `food_wrapper`, `glass_bottle`,
  `lighter`, `metal_can`, `net_like_item`, `non_food_plastic_bottle`,
  `non_food_plastic_container`, `non_pet_food_beverage_container`,
  `non_pet_food_container`, `other`, `plastic_bag`, `plastic_bottle`,
  `plastic_bottle_cap`, `plastic_lid`, `soft_float`, `straw`,
  `syringe_needle`, `takeaway_beverage_cup`, `textile`, `toothbrush`

- `data/raw/test_dataset/prelim test set/` — 2,092 unlabeled preliminary
  competition test images. Inferred on **exactly once**, right before final
  submission — never explored, peeked at, or used to tune anything. All
  train/val splits come out of `train_dataset` only.

## Environment

Conda env `cv` at `/opt/miniforge3/envs/cv` (Python 3.12.14), plus a
separate `rfdetr` env for detector training/inference — the two are never
imported in the same process (see [Running the pipeline](#running-the-full-pipeline)).
Never `conda activate`; invoke the interpreter directly:

```
/opt/miniforge3/envs/cv/bin/python -c "import torch, timm; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.get_device_name(0), timm.__version__)"
```

GPU: single RTX 4090 (24GB). torch/torchvision come from the `cu130` wheel
index to match the driver's CUDA 13.0.

**Modeling constraint:** backbones are frozen for training in this project.
Only head/adapter layers are trained on top of a frozen pretrained backbone
(a frozen timm/transformers backbone with a trainable classification head).

## Repo layout

```
data/                immutable raw data + all derived/processed artifacts (gitignored)
configs/              committed, versioned pipeline state (see below)
runs/                 detector training-run checkpoints and logs (gitignored)
scripts/              one script per pipeline stage (see below)
src/                  the shared, single-implementation modules every script imports
docs/                 methodology write-ups and result reports for each stage
audit/                a documentation-blind audit recomputing pipeline facts from
                       primary artifacts, for cross-checking docs/ against reality
```

`src/` holds the code every script is required to import rather than
reimplement — each module says so in its own docstring:

| Module | Owns |
|---|---|
| `src/crops.py` | The one definition of how an (image, square-region, jitter) triple becomes a 448×448 tensor. |
| `src/feature_preprocessing.py` | Loading the frozen mean/std/PCA stats in `configs/feature_preprocessing.npz`. |
| `src/inference.py` | The live inference path: raw image + boxes → 35-way probe logits. |
| `src/emit.py` | Turning per-box logits into zero or more scored COCO-format detections. |
| `src/submission.py` | Reading/writing the competition submission CSV. |

## Pipeline stages

Run roughly in this order; each step's script docstring is the source of
truth, `docs/` holds the fuller write-up per stage.

1. **`scripts/build_split.py`** — one-time train/val split of `train_dataset`, group-aware (no leakage), writes `configs/split_assignment.csv`.
2. **`scripts/build_crop_manifest.py`** — foreground + background crop manifest (jitter views pre-generated, no JPEGs written), writes `configs/crop_manifest.parquet`.
3. **`scripts/extract_features.py`** — frozen-backbone feature extraction over the crop manifest for EVA-02-L/14 and SigLIP2-So400m in one pass, decode-once-per-image.
4. **`scripts/fit_feature_preprocessing.py`** — one-shot fit of TRAIN-only mean/std/PCA for each cached representation, writes `configs/feature_preprocessing.npz`.
5. **`scripts/train_linear_probes.py`** / **`train_linear_probes_v2.py`** — backbone bake-off: linear probes on cached frozen features, comparing representations and preprocessing recipes.
6. **`scripts/build_val_jitter_manifest.py`** — for every val row, K=7 IoU-banded jitter views, writes `configs/val_jitter_manifest.parquet` (robustness eval, not training).
7. **`scripts/gate_a_retrain.py`** / **`gate_b_check.py`** / **`gate1_live_feature_check.py`** / **`gate2_live_e2e_check.py`** — gating checks: retrain reproduction, extraction-equivalence tolerance, live-vs-cached feature agreement, and the real end-to-end AP gate.
8. **`scripts/build_rfdetr_dataset.py`** — builds `data/rfdetr/{train,valid}/` (symlinked images + collapsed-to-single-foreground-class annotations) from the split assignment, for detector training.
9. **`scripts/train_detector.py`** — RF-DETR Medium fine-tune (`rfdetr` env, GPU, long-running — always via a detached tmux session, never run directly).
10. **`scripts/zeroshot_baseline.py`** / **`sweep_zeroshot_threshold.py`** — zero-shot RF-DETR recall baseline and CPU-only threshold/k sweep against it.
11. **`scripts/eval_detector.py`** — runs inference through one or more trained detector checkpoints, writes a boxes parquet per checkpoint (`rfdetr` env, GPU).
12. **`scripts/run_pipeline.py`** — boxes parquet → live classification (SigLIP2 + P2 probe) → emission (tau/k/forced_group) → submission CSV (`cv` env, GPU, frozen forward pass only).
13. **`scripts/evaluate.py`** / **`emit_and_score.py`** — the COCO-format eval harness and the end-to-end emit+score wrapper; `emit_and_score.score_quiet()` is the one path that reports the competition metric, **AP@50**, correctly labeled.

## Running the full pipeline

`scripts/run_full_pipeline.sh` wraps the two GPU stages (detector inference,
then classifier + emission) that hand off through a boxes parquet on disk —
it is a convenience wrapper around that handoff, not a rewrite of it. Both
stages touch the GPU and the current best config reads the preliminary test
set, so **hand this script to a human to launch in tmux**; don't run it
speculatively or "just to see."

```
scripts/run_full_pipeline.sh
```

Edit the config block at the top of the script (checkpoint, threshold, k,
tau, forced_group) if a later val sweep picks a different winner — nothing
in the script re-derives that choice automatically.

## Git remote

This repo is **pull-only** from an agent's perspective: fetch, pull, and
local commits/branches are fine, but pushing to `origin` — under any
phrasing, including a prior blanket approval — always needs the user to
either run the push themselves or explicitly re-confirm the exact command
in-session. See `CLAUDE.md` for the full policy and the reasoning behind it.

## Provenance

`audit/` contains a documentation-blind audit: independent lanes that
recompute the facts in this README's source scripts and `configs/` files
directly from primary artifacts, without reading `docs/`, and cross-check
them against what `run_full_pipeline.sh` actually shipped. See
`audit/lane-reports/` and `audit/derived_facts.json`.
