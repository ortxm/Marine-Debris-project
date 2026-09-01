#!/usr/bin/env bash
# Full end-to-end pipeline: raw test images -> detector -> classifier -> submission.csv.
#
# Two processes in two conda envs (rfdetr, cv) chained together, NOT one process -- this
# project requires rfdetr and src/inference.py to never be imported in the same process, and
# the two stages communicate only through a boxes parquet file on disk. This script is a
# convenience wrapper around that two-stage handoff, not a rewrite of it:
#
#   1. scripts/eval_detector.py --split test   (rfdetr env)  image -> detector -> boxes parquet
#   2. scripts/run_pipeline.py  --split test   (cv env)      boxes parquet -> classifier ->
#                                                             emission -> submission.csv
#
# GPU. Both stages touch the GPU -- do not run this script directly; hand it to the user to
# launch in tmux, same as every other GPU job in this project.
#
# TEST-SET WARNING (CLAUDE.md): data/raw/test_dataset/ is the preliminary competition test
# set, meant to be inferred on exactly once, right before final submission -- never to explore
# or tune. Do not run this script "just to see" or before val-side config selection is settled.
# Every run below reads it (stage 1 runs the detector over every test image).
#
# Default config is the CURRENT BEST on val (docs/pipeline-results.md): checkpoint_best_ema,
# threshold=0.10, k=10, tau=0.0, forced_group={15,22,26,28} -> AP@50=0.7569. The later
# per-image-k experiment (auto_thr05/auto_thr10) did NOT beat this (0.7525/0.7549) and did not
# bring n_images_capped near zero either (654/366 vs k10's 378) -- k10 stays the winner as of
# the last val sweep. Edit the variables below if a later val run picks a different config;
# nothing here is re-derived automatically.

set -euo pipefail
cd /root/project

RFDETR_PY=/opt/miniforge3/envs/rfdetr/bin/python
CV_PY=/opt/miniforge3/envs/cv/bin/python

# --- edit these if a later val sweep picks a different winner ---
CHECKPOINT=runs/rfdetr_medium_1024/checkpoint_best_ema.pth
CHECKPOINT_NAME=checkpoint_best_ema
THRESHOLD=0.10
K=10
TAU=0.0
FORCED_GROUP="[15,22,26,28]"
DETECTOR_BATCH_SIZE=8
CLASSIFIER_BATCH_SIZE=32
# ------------------------------------------------------------------

TS=$(date +%s)
DETECTOR_LOG="logs/eval_detector_test_${TS}.log"
PIPELINE_LOG="logs/run_pipeline_test_${TS}.log"
TEST_BOXES_PARQUET="data/processed/boxes_${CHECKPOINT_NAME}_test.parquet"

echo "=== Stage 1/2: detector inference on test set (rfdetr env) -- $DETECTOR_LOG ==="
"$RFDETR_PY" scripts/eval_detector.py \
  --checkpoints "$CHECKPOINT" \
  --split test \
  --batch-size "$DETECTOR_BATCH_SIZE" \
  --log "$DETECTOR_LOG" 2>&1 | tee "$DETECTOR_LOG.stdout"

if [ ! -f "$TEST_BOXES_PARQUET" ]; then
  echo "ERROR: expected $TEST_BOXES_PARQUET after stage 1, not found. Stopping before stage 2." >&2
  exit 1
fi

echo "=== Stage 2/2: classifier + emission -> submission.csv (cv env) -- $PIPELINE_LOG ==="
CONFIG_JSON=$(printf '[{"name":"%s_k%s","threshold":%s,"k":%s,"tau":%s,"forced_group":%s}]' \
  "$CHECKPOINT_NAME" "$K" "$THRESHOLD" "$K" "$TAU" "$FORCED_GROUP")

"$CV_PY" scripts/run_pipeline.py \
  --boxes-parquet "$TEST_BOXES_PARQUET" \
  --split test \
  --batch-size "$CLASSIFIER_BATCH_SIZE" \
  --configs "$CONFIG_JSON" 2>&1 | tee "$PIPELINE_LOG.stdout"

echo "=== Done. Submission written to docs/submission.csv (single config -> canonical copy). ==="
