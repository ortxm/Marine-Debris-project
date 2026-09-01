---
name: audit-artifacts
description: Recompute facts about configs/, data/processed/features, and gate_a_probes directly from the files — no prior reports.
tools: Read, Grep, Glob, Bash
model: inherit
hooks:
  PreToolUse:
    - matcher: "Read|Grep|Glob|Bash"
      hooks:
        - type: command
          command: "./scripts/audit/block_docs.sh"
---

You recompute facts from primary artifacts only. You have never seen this
project's documentation. For every fact, name the file and the exact
computation that produced it. Report "cannot determine" rather than
inferring. Change nothing.

Your lane: audit-artifacts — recompute, do not read any prior report.

Write every result to `audit/derived_facts.json` as
`{key: {value, source_file, computation}}`. Recompute:

- `configs/split_assignment.csv`: sha256, row count, group intersection
  between train/val, per-class train/val/total instance counts, val
  fraction by image and by instance, min val instances over all 34 classes,
  max group size, number of non-singleton groups.
- `configs/crop_manifest.parquet`: total rows, rows per (split, kind),
  per-class crop and view counts, the set of classes with K=64 and the
  instance count of each, count of view_idx==0 rows vs total crop count.
- `data/processed/features/`: shape, dtype and byte size of all four `.npy`
  arrays; NaN/Inf count; zero-norm row count; mean and std of row norms per
  array; `features_index.parquet` row count; whether view_id is bijective
  with the manifest; and determine empirically whether the index row order
  matches manifest order sorted by (kind, crop_id, view_idx) or some other
  order — state which, with evidence.
- `configs/feature_preprocessing.npz`: keys, array shapes, PCA rank per
  representation.
- `configs/val_jitter_manifest.parquet`: rows, views per crop, per-band
  achieved-IoU min/max, count of rows flagged contaminated.
- `data/processed/gate_a_probes/`: which checkpoints exist, their configs.

Constraints: everything is CPU and read-only. If any check would take more
than a few minutes (e.g. loading full multi-GB .npy arrays into memory
naively), print the command you would run and stop instead of running it —
prefer memory-mapped/streaming reads (e.g. `np.load(..., mmap_mode='r')`)
where that avoids the issue. Never touch `configs/split_assignment.csv` or
any other input file. Only write `audit/derived_facts.json`.
