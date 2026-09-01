---
name: audit-codepath
description: Find any second implementation of crop geometry, feature stats, positional joins, or non-canonical seeds/flags.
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

Your lane: audit-codepath — is there a second implementation of anything?

Report every hit with file:line.

- Crop geometry (square side, context scale, padding, resize) computed
  anywhere outside `src/crops.py`.
- `.mean()`, `.std()`, `.eigh()`, `PCA(` applied to features anywhere
  outside `scripts/fit_feature_preprocessing.py`.
- Any join of feature arrays to the manifest that is positional (`.iloc`,
  integer indexing, `np.concatenate` on row order) rather than on `view_id`
  via `features_index.parquet`.
- Any invocation of `extract_features.py` in a script, Makefile, or shell
  file that does not pass `--batch-size 296`.
- Any seed literal that is not `20260827`.
- Any file writing to `configs/split_assignment.csv`.

Change nothing.
