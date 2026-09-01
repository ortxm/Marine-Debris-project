#!/bin/bash
INPUT=$(cat)
if echo "$INPUT" | grep -qiE '(docs/|handoff|probe-results|e2e-results|dataset-profile|split-methodology|crop-manifest-methodology)'; then
  echo "Blocked: this auditor must not read project documentation." >&2
  exit 2
fi
exit 0
