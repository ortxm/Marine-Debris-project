# Part 2 + Part 3 results (AP@50)

> Temporary working note, not a project deliverable. The final write-up is
> `docs/e2e-results.md` (Part 5).

## Metric bug and fix

`evaluate.report()`'s `macro_map_all`/`macro_map_selection`/`ap_per_class` keys are always AP@[.50:.95], regardless of whether `--iou50-only` is passed -- that flag only gates printing. The AP@50-only keys (`macro_ap50_all`, `macro_ap50_selection`, `ap50_per_class`) are computed unconditionally but were not being read. All Part 2/Part 3 scoring had been using AP@[.50:.95] instead of AP@50, the competition metric.

Fix: `score_quiet()` is now the sole quiet-scoring entry point. It reads only the AP@50 keys, renames them to `mAP_all`/`mAP_selection`/`ap_per_class`, and raises `KeyError` if `evaluate.report()` ever stops returning them. Every stage prints a `METRIC: AP@50` banner. `gate_0c` computes and prints both metrics side by side and cross-checks agreement with the CLI's `--iou50-only` output. Part 2's k-sweep and final table carry an explicit `AP50:95` column and a `moved?` flag per cell.

## Part 2 rerun under AP@50

k=1, k=2 cells: identical to the AP@[.50:.95] numbers (moved=no). k=3, 5, 10, 20 and the whole final table: flagged `moved=YES`, but the magnitude is below 4-decimal display precision in every case (e.g. k=10: 0.85943... vs 0.85943..., diff ~1e-6-1e-5). Cause: once k>=3 or forced_group adds extra same-location detections, a wrong-category guess can occasionally partially overlap a different, nearby GT box, which the two metrics don't weight identically. Real effect, correctly flagged, negligible in size -- Part 2's k/tau/forced_group choices are unchanged by the metric fix.

## Part 3 under AP@50

| band | mean IoU | pooled k=10 (+bg) | meanpool k=10 (+bg) |
|---:|---:|---:|---:|
| 1 | 0.962 | 0.8610 | 0.8594 |
| 2 | 0.883 | 0.8564 | 0.8625 |
| 3 | 0.790 | 0.8529 | 0.8565 |
| 4 | 0.692 | 0.8494 | 0.8518 |
| 5 | 0.593 | 0.8406 | 0.8423 |
| 6 (diag.) | 0.494 | 0.1774 | 0.1768 |

Flat across bands 1-5 (~0.84-0.86), then a cliff to ~0.18 at band 6 -- the predicted AP@50 shape. The prior (wrong-metric) curve's steep monotonic decay was threshold-counting geometry, not classifier degradation. The real classifier-degradation signal across bands 1-5 is small (~0.02 total).

## k=10 minus k=3, per band

| probe | b1 | b2 | b3 | b4 | b5 | b6 |
|---|---:|---:|---:|---:|---:|---:|
| pooled | +0.0139 | +0.0109 | +0.0122 | +0.0110 | +0.0113 | +0.0029 |
| meanpool | +0.0080 | +0.0086 | +0.0120 | +0.0117 | +0.0096 | +0.0018 |

Delta is roughly constant across bands 1-5 (~0.01-0.014, no upward trend as IoU falls), dropping only at the diagnostic band 6. k is set by the detection cap, not by box quality -- no evidence extra hypotheses buy more when the crop is worse, at least in this k=3-vs-10 comparison.

## Pooled minus meanpool, per band

| k | b1 | b2 | b3 | b4 | b5 | b6 |
|---|---:|---:|---:|---:|---:|---:|
| 3 | −0.0044 | −0.0084 | −0.0037 | −0.0016 | −0.0034 | −0.0006 |
| 10 | +0.0015 | −0.0061 | −0.0036 | −0.0024 | −0.0017 | +0.0006 |

Negative almost everywhere: meanpool leads at every band at k=3, and at bands 2-5 at k=10 (pooled only edges ahead at band 1 and the diagnostic band 6, by ~0.0006-0.0015 -- noise-scale). `siglip2_pooled__P2`'s expand-only/low-IoU robustness argument does not pay off under the corrected metric: meanpool wins at the low-IoU bands (4, 5) at both k values, not just at high IoU.

## Methodological finding (for the Part 5 write-up)

`scripts/evaluate.py`'s default return dict is AP@[.50:.95], not the competition metric; every future caller must read `macro_ap50_all`/`ap50_per_class` explicitly and should not trust a bare `macro_map_all` name. `score_quiet()` now enforces this structurally.

## Pending commits

4 commits pending push: `98db5e2`, `07453f6`, `be26772`, `fd4b7ed` (plus the pre-existing `3cfef6f`/`84d94a2` from before this session). Nothing pushed.
