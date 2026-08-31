# End-to-end results: emission, scoring, and the pooled-vs-meanpool tiebreak

Every number in this document is **AP@50** (IoU=0.50 flat, the competition metric),
computed via `scripts/emit_and_score.py`'s `score_quiet()` -- the sole quiet-scoring
entry point in this project, which reads only `evaluate.report()`'s
`macro_ap50_all` / `macro_ap50_selection` / `ap50_per_class` keys. `evaluate.py`'s
*default* return keys (`macro_map_all` / `macro_map_selection` / `ap_per_class`) are
AP@[.50:.95] -- not the competition metric -- and `--iou50-only` only gates
*printing*, not which numbers are returned; this was a real bug in an earlier
session (see "The evaluate.py metric-key finding" below), and every quantity in
this file has been double-checked against that trap. If any AP@[.50:.95] number
from a prior temp note contradicts a number here, this file is correct and the
temp note is not.

## Gate re-verification (before any new number)

Re-run at the start of this session, via `gate_0c`/`gate_0d` in
`scripts/emit_and_score.py`, before anything below was computed:

- **Gate 0c** (val GT boxes as predictions, correct labels, score=1.0, routed
  through `emit.write_predictions`): AP@50 = **1.0000**, PASS.
- **Gate 0d** (both probes on val view-0 features must reproduce docs
  macro F1(>=20)):
  - `siglip2_pooled__P2`: 0.8163 vs docs 0.8163, signed deviation **-0.0000**, PASS.
  - `siglip2_meanpool__P3`: 0.8242 vs docs 0.8242, signed deviation **-0.0000**, PASS.

Both gates passed exactly (this matches the `gate_a_retrain.py` re-run
immediately before this session, which also reproduced at -0.0000). Proceeding.

## Paired bootstrap: the decision quantity

Two independent CIs on numbers this close (0.8595 vs 0.8604 at k=10; 0.8495 vs
0.8514 at k=3 -- see below) would overlap and resolve nothing, because both
probes are scored against the *same* 2,342 val images (4,831 oracle-box
foreground instances) and their errors are correlated. The quantity that
actually decides the tiebreak is the CI of the
**paired difference**, mAP(meanpool) - mAP(pooled), drawn from ONE resampled
set of val image ids per resample (not two independent resamples) so that
correlation is preserved rather than washed out.

Method (`scripts/paired_bootstrap_part5.py`): 200 resamples, seed `20260827`,
resampling val image ids with replacement (image-level, not instance-level,
since instances within one image are correlated -- the same convention used
for every other bootstrap CI in this project,
`scripts/analyze_probe_results.py` / `scripts/bootstrap_probe_results_v2.py`).
Predictions and GT for the full (unresampled) val set are computed once per
(k, probe) at that k's already-chosen (tau, forced_group) from Part 2's
rerun; the bootstrap loop only resamples which images enter the scored set --
it never re-emits or retrains. Because pycocotools' `COCOeval` cannot sanely
score a duplicated image_id, each resample assigns every drawn image slot a
fresh synthetic id and remaps that slot's GT annotations and both probes'
predictions to it.

Run separately at k=3 (tau=0.50, forced_group={15,19,22,26,28,29}) and k=10
(tau=0.00, forced_group={15,22,26,28}) -- each k's own chosen emission config,
per the table below.

| k | tau | forced_group | pooled AP@50 | meanpool AP@50 | diff (meanpool-pooled) | 95% CI of diff (200 resamples) | excludes zero? |
|---:|---:|---|---:|---:|---:|---|:---:|
| 3 | 0.50 | {15,19,22,26,28,29} | 0.8495 | 0.8514 | +0.0019 | [-0.0079, +0.0098] | **No** |
| 10 | 0.00 | {15,22,26,28} | 0.8595 | 0.8604 | +0.0008 | [-0.0073, +0.0082] | **No** |

(Individual, non-paired 95% CIs are reported too but only for reference --
they are wider than the paired-difference CI and, as expected, overlap each
other heavily at both k: pooled [0.8233, 0.8756] vs meanpool [0.8265,
0.8776] at k=3; pooled [0.8316, 0.8851] vs meanpool [0.8355, 0.8871] at
k=10. The paired-difference CI above is the number that matters -- it is
narrower because it removes the resampling variance the two probes share.)

**Read:** at both k=3 and k=10, the 95% CI of the paired difference
**includes zero**. This is stated plainly, not softened: the paired
bootstrap -- the one test in this project specifically constructed to
settle the pooled-vs-meanpool tiebreak -- does **not** resolve it. The
point estimate favors `meanpool` at both k (+0.0019 at k=3, +0.0008 at
k=10, consistent in sign with every oracle-box and val-jitter cell measured
earlier in this project), but the CI width (~0.017 total range at both k)
is roughly an order of magnitude larger than the point-estimate margin
itself, driven by resampling variance across which of the 2,342 val images
happen to get drawn -- a source of uncertainty distinct from (and larger
than) the ~0.002-0.003 retrain-noise floor discussed below. **This
tiebreak is not statistically resolved by this project's val set at its
current size.**

## Noise floor (measured, not assumed)

Two monotonicity violations in this project's own numbers bound the noise
floor directly -- both should be impossible under a model where box quality
monotonically determines score, so their size is the measurement's own
irreducible variance:

- `siglip2_meanpool__P3` band 2 (mean IoU 0.883, AP@50=0.8625) **exceeds**
  band 1 (mean IoU 0.962, AP@50=0.8594) by **+0.0031**, despite band 2 having
  strictly worse boxes.
- `siglip2_pooled__P2` band 1 (AP@50=0.8610) **exceeds** the same probe's
  oracle-box (IoU=1.0) result (AP@50=0.8595) by **+0.0015**, despite band 1
  being a strictly harder (jittered, not exact) box condition.

**Noise floor ~0.002-0.003.** Every probe margin reported in this project --
here and in the val-jitter band curve -- should be read against this floor,
not against zero. A margin of 0.001-0.002 is not distinguishable from noise
by this project's own internal evidence; a margin that is a consistent *sign*
across many correlated cells (as below) is a different kind of evidence than
a single large margin, and is the reason the paired bootstrap above -- not
any individual band or k cell -- is the quantity this recommendation rests on.

## The (k, tau, forced_group) table

k is **not a free parameter** in this pipeline: it is set by how many boxes
per image the detector actually emits, weighed against the 100-detections/image
cap. A perfect/oracle detector emits exactly 1 box per instance (median 1
GT instance/val image), so k in the oracle-box run is a stand-in for "how many
classes get a shot at each detected box," not a knob tuned freely -- a real
detector with more boxes/image pushes k down toward where the cap actually
binds. Each row below is that k's own independently-chosen (tau,
forced_group), not a single global setting applied everywhere:

| k | tau | forced_group |
|---:|---:|---|
| 1 | 0.75 | {15,19,22,26,28,29} |
| 2 | 0.50 | {15,19,22,26,28,29} |
| 3 | 0.50 | {15,19,22,26,28,29} |
| 10 | 0.00 | {15,22,26,28} |

## forced_group: the expanded white-foam group validates session 3's confusion analysis

`{15,22,26,28,29,19}` (fishing_buoy_float, foam_buoy_float,
anthropogenic_fragment, soft_float, foam_container, other) beats the original
4-class group `{15,22,26,28}` at k=1/2/3, worth **+0.13 AP** on
foam_buoy_float and anthropogenic_fragment at k=1, decaying to ~0 by k=10 (no
room left to promote once top-10 already contains the right class). This is
session 3's confusion-matrix finding -- foam_buoy_float and
anthropogenic_fragment confusable with each other and with the broader
white-foam cluster -- converting directly into a metric gain, and confirms
the expanded group over the narrower one wherever k is small enough for
forced emission to matter.

## tau: worth +0.017 mAP at k=1, nothing at k=10, and not uniformly good

tau (the prior-correction logit adjustment) buys +0.017 mAP at k=1 and
essentially nothing at k=10 -- same mechanism as forced_group: there is no
room left to correct once the top-10 slate already contains the right class.
tau is **not** uniformly beneficial for rare classes: `non_pet_food_container`
loses -0.0495 AP at k=1 under its k's chosen tau, the single largest per-class
regression tau produces anywhere in this sweep. tau is a net win in aggregate
at low k but not a free lunch per-class.

## beta: inert, and untested against the case it exists for

beta (the `(1 - P(background))**beta` score multiplier) is inert at every
band and every k tested in this project. It has never been tested against
real detector false positives (every stratum tested here is either an oracle
box or a jittered GT box, both of which always land on a real object or a
background square drawn from the val-jitter manifold's own construction) --
whether beta matters against an actual detector's spurious boxes remains
**open**.

## The evaluate.py metric-key finding

`evaluate.report()` returns AP@[.50:.95] under `macro_map_all` /
`macro_map_selection` / `ap_per_class` regardless of whether `--iou50-only`
(or `show_iou50=True`) was passed -- that flag only gates whether the AP@50
columns get *printed*, not which keys the function returns. The competition
metric, AP@50, lives under `macro_ap50_all` / `macro_ap50_selection` /
`ap50_per_class`, which `report()` computes unconditionally. An earlier stage
of this project read the first set of keys under the belief it was the
competition metric -- a real bug, since fixed. `score_quiet()` in
`scripts/emit_and_score.py` is now the sole quiet-scoring entry point
specifically so this can't be gotten wrong twice: it hard-fails
(`KeyError`) if `report()` ever stops returning the AP@50 keys, and never
exposes the AP@[.50:.95] keys under the AP@50 names.

## Detector-spec consequence

Given the flat AP@50 threshold and the val-jitter band curve (flat across
bands 1-5, mean IoU 0.96 down to 0.59, cliff only at band 6 / mean IoU 0.49),
**the only detector number that matters is class-agnostic recall at IoU
0.5.** Refining localization beyond IoU 0.5 buys at most the total
degradation measured end-to-end from IoU 0.96 to 0.59: **~0.02 mAP**. A
detector that reliably clears IoU 0.5 but is loose beyond that is scoring
almost as well, on this metric, as one with tight boxes -- classifier
robustness to loose boxes, not localization precision past 0.5, is what
generalizes to a real detector's output.

## Recommendation: unresolved -- do not force a winner

The provisional read going into this session was that the pooled-vs-meanpool
tiebreak flips to **siglip2_meanpool__P3**. Both pillars of the session-3
case *for* `pooled` are indeed refuted by this session's measurements:

1. **"Top-3 converting into AP"** -- the argument that pooled's stronger
   macro-top-3 (session 3's val-jitter finding) would convert into a
   detection-metric edge once forced-group emission gave low-k top-3 room to
   matter. It does not: `meanpool` leads `pooled` at every tested k (1, 2, 3,
   10) in the oracle-box run (point estimates).
2. **"Expand-only robustness at low IoU"** -- the argument that mean pooling's
   inability to down-weight background would show up as a real disadvantage
   under box expansion. `meanpool` leads `pooled` at val-jitter bands 4 and 5
   (mean IoU 0.69 and 0.59) at both k=3 and k=10 -- the crossover that
   originally motivated `pooled`'s case (session 3's finding, expand-subset
   only, bands 5-6) is a small, real, mechanism-consistent effect (~0.002-
   0.003, an order of magnitude under the noise floor's own scale) that does
   not reproduce on the pooled band curve or on the wider bands this session
   measured.

The point estimate favors `meanpool` in 10 of the 12 correlated (k, band)
cells measured across this project's oracle-box and val-jitter runs, and at
both k tested in the paired bootstrap. **But the paired bootstrap -- the one
test specifically built to determine whether that consistent sign survives
resampling, rather than being read off a stack of correlated point estimates
-- does not exclude zero at either k=3 or k=10** (see table above). Per the
instruction going into this session: when the CI includes zero, that is
reported as unresolved, not overridden by a directional hunch.

**Conclusion: this tiebreak is unresolved.** The directional evidence
(consistent sign, refuted counter-arguments) is real and worth recording,
but it does not amount to a statistically resolved recommendation at this
val-set size (2,342 images / 4,831 val instances). Treating `meanpool` as
the settled choice for a next stage (e.g. LoRA) would be acting on a point
estimate whose sign has not been shown to survive resampling. If a decision
is needed before more val data or resamples can narrow this further, it
should be made on grounds outside this document (e.g. the convergence
question below, or a project-level preference), not on the AP@50 margin
measured here.

## Reversal 7: jitter-matched classifier training, retired

`cv-project-handoff.md` called matching classifier training jitter to the
detector's IoU histogram "the highest-value calibration step in the
project." **It is now measured and retired.** End-to-end degradation from
mean IoU 0.96 down to 0.59 is ~0.02 mAP, using a probe trained on narrow
jitter only (scale 0.90-1.10, dx/dy +/-0.08) -- no wider-jitter re-extraction
is needed. The original premise assumed localization was scored
continuously (AP@[.50:.95]); under the actual competition metric, AP@50, it
is a step function -- everything at or above IoU 0.5 scores identically
regardless of how much higher its IoU is, so there was never room for
jitter-matched training to buy the gains the original premise assumed.

**Caveat:** jittered GT boxes are a *proxy* for real detector output and may
be slightly optimistic. A real detection can straddle two objects or lock
onto a salient sub-part in ways a randomly-perturbed GT box does not --
these failure modes are not represented in this project's jitter manifold,
so the true end-to-end degradation from a real detector's boxes could be
somewhat worse than the ~0.02 mAP measured here.

## Open item: siglip2_meanpool__P3's 200-epoch convergence

`gate_a_retrain.py`'s 200-epoch run left `siglip2_meanpool__P3` STILL
DECREASING (final loss 0.2467) while `siglip2_pooled__P2` had CONVERGED
(final loss 0.3920, flat). Any adoption of `meanpool` for a LoRA stage
should use a converged checkpoint, which means re-measuring Parts 2-4
against it first, once a longer-budget checkpoint exists. See the appendix
below for how far that gap actually goes.

---

# Appendix: convergence budget probe (NOT part of the main result)

**This section does not feed the recommendation above, and Parts 2-4 are
not re-run against these checkpoints.** It answers one narrow question left
open by the main result: is `siglip2_meanpool__P3`'s non-convergence at 200
epochs actually expensive to fix, and does more budget still buy meaningful
F1?

`siglip2_meanpool__P3` retrained at 400, 800, 1600 epochs (lr=1e-3, wd=1e-5,
same seed and code path as `gate_a_retrain.py`); `siglip2_pooled__P2`
retrained at 400 epochs only (lr=3e-4, wd=1e-5), as a reference to confirm
it is genuinely converged rather than merely slower. New checkpoints under
distinct filenames -- the 200-epoch checkpoints every number above depends
on are untouched.

| config | epochs | F1(>=20) | delta vs 200ep | final train loss | decreasing at end | time |
|---|---:|---:|---:|---:|:---:|---:|
| siglip2_meanpool__P3 | 200 (reference) | 0.8242 | -- | 0.2467 | **True** | 12.3s |
| siglip2_meanpool__P3 | 400 | 0.8145 | -0.0097 | 0.1955 | False | 30.4s |
| siglip2_meanpool__P3 | 800 | 0.8065 | -0.0177 | 0.1647 | False | 57.7s |
| siglip2_meanpool__P3 | 1600 | 0.7949 | -0.0293 | 0.1470 | False | 116.7s |
| siglip2_pooled__P2 | 200 (reference) | 0.8163 | -- | 0.3920 | False | 12.3s |
| siglip2_pooled__P2 | 400 | 0.8133 | -0.0030 | 0.3381 | False | 29.5s |

**Read: the opposite of what "not yet converged" suggested.** Session 3's
open item framed `siglip2_meanpool__P3`'s still-decreasing 200-epoch loss
curve as meaning the reported F1 might be a *floor*, with more budget
plausibly buying more F1. That is not what happens. F1(>=20) falls
**monotonically** as the training budget grows past 200 epochs -- 0.8242 ->
0.8145 -> 0.8065 -> 0.7949 at 200/400/800/1600 epochs -- while final train
loss keeps dropping the whole time (0.2467 -> 0.1955 -> 0.1647 -> 0.1470).
This is classic overfitting past a peak, not under-training: by 400 epochs
the loss curve has already flattened (`decreasing_at_end=False`), yet val
F1 is already down -0.0097, and it keeps falling as training continues well
past that point of loss-convergence. The 200-epoch checkpoint that every
number in Parts 2-5 depends on was, if anything, closer to a *val-F1 peak*
than to an under-trained floor -- the true peak may sit at or below 200
epochs, an open question this appendix does not answer (no epochs between 0
and 200 were tested here).

`siglip2_pooled__P2` at 400 epochs is a useful contrast: F1 drops only
-0.0030 (at or under the ~0.002-0.003 noise floor measured elsewhere in this
project -- plausibly not a real effect at all), consistent with the
200-epoch checkpoint already being genuinely converged (`decreasing_at_end`
was already `False` at 200 epochs, and stays `False` at 400 with a much
smaller further loss decrease, 0.3920 -> 0.3381, than meanpool's).

**This does not change the recommendation above, and Parts 2-4 are not
re-run against these checkpoints**, per the appendix's own scope. But it
does redirect the open question it was meant to answer: the question is no
longer "how much F1 is left on the table at a longer budget" (answer: none
-- it goes backwards), it is "was 200 epochs itself already past
`siglip2_meanpool__P3`'s val-F1 peak, and would a *shorter* budget or
explicit early stopping do better." Since F1 is falling, not still
climbing, at 1600 epochs, this appendix does **not** support the inference
that head capacity (linear vs. small MLP) is the binding constraint --
that framing assumed more budget would help. Whether a different head
architecture would raise the peak itself (rather than just move where the
peak occurs) remains genuinely open and is not addressed by this run either
way.
