# Backbone bake-off v2: preprocessing-confound decomposition

Supersedes the backbone conclusion of `docs/probe-results.md` (v1). Same join, same train/val split, same 35-way task, same seed (`20260827`), same probe family (linear, AdamW, cosine schedule, batch 4096, class-balanced sampling off) as v1 -- the only change is that every one of the 4 raw representations now receives an identical menu of preprocessing options, instead of PCA being applied to SigLIP alone.

## Why this run exists

v1 gave SigLIP a PCA-to-1024d step to neutralize its 1152-vs-1024 parameter advantage over EVA, but that step *improved* SigLIP (+0.056 macro F1 on meanpool) rather than neutralizing anything -- and EVA never received an equivalent treatment. On the untreated comparison, `eva02_meanpool` (0.759) actually beat `siglip2_meanpool` (0.753) in v1. Separately, `eva02_pooled`'s 0.056 collapse was root-caused to a high-norm outlier channel interacting with the *mandated* L2-normalization step -- an artifact of preprocessing, not necessarily of the backbone. This run gives all four representations identical preprocessing options and decomposes which ingredient of "PCA" (centering vs. truncation) did the work.

## Join re-check

1000 random `view_id`s, `features_index.parquet` vs `configs/crop_manifest.parquet` on `category_id`/`split`/`kind`: **0 mismatches.** (Full-row check already passed at 0/569,797 in the v1 session; this is a re-confirmation, not a re-derivation.)

## Preprocessing definitions

Let `x0 = L2-normalize(raw_x)` per row (identical starting point for every config).

- **P0**: `x0` directly -- this is exactly the v1 configs-1-4 recipe.
- **P1**: `L2renorm(x0 - mean_train(x0))` -- mean-center only.
- **P2**: `L2renorm((x0 - mean_train(x0)) / std_train(x0))` -- per-dimension standardize (elementwise).
- **P3** (SigLIP only): center `x0`, project onto the top-1024 train-fit PCA components of `cov(x0_train)`, L2renorm. Rerun fresh in this session, not quoting the v1 number.
- **P4** (all four): same as P3 but rank 896, applied identically to every representation -- the one config that removes the parameter-count confound for all four backbones simultaneously (EVA 1024d and SigLIP 1152d both truncate down to the same 896d probe input).

P1 is deliberately the PCA recipe (P3/P4) minus the rotation/truncation step, fit from the same `x0` starting point -- so `P1 - P0` isolates centering's contribution and `P3 - P1` (or `P4 - P1`) isolates truncation's, for the decomposition below. All statistics (mean, std, PCA components) are fit on TRAIN rows only and applied unchanged to val -- val is never refit.

## P0 sanity gate

| representation | v1 F1(>=20) | v2 P0 F1(>=20) | abs diff |
|---|---:|---:|---:|
| eva02_pooled | 0.0563 | 0.0563 | 0.0000 |
| eva02_meanpool | 0.7588 | 0.7588 | 0.0000 |
| siglip2_pooled | 0.7937 | 0.7937 | 0.0000 |
| siglip2_meanpool | 0.7533 | 0.7533 | 0.0000 |

**Gate PASSED** -- all four P0 cells reproduce v1 within float/GPU-nondeterminism noise (largest diff 0.0000), so the pipeline is trusted for everything downstream.

## 4x5 grid: macro F1(>=20 val instances) at best weight decay

| representation | P0 | P1 | P2 | P3 | P4 |
|---|---:|---:|---:|---:|---:|
| eva02_pooled | 0.0563 | 0.7514 | 0.7543 | n/a (already 1024d) | 0.7669 |
| eva02_meanpool | 0.7588 | 0.7643 | 0.7646 | n/a (already 1024d) | 0.7700 |
| siglip2_pooled | 0.7937 | 0.8082 | 0.8107 | 0.8038 | 0.8036 |
| siglip2_meanpool | 0.7533 | 0.7961 | 0.7969 | 0.8094 | 0.8076 |

(P3 only ran for SigLIP -- EVA is already 1024-d, so a PCA-to-1024 step would be a near-no-op rotation of a 1024-d space; the matched-rank P4 column is the fair cross-backbone comparison instead.)

## Required decomposition

**(a) Does centering alone (P1) recover most of SigLIP's PCA gain, or does truncation carry it?**

- `siglip2_meanpool`: P0=0.7533, P1=0.7961, P3=0.8094. Total P0->P3 gain = +0.0561; centering alone (P0->P1) = +0.0429 (76.4% of the total gain); truncation's marginal contribution (P1->P3) = +0.0132 (23.6%). **Centering does most of the work.**
- `siglip2_pooled`: P0=0.7937, P1=0.8082, P3=0.8038. Total P0->P3 gain = +0.0101; centering alone (P0->P1) = +0.0145 (143.4% of the total gain). Centering alone (P1) actually **exceeds** the full PCA-to-1024 result (P3) here (0.8082 > 0.8038) -- truncating to 1024 cost back a small amount (-0.0044) relative to just centering at full 1152d. **Centering is the entire operative ingredient for pooled; truncation is net negative, not additive.**

**(b) Does `eva02_meanpool` under P1 close the gap to `siglip2_meanpool_pca1024` (v2: `siglip2_meanpool__P3`)?**

- `eva02_meanpool__P1` = 0.7643 (CI [0.7456, 0.7797]) vs `siglip2_meanpool__P3` = 0.8094 (CI [0.7903, 0.8254]). Gap = 0.0450. **No, the gap is not closed** -- centering does not rescue EVA-meanpool to SigLIP-meanpool's level, and the 95% bootstrap CIs (resampled by source image) **do not overlap** (False). This is resolved: SigLIP genuinely outperforms EVA-meanpool under matched preprocessing.

**(c) Is `eva02_pooled` rescued by P2, and to what level?**

- `eva02_pooled`: P0=0.0563 (the v1 collapse), P1=0.7514, P2=0.7543, P4=0.7669. **Yes -- P2 fully rescues it**, from 0.056 to 0.7543, landing in the same normal range as `eva02_meanpool` under equivalent treatment (P2=0.7646, P1=0.7643). Every non-P0 treatment rescues it (P1=0.7514, P4=0.7669 are also far above P0), not only P2. **The 0.056 figure in `docs/probe-results.md` was a preprocessing artifact of L2-normalizing a representation with a dominant outlier channel, not a backbone characteristic** -- once that interaction is removed, `eva02_pooled` performs comparably to `eva02_meanpool` (both ~0.75-0.77 across P1/P2/P4), just consistently a few points below it.

**(d) Under matched-rank P4 (896d for all four), which backbone leads, and is it resolved?**

- P4: `eva02_pooled`=0.7669, `eva02_meanpool`=0.7700, `siglip2_pooled`=0.8036, `siglip2_meanpool`=0.8076. **SigLIP leads for both pooling strategies** (gap to best-EVA-P4 is +0.0336 for pooled, +0.0376 for meanpool). Bootstrap CIs (source-image-resampled) for best-EVA-P4 (`eva02_meanpool__P4`, CI [0.7509, 0.7850]) vs worst-SigLIP-P4 (`siglip2_pooled__P4`, CI [0.7868, 0.8184]) **do not overlap** (False); vs best-SigLIP-P4 (`siglip2_meanpool__P4`, CI [0.7887, 0.8231]) they also **do not overlap** (False). **This is resolved: SigLIP leads EVA under the fairest single comparison in the whole study**, even though the SigLIP-internal question of *which* SigLIP config is best remains unresolved (see top-5 CIs below).

## Top-5 configs (by F1(>=20) at best wd) -- full metrics + bootstrap CI

| config | best wd | F1(35) | F1(34 real) | F1(>=20) | top-1 acc | macro top3(34-real, all real) | macro top3(34-real, >=20) | 95% bootstrap CI on F1(>=20) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| siglip2_pooled__P2 | 1e-05 | 0.8109 | 0.8083 | 0.8107 | 0.8346 | 0.9288 | 0.9345 | [0.7931, 0.8249] |
| siglip2_meanpool__P3 | 1e-05 | 0.8103 | 0.8077 | 0.8094 | 0.8368 | 0.9146 | 0.9190 | [0.7903, 0.8254] |
| siglip2_pooled__P1 | 0.01 | 0.8094 | 0.8068 | 0.8082 | 0.8337 | 0.9293 | 0.9351 | [0.7914, 0.8218] |
| siglip2_meanpool__P4 | 1e-05 | 0.8086 | 0.8061 | 0.8076 | 0.8354 | 0.9160 | 0.9205 | [0.7887, 0.8231] |
| siglip2_pooled__P3 | 1e-05 | 0.8070 | 0.8047 | 0.8038 | 0.8287 | 0.9168 | 0.9214 | [0.7869, 0.8185] |

**Top two configs by point estimate (siglip2_pooled__P2 vs siglip2_meanpool__P3) have overlapping 95% bootstrap CIs -- too close to call.** As in v1, the measurement does not resolve a single winner between the top SigLIP variants at this val-set size; see the convergence check below for how this shifts at a longer training budget.

## Full weight-decay sweeps (all 18 configs, all evaluated wd including edge extensions)

Note: per-epoch loss deltas were not retained in the reconstructed log for this stage (a JSON-serialization bug caused the main sweep script to crash after training completed but before writing metadata; metrics and best-wd selections were recovered from the saved val logits and the run log, and cross-checked to match the logged values within 1e-3 -- see script `scripts/train_linear_probes_v2.py` and the recovery script's cross-check assertion). Convergence (loss still decreasing at the final epoch) was separately and directly re-verified for the three configs that matter most, in the 200-epoch convergence check below.

### eva02_pooled__P0
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.0563 | 2.4006 |
| 1e-08 | 0.0563 | 2.4006 |
| 1e-07 | 0.0563 | 2.4006 |
| 1e-06 | 0.0563 | 2.4006 |
| 1e-05 **<- best** | 0.0563 | 2.4006 |
| 0.0001 | 0.0563 | 2.4007 |
| 0.001 | 0.0563 | 2.4012 |
| 0.01 | 0.0547 | 2.4070 |
| 0.1 | 0.0440 | 2.4605 |

### eva02_pooled__P1
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.7514 | 0.5927 |
| 1e-08 | 0.7514 | 0.5927 |
| 1e-07 | 0.7514 | 0.5927 |
| 1e-06 | 0.7514 | 0.5927 |
| 1e-05 **<- best** | 0.7514 | 0.5927 |
| 0.0001 | 0.7514 | 0.5928 |
| 0.001 | 0.7514 | 0.5930 |
| 0.01 | 0.7503 | 0.5951 |
| 0.1 | 0.7485 | 0.6170 |

### eva02_pooled__P2
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.7543 | 0.5852 |
| 1e-08 | 0.7543 | 0.5852 |
| 1e-07 | 0.7543 | 0.5852 |
| 1e-06 | 0.7543 | 0.5852 |
| 1e-05 **<- best** | 0.7543 | 0.5852 |
| 0.0001 | 0.7543 | 0.5852 |
| 0.001 | 0.7542 | 0.5854 |
| 0.01 | 0.7539 | 0.5875 |
| 0.1 | 0.7523 | 0.6089 |

### eva02_pooled__P4
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.7668 | 0.6708 |
| 0.0001 | 0.7668 | 0.6709 |
| 0.001 | 0.7668 | 0.6715 |
| 0.01 **<- best** | 0.7669 | 0.6773 |
| 0.1 | 0.7661 | 0.7389 |

### eva02_meanpool__P0
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.7579 | 0.5625 |
| 0.0001 | 0.7579 | 0.5625 |
| 0.001 | 0.7579 | 0.5627 |
| 0.01 **<- best** | 0.7588 | 0.5649 |
| 0.1 | 0.7549 | 0.5876 |

### eva02_meanpool__P1
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.7643 | 0.5378 |
| 1e-08 | 0.7643 | 0.5378 |
| 1e-07 | 0.7643 | 0.5378 |
| 1e-06 | 0.7643 | 0.5378 |
| 1e-05 **<- best** | 0.7643 | 0.5378 |
| 0.0001 | 0.7643 | 0.5378 |
| 0.001 | 0.7643 | 0.5380 |
| 0.01 | 0.7641 | 0.5402 |
| 0.1 | 0.7636 | 0.5627 |

### eva02_meanpool__P2
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.7646 | 0.5322 |
| 0.0001 | 0.7645 | 0.5323 |
| 0.001 | 0.7644 | 0.5325 |
| 0.01 **<- best** | 0.7646 | 0.5346 |
| 0.1 | 0.7635 | 0.5567 |

### eva02_meanpool__P4
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.7693 | 0.6440 |
| 0.0001 | 0.7693 | 0.6441 |
| 0.001 | 0.7691 | 0.6447 |
| 0.01 **<- best** | 0.7700 | 0.6508 |
| 0.1 | 0.7696 | 0.7146 |

### siglip2_pooled__P0
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.7937 | 0.5411 |
| 1e-08 | 0.7937 | 0.5411 |
| 1e-07 | 0.7937 | 0.5411 |
| 1e-06 | 0.7937 | 0.5411 |
| 1e-05 **<- best** | 0.7937 | 0.5411 |
| 0.0001 | 0.7937 | 0.5411 |
| 0.001 | 0.7937 | 0.5414 |
| 0.01 | 0.7931 | 0.5434 |
| 0.1 | 0.7898 | 0.5654 |

### siglip2_pooled__P1
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.8082 | 0.4754 |
| 0.0001 | 0.8082 | 0.4754 |
| 0.001 | 0.8082 | 0.4755 |
| 0.01 **<- best** | 0.8082 | 0.4770 |
| 0.1 | 0.8059 | 0.4922 |

### siglip2_pooled__P2
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.8107 | 0.4671 |
| 1e-08 | 0.8107 | 0.4671 |
| 1e-07 | 0.8107 | 0.4671 |
| 1e-06 | 0.8107 | 0.4671 |
| 1e-05 **<- best** | 0.8107 | 0.4671 |
| 0.0001 | 0.8107 | 0.4672 |
| 0.001 | 0.8107 | 0.4673 |
| 0.01 | 0.8102 | 0.4687 |
| 0.1 | 0.8062 | 0.4837 |

### siglip2_pooled__P4
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.8036 | 0.5853 |
| 1e-08 | 0.8036 | 0.5853 |
| 1e-07 | 0.8036 | 0.5853 |
| 1e-06 | 0.8036 | 0.5853 |
| 1e-05 **<- best** | 0.8036 | 0.5853 |
| 0.0001 | 0.8036 | 0.5853 |
| 0.001 | 0.8036 | 0.5858 |
| 0.01 | 0.8035 | 0.5909 |
| 0.1 | 0.8033 | 0.6455 |

### siglip2_meanpool__P0
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.7533 | 0.7036 |
| 1e-08 | 0.7533 | 0.7036 |
| 1e-07 | 0.7533 | 0.7036 |
| 1e-06 | 0.7533 | 0.7036 |
| 1e-05 **<- best** | 0.7533 | 0.7036 |
| 0.0001 | 0.7533 | 0.7037 |
| 0.001 | 0.7533 | 0.7040 |
| 0.01 | 0.7519 | 0.7077 |
| 0.1 | 0.7443 | 0.7456 |

### siglip2_meanpool__P1
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.7959 | 0.5050 |
| 0.0001 | 0.7959 | 0.5051 |
| 0.001 | 0.7957 | 0.5052 |
| 0.01 **<- best** | 0.7961 | 0.5072 |
| 0.1 | 0.7939 | 0.5271 |

### siglip2_meanpool__P2
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-05 | 0.7961 | 0.4957 |
| 0.0001 | 0.7961 | 0.4957 |
| 0.001 | 0.7961 | 0.4959 |
| 0.01 **<- best** | 0.7969 | 0.4978 |
| 0.1 | 0.7946 | 0.5171 |

### siglip2_meanpool__P4
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.8076 | 0.5921 |
| 1e-08 | 0.8076 | 0.5921 |
| 1e-07 | 0.8076 | 0.5921 |
| 1e-06 | 0.8076 | 0.5921 |
| 1e-05 **<- best** | 0.8076 | 0.5921 |
| 0.0001 | 0.8076 | 0.5922 |
| 0.001 | 0.8076 | 0.5928 |
| 0.01 | 0.8075 | 0.5984 |
| 0.1 | 0.8051 | 0.6585 |

### siglip2_pooled__P3
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.8038 | 0.5840 |
| 1e-08 | 0.8038 | 0.5840 |
| 1e-07 | 0.8038 | 0.5840 |
| 1e-06 | 0.8038 | 0.5840 |
| 1e-05 **<- best** | 0.8038 | 0.5840 |
| 0.0001 | 0.8038 | 0.5841 |
| 0.001 | 0.8038 | 0.5846 |
| 0.01 | 0.8037 | 0.5897 |
| 0.1 | 0.8032 | 0.6443 |

### siglip2_meanpool__P3
| wd | macro F1 (>=20) | final train loss |
|---:|---:|---:|
| 1e-09 | 0.8094 | 0.5849 |
| 1e-08 | 0.8094 | 0.5849 |
| 1e-07 | 0.8094 | 0.5849 |
| 1e-06 | 0.8094 | 0.5849 |
| 1e-05 **<- best** | 0.8094 | 0.5849 |
| 0.0001 | 0.8094 | 0.5850 |
| 0.001 | 0.8094 | 0.5855 |
| 0.01 | 0.8093 | 0.5912 |
| 0.1 | 0.8064 | 0.6515 |

## Convergence check: top-3 configs at 200 epochs x lr in {3e-4, 1e-3, 3e-3}

40-epoch/lr=1e-3 baseline ranking (top 3 of the 18-config grid): `siglip2_pooled__P2` (0.8107) > `siglip2_meanpool__P3` (0.8094) > `siglip2_pooled__P1` (0.8082).

| config | lr | wd (fixed at 40-epoch best) | F1(>=20) @ 200ep | final train loss | still decreasing at epoch 200 |
|---|---:|---:|---:|---:|:---:|
| siglip2_pooled__P2 | 0.0003 | 1e-05 | 0.8163 | 0.3920 | False |
| siglip2_pooled__P2 | 0.001 | 1e-05 | 0.8134 | 0.3133 | True |
| siglip2_pooled__P2 | 0.003 | 1e-05 | 0.8072 | 0.2662 | True |
| siglip2_meanpool__P3 | 0.0003 | 1e-05 | 0.8212 | 0.4002 | True |
| siglip2_meanpool__P3 | 0.001 | 1e-05 | 0.8242 | 0.2467 | True |
| siglip2_meanpool__P3 | 0.003 | 1e-05 | 0.8101 | 0.1788 | True |
| siglip2_pooled__P1 | 0.0003 | 0.01 | 0.8159 | 0.4013 | False |
| siglip2_pooled__P1 | 0.001 | 0.01 | 0.8120 | 0.3242 | True |
| siglip2_pooled__P1 | 0.003 | 0.01 | 0.8086 | 0.2807 | True |

**Ranking stability: NOT STABLE -- changed from the 40-epoch baseline.**

At all three tested learning rates and 200 epochs, `siglip2_meanpool__P3` overtakes `siglip2_pooled__P2` and becomes the top config, and does so by a wider margin than the 40-epoch gap between the original top two (0.0013). Best single result across the whole convergence check: `siglip2_meanpool__P3` at lr=0.001, 200 epochs, F1(>=20)=0.8242, still decreasing at the final epoch (so even this may be a floor, not a ceiling). **This 200-epoch result supersedes the 40-epoch ranking**: the original top-2 ordering (`siglip2_pooled__P2` > `siglip2_meanpool__P3`) reflected training speed at a fixed 40-epoch budget, not a stable feature-quality difference.

### Bootstrap CI at each config's own best-200-epoch lr

| config | best lr (200ep) | F1(>=20) | 95% bootstrap CI |
|---|---:|---:|---|
| siglip2_meanpool__P3 | 0.001 | 0.8242 | [0.8066, 0.8383] |
| siglip2_pooled__P2 | 0.0003 | 0.8163 | [0.7990, 0.8304] |
| siglip2_pooled__P1 | 0.0003 | 0.8159 | [0.8003, 0.8299] |

**Even at 200 epochs, the new top two (siglip2_meanpool__P3 vs siglip2_pooled__P2) have overlapping bootstrap CIs -- too close to call.** The point-estimate gap widened from 0.0013 (40 epochs) to 0.0079 (200 epochs), consistent with `siglip2_meanpool__P3` being the better representation once both configs are trained to convergence, but val-set size (5,845 rows) still isn't enough to make this statistically decisive.

## Bottom line

- The v1 backbone conclusion is **superseded**: SigLIP's advantage over EVA is real and survives matched preprocessing (P4, matched-rank, resolved by non-overlapping CIs in both pooled and meanpool pairings) -- it was not an artifact of PCA being applied unevenly.
- `eva02_pooled`'s v1 collapse (0.056) **was** a preprocessing artifact (L2-norm-only interacting with a high-norm outlier channel), not a backbone characteristic -- any of P1/P2/P4 rescues it to the normal range (~0.75-0.77).
- PCA's benefit for SigLIP was mostly centering, not truncation -- for `siglip2_pooled`, truncation to 1024d was net negative relative to centering alone at full dimensionality.
- The single best point estimate in this study is `siglip2_meanpool__P3` (mean-pooled SigLIP2 features, PCA-to-1024d, L2-renormalized) at 200 epochs, lr=1e-3, wd=1e-5: F1(>=20)=0.8242 (bootstrap CI [0.8066, 0.8383]) -- but this is a nominal pick, not a resolved one: its CI still overlaps the next-best SigLIP configuration, and its 200-epoch loss curve is still decreasing, so even more training budget could move this further. Treat 'SigLIP2 beats EVA-02 under matched preprocessing' as resolved, and 'which exact SigLIP2 config/preprocessing/epoch-budget is optimal' as still open.

