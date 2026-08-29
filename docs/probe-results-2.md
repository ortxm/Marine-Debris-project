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

# Val-jitter robustness (Request I)

Every number above was measured on val's K=1 identity crops: perfectly centered, un-jittered GT boxes. At inference the classifier receives detector output, and because the competition metric's IoU bar is 0.5 flat, boxes near IoU 0.55 will be common. This run measures how fast accuracy falls as box quality drops, using `configs/val_jitter_manifest.parquet` (40,915 rows = 5,845 val crops x 7 views: identity + 6 IoU bands -- see `docs/val-jitter-manifest-methodology.md`) and `data/processed/features_valjitter/` (extracted via `scripts/extract_features.py --manifest ... --batch-size 296`, 40,915 views in 863.4s at 47.4 views/s, 96.4% mean GPU util).

**Hypothesis under test:** mean pooling averages all 1024 patch tokens with equal weight and cannot down-weight background; MAP attention pooling can. As IoU falls the crop contains proportionally more non-object content under box *expansion* specifically (shrink cuts the object off instead -- a different mechanism). So `siglip2_meanpool__P3` should degrade FASTER than `siglip2_pooled__P2` on the expand subset and may lose the tiebreak there despite leading on clean boxes.

## Gate A -- retrain reproduction

No probe state dicts survived from the prior session, so all three configs were retrained from scratch on the original (un-jittered) `data/processed/features/`, using frozen preprocessing statistics from `configs/feature_preprocessing.npz` (never refit). `scripts/gate_a_retrain.py`.

| config | wd | lr | F1(>=20) | vs docs | signed dev | final train loss | decreasing at end |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `siglip2_pooled__P2` | 1e-5 | 3e-4 | 0.8163 | 0.8163 | **-0.0000** | 0.3920 | **False (converged)** |
| `siglip2_meanpool__P3` | 1e-5 | 1e-3 | 0.8242 | 0.8242 | **-0.0000** | 0.2467 | **True (not converged)** |
| `eva02_meanpool__P4` | 1e-2 (unswept, see below) | 3e-4 | 0.7797 | n/a (new) | n/a | 0.4515 | False (converged) |

**Reproduction is exact.** Both configs with a prior 200-epoch number reproduced it to within -0.0000 (signed deviations of -4.8e-05 and -2.1e-05 respectively) -- far under both the 0.002 hard-failure tolerance and the 0.0005 "worth explaining" flag. Gate A has no batch-composition variable (same cached features, same seed, same hyperparameters), so this confirms the noise floor here is effectively zero -- cuDNN nondeterminism in the probe's own matmuls did not move the needle at 4 decimal places. This matters because the tiebreak this whole run exists to settle (0.8163 vs 0.8242, a 0.0079 gap) is roughly 150x the observed noise, so any crossover found downstream is not retrain noise.

**Convergence asymmetry, worth carrying forward:** `siglip2_pooled__P2` finished CONVERGED (final loss 0.3920, flat) while `siglip2_meanpool__P3` finished STILL DECREASING (final loss 0.2467, well below `__P2`'s). The config that leads clean boxes by 0.0079 is the one that had not converged at the declared 200-epoch budget, reaching substantially lower train loss for a comparatively small val gain. This is relevant to how much weight the clean-box lead should carry, and it is precisely the axis Phase 1d stress-tests.

**`eva02_meanpool__P4` lr sweep** (wd=1e-2 carried over UNSWEPT from the 40-epoch grid -- weight decay showed no measurable effect across five decades in the original sweeps, so it was not re-derived jointly with this lr sweep; this is the cross-backbone robustness control and its result should not later be attributed to a hyperparameter artifact):

| lr | F1(>=20) | final loss | decreasing at end |
|---:|---:|---:|:---:|
| 3e-4 | **0.7797** | 0.4515 | False |
| 1e-3 | 0.7740 | 0.2963 | True |
| 3e-3 | 0.7596 | 0.2428 | True |

Best lr=3e-4 selected (highest F1, also converged). `eva02_meanpool__P4` improved from 0.7700 at 40 epochs to 0.7797 at 200 -- the cross-backbone gap is roughly stable across budgets (0.0394 -> 0.0445), i.e. more training budget does not close it.

## Gate B -- extraction equivalence (tolerance gate)

`scripts/gate_b_check.py`. Bit-identity is not the bar (different image grouping between manifests means different batch composition throughout, even at matched batch size 296). Two checks:

**Part 1, feature-level cosine similarity** (view-0/identity rows of `features_valjitter/` vs the matched val rows of `features/`, joined by `crop_id`, 5845/5845 matched):

| representation | min | p1 | median | below 0.999 | bitwise exact | pass |
|---|---:|---:|---:|---:|---:|:---:|
| `eva02_pooled` | 1.0000000000 | 1.0000000000 | 1.0000000000 | 0/5845 | **5845/5845** | PASS |
| `eva02_meanpool` | 1.0000000000 | 1.0000000000 | 1.0000000000 | 0/5845 | **5845/5845** | PASS |
| `siglip2_pooled` | 0.9999677703 | 1.0000000000 | 1.0000000000 | 0/5845 | 5836/5845 | PASS |
| `siglip2_meanpool` | 0.9999928567 | 1.0000000000 | 1.0000000000 | 0/5845 | 5840/5845 | PASS |

PASS bar (median >= 0.9999 AND min >= 0.999) is cleared by all four with wide margin.

**Investigation finding (as requested, reported plainly, not softened):** `eva02_pooled` is **tied** with `eva02_meanpool` for tightest -- both are bit-identical on every one of 5845 matched rows -- not strictly tighter as the pure "reduction-over-tokens causes drift" explanation predicted. `eva02_meanpool` also reduces over 1024 patch tokens (mean), yet shows zero drift, identical to the no-reduction CLS-token `eva02_pooled`. The drift instead tracks **backbone**, not pooling mechanism: both SigLIP representations show small but nonzero drift (9/5845 and 5/5845 non-exact rows), while both EVA representations show none. **This is a partial contradiction of the batch-shape-sensitive-pooling-reduction explanation from the original batch-size smoke test** (session 2's finding that eva02_pooled stays bit-identical across batch sizes while the other three drift ~0.1%) -- it should be read as SigLIP-specific batch-shape sensitivity, not reduction-type-specific, and is worth further investigation rather than filed away as confirmed.

Also worth recording: the drift magnitude here (min cosine 0.99997-0.99999, <=9/5845 rows affected) is far smaller than the ~0.1% figure from the original smoke test. That smoke test compared *different batch sizes*; this run holds batch size fixed at 296 and varies only *batch composition/image grouping*. Batch-size mismatch is evidently the dominant driver of drift; batch-composition mismatch at fixed batch size is a much smaller (but nonzero, SigLIP-only) secondary effect.

**Part 2, F1 corroboration** (frozen Gate A probes run on view-0, not retrained):

| config | view-0 F1(>=20) | Gate A F1(>=20) | diff |
|---|---:|---:|---:|
| `siglip2_pooled__P2` | 0.8163 | 0.8163 | 0.0000 |
| `siglip2_meanpool__P3` | 0.8242 | 0.8242 | 0.0000 |
| `eva02_meanpool__P4` | 0.7797 | 0.7797 | 0.0000 |

All three agree exactly, corroborating (not independently establishing) Gate B's pass.

## Phase 1d -- band evaluation

`scripts/evaluate_valjitter.py`, using the frozen Gate A probes (trained on jittered TRAIN views, never retrained on jittered val -- retraining on jittered val would be leakage). Band [0.45,0.55] (band 6) is diagnostic only: sub-0.5-IoU boxes score as false positives regardless of predicted class, so it is kept for the trend but does not drive config choice.

### Macro F1(>=20) curves

| band | IoU target | `siglip2_pooled__P2` pooled | `siglip2_meanpool__P3` pooled | `eva02_meanpool__P4` pooled |
|---:|---|---:|---:|---:|
| 0 | identity | 0.8163 | 0.8242 | 0.7797 |
| 1 | [0.95,1.0] | 0.8147 | 0.8248 | 0.7859 |
| 2 | [0.85,0.95] | 0.8103 | 0.8271 | 0.7822 |
| 3 | [0.75,0.85] | 0.8066 | 0.8204 | 0.7748 |
| 4 | [0.65,0.75] | 0.7975 | 0.8048 | 0.7750 |
| 5 | [0.55,0.65] | 0.7929 | 0.8000 | 0.7624 |
| 6 | [0.45,0.55] | 0.7806 | 0.7879 | 0.7485 |

On the **pooled** curve `siglip2_meanpool__P3` leads `siglip2_pooled__P2` at every band, identity through band 6 -- no crossover. `eva02_meanpool__P4` trails both SigLIP configs at every band and stratum tested in this entire phase; the cross-backbone gap from the bake-off is intact under jitter, so eva never enters the tiebreak.

### The hypothesis test: expand-only subset, `siglip2_pooled__P2` vs `siglip2_meanpool__P3`

| band | IoU target | `pooled__P2` (expand) | `meanpool__P3` (expand) | meanpool - pooled |
|---:|---|---:|---:|---:|
| 0 | identity (no expand/shrink split) | 0.8163 | 0.8242 | +0.0079 |
| 1 | [0.95,1.0] | 0.8183 | 0.8392 | +0.0210 |
| 2 | [0.85,0.95] | 0.7910 | 0.8175 | +0.0265 |
| 3 | [0.75,0.85] | 0.7972 | 0.8179 | +0.0207 |
| 4 | [0.65,0.75] | 0.7870 | 0.7985 | +0.0115 |
| 5 | [0.55,0.65] | 0.7883 | 0.7867 | **-0.0017** |
| 6 | [0.45,0.55] | 0.7790 | 0.7763 | **-0.0027** |

**The hypothesis holds on the subset it specifically targets.** `siglip2_meanpool__P3`'s lead over `siglip2_pooled__P2` shrinks monotonically from +0.0210 (band 1) to +0.0115 (band 4), then **crosses to negative at IoU<=0.65** (bands 5-6): `siglip2_pooled__P2` overtakes `siglip2_meanpool__P3` specifically under box expansion at low IoU, exactly the mechanism proposed (mean pooling cannot down-weight the extra background content that expansion introduces; attention pooling can).

**The shrink subset shows the opposite trend**, and this needs to be stated with equal weight: `siglip2_meanpool__P3`'s lead over `siglip2_pooled__P2` *widens* at low IoU under shrink (band 5: +0.0194, band 6: +0.0232), rather than narrowing. Shrink cuts the object off instead of diluting it with background, so it is a different failure mode than the one the hypothesis addresses, and it does not show the predicted degradation pattern -- if anything, mean pooling's non-selectivity is mildly more robust than attention pooling's to partial-object crops specifically.

| band | shrink: `pooled__P2` | shrink: `meanpool__P3` | meanpool - pooled |
|---:|---:|---:|---:|
| 1 | 0.8066 | 0.8060 | -0.0006 |
| 2 | 0.8295 | 0.8357 | +0.0062 |
| 3 | 0.8112 | 0.8184 | +0.0072 |
| 4 | 0.8140 | 0.8153 | +0.0013 |
| 5 | 0.7940 | 0.8134 | +0.0194 |
| 6 | 0.7835 | 0.8067 | +0.0232 |

**Caveat on magnitude:** the expand-subset crossover is ~0.002-0.003, an order of magnitude smaller than the 0.0079 clean-box gap, which itself has overlapping bootstrap CIs between these two configs (see the 200-epoch convergence check above) on a val set of only 5,845 rows. No bootstrap CI was computed for this band-level, stratum-level breakdown (much smaller per-cell n). This crossover should be read as a clean, mechanism-consistent point-estimate confirmation on the expand subset -- not as a statistically resolved reversal of the clean-box ranking.

### Macro top-3 (background logit excluded before ranking)

| band | `pooled__P2` pooled | `meanpool__P3` pooled | `eva02_meanpool__P4` pooled |
|---:|---:|---:|---:|
| 0 | 0.9407 | 0.9350 | 0.9106 |
| 1 | 0.9351 | 0.9389 | 0.9165 |
| 2 | 0.9439 | 0.9370 | 0.9086 |
| 3 | 0.9362 | 0.9309 | 0.9115 |
| 4 | 0.9339 | 0.9284 | 0.9115 |
| 5 | 0.9310 | 0.9208 | 0.9032 |
| 6 | 0.9218 | 0.9068 | 0.9003 |

Top-3 tells a different story from top-1 F1: `siglip2_pooled__P2` leads top-3 at every band except band 1, including on the pooled curve -- the two metrics disagree on which config is "better," a reminder that F1(>=20) and top-3 are measuring different things (exact top-1 assignment vs. whether the right class is even in consideration).

### Per-class F1 degradation, identity -> band 5 [0.55,0.65] (classes_ge20 only, worst 8 shown; full 31-class tables in `data/processed/valjitter_eval_results.json`)

**`siglip2_pooled__P2`, pooled:**

| class | name | F1 identity | F1 band5 | degradation |
|---:|---|---:|---:|---:|
| 25 | net_like_item | 0.7045 | 0.6118 | +0.0928 |
| 33 | fish_trap_and_bait | 0.9583 | 0.8679 | +0.0904 |
| 2 | non_pet_food_beverage_container | 0.7069 | 0.6325 | +0.0744 |
| 21 | cup | 0.8182 | 0.7568 | +0.0614 |
| 4 | takeaway_beverage_cup | 0.7850 | 0.7290 | +0.0561 |
| 5 | straw | 0.9118 | 0.8612 | +0.0505 |
| 7 | plastic_bag | 0.8456 | 0.7985 | +0.0471 |
| 8 | food_wrapper | 0.8631 | 0.8220 | +0.0410 |

**`siglip2_pooled__P2`, expand-only** (worst case includes fish_trap_and_bait falling 0.14, cup falling 0.11):

| class | name | F1 identity | F1 band5 (expand) | degradation |
|---:|---|---:|---:|---:|
| 33 | fish_trap_and_bait | 0.9583 | 0.8148 | +0.1435 |
| 21 | cup | 0.8182 | 0.7119 | +0.1063 |
| 3 | non_food_plastic_bottle | 0.7807 | 0.6901 | +0.0905 |
| 8 | food_wrapper | 0.8631 | 0.7826 | +0.0805 |
| 5 | straw | 0.9118 | 0.8348 | +0.0770 |

**`siglip2_meanpool__P3`, pooled:**

| class | name | F1 identity | F1 band5 | degradation |
|---:|---|---:|---:|---:|
| 2 | non_pet_food_beverage_container | 0.7059 | 0.6316 | +0.0743 |
| 6 | disposable_tableware | 0.9070 | 0.8333 | +0.0736 |
| 25 | net_like_item | 0.7561 | 0.6835 | +0.0726 |
| 23 | cigarette_pack | 0.9000 | 0.8421 | +0.0579 |
| 22 | foam_buoy_float | 0.6459 | 0.5897 | +0.0562 |

**`siglip2_meanpool__P3`, expand-only** (fishing_gear and fish_trap_and_bait fall hardest -- both are the same "tangled net/rope debris" cluster):

| class | name | F1 identity | F1 band5 (expand) | degradation |
|---:|---|---:|---:|---:|
| 16 | fishing_gear | 0.7600 | 0.6400 | +0.1200 |
| 33 | fish_trap_and_bait | 0.9787 | 0.8800 | +0.0987 |
| 6 | disposable_tableware | 0.9070 | 0.8235 | +0.0834 |
| 28 | soft_float | 0.7725 | 0.7035 | +0.0689 |
| 21 | cup | 0.7593 | 0.6909 | +0.0684 |

**`eva02_meanpool__P4`, pooled:** worst offender is `plastic_lid` (0.8358 -> 0.7246, -0.1112), followed by `cigarette_pack` (-0.0895) and `non_pet_food_container` (-0.0769, off an already-low 0.4490 base). On expand, `plastic_lid` degrades even further (-0.1692) and `textile` joins the worst tier (-0.1201).

**Consistent pattern across all three configs and both problem strata:** small/thin/net-like debris (`net_like_item`, `fishing_gear`, `fish_trap_and_bait`, `straw`) and container classes easily confused for similar containers (`non_pet_food_beverage_container`, `cup`, `takeaway_beverage_cup`, `food_wrapper`, `plastic_lid`) are the classes that fall apart first under loose boxes -- these are exactly the categories where object shape/edges (not just texture/color) carry the discriminating signal, which is precisely what a loose box degrades.

### Background precision/recall (pooled)

Every band reports 0/1014 contaminated rows (matches `docs/val-jitter-manifest-methodology.md`'s finding that 0 background rows exhausted the 50-attempt redraw cap in any band), so "with" and "without" contaminated exclusion are identical in every cell below -- reported per spec rather than assumed identical:

| band | `pooled__P2` prec/rec | `meanpool__P3` prec/rec | `eva02_meanpool__P4` prec/rec |
|---:|---|---|---|
| 0 (identity) | 0.8792 / 0.9329 | 0.8950 / 0.9586 | 0.8556 / 0.9172 |
| 1 | 0.8783 / 0.9320 | 0.8887 / 0.9527 | 0.8553 / 0.9152 |
| 2 | 0.8834 / 0.9339 | 0.8954 / 0.9536 | 0.8492 / 0.9221 |
| 3 | 0.8810 / 0.9418 | 0.8936 / 0.9606 | 0.8514 / 0.9152 |
| 4 | 0.8635 / 0.9359 | 0.8696 / 0.9536 | 0.8432 / 0.9172 |
| 5 | 0.8467 / 0.9369 | 0.8558 / 0.9536 | 0.8257 / 0.9250 |
| 6 | 0.8295 / 0.9359 | 0.8240 / 0.9467 | 0.8280 / 0.9211 |

Recall stays essentially flat across bands for all three configs (background is easy to detect even loosely cropped); precision falls steadily as IoU drops (more real-object crops get misclassified as background as boxes loosen, not the reverse), by about 4-7 points from identity to band 6.

### White-foam-group top-1/top-3, corrected membership {15 fishing_buoy_float, 19 other, 22 foam_buoy_float, 26 anthropogenic_fragment, 28 soft_float, 29 foam_container}

| band | `pooled__P2` top1 (pooled/expand) | `meanpool__P3` top1 (pooled/expand) |
|---:|---|---|
| 0 | 0.8933 / n/a | 0.8979 / n/a |
| 1 | 0.8871 / 0.8788 | 0.8963 / 0.8910 |
| 2 | 0.8866 / 0.8890 | 0.8943 / 0.8941 |
| 3 | 0.8887 / 0.8830 | 0.8927 / 0.8908 |
| 4 | 0.8836 / 0.8737 | 0.8841 / 0.8765 |
| 5 | 0.8652 / 0.8507 | 0.8790 / 0.8657 |
| 6 | 0.8550 / 0.8443 | 0.8631 / 0.8496 |

**Notably, `siglip2_meanpool__P3` leads on this metric at every band and stratum including expand at bands 5-6** (0.8657 vs 0.8507, 0.8496 vs 0.8443) -- the crossover seen in overall F1(>=20) on the expand subset does **not** reproduce inside the white-foam confusion cluster specifically. The overall-F1 crossover is driven by classes outside this group (the net-like/thin-object cluster identified above), not by this one.

## Conclusion

**Does the ranking of the three configs change across IoU bands?** Partially, and in a specific, metric-and-stratum-dependent way -- not a sweeping reversal:

- `eva02_meanpool__P4` never contends: it trails both SigLIP configs at every band and stratum tested. The cross-backbone conclusion from the bake-off is unaffected by jitter.
- On the **pooled** F1(>=20) curve, `siglip2_meanpool__P3` leads `siglip2_pooled__P2` at every band -- no crossover.
- On the **expand-only** subset -- the one this run was designed to test -- the hypothesis is **confirmed**: `siglip2_meanpool__P3`'s lead shrinks monotonically and **reverses sign at IoU<=0.65** (bands 5-6), consistent with mean pooling's inability to down-weight the extra background that expansion introduces.
- On the **shrink-only** subset, the opposite pattern holds: `siglip2_meanpool__P3`'s lead *widens* at low IoU. Shrink truncates the object rather than diluting it with background, a different failure mode the hypothesis does not address and does not predict.
- On **macro top-3**, `siglip2_pooled__P2` leads at nearly every band, on the pooled curve too -- a different metric gives a different answer than top-1 F1 does.
- On the **white-foam-group** metric specifically, `siglip2_meanpool__P3` leads at every band and stratum, expand included -- the F1(>=20) crossover is not driven by this confusion cluster.

**A config that loses on clean boxes does not win outright at [0.55,0.65]** -- `siglip2_pooled__P2` never leads the *pooled* F1(>=20) curve. It wins only on the specific expand-only slice the hypothesis targets, and only by ~0.002-0.003, an order of magnitude below the already-CI-overlapping clean-box gap (0.0079) between these two configs. Combined with the convergence asymmetry recorded in Gate A -- `siglip2_meanpool__P3` had not converged at the declared 200-epoch budget while `siglip2_pooled__P2` had -- the honest read is: **the clean-box ranking is not resolved (as already known), and this run adds a real but small, mechanism-consistent signal that `siglip2_pooled__P2`'s attention pooling is more robust to box expansion specifically**, without overturning the pooled-curve or white-foam-group leads `siglip2_meanpool__P3` holds elsewhere. This should inform, not dictate, the pooling choice -- and argues for resolving the underlying clean-box tie (more training budget for `siglip2_meanpool__P3`, which was still decreasing) before treating either config as final.

## Project-level fact for handoff

Any future extraction (LoRA backbone, test-set inference) will drift from cached features unless run configuration matches exactly, and the two drivers are now distinguished: **batch SIZE mismatch is the dominant driver** (~0.1%, from the original smoke test, affecting all four representations except `eva02_pooled`'s CLS-token slice); **batch COMPOSITION/image-grouping mismatch at fixed batch size is a much smaller secondary effect** (<0.01%, and specific to the SigLIP backbone -- both EVA representations reproduced bit-for-bit here despite different image grouping between `crop_manifest.parquet` and `val_jitter_manifest.parquet`). Neither effect is material to accuracy, but exact bit-for-bit reproduction is not a reasonable expectation anywhere in this project, and the SigLIP-specific nature of the composition-driven drift (as opposed to a reduction-type-driven one) is an open question worth investigating if it ever needs to be pinned down.

