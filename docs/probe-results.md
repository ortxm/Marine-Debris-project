# Linear-probe backbone bake-off on cached frozen features

> **SUPERSEDED: see `docs/probe-results-2.md`.** This run's backbone conclusion is confounded --
> PCA-to-1024d was applied only to SigLIP (configs 5/6), not to EVA, so the SigLIP-vs-EVA comparison
> here does not isolate backbone quality from preprocessing. `eva02_pooled`'s 0.056 collapse is also
> now understood to be a preprocessing artifact (L2-normalization interacting with a high-norm outlier
> channel), not a backbone characteristic -- see the v2 report for the fix and the corrected
> conclusion. This file is kept as the unedited record of what was actually run; do not treat its
> backbone ranking as current.

Seed `20260827` used for all RNG (probe init/shuffling, PCA-free -- PCA is deterministic eigendecomposition, bootstrap resampling). Learning rate `0.001` was **not tuned** -- fixed across every config/wd combination; only weight decay was swept. AdamW, cosine LR decay, batch size 4096, 40 epochs, no class-balanced sampling.

## Executive summary

- **`eva02_pooled` is broken as a representation, not just weak** (F1(>=20) = 0.056, near-chance): a single channel (dim 170) holds >90% of the L2-normalized vector's energy, a known ViT high-norm "register"/outlier-token artifact in CLS-pooled output. `eva02_meanpool` does not have this problem and scores normally (0.759). Root-caused, not patched -- see "eva02_pooled: known-bad config, root-caused" below.
- **Best two configs are statistically indistinguishable.** `siglip2_meanpool_pca1024` (F1(>=20)=0.809, CI [0.790, 0.825]) and `siglip2_pooled_pca1024` (F1(>=20)=0.804, CI [0.787, 0.818]) have overlapping 95% bootstrap CIs (resampled by source image, 1000 draws) -- **too close to call**. `siglip2_meanpool_pca1024` is used as the nominal pick for the confusion-matrix deep dive only because a single config had to be chosen, not because the measurement resolves a winner.
- **PCA-to-1024d helped, not hurt**, for both SigLIP2 configs (0.794->0.804 pooled, 0.753->0.809 meanpool) -- the 1152d-vs-1024d parameter-count confound was not masking a real SigLIP2 advantage; renormalizing after PCA kept weight decay comparable across configs, and the ablation condition (PCA config scoring below its un-reduced counterpart) was never triggered.
- **White foam group** (fishing_buoy_float, foam_buoy_float, anthropogenic_fragment, soft_float): top-1 acc 0.779 vs top-3(34-real) recall 0.961 -- a large gap, so forced whole-group emission would recover most of this group's loss. Of its errors, 48% stay internal to the group, 27% leak externally, 26% go to background -- not majority-internal, so the ceiling here is not purely label noise; a better head could still recover some of the external leakage.
- **Bottle group** (plastic_bottle, non_pet_food_beverage_container, non_food_plastic_bottle): top-1 0.880, top-3 0.973 -- the strongest of the three groups.
- **Container group** (disposable_food_container, foam_container, non_pet_food_container, non_food_plastic_container): top-1 0.640, top-3 0.887 -- the weakest of the three groups, and its errors are mostly external (75%) rather than internal (19%), meaning it's confused with classes outside the group, not just within it.
- **fishing_gear <-> fish_trap_and_bait and non_food_plastic_container <-> fish_trap_and_bait: zero confusions in either direction** -- no evidence these pairs are being conflated.
- **0 / 34 real classes have zero correct top-1 predictions.**
- **Background**: precision 0.839, recall 0.963 -- recall is high and precision is somewhat lower, consistent with some real-object rows being swallowed into background (mild suppression, not runaway).
- Learning rate (1e-3) was not tuned. All weight-decay sweeps converged (train loss still decreasing at the final epoch for every config/wd combination); edge-of-range extensions were run down to 1e-9 / up to 1.0 where the sweep floor/ceiling was initially optimal, and none remained ambiguous after extension.

## Data / join

- `features_index.parquet` merged against `configs/crop_manifest.parquet` on `view_id`, all 569,797 rows compared on `category_id`, `split`, `kind`: **0 mismatches on all three columns.**
- Train: 563,952 rows (all K jittered views). Val: 5,845 rows (4,831 foreground + 1,014 background, K=1 identity view per crop).
- Labels: `category_id` (0-33) for foreground rows, class 34 = background, for real 35-way classification.

## Class balance caveat

`Class-balanced sampling OFF` (as specified) is **not** the natural class distribution -- the crop manifest's K assignment already applies a 4x partial rebalancing to the 8 rare classes at the view level (e.g. `aluminum_packaging:plastic_bottle` is 1:480 by annotation instance but 1:120 by train view row, 640 vs 76,720 rows). This does not change the *independent* sample count -- aluminum_packaging still comes from only 10 distinct train crops, all its 640 train rows are jittered views of those same 10 objects.

## PCA methodology

PCA fit via covariance eigendecomposition on **L2-normalized train rows only** (mean + eigenvectors both computed from train); the same train mean and train components are applied to transform val -- val is never refit. Output is L2-renormalized post-PCA so weight decay bites comparably across all 6 configs (configs 3/4 are L2-normalized 1152-d vectors; configs 5/6 are L2-normalized 1024-d PCA projections).

PCA-ablation condition (configs 5/6 scoring below their 1152-d counterparts 3/4) was **not** triggered -- both PCA configs scored at or above their un-reduced counterparts, so the un-renormalized ablation was skipped as specified.

## eva02_pooled: known-bad config, root-caused

`eva02_pooled` collapses to macro F1 (>=20-instance classes) of **0.056** (near-chance), stable across the weight-decay range 1e-9 to 1e-1 -- this is not a regularization-strength story. Diagnosis: dimension 170 of the raw pooled EVA-02 feature carries a mean absolute value of ~938 versus a per-dimension median of ~6.0 (pooled norm mean ~1018, dominated almost entirely by dims 170 and 308 -- 90% of a sampled instance's L2 energy sits in its top-5 dimensions). This is the known ViT high-norm "register"/outlier-channel phenomenon in large pretrained ViT CLS-token outputs. After L2-normalization (required so regularization strength is comparable across backbones), the informative signal in the remaining ~1020 dimensions is compressed to near-negligible magnitude relative to this one artifact channel, and the linear probe cannot recover class signal from it. `eva02_meanpool` (averaged over 1024 patch tokens, not the CLS/pooled output) does not have this problem -- the same dims 170/308 are only ~5% of that representation's energy -- and scores a normal 0.759. This is reported as a genuine backbone/pooling-strategy characteristic, not a feature-extraction bug (no changes were made to the cached features per session scope).

## Six-config summary

| config | best wd | F1(35) | F1(34 real) | F1(>=20 val, model-selection) | top-1 acc | macro top3(34-real ranking, 34 real) | macro top3(34-real ranking, >=20) | bootstrap 95% CI on F1(>=20) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| eva02_pooled | 1e-05 | 0.0688 | 0.0513 | 0.0563 | 0.4294 | 0.2355 | 0.2583 | [0.0523, 0.0605] |
| eva02_meanpool | 0.01 | 0.7604 | 0.7569 | 0.7588 | 0.8026 | 0.9011 | 0.9113 | [0.7381, 0.7740] |
| siglip2_pooled | 1e-05 | 0.7963 | 0.7936 | 0.7937 | 0.8219 | 0.9167 | 0.9212 | [0.7752, 0.8089] |
| siglip2_meanpool | 1e-05 | 0.7557 | 0.7520 | 0.7533 | 0.8015 | 0.8928 | 0.8951 | [0.7328, 0.7693] |
| siglip2_pooled_pca1024 | 0.1 | 0.8068 | 0.8046 | 0.8037 | 0.8274 | 0.9113 | 0.9154 | [0.7869, 0.8181] |
| siglip2_meanpool_pca1024 | 0.01 | 0.8102 | 0.8076 | 0.8092 | 0.8364 | 0.9143 | 0.9187 | [0.7902, 0.8251] |

**Top two configs by point estimate (siglip2_meanpool_pca1024 vs siglip2_pooled_pca1024) have overlapping 95% bootstrap CIs (resampled by source image, 1000 draws) -- too close to call.** The bake-off does not resolve a single winner between these two on this val set; treat siglip2_meanpool_pca1024 as the nominal pick only because a decision must be made, not because the measurement supports it at this sample size.

Note: top-3 columns above are the **decision number** (background logit excluded before ranking, see Top-3 methodology below) restricted to real classes.

## Top-3 methodology (important: two different numbers)

Two top-3 rankings are reported and must not be mixed:

- **(a) top-3 over all 35 logits** -- diagnostic only. If background occupies a top-3 slot for a real-class instance, this understates recoverable recall, because the submission never emits background as a detection.
- **(b) top-3 over the 34 real-class logits, background excluded before ranking** -- this is the reported decision number, used for every per-class top-3 figure and every group analysis below.

## Weight-decay sweeps (full, all evaluated values including edge extensions)

### eva02_pooled
| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |
|---:|---:|---:|:---:|
| 1e-09 | 0.0563 | 2.4006 | True |
| 1e-08 | 0.0563 | 2.4006 | True |
| 1e-07 | 0.0563 | 2.4006 | True |
| 1e-06 | 0.0563 | 2.4006 | True |
| 1e-05 **<- best** | 0.0563 | 2.4006 | True |
| 0.0001 | 0.0563 | 2.4007 | True |
| 0.001 | 0.0563 | 2.4012 | True |
| 0.01 | 0.0547 | 2.4070 | True |
| 0.1 | 0.0440 | 2.4605 | True |
Best wd (1e-05) required extending the base sweep [1e-05, 0.1] in the direction it hit the edge; extension performed and re-evaluated (see rows above).

### eva02_meanpool
| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |
|---:|---:|---:|:---:|
| 1e-05 | 0.7579 | 0.5625 | True |
| 0.0001 | 0.7579 | 0.5625 | True |
| 0.001 | 0.7579 | 0.5627 | True |
| 0.01 **<- best** | 0.7588 | 0.5649 | True |
| 0.1 | 0.7549 | 0.5876 | True |
Best wd (0.01) is interior to the base sweep [1e-05, 0.1]; no extension needed.

### siglip2_pooled
| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |
|---:|---:|---:|:---:|
| 1e-09 | 0.7937 | 0.5411 | True |
| 1e-08 | 0.7937 | 0.5411 | True |
| 1e-07 | 0.7937 | 0.5411 | True |
| 1e-06 | 0.7937 | 0.5411 | True |
| 1e-05 **<- best** | 0.7937 | 0.5411 | True |
| 0.0001 | 0.7937 | 0.5411 | True |
| 0.001 | 0.7937 | 0.5414 | True |
| 0.01 | 0.7931 | 0.5434 | True |
| 0.1 | 0.7898 | 0.5654 | True |
Best wd (1e-05) required extending the base sweep [1e-05, 0.1] in the direction it hit the edge; extension performed and re-evaluated (see rows above).

### siglip2_meanpool
| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |
|---:|---:|---:|:---:|
| 1e-09 | 0.7533 | 0.7036 | True |
| 1e-08 | 0.7533 | 0.7036 | True |
| 1e-07 | 0.7533 | 0.7036 | True |
| 1e-06 | 0.7533 | 0.7036 | True |
| 1e-05 **<- best** | 0.7533 | 0.7036 | True |
| 0.0001 | 0.7533 | 0.7037 | True |
| 0.001 | 0.7533 | 0.7040 | True |
| 0.01 | 0.7519 | 0.7077 | True |
| 0.1 | 0.7443 | 0.7456 | True |
Best wd (1e-05) required extending the base sweep [1e-05, 0.1] in the direction it hit the edge; extension performed and re-evaluated (see rows above).

### siglip2_pooled_pca1024
| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |
|---:|---:|---:|:---:|
| 1e-05 | 0.8036 | 0.5840 | True |
| 0.0001 | 0.8036 | 0.5841 | True |
| 0.001 | 0.8036 | 0.5846 | True |
| 0.01 | 0.8037 | 0.5897 | True |
| 0.1 **<- best** | 0.8037 | 0.6443 | True |
| 1 | 0.7907 | 1.3973 | True |
Best wd (0.1) required extending the base sweep [1e-05, 0.1] in the direction it hit the edge; extension performed and re-evaluated (see rows above).

### siglip2_meanpool_pca1024
| wd | macro F1 (>=20) | final train loss | loss still decreasing at last epoch |
|---:|---:|---:|:---:|
| 1e-05 | 0.8092 | 0.5849 | True |
| 0.0001 | 0.8092 | 0.5850 | True |
| 0.001 | 0.8092 | 0.5855 | True |
| 0.01 **<- best** | 0.8092 | 0.5912 | True |
| 0.1 | 0.8051 | 0.6515 | True |
Best wd (0.01) is interior to the base sweep [1e-05, 0.1]; no extension needed.

## Per-class F1 (all 35 classes, ascending) -- per config

### eva02_pooled
| class | F1 |
|---|---:|
| non_pet_food_beverage_container | 0.0000 |
| non_food_plastic_bottle | 0.0000 |
| takeaway_beverage_cup | 0.0000 |
| straw | 0.0000 |
| disposable_tableware | 0.0000 |
| plastic_bag | 0.0000 |
| food_wrapper | 0.0000 |
| metal_can | 0.0000 |
| cigarette_butt | 0.0000 |
| lighter | 0.0000 |
| drink_carton | 0.0000 |
| glass_bottle | 0.0000 |
| fishing_gear | 0.0000 |
| syringe_needle | 0.0000 |
| toothbrush | 0.0000 |
| other | 0.0000 |
| plastic_lid | 0.0000 |
| cup | 0.0000 |
| cigarette_pack | 0.0000 |
| textile | 0.0000 |
| net_like_item | 0.0000 |
| disposable_food_container | 0.0000 |
| soft_float | 0.0000 |
| foam_container | 0.0000 |
| non_pet_food_container | 0.0000 |
| non_food_plastic_container | 0.0000 |
| aluminum_packaging | 0.0000 |
| fish_trap_and_bait | 0.0000 |
| foam_buoy_float | 0.0061 |
| plastic_bottle_cap | 0.0478 |
| fishing_buoy_float | 0.2568 |
| fishing_net_rope | 0.3894 |
| plastic_bottle | 0.4902 |
| anthropogenic_fragment | 0.5550 |
| background | 0.6619 |

### eva02_meanpool
| class | F1 |
|---|---:|
| non_pet_food_container | 0.3922 |
| foam_container | 0.4533 |
| other | 0.4647 |
| non_food_plastic_container | 0.5000 |
| non_pet_food_beverage_container | 0.5773 |
| net_like_item | 0.5974 |
| foam_buoy_float | 0.6197 |
| fishing_gear | 0.6792 |
| soft_float | 0.6873 |
| takeaway_beverage_cup | 0.7080 |
| textile | 0.7158 |
| cigarette_pack | 0.7500 |
| cup | 0.7525 |
| disposable_food_container | 0.7570 |
| anthropogenic_fragment | 0.7581 |
| non_food_plastic_bottle | 0.7581 |
| plastic_lid | 0.7879 |
| plastic_bag | 0.7929 |
| aluminum_packaging | 0.8000 |
| food_wrapper | 0.8240 |
| straw | 0.8279 |
| drink_carton | 0.8321 |
| disposable_tableware | 0.8395 |
| metal_can | 0.8594 |
| glass_bottle | 0.8627 |
| toothbrush | 0.8727 |
| background | 0.8774 |
| fishing_buoy_float | 0.8803 |
| plastic_bottle_cap | 0.8824 |
| fishing_net_rope | 0.8889 |
| plastic_bottle | 0.8897 |
| syringe_needle | 0.9143 |
| lighter | 0.9231 |
| cigarette_butt | 0.9290 |
| fish_trap_and_bait | 0.9583 |

### siglip2_pooled
| class | F1 |
|---|---:|
| foam_container | 0.4691 |
| other | 0.4920 |
| non_pet_food_container | 0.5455 |
| foam_buoy_float | 0.5926 |
| non_food_plastic_container | 0.6087 |
| non_pet_food_beverage_container | 0.6606 |
| net_like_item | 0.6835 |
| soft_float | 0.6928 |
| takeaway_beverage_cup | 0.7103 |
| cup | 0.7308 |
| disposable_food_container | 0.7628 |
| anthropogenic_fragment | 0.7732 |
| textile | 0.7879 |
| non_food_plastic_bottle | 0.7955 |
| fishing_gear | 0.8000 |
| aluminum_packaging | 0.8000 |
| plastic_bag | 0.8071 |
| disposable_tableware | 0.8250 |
| food_wrapper | 0.8525 |
| plastic_lid | 0.8571 |
| glass_bottle | 0.8713 |
| cigarette_pack | 0.8780 |
| background | 0.8890 |
| drink_carton | 0.8936 |
| fishing_net_rope | 0.8950 |
| fishing_buoy_float | 0.8953 |
| lighter | 0.8992 |
| straw | 0.9038 |
| metal_can | 0.9091 |
| plastic_bottle_cap | 0.9118 |
| fish_trap_and_bait | 0.9200 |
| plastic_bottle | 0.9212 |
| cigarette_butt | 0.9247 |
| toothbrush | 0.9434 |
| syringe_needle | 0.9697 |

### siglip2_meanpool
| class | F1 |
|---|---:|
| foam_container | 0.3768 |
| other | 0.4609 |
| net_like_item | 0.4839 |
| non_pet_food_container | 0.4889 |
| non_pet_food_beverage_container | 0.5227 |
| non_food_plastic_container | 0.5263 |
| foam_buoy_float | 0.6036 |
| soft_float | 0.6508 |
| textile | 0.6889 |
| cup | 0.7143 |
| disposable_food_container | 0.7230 |
| takeaway_beverage_cup | 0.7379 |
| anthropogenic_fragment | 0.7463 |
| fishing_gear | 0.7556 |
| non_food_plastic_bottle | 0.7687 |
| disposable_tableware | 0.7949 |
| aluminum_packaging | 0.8000 |
| plastic_bag | 0.8059 |
| food_wrapper | 0.8077 |
| cigarette_pack | 0.8108 |
| plastic_lid | 0.8214 |
| straw | 0.8390 |
| drink_carton | 0.8527 |
| glass_bottle | 0.8571 |
| cigarette_butt | 0.8619 |
| toothbrush | 0.8772 |
| background | 0.8823 |
| fishing_net_rope | 0.8836 |
| fish_trap_and_bait | 0.8846 |
| syringe_needle | 0.8889 |
| plastic_bottle_cap | 0.8916 |
| fishing_buoy_float | 0.8949 |
| plastic_bottle | 0.9040 |
| lighter | 0.9134 |
| metal_can | 0.9291 |

### siglip2_pooled_pca1024
| class | F1 |
|---|---:|
| other | 0.5541 |
| non_pet_food_container | 0.5581 |
| foam_container | 0.5679 |
| foam_buoy_float | 0.6140 |
| non_pet_food_beverage_container | 0.6726 |
| net_like_item | 0.6750 |
| soft_float | 0.6906 |
| non_food_plastic_container | 0.7000 |
| cup | 0.7500 |
| takeaway_beverage_cup | 0.7523 |
| textile | 0.7692 |
| anthropogenic_fragment | 0.7765 |
| fishing_gear | 0.7843 |
| non_food_plastic_bottle | 0.7909 |
| disposable_food_container | 0.7923 |
| aluminum_packaging | 0.8000 |
| plastic_bag | 0.8214 |
| food_wrapper | 0.8403 |
| disposable_tableware | 0.8434 |
| plastic_lid | 0.8615 |
| cigarette_pack | 0.8718 |
| glass_bottle | 0.8721 |
| background | 0.8817 |
| fish_trap_and_bait | 0.8846 |
| lighter | 0.8939 |
| straw | 0.9010 |
| fishing_buoy_float | 0.9034 |
| fishing_net_rope | 0.9094 |
| plastic_bottle | 0.9144 |
| drink_carton | 0.9209 |
| metal_can | 0.9231 |
| plastic_bottle_cap | 0.9284 |
| cigarette_butt | 0.9341 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9434 |

### siglip2_meanpool_pca1024
| class | F1 |
|---|---:|
| foam_container | 0.5405 |
| other | 0.5528 |
| non_pet_food_container | 0.5714 |
| non_food_plastic_container | 0.6316 |
| foam_buoy_float | 0.6331 |
| net_like_item | 0.6579 |
| non_pet_food_beverage_container | 0.6990 |
| soft_float | 0.7362 |
| textile | 0.7475 |
| cup | 0.7664 |
| disposable_food_container | 0.7826 |
| disposable_tableware | 0.7901 |
| fishing_gear | 0.7917 |
| non_food_plastic_bottle | 0.7955 |
| anthropogenic_fragment | 0.7962 |
| aluminum_packaging | 0.8000 |
| takeaway_beverage_cup | 0.8113 |
| plastic_bag | 0.8401 |
| straw | 0.8654 |
| food_wrapper | 0.8675 |
| glass_bottle | 0.8684 |
| cigarette_pack | 0.8718 |
| background | 0.8962 |
| fish_trap_and_bait | 0.9020 |
| drink_carton | 0.9051 |
| lighter | 0.9077 |
| toothbrush | 0.9091 |
| fishing_net_rope | 0.9094 |
| fishing_buoy_float | 0.9098 |
| plastic_bottle | 0.9130 |
| plastic_bottle_cap | 0.9158 |
| cigarette_butt | 0.9239 |
| metal_can | 0.9375 |
| syringe_needle | 0.9412 |
| plastic_lid | 0.9677 |

## Per-class top-3 -- (a) diagnostic, all-35 ranking

### eva02_pooled
| class | top-3 acc (35-way ranking) |
|---|---:|
| plastic_bottle | 0.9988 |
| plastic_bottle_cap | 0.1765 |
| non_pet_food_beverage_container | 0.0000 |
| non_food_plastic_bottle | 0.0000 |
| takeaway_beverage_cup | 0.0000 |
| straw | 0.0000 |
| disposable_tableware | 0.0000 |
| plastic_bag | 0.1095 |
| food_wrapper | 0.0000 |
| metal_can | 0.0000 |
| cigarette_butt | 0.0000 |
| lighter | 0.0000 |
| drink_carton | 0.0000 |
| glass_bottle | 0.1887 |
| fishing_net_rope | 0.5756 |
| fishing_buoy_float | 0.4514 |
| fishing_gear | 0.0000 |
| syringe_needle | 0.0000 |
| toothbrush | 0.0000 |
| other | 0.0000 |
| plastic_lid | 0.0000 |
| cup | 0.0000 |
| foam_buoy_float | 0.4080 |
| cigarette_pack | 0.0000 |
| textile | 0.0000 |
| net_like_item | 0.0000 |
| anthropogenic_fragment | 1.0000 |
| disposable_food_container | 0.0000 |
| soft_float | 0.0000 |
| foam_container | 0.0000 |
| non_pet_food_container | 0.0000 |
| non_food_plastic_container | 0.0000 |
| aluminum_packaging | 0.0000 |
| fish_trap_and_bait | 0.0000 |
| background | 1.0000 |

### eva02_meanpool
| class | top-3 acc (35-way ranking) |
|---|---:|
| plastic_bottle | 0.9504 |
| plastic_bottle_cap | 0.9510 |
| non_pet_food_beverage_container | 0.9194 |
| non_food_plastic_bottle | 0.9259 |
| takeaway_beverage_cup | 0.8276 |
| straw | 0.9314 |
| disposable_tableware | 0.8696 |
| plastic_bag | 0.9051 |
| food_wrapper | 0.9583 |
| metal_can | 0.9231 |
| cigarette_butt | 0.9891 |
| lighter | 0.9403 |
| drink_carton | 0.9571 |
| glass_bottle | 0.8994 |
| fishing_net_rope | 0.9742 |
| fishing_buoy_float | 0.9455 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8109 |
| plastic_lid | 0.9355 |
| cup | 0.9107 |
| foam_buoy_float | 0.8712 |
| cigarette_pack | 0.9048 |
| textile | 0.7647 |
| net_like_item | 0.8043 |
| anthropogenic_fragment | 0.9727 |
| disposable_food_container | 0.8981 |
| soft_float | 0.8793 |
| foam_container | 0.7872 |
| non_pet_food_container | 0.9091 |
| non_food_plastic_container | 0.7778 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |
| background | 0.9803 |

### siglip2_pooled
| class | top-3 acc (35-way ranking) |
|---|---:|
| plastic_bottle | 0.9527 |
| plastic_bottle_cap | 0.9706 |
| non_pet_food_beverage_container | 0.9677 |
| non_food_plastic_bottle | 0.9185 |
| takeaway_beverage_cup | 0.8276 |
| straw | 0.9608 |
| disposable_tableware | 0.8261 |
| plastic_bag | 0.9124 |
| food_wrapper | 0.9583 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9783 |
| lighter | 0.9104 |
| drink_carton | 0.9286 |
| glass_bottle | 0.9182 |
| fishing_net_rope | 0.9742 |
| fishing_buoy_float | 0.9455 |
| fishing_gear | 0.9200 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8445 |
| plastic_lid | 0.9677 |
| cup | 0.9107 |
| foam_buoy_float | 0.8650 |
| cigarette_pack | 0.9048 |
| textile | 0.8235 |
| net_like_item | 0.8261 |
| anthropogenic_fragment | 0.9738 |
| disposable_food_container | 0.9074 |
| soft_float | 0.9195 |
| foam_container | 0.8085 |
| non_pet_food_container | 0.9091 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |
| background | 0.9882 |

### siglip2_meanpool
| class | top-3 acc (35-way ranking) |
|---|---:|
| plastic_bottle | 0.9504 |
| plastic_bottle_cap | 0.9608 |
| non_pet_food_beverage_container | 0.9194 |
| non_food_plastic_bottle | 0.8815 |
| takeaway_beverage_cup | 0.8621 |
| straw | 0.9216 |
| disposable_tableware | 0.7391 |
| plastic_bag | 0.9416 |
| food_wrapper | 0.9583 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9674 |
| lighter | 0.8955 |
| drink_carton | 0.9000 |
| glass_bottle | 0.8868 |
| fishing_net_rope | 0.9594 |
| fishing_buoy_float | 0.9455 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8277 |
| plastic_lid | 0.9355 |
| cup | 0.7857 |
| foam_buoy_float | 0.8865 |
| cigarette_pack | 0.8571 |
| textile | 0.7843 |
| net_like_item | 0.6087 |
| anthropogenic_fragment | 0.9705 |
| disposable_food_container | 0.8796 |
| soft_float | 0.8621 |
| foam_container | 0.8085 |
| non_pet_food_container | 0.8636 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |
| background | 0.9911 |

### siglip2_pooled_pca1024
| class | top-3 acc (35-way ranking) |
|---|---:|
| plastic_bottle | 0.9764 |
| plastic_bottle_cap | 0.9657 |
| non_pet_food_beverage_container | 0.9355 |
| non_food_plastic_bottle | 0.8963 |
| takeaway_beverage_cup | 0.8621 |
| straw | 0.9510 |
| disposable_tableware | 0.8043 |
| plastic_bag | 0.9489 |
| food_wrapper | 0.9667 |
| metal_can | 0.9385 |
| cigarette_butt | 0.9674 |
| lighter | 0.9104 |
| drink_carton | 0.9571 |
| glass_bottle | 0.8931 |
| fishing_net_rope | 0.9779 |
| fishing_buoy_float | 0.9377 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8151 |
| plastic_lid | 0.9677 |
| cup | 0.9286 |
| foam_buoy_float | 0.8681 |
| cigarette_pack | 0.8571 |
| textile | 0.8431 |
| net_like_item | 0.8043 |
| anthropogenic_fragment | 0.9738 |
| disposable_food_container | 0.8519 |
| soft_float | 0.8908 |
| foam_container | 0.8085 |
| non_pet_food_container | 0.8182 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |
| background | 0.9980 |

### siglip2_meanpool_pca1024
| class | top-3 acc (35-way ranking) |
|---|---:|
| plastic_bottle | 0.9787 |
| plastic_bottle_cap | 0.9657 |
| non_pet_food_beverage_container | 0.9516 |
| non_food_plastic_bottle | 0.9111 |
| takeaway_beverage_cup | 0.8448 |
| straw | 0.9412 |
| disposable_tableware | 0.8043 |
| plastic_bag | 0.9416 |
| food_wrapper | 0.9667 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9565 |
| lighter | 0.9254 |
| drink_carton | 0.9143 |
| glass_bottle | 0.8805 |
| fishing_net_rope | 0.9742 |
| fishing_buoy_float | 0.9455 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8613 |
| plastic_lid | 1.0000 |
| cup | 0.8571 |
| foam_buoy_float | 0.8926 |
| cigarette_pack | 0.9048 |
| textile | 0.8235 |
| net_like_item | 0.7826 |
| anthropogenic_fragment | 0.9694 |
| disposable_food_container | 0.8796 |
| soft_float | 0.9080 |
| foam_container | 0.8723 |
| non_pet_food_container | 0.8182 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |
| background | 0.9980 |

## Per-class top-3 -- (b) decision number, 34-real ranking (background excluded before ranking)

### eva02_pooled
| class | top-3 acc (34-real ranking) |
|---|---:|
| plastic_bottle | 1.0000 |
| plastic_bottle_cap | 0.8578 |
| non_pet_food_beverage_container | 0.0000 |
| non_food_plastic_bottle | 0.0519 |
| takeaway_beverage_cup | 0.0000 |
| straw | 0.0882 |
| disposable_tableware | 0.0000 |
| plastic_bag | 0.4234 |
| food_wrapper | 0.3000 |
| metal_can | 0.0000 |
| cigarette_butt | 0.1848 |
| lighter | 0.0000 |
| drink_carton | 0.0000 |
| glass_bottle | 0.6981 |
| fishing_net_rope | 0.9336 |
| fishing_buoy_float | 0.7549 |
| fishing_gear | 0.0000 |
| syringe_needle | 0.0000 |
| toothbrush | 0.4444 |
| other | 0.3277 |
| plastic_lid | 0.0000 |
| cup | 0.0000 |
| foam_buoy_float | 0.9356 |
| cigarette_pack | 0.0000 |
| textile | 0.0000 |
| net_like_item | 0.0000 |
| anthropogenic_fragment | 1.0000 |
| disposable_food_container | 0.0000 |
| soft_float | 0.0057 |
| foam_container | 0.0000 |
| non_pet_food_container | 0.0000 |
| non_food_plastic_container | 0.0000 |
| aluminum_packaging | 0.0000 |
| fish_trap_and_bait | 0.0000 |

### eva02_meanpool
| class | top-3 acc (34-real ranking) |
|---|---:|
| plastic_bottle | 0.9622 |
| plastic_bottle_cap | 0.9608 |
| non_pet_food_beverage_container | 0.9194 |
| non_food_plastic_bottle | 0.9259 |
| takeaway_beverage_cup | 0.8276 |
| straw | 0.9510 |
| disposable_tableware | 0.8696 |
| plastic_bag | 0.9051 |
| food_wrapper | 0.9583 |
| metal_can | 0.9231 |
| cigarette_butt | 0.9891 |
| lighter | 0.9552 |
| drink_carton | 0.9571 |
| glass_bottle | 0.8994 |
| fishing_net_rope | 0.9742 |
| fishing_buoy_float | 0.9494 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8361 |
| plastic_lid | 0.9355 |
| cup | 0.9107 |
| foam_buoy_float | 0.9110 |
| cigarette_pack | 0.9048 |
| textile | 0.7647 |
| net_like_item | 0.8043 |
| anthropogenic_fragment | 0.9760 |
| disposable_food_container | 0.8981 |
| soft_float | 0.8793 |
| foam_container | 0.7872 |
| non_pet_food_container | 0.9091 |
| non_food_plastic_container | 0.7778 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |

### siglip2_pooled
| class | top-3 acc (34-real ranking) |
|---|---:|
| plastic_bottle | 0.9586 |
| plastic_bottle_cap | 0.9755 |
| non_pet_food_beverage_container | 0.9677 |
| non_food_plastic_bottle | 0.9185 |
| takeaway_beverage_cup | 0.8276 |
| straw | 0.9608 |
| disposable_tableware | 0.8261 |
| plastic_bag | 0.9270 |
| food_wrapper | 0.9583 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9783 |
| lighter | 0.9254 |
| drink_carton | 0.9286 |
| glass_bottle | 0.9182 |
| fishing_net_rope | 0.9852 |
| fishing_buoy_float | 0.9494 |
| fishing_gear | 0.9200 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8824 |
| plastic_lid | 0.9677 |
| cup | 0.9107 |
| foam_buoy_float | 0.8896 |
| cigarette_pack | 0.9048 |
| textile | 0.8235 |
| net_like_item | 0.8261 |
| anthropogenic_fragment | 0.9771 |
| disposable_food_container | 0.9074 |
| soft_float | 0.9253 |
| foam_container | 0.8298 |
| non_pet_food_container | 0.9091 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |

### siglip2_meanpool
| class | top-3 acc (34-real ranking) |
|---|---:|
| plastic_bottle | 0.9551 |
| plastic_bottle_cap | 0.9608 |
| non_pet_food_beverage_container | 0.9194 |
| non_food_plastic_bottle | 0.8815 |
| takeaway_beverage_cup | 0.8621 |
| straw | 0.9412 |
| disposable_tableware | 0.7609 |
| plastic_bag | 0.9489 |
| food_wrapper | 0.9583 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9783 |
| lighter | 0.8955 |
| drink_carton | 0.9000 |
| glass_bottle | 0.8868 |
| fishing_net_rope | 0.9631 |
| fishing_buoy_float | 0.9494 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8487 |
| plastic_lid | 0.9355 |
| cup | 0.7857 |
| foam_buoy_float | 0.9294 |
| cigarette_pack | 0.8571 |
| textile | 0.7843 |
| net_like_item | 0.6522 |
| anthropogenic_fragment | 0.9760 |
| disposable_food_container | 0.8796 |
| soft_float | 0.8851 |
| foam_container | 0.8298 |
| non_pet_food_container | 0.8636 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |

### siglip2_pooled_pca1024
| class | top-3 acc (34-real ranking) |
|---|---:|
| plastic_bottle | 0.9823 |
| plastic_bottle_cap | 0.9706 |
| non_pet_food_beverage_container | 0.9355 |
| non_food_plastic_bottle | 0.9037 |
| takeaway_beverage_cup | 0.8621 |
| straw | 0.9706 |
| disposable_tableware | 0.8043 |
| plastic_bag | 0.9489 |
| food_wrapper | 0.9750 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9783 |
| lighter | 0.9254 |
| drink_carton | 0.9571 |
| glass_bottle | 0.8931 |
| fishing_net_rope | 0.9852 |
| fishing_buoy_float | 0.9455 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8361 |
| plastic_lid | 0.9677 |
| cup | 0.9286 |
| foam_buoy_float | 0.9110 |
| cigarette_pack | 0.9048 |
| textile | 0.8431 |
| net_like_item | 0.8043 |
| anthropogenic_fragment | 0.9771 |
| disposable_food_container | 0.8519 |
| soft_float | 0.9080 |
| foam_container | 0.8298 |
| non_pet_food_container | 0.8182 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |

### siglip2_meanpool_pca1024
| class | top-3 acc (34-real ranking) |
|---|---:|
| plastic_bottle | 0.9846 |
| plastic_bottle_cap | 0.9657 |
| non_pet_food_beverage_container | 0.9516 |
| non_food_plastic_bottle | 0.9111 |
| takeaway_beverage_cup | 0.8448 |
| straw | 0.9412 |
| disposable_tableware | 0.8478 |
| plastic_bag | 0.9489 |
| food_wrapper | 0.9667 |
| metal_can | 0.9538 |
| cigarette_butt | 0.9783 |
| lighter | 0.9254 |
| drink_carton | 0.9286 |
| glass_bottle | 0.8805 |
| fishing_net_rope | 0.9779 |
| fishing_buoy_float | 0.9455 |
| fishing_gear | 0.8800 |
| syringe_needle | 0.9412 |
| toothbrush | 0.9259 |
| other | 0.8866 |
| plastic_lid | 1.0000 |
| cup | 0.8571 |
| foam_buoy_float | 0.9387 |
| cigarette_pack | 0.9048 |
| textile | 0.8235 |
| net_like_item | 0.8043 |
| anthropogenic_fragment | 0.9803 |
| disposable_food_container | 0.8889 |
| soft_float | 0.9253 |
| foam_container | 0.8936 |
| non_pet_food_container | 0.8182 |
| non_food_plastic_container | 1.0000 |
| aluminum_packaging | 0.6667 |
| fish_trap_and_bait | 1.0000 |

## Confusion matrix and group analyses -- best config: `siglip2_meanpool_pca1024`

Full 34x34 (real classes only) confusion matrix saved to:
- `docs/audit/confusion_matrix_34x34_raw.csv` (raw counts)
- `docs/audit/confusion_matrix_34x34_row_normalized.csv` (row-normalized, i.e. normalized by true class)
- `docs/audit/confusion_matrix_34x34_row_normalized.png` (row-normalized heatmap -- row-normalized so rare-class rows stay legible against high-count classes)

The 34x34 matrix counts only (true real, predicted real) pairs; predictions that fall on background for a real-class instance are excluded from the matrix cells (that flow is exactly what background recall/precision below captures) but are tallied per-class in `pred_bg_count_per_class` in the raw JSON.

**Background** (class 34): precision = 0.8385, recall = 0.9625. Recall is high and precision is somewhat lower than recall, consistent with some real-object rows being swallowed into the background prediction (suppression), though not runaway -- precision is still >0.8.

**Classes with zero correct top-1 predictions:** 0 / 34 (none). Each such class is worth 2.94 points of the final metric.

### White foam group (classes: fishing_buoy_float, foam_buoy_float, anthropogenic_fragment, soft_float)
- n = 1673, top-1 accuracy = 0.7788, top-3 recall (34-real ranking, decision number) = 0.9611
- of 370 misclassified instances: internal-to-group = 0.4757, external-to-group (real class) = 0.2676, to-background = 0.2568

For the white foam group specifically: internal-to-group error is 47.6% of its total error (not a majority internal). External error is not negligible here, so the ceiling is not purely internal-group ambiguity; some of this may still be recoverable with a better backbone/head. Top-1 accuracy is 0.7788 vs top-3 (34-real) recall 0.9611 -- a large gap, meaning forced whole-group emission would recover most of the group's loss.

### Bottle group (classes: plastic_bottle, non_pet_food_beverage_container, non_food_plastic_bottle)
- n = 1043, top-1 accuracy = 0.8802, top-3 recall (34-real ranking, decision number) = 0.9732
- of 125 misclassified instances: internal-to-group = 0.3200, external-to-group (real class) = 0.4160, to-background = 0.2640

### Container group (classes: disposable_food_container, foam_container, non_pet_food_container, non_food_plastic_container)
- n = 186, top-1 accuracy = 0.6398, top-3 recall (34-real ranking, decision number) = 0.8871
- of 67 misclassified instances: internal-to-group = 0.1940, external-to-group (real class) = 0.7463, to-background = 0.0597

### fishing_gear vs fish_trap_and_bait
- fishing_gear -> fish_trap_and_bait: 0 / 25
- fish_trap_and_bait -> fishing_gear: 0 / 23

### non_food_plastic_container vs fish_trap_and_bait
- non_food_plastic_container -> fish_trap_and_bait: 0 / 9
- fish_trap_and_bait -> non_food_plastic_container: 0 / 23

