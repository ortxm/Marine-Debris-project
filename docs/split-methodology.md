# Train/val split methodology

Generated once by `scripts/build_split.py`. This document is the permanent record of the grouping rule, stratification target, seed, and verification results.

## Grouping key

Undirected graph over the training images; a group is a connected component.

Edges:

- (a) perceptual-hash Hamming distance <= 5 (threshold 5 only -- 8/10/12 chain into unusably large components of 131/627/1785 images, per `docs/dataset-profile-2.md`)
- (b) EXIF capture timestamp <= 10s apart AND identical, non-null camera_model, with two backstops (below)

### GPS proximity was dropped from the grouping key

The original grouping key also specified an edge for EXIF GPS coordinates < 100m apart. This was dropped after review, for three reasons:

1. GPS EXIF is only present on ~8% of images, so grouping by site would apply to a small, non-representative slice of the dataset rather than the dataset as a whole.
2. Site proximity is a different phenomenon from near-duplication/burst capture: two photos taken at the same site are not the same physical scene the way a burst or a near-duplicate is, so folding it into the same grouping key as (a) and (b) conflates "don't leak duplicate content" with "don't leak location," which don't need the same treatment.
3. A rare class that happens to be concentrated at one GPS site would become impossible to split against the >=3-val-instance floor if that entire site were forced into a single group -- one already-computed GPS cluster in `docs/dataset-profile-2.json` (`duplicates_and_bursts.gps_clusters.cluster_size_histogram`) has 350 images, which alone breaches a 300-image cap.

### Burst-chaining problem and fix

The first run of this script used the originally specified rule (b) -- adjacent gap <= 60s, identical camera_model -- with no other constraint, and a 300-image group cap. That run passed the phash side cleanly (48 edges, max cluster size 4) but produced a 364-image group from rule (b) alone (plus others at 206, 130, 129, 104, ... images), breaching the cap. The cause: connectivity is transitive, so a camera shooting continuously with every *adjacent* frame <=60s apart chains into one component whose *total* time span can be arbitrarily long -- the same chaining pathology already identified for phash at thresholds 8/10/12, just occurring in the time domain instead of the hash-distance domain. Only 23 camera_model groups have more than one timestamped image at all, so a handful of long shooting sessions were producing these mega-components.

Fix, three parts:

1. Tightened the adjacent-gap threshold from 60s to 10s -- a burst is consecutive frames seconds apart; 60s was chaining an entire shooting session.
2. Added a hard cap on each chain's total span (first timestamp to last): <= 300s. Any chain exceeding it is split at its largest internal gap, recursively, until every resulting piece satisfies both the adjacent-gap rule and the span cap.
3. Lowered the group-size cap itself from 300 to 150 -- at 15% val, a 300-image group would be ~13% of the entire val set on its own, too lumpy for stratification to work with. Any group still exceeding the cap after (1) and (2) -- e.g. a burst of rapid-fire frames within the 300s span window -- is split the same way, at its largest internal time gaps, until every group is <= 150.

Both splitting steps only ever cut rule-(b) time-gap edges, never phash edges (a) -- near-duplicate content stays grouped regardless of timing.

### Adjacent-gap threshold sweep (rule (b) alone, no phash, no span/size caps)

| gap threshold | edges | images in non-singleton groups | max group size |
|---:|---:|---:|---:|
| 5s | 937 | 1415 | 25 |
| 10s | 1490 | 1977 | 49 |
| 20s | 1973 | 2342 | 78 |
| 30s | 2183 | 2512 | 307 |
| 60s | 2411 | 2663 | 340 |

We use 10s for rule (b) (plus the span and size backstops above).

## Result: group cap enforcement

Hard cap: no group may exceed 150 images. This is now guaranteed by construction (the size-cap enforcement pass runs until it holds), not just checked.

- phash edges: 48
- raw burst edges at 10s (before span/size fixes): 1490
- edges cut by the 300s span cap: 0
- edges cut by the 150-image size cap: 0
- final burst edges: 1490
- groups found: 13618
- max group size: 54
- images in non-singleton groups: 1998 (13.21%)

### Group-size histogram (size -> count of groups)

- 1: 13129
- 2: 237
- 3: 93
- 4: 46
- 5: 31
- 6: 18
- 7: 13
- 8: 12
- 9: 6
- 10: 6
- 11: 3
- 13: 5
- 14: 1
- 15: 4
- 16: 2
- 17: 4
- 18: 1
- 21: 1
- 22: 1
- 24: 2
- 30: 1
- 32: 1
- 54: 1

### 20 largest groups

- group 546: size=54 (e.g. `09136d67c1c0f2c8.jpg`)
- group 118: size=32 (e.g. `01da6c193b1b296c.jpg`)
- group 481: size=30 (e.g. `07fb8ffd49d01adc.jpg`)
- group 4: size=24 (e.g. `00088fbda38bff1f.jpg`)
- group 109: size=24 (e.g. `01bc943e2e14ce09.jpg`)
- group 735: size=22 (e.g. `0c898af498e417dc.jpg`)
- group 396: size=21 (e.g. `06984d0f348e17d3.jpg`)
- group 2514: size=18 (e.g. `2cd6ec9cbe1b5b7c.jpg`)
- group 243: size=17 (e.g. `03e6116ccbcf6085.jpg`)
- group 339: size=17 (e.g. `058b6db046b9d844.jpg`)
- group 548: size=17 (e.g. `091845bf01f0f4f7.jpg`)
- group 1317: size=17 (e.g. `170e4428c1f700f5.jpg`)
- group 679: size=16 (e.g. `0b7ba14e5b475b7a.jpg`)
- group 3187: size=16 (e.g. `38da4436eb5e84a0.jpg`)
- group 13: size=15 (e.g. `00334b8189dca624.jpg`)
- group 236: size=15 (e.g. `03b7b80accab81a4.jpg`)
- group 472: size=15 (e.g. `07d2e0c9931a4889.jpg`)
- group 900: size=15 (e.g. `0f5b909255277ff2.jpg`)
- group 589: size=14 (e.g. `09ea56afaddd11fb.jpg`)
- group 234: size=13 (e.g. `03a8063fc86b8dca.jpg`)

## Determinism

- seed: 20260827

- phash function: `imagehash.phash` (ImageHash version 4.3.2), hash_size=8 (default, 64-bit hash), computed on `img.draft("L", (32, 32))` before hashing -- identical preprocessing to `scripts/profile_dataset_2.py::_scan_one`.

## Stratification

Target val fraction: 0.15 at the group level, stratified jointly on:

- resolution bucket (+/-2px tolerance): 125 buckets, computed via connected components on distinct (width,height) pairs
- the 34 class labels (per-group instance counts)

Hard constraint: every class must have >= 3 instances in val. Enforced by setting each class's val target to max(round(0.15 * total), 3), and by an iterative stratification assignment loop that always processes the currently scarcest label (fewest remaining unassigned groups containing it) first -- this naturally prioritizes rare classes like aluminum_packaging before the few groups containing them are consumed by other labels' assignment. All tie-breaks use `random.Random(20260827)`.

## Verification

### Per-split per-class instance counts

| class | train | val | total |
|---|---:|---:|---:|
| plastic_bottle | 4795 | 846 | 5641 |
| plastic_bottle_cap | 1157 | 204 | 1361 |
| non_pet_food_beverage_container | 350 | 62 | 412 |
| non_food_plastic_bottle | 763 | 135 | 898 |
| takeaway_beverage_cup | 330 | 58 | 388 |
| straw | 578 | 102 | 680 |
| disposable_tableware | 264 | 46 | 310 |
| plastic_bag | 774 | 137 | 911 |
| food_wrapper | 678 | 120 | 798 |
| metal_can | 366 | 65 | 431 |
| cigarette_butt | 520 | 92 | 612 |
| lighter | 382 | 67 | 449 |
| drink_carton | 396 | 70 | 466 |
| glass_bottle | 901 | 159 | 1060 |
| fishing_net_rope | 1533 | 271 | 1804 |
| fishing_buoy_float | 1458 | 257 | 1715 |
| fishing_gear | 144 | 25 | 169 |
| syringe_needle | 95 | 17 | 112 |
| toothbrush | 151 | 27 | 178 |
| other | 1352 | 238 | 1590 |
| plastic_lid | 176 | 31 | 207 |
| cup | 318 | 56 | 374 |
| foam_buoy_float | 1848 | 326 | 2174 |
| cigarette_pack | 118 | 21 | 139 |
| textile | 286 | 51 | 337 |
| net_like_item | 258 | 46 | 304 |
| anthropogenic_fragment | 5191 | 916 | 6107 |
| disposable_food_container | 612 | 108 | 720 |
| soft_float | 985 | 174 | 1159 |
| foam_container | 265 | 47 | 312 |
| non_pet_food_container | 122 | 22 | 144 |
| non_food_plastic_container | 53 | 9 | 62 |
| aluminum_packaging | 10 | 3 | 13 |
| fish_trap_and_bait | 129 | 23 | 152 |

### Per-split resolution-bucket image counts

| bucket | resolutions | train | val | % val |
|---:|---|---:|---:|---:|
| 0 | 385x294 | 1 | 0 | 0.0% |
| 1 | 469x565 | 1 | 0 | 0.0% |
| 2 | 520x867 | 1 | 0 | 0.0% |
| 3 | 530x811 | 1 | 0 | 0.0% |
| 4 | 545x859 | 1 | 0 | 0.0% |
| 5 | 546x699 | 1 | 0 | 0.0% |
| 6 | 554x683 | 1 | 0 | 0.0% |
| 7 | 558x809 | 1 | 0 | 0.0% |
| 8 | 563x374 | 1 | 0 | 0.0% |
| 9 | 572x386 | 1 | 0 | 0.0% |
| 10 | 572x1020 | 1 | 0 | 0.0% |
| 11 | 576x768 | 236 | 42 | 15.1% |
| 12 | 602x751 | 1 | 0 | 0.0% |
| 13 | 603x926 | 1 | 0 | 0.0% |
| 14 | 615x747 | 1 | 0 | 0.0% |
| 15 | 619x829 | 1 | 0 | 0.0% |
| 16 | 622x662 | 1 | 0 | 0.0% |
| 17 | 626x1152 | 1 | 0 | 0.0% |
| 18 | 639x446 | 1 | 0 | 0.0% |
| 19 | 640x825 | 1 | 0 | 0.0% |
| 20 | 642x1035 | 1 | 0 | 0.0% |
| 21 | 649x973 | 1 | 0 | 0.0% |
| 22 | 674x900 | 1 | 0 | 0.0% |
| 23 | 685x570 | 1 | 0 | 0.0% |
| 24 | 716x580 | 1 | 0 | 0.0% |
| 25 | 718x941 | 1 | 0 | 0.0% |
| 26 | 720x1280, 722x1280 | 125 | 22 | 15.0% |
| 27 | 755x1004 | 1 | 0 | 0.0% |
| 28 | 758x951 | 1 | 0 | 0.0% |
| 29 | 760x529 | 1 | 0 | 0.0% |
| 30 | 811x1149 | 1 | 0 | 0.0% |
| 31 | 816x1025 | 1 | 0 | 0.0% |
| 32 | 820x547 | 708 | 127 | 15.2% |
| 33 | 829x566 | 1 | 0 | 0.0% |
| 34 | 829x1101 | 1 | 0 | 0.0% |
| 35 | 830x537 | 1 | 0 | 0.0% |
| 36 | 848x930 | 1 | 0 | 0.0% |
| 37 | 861x554 | 1 | 0 | 0.0% |
| 38 | 865x1134 | 1 | 0 | 0.0% |
| 39 | 871x672 | 1 | 0 | 0.0% |
| 40 | 872x1141 | 1 | 0 | 0.0% |
| 41 | 882x1012 | 1 | 0 | 0.0% |
| 42 | 925x542 | 1 | 0 | 0.0% |
| 43 | 936x790 | 1 | 0 | 0.0% |
| 44 | 940x707 | 1 | 0 | 0.0% |
| 45 | 951x984 | 1 | 0 | 0.0% |
| 46 | 957x659 | 1 | 0 | 0.0% |
| 47 | 960x1280 | 325 | 57 | 14.9% |
| 48 | 960x1705, 960x1706 | 22 | 4 | 15.4% |
| 49 | 984x1185 | 1 | 0 | 0.0% |
| 50 | 984x1315 | 1 | 0 | 0.0% |
| 51 | 1005x851 | 1 | 0 | 0.0% |
| 52 | 1022x683, 1024x682 | 209 | 36 | 14.7% |
| 53 | 1022x823, 1023x823 | 2 | 0 | 0.0% |
| 54 | 1024x768 | 378 | 67 | 15.1% |
| 55 | 1030x822 | 1 | 0 | 0.0% |
| 56 | 1040x746 | 1 | 0 | 0.0% |
| 57 | 1085x841 | 1 | 0 | 0.0% |
| 58 | 1108x1185 | 1 | 0 | 0.0% |
| 59 | 1108x1204 | 1 | 0 | 0.0% |
| 60 | 1108x1476, 1108x1477, 1108x1478, 1109x1479 | 5726 | 1114 | 16.3% |
| 61 | 1136x1441 | 1 | 0 | 0.0% |
| 62 | 1156x816 | 1 | 0 | 0.0% |
| 63 | 1157x790 | 1 | 0 | 0.0% |
| 64 | 1159x812 | 1 | 0 | 0.0% |
| 65 | 1185x816 | 1 | 0 | 0.0% |
| 66 | 1200x800 | 184 | 33 | 15.2% |
| 67 | 1210x797 | 1 | 0 | 0.0% |
| 68 | 1216x834 | 1 | 0 | 0.0% |
| 69 | 1216x927 | 1 | 0 | 0.0% |
| 70 | 1280x720, 1280x722 | 199 | 35 | 15.0% |
| 71 | 1280x853 | 111 | 20 | 15.3% |
| 72 | 1280x960 | 441 | 78 | 15.0% |
| 73 | 1280x1280 | 190 | 34 | 15.2% |
| 74 | 1361x1203 | 1 | 0 | 0.0% |
| 75 | 1375x1191 | 1 | 0 | 0.0% |
| 76 | 1420x1152 | 1 | 0 | 0.0% |
| 77 | 1474x1110, 1476x1108, 1477x1108, 1478x1108, 1479x1109 | 1817 | 320 | 15.0% |
| 78 | 1477x813 | 1 | 0 | 0.0% |
| 79 | 1477x929 | 1 | 0 | 0.0% |
| 80 | 1536x2048, 1537x2048 | 256 | 45 | 15.0% |
| 81 | 1536x2730 | 5 | 1 | 16.7% |
| 82 | 1604x1022 | 1 | 0 | 0.0% |
| 83 | 1705x959, 1706x960 | 63 | 11 | 14.9% |
| 84 | 2048x1536, 2048x1537 | 183 | 32 | 14.9% |
| 85 | 2160x3840 | 13 | 2 | 13.3% |
| 86 | 2268x4032 | 29 | 5 | 14.7% |
| 87 | 2304x4096 | 6 | 1 | 14.3% |
| 88 | 2434x1366 | 1 | 0 | 0.0% |
| 89 | 2678x2008 | 1 | 0 | 0.0% |
| 90 | 2730x1536 | 27 | 5 | 15.6% |
| 91 | 2820x2115 | 1 | 0 | 0.0% |
| 92 | 2912x1699 | 1 | 0 | 0.0% |
| 93 | 2959x2219 | 1 | 0 | 0.0% |
| 94 | 3000x4000 | 2 | 0 | 0.0% |
| 95 | 3024x4032 | 1 | 0 | 0.0% |
| 96 | 3061x2296 | 1 | 0 | 0.0% |
| 97 | 3066x1843 | 1 | 0 | 0.0% |
| 98 | 3072x4080 | 21 | 4 | 16.0% |
| 99 | 3213x5712 | 12 | 2 | 14.3% |
| 100 | 3245x2437 | 1 | 0 | 0.0% |
| 101 | 3264x1840 | 7 | 1 | 12.5% |
| 102 | 3264x2448 | 1 | 0 | 0.0% |
| 103 | 3284x2463 | 1 | 0 | 0.0% |
| 104 | 3439x2579 | 1 | 0 | 0.0% |
| 105 | 3468x4624 | 17 | 3 | 15.0% |
| 106 | 3478x2608 | 1 | 0 | 0.0% |
| 107 | 3488x2616 | 1 | 0 | 0.0% |
| 108 | 3636x2727 | 1 | 0 | 0.0% |
| 109 | 3648x2736 | 3 | 0 | 0.0% |
| 110 | 3674x2756 | 1 | 0 | 0.0% |
| 111 | 3800x2850 | 1 | 0 | 0.0% |
| 112 | 3840x2160 | 19 | 3 | 13.6% |
| 113 | 3897x2922 | 1 | 0 | 0.0% |
| 114 | 4000x2256 | 212 | 38 | 15.2% |
| 115 | 4000x3000 | 108 | 19 | 15.0% |
| 116 | 4025x3019 | 1 | 0 | 0.0% |
| 117 | 4028x3021, 4029x3022, 4030x3022, 4030x3023, 4031x3023, 4032x3024 | 662 | 116 | 14.9% |
| 118 | 4029x2266, 4030x2267, 4031x2267, 4032x2267, 4032x2268 | 341 | 58 | 14.5% |
| 119 | 4030x2686, 4030x2687, 4031x2687 | 7 | 2 | 22.2% |
| 120 | 4032x2256 | 6 | 0 | 0.0% |
| 121 | 4080x2296 | 7 | 1 | 12.5% |
| 122 | 4624x3468 | 1 | 0 | 0.0% |
| 123 | 5184x3888 | 12 | 2 | 14.3% |
| 124 | 5712x3213 | 8 | 2 | 20.0% |

### Realized val fraction

- by image: 0.1548 (2342/15127)
- by instance: 0.1501

### Assertions

- group intersection between train/val is empty: passed
- no image appears twice: passed
- every class has >= 3 val instances: passed
