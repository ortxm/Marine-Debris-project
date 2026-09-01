
---

# Checkpoint: `checkpoint_12`

Path: `runs/rfdetr_medium_1024/checkpoint_12.ckpt`. Val split: 2342 images, 4831 GT boxes. Inference threshold=0.01, resolution=1024.

## (a) recall @ IoU 0.5 vs score threshold -- checkpoint selection metric

| threshold | recall | mean boxes/img |
|---|---|---|
| 0.01 | 0.9472 | 161.03 |
| 0.05 | 0.9253 | 14.61 |
| 0.10 | 0.8994 | 6.66 |
| 0.20 | 0.8439 | 3.47 |
| 0.30 | 0.7901 | 2.48 |
| 0.50 | 0.6798 | 1.67 |

## (a2) recall @ IoU 0.5 vs top-N boxes/image -- compare directly to zero-shot baseline (0.7648 at N=100, 0.6874 at N=33)

| N | recall | matched | total |
|---|---|---|---|
| 10 | 0.7992 | 3861 | 4831 |
| 20 | 0.8615 | 4162 | 4831 |
| 30 | 0.8901 | 4300 | 4831 |
| 33 | 0.8973 | 4335 | 4831 |
| 50 | 0.9164 | 4427 | 4831 |
| 100 | 0.9331 | 4508 | 4831 |
| 150 | 0.9389 | 4536 | 4831 |
| 300 | 0.9472 | 4576 | 4831 |

## (b) recall by RELATIVE size bucket, threshold=0.01 (full set)

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8723 | 362 | 415 |
| medium_0.05-0.15 | 0.9013 | 1488 | 1651 |
| large_>=0.15 | 0.9859 | 2726 | 2765 |

### (b) recall by RELATIVE size bucket at N=33

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.6819 | 283 | 415 |
| medium_0.05-0.15 | 0.8268 | 1365 | 1651 |
| large_>=0.15 | 0.9718 | 2687 | 2765 |

### (b) recall by RELATIVE size bucket at N=100

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8434 | 350 | 415 |
| medium_0.05-0.15 | 0.8734 | 1442 | 1651 |
| large_>=0.15 | 0.9823 | 2716 | 2765 |

## (c) per-class recall @ IoU 0.5, N=100 (original 34 GT categories)

| category_id | name | recall | matched | total |
|---|---|---|---|---|
| 0 | plastic_bottle | 0.9303 | 787 | 846 |
| 1 | plastic_bottle_cap | 0.9657 | 197 | 204 |
| 2 | non_pet_food_beverage_container | 1.0000 | 62 | 62 |
| 3 | non_food_plastic_bottle | 0.9556 | 129 | 135 |
| 4 | takeaway_beverage_cup | 0.9483 | 55 | 58 |
| 5 | straw | 0.9314 | 95 | 102 |
| 6 | disposable_tableware | 1.0000 | 46 | 46 |
| 7 | plastic_bag | 0.9781 | 134 | 137 |
| 8 | food_wrapper | 0.9833 | 118 | 120 |
| 9 | metal_can | 0.9846 | 64 | 65 |
| 10 | cigarette_butt | 0.9674 | 89 | 92 |
| 11 | lighter | 0.9552 | 64 | 67 |
| 12 | drink_carton | 1.0000 | 70 | 70 |
| 13 | glass_bottle | 0.9057 | 144 | 159 |
| 14 | fishing_net_rope | 0.9668 | 262 | 271 |
| 15 | fishing_buoy_float | 0.9533 | 245 | 257 |
| 16 | fishing_gear | 0.9600 | 24 | 25 |
| 17 | syringe_needle | 0.9412 | 16 | 17 |
| 18 | toothbrush | 0.9630 | 26 | 27 |
| 19 | other | 0.9664 | 230 | 238 |
| 20 | plastic_lid | 1.0000 | 31 | 31 |
| 21 | cup | 0.9821 | 55 | 56 |
| 22 | foam_buoy_float | 0.8098 | 264 | 326 |
| 23 | cigarette_pack | 0.9048 | 19 | 21 |
| 24 | textile | 0.9608 | 49 | 51 |
| 25 | net_like_item | 0.9130 | 42 | 46 |
| 26 | anthropogenic_fragment | 0.9028 | 827 | 916 |
| 27 | disposable_food_container | 0.9722 | 105 | 108 |
| 28 | soft_float | 0.8966 | 156 | 174 |
| 29 | foam_container | 1.0000 | 47 | 47 |
| 30 | non_pet_food_container | 1.0000 | 22 | 22 |
| 31 | non_food_plastic_container | 1.0000 | 9 | 9 |
| 32 | aluminum_packaging | 0.6667 | 2 | 3 |
| 33 | fish_trap_and_bait | 1.0000 | 23 | 23 |

## (d) histogram of achieved IoU for matched boxes, threshold=0.01 (n=4576)

| bin | count |
|---|---|
| [0.50, 0.55) | 107 |
| [0.55, 0.60) | 123 |
| [0.60, 0.65) | 110 |
| [0.65, 0.70) | 163 |
| [0.70, 0.75) | 184 |
| [0.75, 0.80) | 256 |
| [0.80, 0.85) | 429 |
| [0.85, 0.90) | 677 |
| [0.90, 0.95) | 1102 |
| [0.95, 1.00) | 1425 |

---

# Checkpoint: `checkpoint_13`

Path: `runs/rfdetr_medium_1024/checkpoint_13.ckpt`. Val split: 2342 images, 4831 GT boxes. Inference threshold=0.01, resolution=1024.

## (a) recall @ IoU 0.5 vs score threshold -- checkpoint selection metric

| threshold | recall | mean boxes/img |
|---|---|---|
| 0.01 | 0.9491 | 155.64 |
| 0.05 | 0.9298 | 16.28 |
| 0.10 | 0.9017 | 7.01 |
| 0.20 | 0.8369 | 3.36 |
| 0.30 | 0.7746 | 2.31 |
| 0.50 | 0.6491 | 1.53 |

## (a2) recall @ IoU 0.5 vs top-N boxes/image -- compare directly to zero-shot baseline (0.7648 at N=100, 0.6874 at N=33)

| N | recall | matched | total |
|---|---|---|---|
| 10 | 0.8029 | 3879 | 4831 |
| 20 | 0.8646 | 4177 | 4831 |
| 30 | 0.8942 | 4320 | 4831 |
| 33 | 0.9006 | 4351 | 4831 |
| 50 | 0.9205 | 4447 | 4831 |
| 100 | 0.9373 | 4528 | 4831 |
| 150 | 0.9431 | 4556 | 4831 |
| 300 | 0.9491 | 4585 | 4831 |

## (b) recall by RELATIVE size bucket, threshold=0.01 (full set)

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8892 | 369 | 415 |
| medium_0.05-0.15 | 0.8982 | 1483 | 1651 |
| large_>=0.15 | 0.9884 | 2733 | 2765 |

### (b) recall by RELATIVE size bucket at N=33

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.7133 | 296 | 415 |
| medium_0.05-0.15 | 0.8250 | 1362 | 1651 |
| large_>=0.15 | 0.9740 | 2693 | 2765 |

### (b) recall by RELATIVE size bucket at N=100

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8627 | 358 | 415 |
| medium_0.05-0.15 | 0.8807 | 1454 | 1651 |
| large_>=0.15 | 0.9823 | 2716 | 2765 |

## (c) per-class recall @ IoU 0.5, N=100 (original 34 GT categories)

| category_id | name | recall | matched | total |
|---|---|---|---|---|
| 0 | plastic_bottle | 0.9362 | 792 | 846 |
| 1 | plastic_bottle_cap | 0.9657 | 197 | 204 |
| 2 | non_pet_food_beverage_container | 1.0000 | 62 | 62 |
| 3 | non_food_plastic_bottle | 0.9630 | 130 | 135 |
| 4 | takeaway_beverage_cup | 0.9655 | 56 | 58 |
| 5 | straw | 0.9412 | 96 | 102 |
| 6 | disposable_tableware | 1.0000 | 46 | 46 |
| 7 | plastic_bag | 0.9854 | 135 | 137 |
| 8 | food_wrapper | 0.9833 | 118 | 120 |
| 9 | metal_can | 1.0000 | 65 | 65 |
| 10 | cigarette_butt | 0.9565 | 88 | 92 |
| 11 | lighter | 0.9403 | 63 | 67 |
| 12 | drink_carton | 1.0000 | 70 | 70 |
| 13 | glass_bottle | 0.8994 | 143 | 159 |
| 14 | fishing_net_rope | 0.9742 | 264 | 271 |
| 15 | fishing_buoy_float | 0.9572 | 246 | 257 |
| 16 | fishing_gear | 0.9200 | 23 | 25 |
| 17 | syringe_needle | 0.9412 | 16 | 17 |
| 18 | toothbrush | 0.9630 | 26 | 27 |
| 19 | other | 0.9664 | 230 | 238 |
| 20 | plastic_lid | 1.0000 | 31 | 31 |
| 21 | cup | 1.0000 | 56 | 56 |
| 22 | foam_buoy_float | 0.8067 | 263 | 326 |
| 23 | cigarette_pack | 0.9048 | 19 | 21 |
| 24 | textile | 0.9412 | 48 | 51 |
| 25 | net_like_item | 0.9130 | 42 | 46 |
| 26 | anthropogenic_fragment | 0.9159 | 839 | 916 |
| 27 | disposable_food_container | 0.9722 | 105 | 108 |
| 28 | soft_float | 0.8908 | 155 | 174 |
| 29 | foam_container | 1.0000 | 47 | 47 |
| 30 | non_pet_food_container | 1.0000 | 22 | 22 |
| 31 | non_food_plastic_container | 1.0000 | 9 | 9 |
| 32 | aluminum_packaging | 1.0000 | 3 | 3 |
| 33 | fish_trap_and_bait | 1.0000 | 23 | 23 |

## (d) histogram of achieved IoU for matched boxes, threshold=0.01 (n=4585)

| bin | count |
|---|---|
| [0.50, 0.55) | 108 |
| [0.55, 0.60) | 108 |
| [0.60, 0.65) | 115 |
| [0.65, 0.70) | 169 |
| [0.70, 0.75) | 201 |
| [0.75, 0.80) | 268 |
| [0.80, 0.85) | 420 |
| [0.85, 0.90) | 674 |
| [0.90, 0.95) | 1155 |
| [0.95, 1.00) | 1367 |

---

# Checkpoint: `checkpoint_18`

Path: `runs/rfdetr_medium_1024/checkpoint_18.ckpt`. Val split: 2342 images, 4831 GT boxes. Inference threshold=0.01, resolution=1024.

## (a) recall @ IoU 0.5 vs score threshold -- checkpoint selection metric

| threshold | recall | mean boxes/img |
|---|---|---|
| 0.01 | 0.9410 | 79.10 |
| 0.05 | 0.9097 | 8.91 |
| 0.10 | 0.8748 | 4.64 |
| 0.20 | 0.8100 | 2.77 |
| 0.30 | 0.7595 | 2.16 |
| 0.50 | 0.6748 | 1.64 |

## (a2) recall @ IoU 0.5 vs top-N boxes/image -- compare directly to zero-shot baseline (0.7648 at N=100, 0.6874 at N=33)

| N | recall | matched | total |
|---|---|---|---|
| 10 | 0.8052 | 3890 | 4831 |
| 20 | 0.8684 | 4195 | 4831 |
| 30 | 0.8930 | 4314 | 4831 |
| 33 | 0.8990 | 4343 | 4831 |
| 50 | 0.9172 | 4431 | 4831 |
| 100 | 0.9338 | 4511 | 4831 |
| 150 | 0.9379 | 4531 | 4831 |
| 300 | 0.9410 | 4546 | 4831 |

## (b) recall by RELATIVE size bucket, threshold=0.01 (full set)

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8747 | 363 | 415 |
| medium_0.05-0.15 | 0.8892 | 1468 | 1651 |
| large_>=0.15 | 0.9819 | 2715 | 2765 |

### (b) recall by RELATIVE size bucket at N=33

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.7133 | 296 | 415 |
| medium_0.05-0.15 | 0.8292 | 1369 | 1651 |
| large_>=0.15 | 0.9685 | 2678 | 2765 |

### (b) recall by RELATIVE size bucket at N=100

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8554 | 355 | 415 |
| medium_0.05-0.15 | 0.8783 | 1450 | 1651 |
| large_>=0.15 | 0.9787 | 2706 | 2765 |

## (c) per-class recall @ IoU 0.5, N=100 (original 34 GT categories)

| category_id | name | recall | matched | total |
|---|---|---|---|---|
| 0 | plastic_bottle | 0.9279 | 785 | 846 |
| 1 | plastic_bottle_cap | 0.9608 | 196 | 204 |
| 2 | non_pet_food_beverage_container | 1.0000 | 62 | 62 |
| 3 | non_food_plastic_bottle | 0.9556 | 129 | 135 |
| 4 | takeaway_beverage_cup | 0.9483 | 55 | 58 |
| 5 | straw | 0.9608 | 98 | 102 |
| 6 | disposable_tableware | 1.0000 | 46 | 46 |
| 7 | plastic_bag | 0.9927 | 136 | 137 |
| 8 | food_wrapper | 0.9917 | 119 | 120 |
| 9 | metal_can | 1.0000 | 65 | 65 |
| 10 | cigarette_butt | 0.9565 | 88 | 92 |
| 11 | lighter | 0.9552 | 64 | 67 |
| 12 | drink_carton | 1.0000 | 70 | 70 |
| 13 | glass_bottle | 0.8994 | 143 | 159 |
| 14 | fishing_net_rope | 0.9631 | 261 | 271 |
| 15 | fishing_buoy_float | 0.9572 | 246 | 257 |
| 16 | fishing_gear | 0.8800 | 22 | 25 |
| 17 | syringe_needle | 0.9412 | 16 | 17 |
| 18 | toothbrush | 0.9630 | 26 | 27 |
| 19 | other | 0.9538 | 227 | 238 |
| 20 | plastic_lid | 1.0000 | 31 | 31 |
| 21 | cup | 1.0000 | 56 | 56 |
| 22 | foam_buoy_float | 0.8098 | 264 | 326 |
| 23 | cigarette_pack | 0.9048 | 19 | 21 |
| 24 | textile | 0.9412 | 48 | 51 |
| 25 | net_like_item | 0.8913 | 41 | 46 |
| 26 | anthropogenic_fragment | 0.9138 | 837 | 916 |
| 27 | disposable_food_container | 0.9722 | 105 | 108 |
| 28 | soft_float | 0.8736 | 152 | 174 |
| 29 | foam_container | 1.0000 | 47 | 47 |
| 30 | non_pet_food_container | 1.0000 | 22 | 22 |
| 31 | non_food_plastic_container | 1.0000 | 9 | 9 |
| 32 | aluminum_packaging | 1.0000 | 3 | 3 |
| 33 | fish_trap_and_bait | 1.0000 | 23 | 23 |

## (d) histogram of achieved IoU for matched boxes, threshold=0.01 (n=4546)

| bin | count |
|---|---|
| [0.50, 0.55) | 92 |
| [0.55, 0.60) | 98 |
| [0.60, 0.65) | 125 |
| [0.65, 0.70) | 145 |
| [0.70, 0.75) | 189 |
| [0.75, 0.80) | 251 |
| [0.80, 0.85) | 419 |
| [0.85, 0.90) | 688 |
| [0.90, 0.95) | 1104 |
| [0.95, 1.00) | 1435 |

---

# Checkpoint: `checkpoint_19`

Path: `runs/rfdetr_medium_1024/checkpoint_19.ckpt`. Val split: 2342 images, 4831 GT boxes. Inference threshold=0.01, resolution=1024.

## (a) recall @ IoU 0.5 vs score threshold -- checkpoint selection metric

| threshold | recall | mean boxes/img |
|---|---|---|
| 0.01 | 0.9493 | 138.25 |
| 0.05 | 0.9228 | 14.54 |
| 0.10 | 0.8841 | 6.02 |
| 0.20 | 0.8201 | 3.13 |
| 0.30 | 0.7659 | 2.32 |
| 0.50 | 0.6732 | 1.66 |

## (a2) recall @ IoU 0.5 vs top-N boxes/image -- compare directly to zero-shot baseline (0.7648 at N=100, 0.6874 at N=33)

| N | recall | matched | total |
|---|---|---|---|
| 10 | 0.7996 | 3863 | 4831 |
| 20 | 0.8657 | 4182 | 4831 |
| 30 | 0.8965 | 4331 | 4831 |
| 33 | 0.9013 | 4354 | 4831 |
| 50 | 0.9184 | 4437 | 4831 |
| 100 | 0.9365 | 4524 | 4831 |
| 150 | 0.9425 | 4553 | 4831 |
| 300 | 0.9493 | 4586 | 4831 |

## (b) recall by RELATIVE size bucket, threshold=0.01 (full set)

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.9012 | 374 | 415 |
| medium_0.05-0.15 | 0.8976 | 1482 | 1651 |
| large_>=0.15 | 0.9873 | 2730 | 2765 |

### (b) recall by RELATIVE size bucket at N=33

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.7205 | 299 | 415 |
| medium_0.05-0.15 | 0.8250 | 1362 | 1651 |
| large_>=0.15 | 0.9740 | 2693 | 2765 |

### (b) recall by RELATIVE size bucket at N=100

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8723 | 362 | 415 |
| medium_0.05-0.15 | 0.8770 | 1448 | 1651 |
| large_>=0.15 | 0.9816 | 2714 | 2765 |

## (c) per-class recall @ IoU 0.5, N=100 (original 34 GT categories)

| category_id | name | recall | matched | total |
|---|---|---|---|---|
| 0 | plastic_bottle | 0.9291 | 786 | 846 |
| 1 | plastic_bottle_cap | 0.9706 | 198 | 204 |
| 2 | non_pet_food_beverage_container | 1.0000 | 62 | 62 |
| 3 | non_food_plastic_bottle | 0.9481 | 128 | 135 |
| 4 | takeaway_beverage_cup | 0.9483 | 55 | 58 |
| 5 | straw | 0.9608 | 98 | 102 |
| 6 | disposable_tableware | 1.0000 | 46 | 46 |
| 7 | plastic_bag | 0.9927 | 136 | 137 |
| 8 | food_wrapper | 1.0000 | 120 | 120 |
| 9 | metal_can | 1.0000 | 65 | 65 |
| 10 | cigarette_butt | 0.9674 | 89 | 92 |
| 11 | lighter | 0.9851 | 66 | 67 |
| 12 | drink_carton | 1.0000 | 70 | 70 |
| 13 | glass_bottle | 0.9057 | 144 | 159 |
| 14 | fishing_net_rope | 0.9594 | 260 | 271 |
| 15 | fishing_buoy_float | 0.9572 | 246 | 257 |
| 16 | fishing_gear | 0.8800 | 22 | 25 |
| 17 | syringe_needle | 0.9412 | 16 | 17 |
| 18 | toothbrush | 0.9630 | 26 | 27 |
| 19 | other | 0.9622 | 229 | 238 |
| 20 | plastic_lid | 1.0000 | 31 | 31 |
| 21 | cup | 1.0000 | 56 | 56 |
| 22 | foam_buoy_float | 0.8129 | 265 | 326 |
| 23 | cigarette_pack | 0.9048 | 19 | 21 |
| 24 | textile | 0.9412 | 48 | 51 |
| 25 | net_like_item | 0.9130 | 42 | 46 |
| 26 | anthropogenic_fragment | 0.9116 | 835 | 916 |
| 27 | disposable_food_container | 0.9722 | 105 | 108 |
| 28 | soft_float | 0.9023 | 157 | 174 |
| 29 | foam_container | 1.0000 | 47 | 47 |
| 30 | non_pet_food_container | 1.0000 | 22 | 22 |
| 31 | non_food_plastic_container | 1.0000 | 9 | 9 |
| 32 | aluminum_packaging | 1.0000 | 3 | 3 |
| 33 | fish_trap_and_bait | 1.0000 | 23 | 23 |

## (d) histogram of achieved IoU for matched boxes, threshold=0.01 (n=4586)

| bin | count |
|---|---|
| [0.50, 0.55) | 104 |
| [0.55, 0.60) | 122 |
| [0.60, 0.65) | 122 |
| [0.65, 0.70) | 149 |
| [0.70, 0.75) | 194 |
| [0.75, 0.80) | 259 |
| [0.80, 0.85) | 458 |
| [0.85, 0.90) | 688 |
| [0.90, 0.95) | 1135 |
| [0.95, 1.00) | 1355 |

---

# Checkpoint: `checkpoint_best_ema`

Path: `runs/rfdetr_medium_1024/checkpoint_best_ema.pth`. Val split: 2342 images, 4831 GT boxes. Inference threshold=0.01, resolution=1024.

## (a) recall @ IoU 0.5 vs score threshold -- checkpoint selection metric

| threshold | recall | mean boxes/img |
|---|---|---|
| 0.01 | 0.9460 | 146.70 |
| 0.05 | 0.9269 | 13.17 |
| 0.10 | 0.8998 | 6.19 |
| 0.20 | 0.8448 | 3.28 |
| 0.30 | 0.7893 | 2.40 |
| 0.50 | 0.6829 | 1.66 |

## (a2) recall @ IoU 0.5 vs top-N boxes/image -- compare directly to zero-shot baseline (0.7648 at N=100, 0.6874 at N=33)

| N | recall | matched | total |
|---|---|---|---|
| 10 | 0.8071 | 3899 | 4831 |
| 20 | 0.8698 | 4202 | 4831 |
| 30 | 0.8973 | 4335 | 4831 |
| 33 | 0.9021 | 4358 | 4831 |
| 50 | 0.9207 | 4448 | 4831 |
| 100 | 0.9352 | 4518 | 4831 |
| 150 | 0.9398 | 4540 | 4831 |
| 300 | 0.9460 | 4570 | 4831 |

## (b) recall by RELATIVE size bucket, threshold=0.01 (full set)

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8892 | 369 | 415 |
| medium_0.05-0.15 | 0.8958 | 1479 | 1651 |
| large_>=0.15 | 0.9844 | 2722 | 2765 |

### (b) recall by RELATIVE size bucket at N=33

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.7012 | 291 | 415 |
| medium_0.05-0.15 | 0.8316 | 1373 | 1651 |
| large_>=0.15 | 0.9743 | 2694 | 2765 |

### (b) recall by RELATIVE size bucket at N=100

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.8699 | 361 | 415 |
| medium_0.05-0.15 | 0.8752 | 1445 | 1651 |
| large_>=0.15 | 0.9808 | 2712 | 2765 |

## (c) per-class recall @ IoU 0.5, N=100 (original 34 GT categories)

| category_id | name | recall | matched | total |
|---|---|---|---|---|
| 0 | plastic_bottle | 0.9303 | 787 | 846 |
| 1 | plastic_bottle_cap | 0.9706 | 198 | 204 |
| 2 | non_pet_food_beverage_container | 1.0000 | 62 | 62 |
| 3 | non_food_plastic_bottle | 0.9481 | 128 | 135 |
| 4 | takeaway_beverage_cup | 0.9655 | 56 | 58 |
| 5 | straw | 0.9412 | 96 | 102 |
| 6 | disposable_tableware | 1.0000 | 46 | 46 |
| 7 | plastic_bag | 0.9927 | 136 | 137 |
| 8 | food_wrapper | 0.9750 | 117 | 120 |
| 9 | metal_can | 0.9846 | 64 | 65 |
| 10 | cigarette_butt | 0.9674 | 89 | 92 |
| 11 | lighter | 0.9254 | 62 | 67 |
| 12 | drink_carton | 1.0000 | 70 | 70 |
| 13 | glass_bottle | 0.9057 | 144 | 159 |
| 14 | fishing_net_rope | 0.9446 | 256 | 271 |
| 15 | fishing_buoy_float | 0.9572 | 246 | 257 |
| 16 | fishing_gear | 0.9600 | 24 | 25 |
| 17 | syringe_needle | 0.9412 | 16 | 17 |
| 18 | toothbrush | 0.9630 | 26 | 27 |
| 19 | other | 0.9622 | 229 | 238 |
| 20 | plastic_lid | 1.0000 | 31 | 31 |
| 21 | cup | 0.9821 | 55 | 56 |
| 22 | foam_buoy_float | 0.8098 | 264 | 326 |
| 23 | cigarette_pack | 0.9048 | 19 | 21 |
| 24 | textile | 0.9608 | 49 | 51 |
| 25 | net_like_item | 0.9130 | 42 | 46 |
| 26 | anthropogenic_fragment | 0.9170 | 840 | 916 |
| 27 | disposable_food_container | 0.9722 | 105 | 108 |
| 28 | soft_float | 0.9080 | 158 | 174 |
| 29 | foam_container | 1.0000 | 47 | 47 |
| 30 | non_pet_food_container | 1.0000 | 22 | 22 |
| 31 | non_food_plastic_container | 1.0000 | 9 | 9 |
| 32 | aluminum_packaging | 0.6667 | 2 | 3 |
| 33 | fish_trap_and_bait | 1.0000 | 23 | 23 |

## (d) histogram of achieved IoU for matched boxes, threshold=0.01 (n=4570)

| bin | count |
|---|---|
| [0.50, 0.55) | 104 |
| [0.55, 0.60) | 96 |
| [0.60, 0.65) | 117 |
| [0.65, 0.70) | 131 |
| [0.70, 0.75) | 188 |
| [0.75, 0.80) | 248 |
| [0.80, 0.85) | 410 |
| [0.85, 0.90) | 697 |
| [0.90, 0.95) | 1093 |
| [0.95, 1.00) | 1486 |
