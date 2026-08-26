# Marine debris training dataset — profile part 2

Appends four follow-ups to `dataset-profile.md`. Read-only against `data/raw/`; numbers and images only, no split recommendations here.

## 1. Relative box size + letterbox simulation

Overall r = sqrt(box area)/sqrt(image area): p5=0.0377, p25=0.0832, p50=0.1710, p75=0.3277, p95=0.5958

### Per-class r (p5/p25/median/p75/p95)

| class | p5 | p25 | median | p75 | p95 |
|---|---:|---:|---:|---:|---:|
| plastic_bottle | 0.0454 | 0.0943 | 0.1925 | 0.3561 | 0.5588 |
| plastic_bottle_cap | 0.0226 | 0.0602 | 0.1142 | 0.1936 | 0.3128 |
| non_pet_food_beverage_container | 0.0608 | 0.1540 | 0.2522 | 0.3650 | 0.5159 |
| non_food_plastic_bottle | 0.0691 | 0.1806 | 0.3020 | 0.4437 | 0.6085 |
| takeaway_beverage_cup | 0.0626 | 0.1786 | 0.2964 | 0.4204 | 0.5949 |
| straw | 0.0631 | 0.1510 | 0.2391 | 0.3428 | 0.5228 |
| disposable_tableware | 0.0593 | 0.1360 | 0.2301 | 0.3383 | 0.4745 |
| plastic_bag | 0.0792 | 0.1627 | 0.2658 | 0.4352 | 0.6745 |
| food_wrapper | 0.0720 | 0.1726 | 0.3019 | 0.4511 | 0.6580 |
| metal_can | 0.0765 | 0.1603 | 0.2504 | 0.3855 | 0.5791 |
| cigarette_butt | 0.0227 | 0.0459 | 0.0769 | 0.1172 | 0.2050 |
| lighter | 0.0543 | 0.1137 | 0.1914 | 0.2828 | 0.4336 |
| drink_carton | 0.0460 | 0.1525 | 0.2409 | 0.3776 | 0.5432 |
| glass_bottle | 0.0620 | 0.1390 | 0.2407 | 0.3631 | 0.5443 |
| fishing_net_rope | 0.0986 | 0.2264 | 0.4487 | 0.7257 | 0.9444 |
| fishing_buoy_float | 0.0548 | 0.1210 | 0.2090 | 0.3583 | 0.5717 |
| fishing_gear | 0.0699 | 0.1228 | 0.2152 | 0.3150 | 0.5660 |
| syringe_needle | 0.0753 | 0.1348 | 0.2351 | 0.2989 | 0.4344 |
| toothbrush | 0.1158 | 0.2075 | 0.2854 | 0.3830 | 0.5439 |
| other | 0.0518 | 0.1221 | 0.2216 | 0.3679 | 0.6386 |
| plastic_lid | 0.0556 | 0.1387 | 0.2548 | 0.3708 | 0.5390 |
| cup | 0.0722 | 0.1425 | 0.2185 | 0.3390 | 0.4882 |
| foam_buoy_float | 0.0437 | 0.0715 | 0.1175 | 0.2189 | 0.5249 |
| cigarette_pack | 0.0585 | 0.1560 | 0.2582 | 0.3902 | 0.6123 |
| textile | 0.0680 | 0.1216 | 0.2198 | 0.3781 | 0.6411 |
| net_like_item | 0.0500 | 0.0986 | 0.1888 | 0.3287 | 0.6243 |
| anthropogenic_fragment | 0.0281 | 0.0469 | 0.0728 | 0.1228 | 0.2898 |
| disposable_food_container | 0.0694 | 0.1836 | 0.3115 | 0.4570 | 0.6401 |
| soft_float | 0.0337 | 0.0654 | 0.1189 | 0.2584 | 0.5263 |
| foam_container | 0.0614 | 0.1240 | 0.2035 | 0.3390 | 0.5755 |
| non_pet_food_container | 0.0696 | 0.1693 | 0.2767 | 0.4021 | 0.5770 |
| non_food_plastic_container | 0.0793 | 0.1480 | 0.2954 | 0.4815 | 0.6539 |
| aluminum_packaging | 0.0915 | 0.2438 | 0.4005 | 0.5515 | 0.6091 |
| fish_trap_and_bait | 0.0811 | 0.1980 | 0.3169 | 0.4212 | 0.6174 |

### Letterbox to 448x448

Min-side px — p5=11.4, p25=25.5, p50=51.6
Under 8px: 567 (1.76%); under 16px: 3587 (11.14%); under 32px: 10565 (32.82%)

| class | n | median min-side px | %<8px | %<16px | %<32px |
|---|---:|---:|---:|---:|---:|
| plastic_bottle | 5641 | 55.1 | 1.45% | 8.65% | 30.30% |
| plastic_bottle_cap | 1361 | 41.3 | 5.51% | 15.50% | 38.87% |
| non_pet_food_beverage_container | 412 | 71.4 | 0.24% | 2.67% | 14.56% |
| non_food_plastic_bottle | 898 | 87.9 | 0.11% | 2.12% | 12.92% |
| takeaway_beverage_cup | 388 | 96.7 | 0.00% | 3.09% | 11.60% |
| straw | 680 | 51.0 | 3.38% | 9.26% | 28.38% |
| disposable_tableware | 310 | 53.6 | 0.97% | 6.45% | 23.23% |
| plastic_bag | 911 | 87.7 | 0.00% | 2.09% | 10.10% |
| food_wrapper | 798 | 97.5 | 0.13% | 2.01% | 11.03% |
| metal_can | 431 | 78.6 | 0.46% | 1.62% | 10.44% |
| cigarette_butt | 612 | 20.6 | 9.97% | 36.60% | 71.08% |
| lighter | 449 | 53.1 | 0.00% | 7.80% | 23.83% |
| drink_carton | 466 | 78.8 | 0.43% | 5.79% | 14.81% |
| glass_bottle | 1060 | 66.3 | 0.66% | 3.11% | 17.92% |
| fishing_net_rope | 1804 | 128.4 | 0.17% | 1.33% | 7.54% |
| fishing_buoy_float | 1715 | 57.6 | 0.82% | 5.95% | 25.13% |
| fishing_gear | 169 | 53.4 | 1.78% | 9.47% | 30.18% |
| syringe_needle | 112 | 50.7 | 0.00% | 6.25% | 27.68% |
| toothbrush | 178 | 61.2 | 0.56% | 3.37% | 16.85% |
| other | 1590 | 68.7 | 0.69% | 5.35% | 20.57% |
| plastic_lid | 207 | 89.6 | 1.45% | 3.38% | 13.04% |
| cup | 374 | 76.0 | 0.53% | 3.21% | 10.96% |
| foam_buoy_float | 2174 | 39.1 | 0.32% | 8.69% | 40.11% |
| cigarette_pack | 139 | 84.8 | 0.00% | 1.44% | 15.83% |
| textile | 337 | 67.2 | 0.00% | 2.67% | 19.58% |
| net_like_item | 304 | 61.0 | 0.33% | 6.58% | 24.67% |
| anthropogenic_fragment | 6107 | 23.4 | 3.95% | 28.03% | 65.97% |
| disposable_food_container | 720 | 108.4 | 0.42% | 2.78% | 9.58% |
| soft_float | 1159 | 37.3 | 1.73% | 14.84% | 43.74% |
| foam_container | 312 | 65.9 | 0.00% | 3.85% | 19.55% |
| non_pet_food_container | 144 | 93.7 | 0.00% | 2.08% | 11.81% |
| non_food_plastic_container | 62 | 109.8 | 0.00% | 1.61% | 14.52% |
| aluminum_packaging | 13 | 128.0 | 0.00% | 0.00% | 7.69% |
| fish_trap_and_bait | 152 | 106.1 | 0.00% | 1.97% | 8.55% |

### Letterbox to 672x672

Min-side px — p5=17.1, p25=38.2, p50=77.3
Under 8px: 147 (0.46%); under 16px: 1340 (4.16%); under 32px: 6235 (19.37%)

| class | n | median min-side px | %<8px | %<16px | %<32px |
|---|---:|---:|---:|---:|---:|
| plastic_bottle | 5641 | 82.7 | 0.73% | 3.21% | 16.89% |
| plastic_bottle_cap | 1361 | 61.9 | 2.79% | 8.23% | 24.69% |
| non_pet_food_beverage_container | 412 | 107.2 | 0.00% | 0.73% | 8.01% |
| non_food_plastic_bottle | 898 | 131.9 | 0.00% | 0.45% | 5.79% |
| takeaway_beverage_cup | 388 | 145.0 | 0.00% | 1.03% | 6.96% |
| straw | 680 | 76.6 | 0.59% | 5.44% | 13.82% |
| disposable_tableware | 310 | 80.4 | 0.00% | 1.61% | 12.58% |
| plastic_bag | 911 | 131.5 | 0.00% | 0.22% | 4.39% |
| food_wrapper | 798 | 146.3 | 0.00% | 1.25% | 4.64% |
| metal_can | 431 | 117.8 | 0.00% | 0.70% | 3.02% |
| cigarette_butt | 612 | 30.9 | 4.41% | 17.81% | 51.96% |
| lighter | 449 | 79.6 | 0.00% | 1.11% | 12.92% |
| drink_carton | 466 | 118.2 | 0.00% | 1.93% | 7.08% |
| glass_bottle | 1060 | 99.4 | 0.38% | 1.13% | 8.02% |
| fishing_net_rope | 1804 | 192.6 | 0.00% | 0.39% | 2.66% |
| fishing_buoy_float | 1715 | 86.4 | 0.23% | 2.22% | 11.84% |
| fishing_gear | 169 | 80.1 | 0.59% | 3.55% | 13.61% |
| syringe_needle | 112 | 76.0 | 0.00% | 1.79% | 9.82% |
| toothbrush | 178 | 91.8 | 0.00% | 1.12% | 6.18% |
| other | 1590 | 103.0 | 0.06% | 1.82% | 8.99% |
| plastic_lid | 207 | 134.4 | 0.48% | 1.45% | 7.73% |
| cup | 374 | 114.0 | 0.00% | 0.80% | 4.28% |
| foam_buoy_float | 2174 | 58.7 | 0.05% | 1.47% | 20.75% |
| cigarette_pack | 139 | 127.2 | 0.00% | 0.00% | 8.63% |
| textile | 337 | 100.8 | 0.00% | 0.00% | 8.61% |
| net_like_item | 304 | 91.6 | 0.00% | 1.97% | 13.16% |
| anthropogenic_fragment | 6107 | 35.2 | 0.36% | 10.55% | 44.83% |
| disposable_food_container | 720 | 162.6 | 0.14% | 0.83% | 4.17% |
| soft_float | 1159 | 56.0 | 0.17% | 5.44% | 26.23% |
| foam_container | 312 | 98.8 | 0.00% | 0.64% | 8.97% |
| non_pet_food_container | 144 | 140.5 | 0.00% | 0.00% | 4.17% |
| non_food_plastic_container | 62 | 164.8 | 0.00% | 0.00% | 3.23% |
| aluminum_packaging | 13 | 192.0 | 0.00% | 0.00% | 7.69% |
| fish_trap_and_bait | 152 | 159.1 | 0.00% | 0.66% | 3.29% |

### Letterbox to 784x784

Min-side px — p5=19.9, p25=44.6, p50=90.2
Under 8px: 96 (0.30%); under 16px: 865 (2.69%); under 32px: 4776 (14.84%)

| class | n | median min-side px | %<8px | %<16px | %<32px |
|---|---:|---:|---:|---:|---:|
| plastic_bottle | 5641 | 96.5 | 0.55% | 2.11% | 12.30% |
| plastic_bottle_cap | 1361 | 72.2 | 2.28% | 6.47% | 18.96% |
| non_pet_food_beverage_container | 412 | 125.0 | 0.00% | 0.24% | 5.10% |
| non_food_plastic_bottle | 898 | 153.9 | 0.00% | 0.33% | 3.90% |
| takeaway_beverage_cup | 388 | 169.2 | 0.00% | 0.77% | 4.64% |
| straw | 680 | 89.3 | 0.15% | 4.26% | 12.06% |
| disposable_tableware | 310 | 93.8 | 0.00% | 1.29% | 9.68% |
| plastic_bag | 911 | 153.4 | 0.00% | 0.11% | 2.96% |
| food_wrapper | 798 | 170.7 | 0.00% | 0.38% | 2.88% |
| metal_can | 431 | 137.5 | 0.00% | 0.46% | 2.09% |
| cigarette_butt | 612 | 36.0 | 2.78% | 13.73% | 43.63% |
| lighter | 449 | 92.9 | 0.00% | 0.22% | 9.58% |
| drink_carton | 466 | 137.9 | 0.00% | 1.07% | 6.01% |
| glass_bottle | 1060 | 115.9 | 0.38% | 0.85% | 5.09% |
| fishing_net_rope | 1804 | 224.7 | 0.00% | 0.22% | 2.05% |
| fishing_buoy_float | 1715 | 100.8 | 0.06% | 1.34% | 8.05% |
| fishing_gear | 169 | 93.4 | 0.00% | 2.37% | 11.83% |
| syringe_needle | 112 | 88.7 | 0.00% | 0.89% | 7.14% |
| toothbrush | 178 | 107.2 | 0.00% | 1.12% | 3.37% |
| other | 1590 | 120.2 | 0.06% | 1.19% | 7.74% |
| plastic_lid | 207 | 156.8 | 0.48% | 1.45% | 4.83% |
| cup | 374 | 133.0 | 0.00% | 0.53% | 3.21% |
| foam_buoy_float | 2174 | 68.5 | 0.00% | 0.92% | 13.71% |
| cigarette_pack | 139 | 148.4 | 0.00% | 0.00% | 3.60% |
| textile | 337 | 117.6 | 0.00% | 0.00% | 5.34% |
| net_like_item | 304 | 106.8 | 0.00% | 1.32% | 9.54% |
| anthropogenic_fragment | 6107 | 41.0 | 0.13% | 6.34% | 35.98% |
| disposable_food_container | 720 | 189.7 | 0.00% | 0.42% | 2.92% |
| soft_float | 1159 | 65.3 | 0.09% | 3.54% | 20.10% |
| foam_container | 312 | 115.3 | 0.00% | 0.00% | 6.41% |
| non_pet_food_container | 144 | 164.0 | 0.00% | 0.00% | 4.17% |
| non_food_plastic_container | 62 | 192.2 | 0.00% | 0.00% | 1.61% |
| aluminum_packaging | 13 | 224.0 | 0.00% | 0.00% | 7.69% |
| fish_trap_and_bait | 152 | 185.6 | 0.00% | 0.00% | 2.63% |

### Letterbox to 1024x1024

Min-side px — p5=26.0, p25=58.2, p50=117.9
Under 8px: 50 (0.16%); under 16px: 346 (1.07%); under 32px: 2697 (8.38%)

| class | n | median min-side px | %<8px | %<16px | %<32px |
|---|---:|---:|---:|---:|---:|
| plastic_bottle | 5641 | 126.0 | 0.34% | 1.15% | 6.24% |
| plastic_bottle_cap | 1361 | 94.3 | 1.76% | 4.26% | 12.64% |
| non_pet_food_beverage_container | 412 | 163.3 | 0.00% | 0.00% | 1.94% |
| non_food_plastic_bottle | 898 | 201.0 | 0.00% | 0.00% | 1.11% |
| takeaway_beverage_cup | 388 | 221.0 | 0.00% | 0.00% | 2.58% |
| straw | 680 | 116.6 | 0.15% | 2.50% | 7.65% |
| disposable_tableware | 310 | 122.5 | 0.00% | 0.97% | 4.84% |
| plastic_bag | 911 | 200.4 | 0.00% | 0.00% | 0.99% |
| food_wrapper | 798 | 223.0 | 0.00% | 0.00% | 1.88% |
| metal_can | 431 | 179.6 | 0.00% | 0.23% | 1.16% |
| cigarette_butt | 612 | 47.1 | 0.49% | 7.52% | 30.39% |
| lighter | 449 | 121.3 | 0.00% | 0.00% | 6.01% |
| drink_carton | 466 | 180.1 | 0.00% | 0.00% | 4.08% |
| glass_bottle | 1060 | 151.4 | 0.00% | 0.57% | 2.17% |
| fishing_net_rope | 1804 | 293.5 | 0.00% | 0.00% | 0.94% |
| fishing_buoy_float | 1715 | 131.6 | 0.06% | 0.47% | 4.31% |
| fishing_gear | 169 | 122.0 | 0.00% | 1.18% | 8.88% |
| syringe_needle | 112 | 115.8 | 0.00% | 0.00% | 5.36% |
| toothbrush | 178 | 140.0 | 0.00% | 0.00% | 2.25% |
| other | 1590 | 157.0 | 0.00% | 0.50% | 4.21% |
| plastic_lid | 207 | 204.8 | 0.00% | 0.97% | 1.93% |
| cup | 374 | 173.7 | 0.00% | 0.53% | 2.41% |
| foam_buoy_float | 2174 | 89.4 | 0.00% | 0.14% | 5.47% |
| cigarette_pack | 139 | 193.8 | 0.00% | 0.00% | 1.44% |
| textile | 337 | 153.6 | 0.00% | 0.00% | 1.19% |
| net_like_item | 304 | 139.5 | 0.00% | 0.00% | 4.28% |
| anthropogenic_fragment | 6107 | 53.6 | 0.02% | 1.82% | 21.37% |
| disposable_food_container | 720 | 247.8 | 0.00% | 0.28% | 2.22% |
| soft_float | 1159 | 85.3 | 0.09% | 1.04% | 11.39% |
| foam_container | 312 | 150.6 | 0.00% | 0.00% | 1.28% |
| non_pet_food_container | 144 | 214.2 | 0.00% | 0.00% | 0.00% |
| non_food_plastic_container | 62 | 251.1 | 0.00% | 0.00% | 1.61% |
| aluminum_packaging | 13 | 292.6 | 0.00% | 0.00% | 0.00% |
| fish_trap_and_bait | 152 | 242.4 | 0.00% | 0.00% | 1.32% |

**Classes losing >5.0% of instances below 16px min-side at S=672:**

- cigarette_butt: 17.81% of 612 instances
- anthropogenic_fragment: 10.55% of 6107 instances
- plastic_bottle_cap: 8.23% of 1361 instances
- straw: 5.44% of 680 instances
- soft_float: 5.44% of 1159 instances

## 2. Full-dataset duplicate and burst detection

Scanned 15127 images, 0 unreadable.

### Perceptual-hash connected components

| Hamming threshold | non-singleton clusters | images in clusters | % of dataset |
|---:|---:|---:|---:|
| 5 | 40 | 87 | 0.58% |
| 8 | 94 | 390 | 2.58% |
| 10 | 167 | 1001 | 6.62% |
| 12 | 338 | 2554 | 16.88% |

**Top 10 largest clusters at threshold 5:**
- size 4: ['136421a955e49df5.jpg', '325fb4adbd0e7ec6.jpg', '4cd5171851f8aa42.jpg', 'ee5b2d71f39ebea4.jpg']
- size 4: ['4472f38521cd429d.jpg', '97fe6386c213d2b5.jpg', 'b5470ec0c5325381.jpg', 'da91f178a6239dee.jpg']
- size 4: ['ed2022fcaa14e2b4.jpg', 'edc40a804a958de6.jpg', 'edd66cf17f729351.jpg', 'fb46e78374dbbb21.jpg']
- size 3: ['2a548df2e06bf0be.jpg', '441d221bc97f50c9.jpg', '8f2816fb2798d314.jpg']
- size 2: ['03c0a9341087e49c.jpg', '1ca13eed285df17b.jpg']
- size 2: ['081f984ffd41ccc2.jpg', '4e495b1523fb0d06.jpg']
- size 2: ['0c526b5a2b8cd149.jpg', '78889c674936fe24.jpg']
- size 2: ['103544200510c974.jpg', '7e7a997031a3c863.jpg']
- size 2: ['179204dd8f9b4bc9.jpg', '45d6825b562e2cbf.jpg']
- size 2: ['17dd2a3ef217ef4a.jpg', '5c0a4c9c9beb3117.jpg']

**Top 10 largest clusters at threshold 8:**
- size 131: ['076a0447fe1cb0ab.jpg', '099458a50c02cfdb.jpg', '10fd80299bd7f3ea.jpg', '12647130098c69ec.jpg', '136421a955e49df5.jpg', '14754ae506d50ee9.jpg', '149e82d947949c2d.jpg', '14fb4c12f49f74f6.jpg', '151269bba6684467.jpg', '1af00fa2ef477959.jpg', '1fb66dad9d7fef97.jpg', '20c80aed86546def.jpg', '216d3eb96994853c.jpg', '21aa0225e45a7df2.jpg', '24fd4e91a08875c1.jpg', '255938a80fb66794.jpg', '260e20b600444f76.jpg', '2766d0f030b22447.jpg', '2beea6f692800907.jpg', '2bf8adb982cf290e.jpg', '2df28f4965ccf670.jpg', '2e7ce37f731ce1bc.jpg', '306f23386622f177.jpg', '31bc225e42311603.jpg', '325fb4adbd0e7ec6.jpg', '33061c9f904f0560.jpg', '342ef790b44d24bd.jpg', '359633892c5d5a8a.jpg', '36faa016776a0214.jpg', '3856fca9879bc950.jpg', '3f502f6881072929.jpg', '41c0234667b98262.jpg', '433f88e4a82c9b74.jpg', '4472f38521cd429d.jpg', '485882a1328536e6.jpg', '498d5ecedc02f797.jpg', '4cd5171851f8aa42.jpg', '4dd981e4f53e5e7b.jpg', '4e91b432753f4cc8.jpg', '532c557fe5f9083e.jpg', '558ac9c8a71e8f5c.jpg', '5643017f18e22027.jpg', '56acc53e305436e6.jpg', '570bb4d1dad25797.jpg', '5bc56de197eb4de7.jpg', '5bd1b86e06c14ab9.jpg', '5e106ee3f3e6118f.jpg', '6044618174358b1f.jpg', '605bba979a091437.jpg', '610755af5ebb681e.jpg', '63359b4cd0ac2ef4.jpg', '668e26ff54b59da9.jpg', '67c12ff53555a0b2.jpg', '68155bd42193d4d6.jpg', '6ab323be1d48e696.jpg', '6e0bf60096a9d734.jpg', '6e59714248f130a5.jpg', '6fe91a764cf91b00.jpg', '711a548aee4aed68.jpg', '721c2028d60fa3ac.jpg', '7a540b05180f256c.jpg', '7c2c098ef57905a0.jpg', '82c9c78d701a8a6a.jpg', '86f617abc56543e8.jpg', '8a8d9270e3fec2fe.jpg', '8b8ebc18b57b796e.jpg', '8f0ce0f591c97747.jpg', '8f75712af1f0c465.jpg', '90026f9c344eebfc.jpg', '97f37f6c608a9b93.jpg', '97fe6386c213d2b5.jpg', '987c041b07508c27.jpg', '99d1171cdb84f2af.jpg', '9c7adac16cb936e5.jpg', '9cc3c459e947d898.jpg', '9d3aadc80caf2d8e.jpg', '9f0740fd5350c313.jpg', 'a3a50bb9c1249d8c.jpg', 'a7bf66f53dca6d37.jpg', 'a7d76ca9f21d7503.jpg', 'aab79b580e285490.jpg', 'abdf332be9fa5e6f.jpg', 'ac0a33576514d53a.jpg', 'b26040f48bb61168.jpg', 'b4e994641948efe7.jpg', 'b5470ec0c5325381.jpg', 'b7666c439eee3e21.jpg', 'bacc1b6fb98a06d6.jpg', 'bb579f00428db6b3.jpg', 'bcf88a2e5bc56410.jpg', 'be9509c124f4bfe8.jpg', 'c0597a0a3cc1bdfa.jpg', 'c11aaafee1ee6d81.jpg', 'c241f1a97bae3075.jpg', 'c2d81e246666e0a5.jpg', 'c7df5cc5219d7340.jpg', 'c8849a40ff1bb003.jpg', 'cb9bb42d0ba1405b.jpg', 'cf520f5f2468952b.jpg', 'cff43ffd92c7ce17.jpg', 'd3e7bbe19cb73b1f.jpg', 'd671dea5f485b695.jpg', 'd88c2dd6019920f2.jpg', 'da7e8103e103735d.jpg', 'da91f178a6239dee.jpg', 'daf5c34f24a04ac4.jpg', 'dc59c186661ad4e2.jpg', 'dced6297e849b33e.jpg', 'dd68e6af037ae526.jpg', 'e0a60ef10007f9dc.jpg', 'ed2022fcaa14e2b4.jpg', 'ed6abcc93b3a3a6f.jpg', 'ed90e3f2761f6d40.jpg', 'edc40a804a958de6.jpg', 'edd66cf17f729351.jpg', 'ee5b2d71f39ebea4.jpg', 'f02eb9c508ee2341.jpg', 'f2a81c19dbcf660c.jpg', 'f3d42a401b5055d7.jpg', 'f3f532c843e67707.jpg', 'f55cda5dab959a10.jpg', 'f6238da04445840f.jpg', 'f89af3b7682fdedb.jpg', 'f8d54e63c186dd4d.jpg', 'f8dfc039a59c1ae7.jpg', 'f9c4dc45c5936359.jpg', 'fb34ea2a6878d83f.jpg', 'fb46e78374dbbb21.jpg', 'fe2bdd1f6fe54513.jpg', 'ff1037c13eca9da4.jpg', 'ffd454742a2d6e55.jpg']
- size 31: ['03c0a9341087e49c.jpg', '1c084ba9477d2120.jpg', '1ca13eed285df17b.jpg', '311df3110f26df19.jpg', '32540ee967c8c726.jpg', '36b481bbd8b2331f.jpg', '43bbc51836326582.jpg', '46c0961e82276099.jpg', '4702affe4c6c9f6d.jpg', '58e2069846ab373f.jpg', '5a9e97caef0a3d0c.jpg', '5cf4b9114bba2ee2.jpg', '63525e8981b8852d.jpg', '6fbcf05f3992dbad.jpg', '72fbfeca51d3a4e4.jpg', '88ed36f0cf57a42c.jpg', '89809113126588fb.jpg', '8abd0a9b9a49c50e.jpg', '8b6f002db100ee9d.jpg', '9a6d1ccf1357231c.jpg', '9d204814d785f3e8.jpg', 'a0e445ed6960ed69.jpg', 'b1baf84c7e5897d1.jpg', 'b41c1e674ee76f63.jpg', 'bbcb2ccd7d688b56.jpg', 'cb9807710f66b025.jpg', 'd61ab380dc42f97f.jpg', 'd9602361dbc557f3.jpg', 'df8b0cda3d2b7610.jpg', 'e3c26cd26a4f5f75.jpg', 'f775d3aae39937c6.jpg']
- size 19: ['0f739fb5efca948a.jpg', '11ec44d57a6b0c56.jpg', '2a548df2e06bf0be.jpg', '2e66d39d6fb3fae8.jpg', '441d221bc97f50c9.jpg', '47e56e1f5c992bba.jpg', '63f9e467af9e443d.jpg', '74fe72f0985c4669.jpg', '7f515f41a7daa55c.jpg', '7fddba8150d5159d.jpg', '83ae1ada1b990db2.jpg', '8f2816fb2798d314.jpg', '97845b6e6f166214.jpg', '97d24310afe9f69e.jpg', 'bbe781f5d527fb91.jpg', 'c977b2a33dd417b0.jpg', 'ce915bedab86e1fb.jpg', 'e5a55d48e10bfc7d.jpg', 'e5d19ba23a60a2b0.jpg']
- size 13: ['03779b96b07c6e54.jpg', '0ef4eaeedc1768fe.jpg', '1f464b7dfa3a680d.jpg', '2dc74a9690a9c517.jpg', '5662bc075961eac9.jpg', '58d8b82cbefd1da3.jpg', '627ea549f5b1de49.jpg', '8378cd7c7e9bec5b.jpg', '8e79484090008dfa.jpg', 'b4499e3e3fcec20a.jpg', 'c03475759e6c5b85.jpg', 'c40feb3dfb389b4e.jpg', 'f2489f3847e3caf3.jpg']
- size 8: ['17e62df7df52d87b.jpg', '3bfc10329c4d6f61.jpg', '58f950641105602b.jpg', '80c0081e95340086.jpg', '9ede07bded369036.jpg', 'b40414aa958d26b8.jpg', 'befb77a6c4bba10e.jpg', 'cb5edefb387e7f8e.jpg']
- size 4: ['2382633677e759f1.jpg', '7d8dc58596a9ab8a.jpg', '8819244a08712d0b.jpg', '90a8a33fe95edc58.jpg']
- size 3: ['06835442eb0d3f4d.jpg', '65c02bd04119c5d9.jpg', 'cb426c07ef69486d.jpg']
- size 3: ['08bba2c56009f54d.jpg', '52ac4e6ae8eba80b.jpg', 'cb791497f1d0a33e.jpg']
- size 3: ['11d96b4bcb5f9afa.jpg', 'b0ed44465389d3dd.jpg', 'ca8caf5fcb6ec178.jpg']
- size 3: ['1487a359d78c38be.jpg', '481d69d26b0d4c40.jpg', 'b8c161b3faa84c78.jpg']

**Top 10 largest clusters at threshold 10:**
- size 627: ['007fa619278dbbb9.jpg', '012784a220a467aa.jpg', '015a6418b1e689f5.jpg', '019cfc8c20056bbb.jpg', '01a9714cad78df3c.jpg', '0321a3545bc8bfe8.jpg', '03779b96b07c6e54.jpg', '03c0a9341087e49c.jpg', '03ef7939e0082ee4.jpg', '048e66e0dd23db6b.jpg', '058d5022f6b863b2.jpg', '06835442eb0d3f4d.jpg', '06d22851399c696f.jpg', '07557c78d9c3c899.jpg', '076a0447fe1cb0ab.jpg', '08bba2c56009f54d.jpg', '099458a50c02cfdb.jpg', '0a20bc5fa9da534c.jpg', '0a6488c25d809547.jpg', '0a665f2b0fe1c087.jpg', '0b03c5d9fc27d46d.jpg', '0b38d36edd0c46d4.jpg', '0b4f46f6e85941f4.jpg', '0c1a5b695d013131.jpg', '0d1be09be9fa355b.jpg', '0d272bc0876c9cee.jpg', '0e415d2724cef686.jpg', '0e5675168cdadf0f.jpg', '0e81f11efa638c4d.jpg', '0e9b7316a0a35df6.jpg', '0ee4e08dbe27a397.jpg', '0ef4eaeedc1768fe.jpg', '0f66d2094cadf30e.jpg', '0f6d113fbad4fee3.jpg', '0f739fb5efca948a.jpg', '0f842200a96e4ad9.jpg', '103d237968a38313.jpg', '103fd155d4ad39cc.jpg', '10fd80299bd7f3ea.jpg', '11d96b4bcb5f9afa.jpg', '11ec44d57a6b0c56.jpg', '12647130098c69ec.jpg', '1288089eb3c18128.jpg', '136421a955e49df5.jpg', '146b70f6643f90bb.jpg', '146c1da6ba88c7df.jpg', '14754ae506d50ee9.jpg', '1487a359d78c38be.jpg', '149e82d947949c2d.jpg', '14b9140515e26a56.jpg', '14fb4c12f49f74f6.jpg', '151269bba6684467.jpg', '15300dc453efad11.jpg', '159839b7e8304c45.jpg', '16682126a27d2f80.jpg', '16b64ae527f35aad.jpg', '16e975731f4a04c4.jpg', '17218b706e3a5e46.jpg', '17e62df7df52d87b.jpg', '183bbb130f385068.jpg', '1909ee7d7034bf4f.jpg', '193042a663516bcf.jpg', '19720c783a144902.jpg', '1977691bf316bb0f.jpg', '1a5e40186e35a613.jpg', '1af00fa2ef477959.jpg', '1b4149879692b7b1.jpg', '1c084ba9477d2120.jpg', '1ca13eed285df17b.jpg', '1ca5c0939d97c894.jpg', '1d0d5782ec3c1a8b.jpg', '1e14b0eec1be6e90.jpg', '1f464b7dfa3a680d.jpg', '1fb66dad9d7fef97.jpg', '203295f176399bea.jpg', '20a4a618a80f3d08.jpg', '20c80aed86546def.jpg', '20ded25aa7f68f9b.jpg', '20ee4851eb10525e.jpg', '212a6a49a399fc2d.jpg', '216d3eb96994853c.jpg', '21aa0225e45a7df2.jpg', '2310768bd0a58fb3.jpg', '237bfac0b10ca5e3.jpg', '2382633677e759f1.jpg', '2397fccae7c1ea07.jpg', '23e51fea2fffc325.jpg', '240018475cebef8b.jpg', '24c2879c8b6b2ae0.jpg', '24fd4e91a08875c1.jpg', '255938a80fb66794.jpg', '260e20b600444f76.jpg', '2667b41b832319e9.jpg', '274b03ec323e602d.jpg', '2766d0f030b22447.jpg', '2a548df2e06bf0be.jpg', '2a79d32c2aec9910.jpg', '2beea6f692800907.jpg', '2bf8adb982cf290e.jpg', '2c0d9bf9dbdd03db.jpg', '2c707b92059bd4b8.jpg', '2dc74a9690a9c517.jpg', '2df28f4965ccf670.jpg', '2e545e2e1dee5c1c.jpg', '2e66d39d6fb3fae8.jpg', '2e7ce37f731ce1bc.jpg', '2e86cea97ce3acdf.jpg', '2ee03b53458c55d2.jpg', '2f312935b5cfa8b5.jpg', '306f23386622f177.jpg', '30b0f418dc325f82.jpg', '311df3110f26df19.jpg', '316afbc05b4619c7.jpg', '31bc225e42311603.jpg', '32540ee967c8c726.jpg', '325e471e3ad6f3ba.jpg', '325fb4adbd0e7ec6.jpg', '326e17c64b6828ea.jpg', '33061c9f904f0560.jpg', '342ef790b44d24bd.jpg', '3482b720ce6d162d.jpg', '3518e041f274b0b6.jpg', '352ece5b20788901.jpg', '359633892c5d5a8a.jpg', '36b481bbd8b2331f.jpg', '36faa016776a0214.jpg', '3717a78b9668c56f.jpg', '3748542fed137823.jpg', '3856fca9879bc950.jpg', '385f99007a28433e.jpg', '38f3d5205efb5344.jpg', '3aa7c134fed1ded5.jpg', '3bfc10329c4d6f61.jpg', '3c15d4f650269481.jpg', '3e64838e6ed55e7d.jpg', '3e8139feb3a24914.jpg', '3efc0cbdf8d6fb0f.jpg', '3f2e9386e58d70c1.jpg', '3f502f6881072929.jpg', '415e01bdec3e59f6.jpg', '418b0b8027f3a02a.jpg', '41a08fd3dce76310.jpg', '41c0234667b98262.jpg', '4275239d6674433e.jpg', '427bee7490c57850.jpg', '428f0f14c6426265.jpg', '433f88e4a82c9b74.jpg', '43820088bf075717.jpg', '43bbc51836326582.jpg', '43c641b330c84e11.jpg', '43dbd91edd07fd2d.jpg', '441d221bc97f50c9.jpg', '4472f38521cd429d.jpg', '44c7a435eac82899.jpg', '44dec183021047b5.jpg', '460ecb4998898aab.jpg', '4635ce48434c85b4.jpg', '46c0961e82276099.jpg', '46c66a8a4799865b.jpg', '46ee7d25f058c504.jpg', '4702affe4c6c9f6d.jpg', '477781f56bedd430.jpg', '47e56e1f5c992bba.jpg', '481d69d26b0d4c40.jpg', '485882a1328536e6.jpg', '4873e39772285d17.jpg', '48da32658651c0a6.jpg', '48f42b173fd5bec5.jpg', '491435e2079d109b.jpg', '495a2dd12c4f042d.jpg', '4979f25a43e3b8e7.jpg', '498d5ecedc02f797.jpg', '49a4d2b37a15c63c.jpg', '49ede0873f957ea6.jpg', '4acc23c5b2841f27.jpg', '4b3c673e914348cb.jpg', '4c2d1e94c05171f0.jpg', '4c2d7840f9d619a9.jpg', '4c6102dde941f718.jpg', '4cd5171851f8aa42.jpg', '4d66fd6a2f5c9646.jpg', '4d690b565e1aeef7.jpg', '4d8ef7f71e060343.jpg', '4dd981e4f53e5e7b.jpg', '4ddd2064da3ceef4.jpg', '4dde44905ec08ca6.jpg', '4e0a917ef69b6100.jpg', '4e91b432753f4cc8.jpg', '4f16a097b72f8d07.jpg', '507ead56e6f098ff.jpg', '508a7f70d6938628.jpg', '51012e59bee7d2de.jpg', '517014fdd94464c2.jpg', '52ac4e6ae8eba80b.jpg', '532c42e71a05c126.jpg', '532c557fe5f9083e.jpg', '53aa7210e687ab5e.jpg', '540febc525ea2c0d.jpg', '54570fa536c33eee.jpg', '54c0c67ee9b1c15c.jpg', '558ac9c8a71e8f5c.jpg', '563b8e45e02b7c29.jpg', '5643017f18e22027.jpg', '5662bc075961eac9.jpg', '56acc53e305436e6.jpg', '570bb4d1dad25797.jpg', '573de8676f44b12e.jpg', '576f85f3d1cdd26d.jpg', '57f2fc2edfa97d86.jpg', '582f227f38b14736.jpg', '58b2f400bfd71100.jpg', '58d8b82cbefd1da3.jpg', '58e2069846ab373f.jpg', '58f950641105602b.jpg', '5901e5d33be21ff9.jpg', '598c4f5b35a71231.jpg', '59a613fcd4181e51.jpg', '59f81e3724a18050.jpg', '5a79449bdfe4ff1f.jpg', '5a9c89f994d41dcd.jpg', '5a9e97caef0a3d0c.jpg', '5a9fdbe08a9a02f8.jpg', '5b3824d6cade02b3.jpg', '5bc56de197eb4de7.jpg', '5bd1b86e06c14ab9.jpg', '5be6e7deed02dc0a.jpg', '5c812b5bfb607272.jpg', '5ce531de775a69d9.jpg', '5cf4b9114bba2ee2.jpg', '5d54888dcb10ce48.jpg', '5dc0139e472f0459.jpg', '5dca763a22592e4e.jpg', '5e106ee3f3e6118f.jpg', '5e19377fd0135e27.jpg', '5e222d0012e44673.jpg', '5e29ea2835490537.jpg', '5ea4e8c5f1148ddb.jpg', '6044618174358b1f.jpg', '605bba979a091437.jpg', '60b8adbf1f042bb4.jpg', '610755af5ebb681e.jpg', '6177bb7f38878082.jpg', '621c40fcb4346929.jpg', '627ea549f5b1de49.jpg', '63359b4cd0ac2ef4.jpg', '63365c2b207cb0f9.jpg', '63525e8981b8852d.jpg', '63e88736ef7d0271.jpg', '63f9e467af9e443d.jpg', '648324d88d8f073d.jpg', '64bbc1e8e80866e4.jpg', '65182ee9d923d2ba.jpg', '65267b11f3476966.jpg', '6528e18ea1d0b5db.jpg', '65561b04358dc4f6.jpg', '65b312c09f3d2a6d.jpg', '65c02bd04119c5d9.jpg', '668e26ff54b59da9.jpg', '670267fe267296f1.jpg', '6702f16fbf71d437.jpg', '674543b90ec1989e.jpg', '67c12ff53555a0b2.jpg', '68155bd42193d4d6.jpg', '68208807054db149.jpg', '687113218bb4e0b7.jpg', '6918133c025d7671.jpg', '691a209e5eaaf839.jpg', '699961f40b27b7c8.jpg', '69abf0d3e332ddd6.jpg', '6a60dcaa2deb0840.jpg', '6a8f726e7638ba18.jpg', '6ab323be1d48e696.jpg', '6b7c3d7ce37d0ea7.jpg', '6c0bfcb4a58c05f6.jpg', '6dfb404c8fb48c81.jpg', '6e0bf60096a9d734.jpg', '6e4ba2c0de3e1e1c.jpg', '6e59714248f130a5.jpg', '6e60ef1a377ba2f0.jpg', '6e71b31a82677976.jpg', '6ee3f9522fd8880b.jpg', '6efb13df104797ed.jpg', '6fb6791f2bb581d2.jpg', '6fbcf05f3992dbad.jpg', '6fe91a764cf91b00.jpg', '711a548aee4aed68.jpg', '712290979985db5a.jpg', '712cc30dced43423.jpg', '721c2028d60fa3ac.jpg', '72887a23cdd710a4.jpg', '72fbfeca51d3a4e4.jpg', '72febd643fc14a95.jpg', '730d41760c00d6f0.jpg', '7357c82dd0de5f12.jpg', '73f73157ac66f9c0.jpg', '749b34f05f44d584.jpg', '74fe72f0985c4669.jpg', '75cd8c6fd8fc001a.jpg', '75d5c5c5de9e0f1c.jpg', '7617ea90f13ef0bc.jpg', '7641ffefe8385d25.jpg', '76ac8a933c306fe2.jpg', '7707b6d308e7ccc8.jpg', '774145f3d054c708.jpg', '7821c765f4c029be.jpg', '789397cad867116e.jpg', '78b773e7737ae854.jpg', '78f2af4d015a9846.jpg', '793ff7ba4f3c512a.jpg', '796a8d13b89173df.jpg', '7a127d8832c3c257.jpg', '7a540b05180f256c.jpg', '7acf3b153a1fc659.jpg', '7b707be148e9b932.jpg', '7c2c098ef57905a0.jpg', '7c61281660f4bbc4.jpg', '7cb09d24eded8fe2.jpg', '7d7b10d5a970bf46.jpg', '7d8dc58596a9ab8a.jpg', '7dd0e4870c239f44.jpg', '7e7ac6b73472f9e7.jpg', '7eb96b2ff8f6196f.jpg', '7f476e4c51b434a9.jpg', '7f515f41a7daa55c.jpg', '7fddba8150d5159d.jpg', '80aa1cfafd90f7f2.jpg', '80c0081e95340086.jpg', '81eaa18eb24babac.jpg', '825fcc1297944eaa.jpg', '82c9c78d701a8a6a.jpg', '8378cd7c7e9bec5b.jpg', '83ae1ada1b990db2.jpg', '83c5d181f10ad4a5.jpg', '85515124919b78e9.jpg', '85e2caf4b7809c30.jpg', '85f81cccf5baec13.jpg', '86f617abc56543e8.jpg', '875dc64b439fe6d3.jpg', '87f34cfe231b60ef.jpg', '880a33612978140d.jpg', '8819244a08712d0b.jpg', '88ed36f0cf57a42c.jpg', '88fe526be72b78c2.jpg', '893fe54aed8abbe7.jpg', '89809113126588fb.jpg', '89ab2adfc70ed8d8.jpg', '8a3e57d5a2be0e1c.jpg', '8a4252669b3db045.jpg', '8a882a7e304df2ab.jpg', '8a8d9270e3fec2fe.jpg', '8abd0a9b9a49c50e.jpg', '8aef439067910bd8.jpg', '8b1c98e0ae616ed2.jpg', '8b6f002db100ee9d.jpg', '8b8ebc18b57b796e.jpg', '8ce6472b80af5b60.jpg', '8cef54ddf9abf93e.jpg', '8d7701fcb46654a8.jpg', '8e4423d08c6c0844.jpg', '8e79484090008dfa.jpg', '8f0ce0f591c97747.jpg', '8f2816fb2798d314.jpg', '8f6604ab69661553.jpg', '8f75712af1f0c465.jpg', '8fbb75b05773cf0f.jpg', '90026f9c344eebfc.jpg', '90373867de496754.jpg', '905ebfba6b9eef16.jpg', '90a8a33fe95edc58.jpg', '90fa216f831ae608.jpg', '912461cda544a4f1.jpg', '912c718b40d82576.jpg', '9130c95d09d33dba.jpg', '9229e921ed901a6e.jpg', '92d7e986b5168646.jpg', '949ded6dde8da730.jpg', '9561d35fc59aa0ae.jpg', '963f2ac906c08587.jpg', '96c19d0f91a67ec0.jpg', '97474699271c3e26.jpg', '97845b6e6f166214.jpg', '97bfc59af9d8e9ee.jpg', '97d24310afe9f69e.jpg', '97f37f6c608a9b93.jpg', '97fe6386c213d2b5.jpg', '980904400c9c7432.jpg', '987c041b07508c27.jpg', '98e98c63696cc9e0.jpg', '999ab9cf014e7f50.jpg', '99b1b111dbf8f6c1.jpg', '99c4093903d7370b.jpg', '99d1171cdb84f2af.jpg', '9a6d1ccf1357231c.jpg', '9abef0ee2b91bb5a.jpg', '9aea2910d4e37d4e.jpg', '9af8cd2dc23b8827.jpg', '9bbd772dbde8b314.jpg', '9bfb344146e2d605.jpg', '9c1d577547b54a09.jpg', '9c7adac16cb936e5.jpg', '9cafee2202a75b23.jpg', '9cc3c459e947d898.jpg', '9ccd06ca49fbbd24.jpg', '9d142f5cb092749a.jpg', '9d204814d785f3e8.jpg', '9d3aadc80caf2d8e.jpg', '9e44634fda000c41.jpg', '9ede07bded369036.jpg', '9efe4c8e45ed6389.jpg', '9f0740fd5350c313.jpg', 'a00b89a8d35aa107.jpg', 'a0e445ed6960ed69.jpg', 'a189f799dfc51fd1.jpg', 'a35c60a21200fa76.jpg', 'a3a50bb9c1249d8c.jpg', 'a49b958acef595e1.jpg', 'a6da0c2c2d501b8f.jpg', 'a7bf66f53dca6d37.jpg', 'a7d76ca9f21d7503.jpg', 'a7eb858c22774dbd.jpg', 'a85be2eecc82784f.jpg', 'a91546da98a6a698.jpg', 'a96f057bbac595e1.jpg', 'aa6249c28d2f7177.jpg', 'aab79b580e285490.jpg', 'aaf724b611c7027f.jpg', 'ab1260c28ae80b1f.jpg', 'abdf332be9fa5e6f.jpg', 'ac0a33576514d53a.jpg', 'ac348b1a029bd367.jpg', 'ac3c71da439a2a72.jpg', 'ac70fc66165da5e4.jpg', 'adba49055906bc64.jpg', 'addc5fd9092fcc23.jpg', 'aec1bc228dc5df04.jpg', 'aef264ee90fe237c.jpg', 'af58252749f92990.jpg', 'af6df2fb3548f732.jpg', 'b08fc69ead100a25.jpeg', 'b0ed44465389d3dd.jpg', 'b12e23774d99795f.jpg', 'b1baf84c7e5897d1.jpg', 'b1dcd0a156ee58eb.jpg', 'b26040f48bb61168.jpg', 'b3774070bcbf3586.jpg', 'b3b7f9219e4db22e.jpg', 'b40414aa958d26b8.jpg', 'b41c1e674ee76f63.jpg', 'b4499e3e3fcec20a.jpg', 'b4e994641948efe7.jpg', 'b4eb6ecebe782fb8.jpg', 'b5470ec0c5325381.jpg', 'b7666c439eee3e21.jpg', 'b8c161b3faa84c78.jpg', 'b953d4b530d2648c.jpg', 'ba3027fff77eced6.jpg', 'ba76d6194ba5db71.jpg', 'bacc1b6fb98a06d6.jpg', 'bb579f00428db6b3.jpg', 'bb7f5c8043e55c33.jpg', 'bbcb2ccd7d688b56.jpg', 'bbda7387ddf0b546.jpg', 'bbe781f5d527fb91.jpg', 'bc617f46abd6cdc4.jpg', 'bcf88a2e5bc56410.jpg', 'bd60f8f8b721f357.jpg', 'bdb617f21593e91e.jpg', 'be22e5b93d972830.jpg', 'be9509c124f4bfe8.jpg', 'beae7baaf3cb61ef.jpg', 'befb77a6c4bba10e.jpg', 'bfccce440314b6b2.jpg', 'c03475759e6c5b85.jpg', 'c0597a0a3cc1bdfa.jpg', 'c11aaafee1ee6d81.jpg', 'c18ca29a206e92fd.jpg', 'c241f1a97bae3075.jpg', 'c2ad4213ca285b77.jpg', 'c2af4bce67db0c1a.jpg', 'c2d81e246666e0a5.jpg', 'c40feb3dfb389b4e.jpg', 'c5bf6d4d045bd7b2.jpg', 'c636814286b9a8ca.jpg', 'c7df5cc5219d7340.jpg', 'c8849a40ff1bb003.jpg', 'c890caa4f6237893.jpg', 'c89d69e9aa367aaa.jpg', 'c977b2a33dd417b0.jpg', 'c9a3d837005a6215.jpg', 'ca8171ceaac0f832.jpg', 'ca8caf5fcb6ec178.jpg', 'cab3086f1ad0d4d9.jpg', 'cb22763d2fa34d30.jpg', 'cb426c07ef69486d.jpg', 'cb5c8911b79c15c2.jpg', 'cb5edefb387e7f8e.jpg', 'cb791497f1d0a33e.jpg', 'cb9807710f66b025.jpg', 'cb9bb42d0ba1405b.jpg', 'cbca425e8fd4f3ce.jpg', 'cc29a348951477d8.jpg', 'cd10cb22ce2f133a.jpg', 'ce1b6dc3118a8cc1.jpg', 'ce915bedab86e1fb.jpg', 'cf520f5f2468952b.jpg', 'cff43ffd92c7ce17.jpg', 'd1c6e452f792031b.jpg', 'd1e9514ee2f7c583.jpg', 'd2664c07eafe634c.jpg', 'd2df7915457079d1.jpg', 'd3a72c2758e6cc24.jpg', 'd3b5acbc9149e943.jpg', 'd3e7bbe19cb73b1f.jpg', 'd53a06ca667c299e.jpg', 'd56993b31e5f569b.jpg', 'd6187825ef3e8b8a.jpg', 'd61ab380dc42f97f.jpg', 'd671dea5f485b695.jpg', 'd6a7bee0e22813fc.jpg', 'd6d483f16efcfb2f.jpg', 'd78b535da1a63aa8.jpg', 'd7945275aebcff95.jpg', 'd7da633b35f964c1.jpg', 'd836042649d4b08b.jpg', 'd88c2dd6019920f2.jpg', 'd949545b3a101821.jpg', 'd9602361dbc557f3.jpg', 'da01093de5075be1.jpg', 'da6ea4a59822cef5.jpg', 'da7e8103e103735d.jpg', 'da91f178a6239dee.jpg', 'daf5c34f24a04ac4.jpg', 'db12425fb93ac99c.jpg', 'db4835a419294cec.jpg', 'db6a7aa626f24522.jpg', 'dc59c186661ad4e2.jpg', 'dc653508c661a4c7.jpg', 'dced6297e849b33e.jpg', 'dd321f1642b7859e.jpg', 'dd50d319487cb38a.jpg', 'dd68e6af037ae526.jpg', 'de8153e5b8d9e8d0.jpg', 'dec147d69a8b64c2.jpg', 'df8b0cda3d2b7610.jpg', 'e0a60ef10007f9dc.jpg', 'e0ea7fe9744734e7.jpg', 'e1af6920e562da09.jpg', 'e241e7ae74c327f5.jpg', 'e3c26cd26a4f5f75.jpg', 'e3ede65d1f533f42.jpg', 'e4a9e32a06ac1fa4.jpg', 'e4e18bb025ba96e5.jpg', 'e4ecd24da0fbc75b.jpg', 'e5015f7be657b10a.jpg', 'e5288d8bdf3f9444.jpg', 'e53c85bc7b249927.jpg', 'e553575efd97ab1d.jpg', 'e5a55d48e10bfc7d.jpg', 'e5c1c4fd17a0177c.jpg', 'e5d19ba23a60a2b0.jpg', 'e6ea45734036579e.jpg', 'e7fd549f5f200c84.jpg', 'e82dee103d8513f2.jpg', 'e9f71c88e55ad4b7.jpg', 'ea9a29e52a6614f5.jpg', 'eaf1c06a349d12a7.jpg', 'eb41109473a65658.jpg', 'ec6bb606bb0abb1a.jpg', 'ed1ef2f6a43954d9.jpg', 'ed2022fcaa14e2b4.jpg', 'ed6abcc93b3a3a6f.jpg', 'ed8c9da3f6bf5d52.jpg', 'ed90e3f2761f6d40.jpg', 'edc40a804a958de6.jpg', 'edd66cf17f729351.jpg', 'ee31853b0b52082f.jpg', 'ee4636255e344589.jpg', 'ee5b2d71f39ebea4.jpg', 'ee704f3a7259b216.jpg', 'ef206ed61875c6fc.jpg', 'eff03c946c531dd1.jpg', 'f02eb9c508ee2341.jpg', 'f12d0444e0b83862.jpg', 'f1d77028b0c1cccd.jpg', 'f2489f3847e3caf3.jpg', 'f251bb864c946c15.jpg', 'f2a81c19dbcf660c.jpg', 'f3d42a401b5055d7.jpg', 'f3f532c843e67707.jpg', 'f4c711c506114167.jpg', 'f4cfcca00ecab409.jpg', 'f55cda5dab959a10.jpg', 'f566cb38d3cc95f1.jpg', 'f5ae8de5152d879b.jpg', 'f6238da04445840f.jpg', 'f66fc92d4b874400.jpg', 'f775d3aae39937c6.jpg', 'f7a6c962c3c5a802.jpg', 'f7adc18ed221f17b.jpg', 'f7c77ce3aab256cf.jpg', 'f7d4402e3d90e7d9.jpg', 'f821f277627ff528.jpg', 'f89af3b7682fdedb.jpg', 'f8ceada257556834.jpg', 'f8d54e63c186dd4d.jpg', 'f8dfc039a59c1ae7.jpg', 'f9c4dc45c5936359.jpg', 'f9f7318d051c388b.jpg', 'faf0d68079bf4961.jpg', 'fb34ea2a6878d83f.jpg', 'fb46e78374dbbb21.jpg', 'fb4eedf2ae79b33c.jpg', 'fbdddb929c77aa65.jpg', 'fc99ad2e306e5de3.jpg', 'fcbc8c079064f93c.jpg', 'fcfc5ad7eed0fe7b.jpg', 'fd0d7e1365cdd378.jpg', 'fd85a7d00f4a9a68.jpg', 'fdd47523e0c23e8a.jpg', 'fe26170f4f5b37ee.jpg', 'fe2bdd1f6fe54513.jpg', 'fe467add9b352b5a.jpg', 'ff1037c13eca9da4.jpg', 'ff433445f5d6e93e.jpg', 'ffcbd9e75d12d751.jpg', 'ffd454742a2d6e55.jpg', 'ffd93746c473dbec.jpg']
- size 8: ['61b78ea991e1cacc.jpg', '762e56ff5bfc28fb.jpg', '7924794011be0331.jpg', '82c7121145167961.jpg', 'a3ad76f9e785de7a.jpg', 'c877c2043039ed61.jpg', 'e8474ad76ebcb27d.jpg', 'fa60ef000370e804.jpg']
- size 6: ['45d67e419b44568d.jpg', '6f615ba282fafa95.jpg', '86b5323d8da38804.jpg', 'a73afbb5b2d0e7b8.jpg', 'ae4f33da6327bc48.jpg', 'e4ac4cb68e9f23eb.jpg']
- size 5: ['21750a1ee5aa9622.jpg', '7983aa2d4726e3b7.jpg', '79eab56a16bdd23f.jpg', '9717d4b8a6216bc0.jpg', 'ad841baf297326a1.jpg']
- size 4: ['00582468f369e846.jpg', '0548aba314616ba7.jpg', 'ccf90db81e92c1e5.jpg', 'e526c117cbc014f1.jpg']
- size 4: ['0bfde2733568e555.jpg', '77828f2f9861e812.jpg', 'dbd21981708c54a4.jpg', 'f848dd66a132f0a7.jpg']
- size 4: ['0e6ba33a2de25c1c.jpg', '548dd4ec9c264f59.jpg', '570d65261c528492.jpg', 'c31add5430b0aefd.jpg']
- size 4: ['2129b7ec0184e6d1.jpg', '3a59b75d92bb7cfd.jpg', 'b26ecc8e78945745.jpg', 'c01f013f2e7f7865.jpg']
- size 4: ['24dba880677626f3.jpg', '659f10da2ac9982e.jpg', 'b2ef09a184e9f2ce.jpg', 'e22bc6744d4de5b5.jpg']
- size 4: ['6122cfe1448ae6c4.jpg', '743ea572551136c6.jpg', 'a0807942ccf0b282.jpg', 'a6a5cd4ad69ac49a.jpg']

**Top 10 largest clusters at threshold 12:**
- size 1785: ['00582468f369e846.jpg', '007fa619278dbbb9.jpg', '00f3f1b944a05df3.jpg', '012784a220a467aa.jpg', '013b94fe20be1013.jpg', '015a6418b1e689f5.jpg', '019cfc8c20056bbb.jpg', '01a9714cad78df3c.jpg', '01b3114e89eb0c73.jpg', '01da6c193b1b296c.jpg', '01eac1d23d8cca0e.jpg', '01f408701ee5d4cc.jpg', '0228fbaf4d2c7a19.jpg', '022acf11ee679a76.jpg', '027ba0152614a37a.jpg', '029f4d68fa0cc5ee.jpg', '02ad87ea35b0bf81.jpg', '02e187c3e9623b55.jpg', '0321a3545bc8bfe8.jpg', '03779b96b07c6e54.jpg', '03c0a9341087e49c.jpg', '03ef7939e0082ee4.jpg', '042b9ae2aee83c4e.jpg', '042e1b3d6ef2c90e.jpg', '043f6410e1223b66.jpg', '048de071bbdc5e4e.jpg', '048e66e0dd23db6b.jpg', '04ce6d22171f5e51.jpg', '04e22a0137f66465.jpg', '04ed4cda177e49ea.jpg', '0510b0593ad4c87b.jpg', '051cb0afedc2267b.jpg', '0525318764be8af8.jpg', '0548aba314616ba7.jpg', '0565987e2cc66d0a.jpg', '058d5022f6b863b2.jpg', '05c46b12493a0cf7.jpg', '06835442eb0d3f4d.jpg', '06bc488b6b23d823.jpg', '06d22851399c696f.jpg', '06e0010fbcfdc3f1.jpg', '0716cc23a142f893.jpg', '07557c78d9c3c899.jpg', '076a0447fe1cb0ab.jpg', '07fb8ffd49d01adc.jpg', '0831f345c41f28a7.jpg', '0885e2cbe78076b1.jpg', '08a943c107da56b3.jpg', '08bba2c56009f54d.jpg', '08fb360f02576311.jpg', '099458a50c02cfdb.jpg', '0a05e5744d5292ef.jpg', '0a0fad3a32ecc793.jpg', '0a20bc5fa9da534c.jpg', '0a2e20509bde70aa.jpg', '0a367ecf9854c557.jpg', '0a38b2c2585cd557.jpg', '0a605614bde3b3c1.jpg', '0a6488c25d809547.jpg', '0a665f2b0fe1c087.jpg', '0aa764209353f088.jpg', '0abd3124941b80fb.jpg', '0ada473f5227687a.jpg', '0b03c5d9fc27d46d.jpg', '0b05e64a90320229.jpg', '0b38d36edd0c46d4.jpg', '0b4f46f6e85941f4.jpg', '0b5450df4d3a8043.jpg', '0b7ba14e5b475b7a.jpg', '0b7ee710f5077082.jpg', '0b9078ffe20801e6.jpg', '0b9a0011a5a25fff.jpg', '0bbad348ef3c1538.jpg', '0bfde2733568e555.jpg', '0c1a5b695d013131.jpg', '0c2194502de8da96.jpg', '0c34797c44ca1f56.jpg', '0c35a8c118b23827.jpg', '0c5bb8ade6c9e38f.jpg', '0ca9742606a030d8.jpg', '0cf32ccb170505d9.jpg', '0d1be09be9fa355b.jpg', '0d272bc0876c9cee.jpg', '0d411333ffd37f7e.jpg', '0d81028e9ce57ba9.jpg', '0d905cc5b8afa871.jpg', '0e415d2724cef686.jpg', '0e5675168cdadf0f.jpg', '0e6ba33a2de25c1c.jpg', '0e754af8de9beeaa.jpg', '0e81f11efa638c4d.jpg', '0e9b7316a0a35df6.jpg', '0eddc05d8a5560fa.jpg', '0ee4e08dbe27a397.jpg', '0ee8daa9b1285c8d.jpg', '0ef4eaeedc1768fe.jpg', '0f03a18b67046d78.jpg', '0f49acd233e05182.jpg', '0f66d2094cadf30e.jpg', '0f6d113fbad4fee3.jpg', '0f739fb5efca948a.jpg', '0f842200a96e4ad9.jpg', '0fce967d7e9bb44e.jpg', '0fe83b79fe8ed3ef.jpg', '103d237968a38313.jpg', '103fd155d4ad39cc.jpg', '10642d19e880a144.jpg', '10a27112a799d756.jpg', '10fd80299bd7f3ea.jpg', '11131e53334203e2.jpg', '1139acfebc9614c7.jpg', '113cfbed0a107238.jpg', '11d540c812805d03.jpg', '11d852cce5973ea8.jpg', '11d96b4bcb5f9afa.jpg', '11da8bcad1387d2d.jpg', '11dbc24e939318e5.jpg', '11ec44d57a6b0c56.jpg', '124dd257f33a3a19.jpg', '12647130098c69ec.jpg', '1268a67f878fedcc.jpg', '1270daca1f9eaf22.jpg', '12757bc56e2e5ac1.jpg', '12821e513f7cf1d7.jpg', '1288089eb3c18128.jpg', '12f52178c327af95.jpg', '136421a955e49df5.jpg', '1370669b61b1477c.jpg', '13ce30768dd0eec1.jpg', '1406f2280ef98662.jpg', '143d9b39dac2403c.jpg', '146b70f6643f90bb.jpg', '146c1da6ba88c7df.jpg', '14754ae506d50ee9.jpg', '1487a359d78c38be.jpg', '149e82d947949c2d.jpg', '14b9140515e26a56.jpg', '14e531bd788d0fd7.jpg', '14fb4c12f49f74f6.jpg', '14fddea285881b3f.jpg', '151269bba6684467.jpg', '15300dc453efad11.jpg', '1534b7b4d1eafa02.jpg', '1562ecc527aa4b6e.jpg', '15668df3a3389057.jpg', '156fc58aa1c4034d.jpg', '15980c4290b7a8ae.jpg', '159839b7e8304c45.jpg', '15c6731d953ffd5f.jpg', '15fc49b305b6c4b4.jpg', '16682126a27d2f80.jpg', '167b39eb983050e7.jpg', '1681d81df82075a2.jpg', '16998863401789c9.jpg', '16a4d6ea975246dd.jpg', '16b64ae527f35aad.jpg', '16db16617766dc0e.jpg', '16e975731f4a04c4.jpg', '17035f44def13b03.jpg', '17218b706e3a5e46.jpg', '177cd4652f9d02d2.jpg', '178805576968e464.jpg', '17b3a0f64c9e4db5.jpg', '17b55a6e86ad3348.jpg', '17e62df7df52d87b.jpg', '17f7bd3ad2293a53.jpg', '180e07dc8188dd33.jpg', '18111677bfe95040.jpg', '183ab815d901d058.jpg', '183bbb130f385068.jpg', '184fffc462c82069.jpg', '1862adc2785e1ce8.jpg', '186a9b51da9c951c.jpg', '18e17222dd6b1626.jpg', '1909ee7d7034bf4f.jpg', '191538f59274b6f8.jpg', '193042a663516bcf.jpg', '194c9e0b390b15b1.jpg', '19720c783a144902.jpg', '1977691bf316bb0f.jpg', '19c2d73a6ba33da9.jpg', '19fa1dd239449e7e.jpg', '1a422c93b9dc9544.jpg', '1a490cff06d2e36f.jpg', '1a5e40186e35a613.jpg', '1a9a32b388173a34.jpg', '1ab367f2488c36bc.jpg', '1abe3d71bd575332.jpg', '1ae976ec0980a654.jpg', '1af00fa2ef477959.jpg', '1b01032738da1ae0.jpg', '1b10418d6f0d7260.jpg', '1b4149879692b7b1.jpg', '1bddf7f479f0cd8f.jpg', '1c084ba9477d2120.jpg', '1c29951044ed4dc8.jpg', '1c3639a11a79fd3e.jpg', '1c3bb8cc4f61a8b0.jpg', '1c4742a0463ebc37.jpg', '1c4c292bfe965d21.jpg', '1c59988393d2d4ef.jpg', '1c91757ecf66b08e.jpg', '1ca13eed285df17b.jpg', '1ca5c0939d97c894.jpg', '1cd3437163a4ba06.jpg', '1d0d5782ec3c1a8b.jpg', '1d44a9e304d218c2.jpg', '1da03d87a6f1a5a3.jpg', '1db3cccc2804f6f7.jpg', '1dd4c93a34823983.jpg', '1e14a48bc287886c.jpg', '1e14b0eec1be6e90.jpg', '1e218aa0be2246aa.jpg', '1e37a39d43aa5814.jpg', '1e60df36cef1a428.jpg', '1ea80f1b580b51a4.jpg', '1f0c9f8231a12850.jpg', '1f464b7dfa3a680d.jpg', '1f827c45017b4590.jpg', '1f838e9e0440ead9.jpg', '1f89276be8a45daf.jpg', '1f9b3188ac5ae018.jpg', '1fa2b3774b3714ea.jpg', '1fb66dad9d7fef97.jpg', '1fb9a16b02dc0689.jpg', '203295f176399bea.jpg', '208b41c87b58e82c.jpg', '20a4a618a80f3d08.jpg', '20c80aed86546def.jpg', '20ded25aa7f68f9b.jpg', '20ee4851eb10525e.jpg', '21094dc603d4679e.jpg', '211df339eeec11d4.jpg', '2129b7ec0184e6d1.jpg', '212a6a49a399fc2d.jpg', '21376380b3d3a23f.jpg', '216d3eb96994853c.jpg', '21a82e5cbe34bac9.jpg', '21aa0225e45a7df2.jpg', '21e25fdfd488b304.jpg', '2252d36b0f51ef3c.jpg', '2286afd4ca377a03.jpg', '229183ce949e493d.jpg', '22d653c883e0718c.jpg', '22d897dfee5d57d1.jpg', '2310768bd0a58fb3.jpg', '237bfac0b10ca5e3.jpg', '2382633677e759f1.jpg', '238c73337b2f2202.jpg', '2397fccae7c1ea07.jpg', '23e51fea2fffc325.jpg', '23f0809c8688932f.jpg', '23fea074c9aea20e.jpg', '240018475cebef8b.jpg', '2401e5f25ddc6683.jpg', '243d3593c3898e8b.jpg', '245bae1f28423337.jpg', '24b119a6e122fb4e.jpg', '24c2879c8b6b2ae0.jpg', '24dba880677626f3.jpg', '24fd4e91a08875c1.jpg', '255938a80fb66794.jpg', '25c4b4e10518f630.jpg', '260e20b600444f76.jpg', '2667b41b832319e9.jpg', '26c2dcccfd70debb.jpg', '26f5a3384da1f942.jpg', '274b03ec323e602d.jpg', '274da10df2283f65.jpg', '2766d0f030b22447.jpg', '277b9e50ef26b3a5.jpg', '278a7a74f9283ce4.jpg', '27fc2fc6274954ac.jpg', '291f16dc78082254.jpg', '29316bcb433f4975.jpg', '298ecb53a8861d7e.jpg', '29a46b51d0e135cb.jpg', '29c7ca4e3ad9fec5.jpg', '2a548df2e06bf0be.jpg', '2a71e8ec064e2b00.jpg', '2a79d32c2aec9910.jpg', '2a7f6ea346509178.jpg', '2ab0142bb80ee7ff.jpg', '2ab20d8a3e3dec63.jpg', '2ac927cbd671ec8c.jpg', '2ae1efd5323b8517.jpg', '2b37faf936b4f7ce.jpg', '2b6028ce24b92d2e.jpg', '2b60dec0c9f28673.jpg', '2b718624f7305c53.jpg', '2bac432320eeec9b.jpg', '2bd9b4c7a1e701fc.jpg', '2beea6f692800907.jpg', '2bf8adb982cf290e.jpg', '2c0d9bf9dbdd03db.jpg', '2c16fe3fec571967.jpg', '2c1aca2194e69c0b.jpg', '2c707b92059bd4b8.jpg', '2ccd7c1677799e42.jpg', '2d09c899ff137328.jpg', '2d14acdbba4044dc.jpg', '2d241f60f1287b63.jpg', '2d3fa9a34ac933ae.jpg', '2d6c89517149b592.jpg', '2d713275217e4ae4.jpg', '2dc74a9690a9c517.jpg', '2dd7f39e51690046.jpg', '2df28f4965ccf670.jpg', '2df64e625f54df95.jpg', '2e23c03f68274a6f.jpg', '2e28e666db78d032.jpg', '2e4cd4ca2dba642b.jpg', '2e545e2e1dee5c1c.jpg', '2e66d39d6fb3fae8.jpg', '2e7ce37f731ce1bc.jpg', '2e86cea97ce3acdf.jpg', '2ee03b53458c55d2.jpg', '2efefdd57eeb7fbd.jpg', '2eff7112e48c8b81.jpg', '2effce7457b04120.jpg', '2f2d0b471549393e.jpg', '2f312935b5cfa8b5.jpg', '2f5fda69c9d41889.jpg', '2f60110db1bb8b31.jpg', '2f902676de08ef40.jpg', '2fb30f031094ad40.jpg', '3015d3aaefd20310.jpg', '3043eb8f66e6c5cc.jpg', '306f23386622f177.jpg', '3072a4fc3eef5869.jpg', '30b0f418dc325f82.jpg', '30ec6ba71870d841.jpg', '311df3110f26df19.jpg', '3126f88be347fbf7.jpg', '31613c98f8923574.jpg', '316afbc05b4619c7.jpg', '3179af32f1ec34a5.jpg', '318812642e134c1e.jpg', '319ec7e75100ef1b.jpg', '31a9f6f71b3e800c.jpg', '31bc225e42311603.jpg', '31c30beee311ae94.jpg', '32540ee967c8c726.jpg', '325e471e3ad6f3ba.jpg', '325fb4adbd0e7ec6.jpg', '326e17c64b6828ea.jpg', '33061c9f904f0560.jpg', '335e715ffe36e896.jpg', '338768991869a5c4.jpg', '338a59b038576891.jpg', '33b7b58ed47dac00.jpg', '33ec25653a93bf49.jpg', '33fc0032b8171918.jpg', '342ef790b44d24bd.jpg', '343580f81a9f1863.jpg', '3482b720ce6d162d.jpg', '34d60d90af8a85a5.jpg', '35023548d28ba0e6.jpg', '3518e041f274b0b6.jpg', '352ece5b20788901.jpg', '359633892c5d5a8a.jpg', '35cb20304b6e2853.jpg', '362ab753c986ac77.jpg', '364cd5541c1286e2.jpg', '366955cb3a2e0d2b.jpg', '36b481bbd8b2331f.jpg', '36faa016776a0214.jpg', '3717a78b9668c56f.jpg', '373cf8d97bc0d681.jpg', '3747412e9c44f6e1.jpg', '3748542fed137823.jpg', '37d553628d306a93.jpg', '3856fca9879bc950.jpg', '385f99007a28433e.jpg', '387c35d8844b0b50.jpg', '38996b03cc931328.jpg', '38a55689387935e5.jpg', '38da4436eb5e84a0.jpg', '38e5061028d957b8.jpg', '38f3d5205efb5344.jpg', '395c5f0025658bb4.jpg', '3a59b75d92bb7cfd.jpg', '3a6068d724aa8c45.jpg', '3a6a7b994149d431.jpg', '3a70dc72ffd4e3c1.jpg', '3aa7c134fed1ded5.jpg', '3ab33d7cf6c93f1a.jpg', '3b45efde612ab3da.jpg', '3b5771920029cf50.jpg', '3b582e20d7f7837f.jpg', '3bd1a64dae47e979.jpg', '3bd606eddf6b58fd.jpg', '3beafbb4cc34061f.jpg', '3bf646faff2050f3.jpg', '3bf6c1e3e87ef423.jpg', '3bfc10329c4d6f61.jpg', '3c15d4f650269481.jpg', '3c7189d5144bd7e8.jpg', '3ca0b11355d940ec.jpg', '3cff468cf9a80efe.jpg', '3d06cad526fb56e1.jpg', '3d0b3dc2f6b3cf82.jpg', '3d4927f9c26904a2.jpg', '3d597c35f5cab7ed.jpg', '3dd3b79c16e95ab2.jpg', '3e1bc206db57bb04.jpg', '3e4c2b25b37c573e.jpg', '3e5178a6548d0e48.jpg', '3e64838e6ed55e7d.jpg', '3e7fcf19a3709c65.jpg', '3e8139feb3a24914.jpg', '3e9fa7b3d6a30a67.jpg', '3ec941d01c040495.jpg', '3efc0cbdf8d6fb0f.jpg', '3f08fd2b9ac3bf2b.jpg', '3f2e9386e58d70c1.jpg', '3f4403cbde1c95de.jpg', '3f502f6881072929.jpg', '3f67c2cba393ca01.jpg', '3f9ef6323ea1fc8f.jpg', '40509b5a9231cee1.jpg', '405256a9a6d3ce84.jpg', '413fab3acccf277e.jpg', '415e01bdec3e59f6.jpg', '418b0b8027f3a02a.jpg', '41a08fd3dce76310.jpg', '41c0234667b98262.jpg', '41d31fd74cb78803.jpg', '41d34de275a21ea1.jpg', '42700fc797871c11.jpg', '4275239d6674433e.jpg', '427bee7490c57850.jpg', '428f0f14c6426265.jpg', '4291026be1c36757.jpg', '4292e741ed77179d.jpg', '42ede023fdc56ba3.jpg', '430e4d1b97aae3a3.jpg', '433741e62e3dbc24.jpg', '433f88e4a82c9b74.jpg', '435d3648eed1a122.jpg', '43820088bf075717.jpg', '4388eed11b6314b4.jpg', '43bbc51836326582.jpg', '43c641b330c84e11.jpg', '43dbd91edd07fd2d.jpg', '43f5f1542d44b0b8.jpg', '441d221bc97f50c9.jpg', '442b3e862296ffa2.jpg', '4472f38521cd429d.jpg', '448135662bd5ebd8.jpg', '44c7a435eac82899.jpg', '44dec183021047b5.jpg', '450d59cb0f3f35ee.jpg', '457101464c90d7e3.jpg', '458c7d7174a3baa9.jpg', '458f172a8a9da0a8.jpg', '458ffde752d6544e.jpg', '45bb4a5e3f76f75c.jpg', '45d67e419b44568d.jpg', '45edaf40ebe8341d.jpg', '460ecb4998898aab.jpg', '4635ce48434c85b4.jpg', '46921b8de41fb3f9.jpg', '46a8fd60d7b23b47.jpg', '46c0961e82276099.jpg', '46c66a8a4799865b.jpg', '46ee7d25f058c504.jpg', '4700e80d8c78cc18.jpg', '4702affe4c6c9f6d.jpg', '472b8813fd21ef20.jpg', '477781f56bedd430.jpg', '479c0c1eff7ea20c.jpg', '47bb8971a1da3f41.jpg', '47e56e1f5c992bba.jpg', '4813d2e782d47ad2.jpg', '481d69d26b0d4c40.jpg', '483b467364110216.jpeg', '483e44597ee95962.jpg', '484e8911f16eb310.jpg', '4854f5d41a128742.jpg', '485882a1328536e6.jpg', '4873e39772285d17.jpg', '48ad7b2207e6861f.jpg', '48c266b81a5a86bd.jpg', '48c4a6cd51d543b3.jpg', '48da32658651c0a6.jpg', '48e1dd68a92f4d72.jpg', '48e8e6917a654ce6.jpg', '48f42b173fd5bec5.jpg', '491435e2079d109b.jpg', '49225b9d959fb6dd.jpg', '495a2dd12c4f042d.jpg', '4979f25a43e3b8e7.jpg', '498d5ecedc02f797.jpg', '499f7af98c40ede2.jpg', '49a4d2b37a15c63c.jpg', '49ab5763c41527bc.jpg', '49b22440950a7b2a.jpg', '49ede0873f957ea6.jpg', '4a9aecfe6337ea39.jpg', '4aa60dd0d62c0af2.jpg', '4ac73b97c4be4e96.jpg', '4acc23c5b2841f27.jpg', '4ad6ea1e988b7ccc.jpg', '4b2b9bcc29f4bcce.jpg', '4b3c673e914348cb.jpg', '4b4a222c4ff4eb41.jpg', '4b733cf90e0311ad.jpg', '4b95c0909e9b2770.jpg', '4ba99499d289938d.jpg', '4c0c9315b8bc5e7a.jpg', '4c29588f6fc0b490.jpg', '4c2d1e94c05171f0.jpg', '4c2d7840f9d619a9.jpg', '4c6102dde941f718.jpg', '4c72d5ad4e304bde.jpg', '4cbac400fbcadbb4.jpg', '4cd5171851f8aa42.jpg', '4d0b02f3bcd61d7e.jpg', '4d4fbcd49c5c66d3.jpg', '4d6065cf8f47e719.jpg', '4d66fd6a2f5c9646.jpg', '4d690b565e1aeef7.jpg', '4d8ef7f71e060343.jpg', '4d9f8b5aede5ed5c.jpg', '4dd981e4f53e5e7b.jpg', '4ddd2064da3ceef4.jpg', '4dde44905ec08ca6.jpg', '4e0a917ef69b6100.jpg', '4e297411025af435.jpg', '4e33b6551aa78773.jpg', '4e385dca688be860.jpg', '4e51d78c1a9189a5.jpg', '4e79cd7f927b7d62.jpg', '4e91b432753f4cc8.jpg', '4ed7a7e8692ff8b6.jpg', '4f16a097b72f8d07.jpg', '4f6a2640136c4b7d.jpg', '4f6e2c5c2a0e8032.jpg', '4ff771bd6502baaa.jpg', '5000e571de5c484e.jpg', '5038bb86b632301a.jpg', '504bb6b21ecefe7b.jpg', '507ead56e6f098ff.jpg', '508a7f70d6938628.jpg', '50bf9f5d52df0f3f.jpg', '51012e59bee7d2de.jpg', '515c3925c1f7af5a.jpg', '517014fdd94464c2.jpg', '518e0cc08361ebae.jpg', '51b6e07870dcf19a.jpg', '51fb21a1e60e78e9.jpg', '520a2baaa5eede2d.jpg', '5251dfd0e10c8271.jpg', '5287878b1c514fc6.jpg', '52ac4e6ae8eba80b.jpg', '530bfe187d44c92e.jpg', '5315f8bdbabaf44f.jpg', '53185c60c6421bf5.jpg', '531fa8e10c1ce266.jpg', '532c42e71a05c126.jpg', '532c557fe5f9083e.jpg', '533606987092088f.jpg', '53a2d17cc448b1f9.jpg', '53aa7210e687ab5e.jpg', '53da979b17df79ff.jpg', '540febc525ea2c0d.jpg', '54570fa536c33eee.jpg', '546cc95f201108f0.jpg', '5474b5123b60c818.jpg', '547783357078e68f.jpg', '548dd4ec9c264f59.jpg', '5497876c86482e69.jpg', '54c0c67ee9b1c15c.jpg', '550185497e4bc195.jpg', '552c4d2b2c990bbb.jpg', '5543043036f8ac47.jpg', '5581705c072283de.jpg', '558ac9c8a71e8f5c.jpg', '559f39fea858487c.jpg', '55e601c4780e837d.jpg', '55ef22131fe48432.jpg', '562a6c89400fbbe7.jpg', '563b8e45e02b7c29.jpg', '5643017f18e22027.jpg', '5656fe68d958891d.jpg', '5661a2390e7a753d.jpg', '5662bc075961eac9.jpg', '56acc53e305436e6.jpg', '56c5c318e482e60f.jpg', '56e9636dd0a8741f.jpg', '570bb4d1dad25797.jpg', '570d65261c528492.jpg', '5718f534008c8643.jpg', '573de8676f44b12e.jpg', '576f85f3d1cdd26d.jpg', '57d673a332723b32.jpg', '57f2fc2edfa97d86.jpg', '57f90b4ce4723b75.jpg', '580678e8c7bdf41c.jpg', '582f227f38b14736.jpg', '58633142a817bc25.jpg', '58b2f400bfd71100.jpg', '58d8b82cbefd1da3.jpg', '58e2069846ab373f.jpg', '58f950641105602b.jpg', '5901e5d33be21ff9.jpg', '594bd1100f600009.jpg', '59778cdfd4351719.jpg', '598c4f5b35a71231.jpg', '59a613fcd4181e51.jpg', '59d6cda7cce8f01d.jpg', '59de507568faa1e7.jpg', '59f81e3724a18050.jpg', '5a3f1ea3c6fe38cb.jpg', '5a563e8b7e330684.jpg', '5a79449bdfe4ff1f.jpg', '5a9c89f994d41dcd.jpg', '5a9e97caef0a3d0c.jpg', '5a9fdbe08a9a02f8.jpg', '5aa35d4c8e44e31e.jpg', '5b3824d6cade02b3.jpg', '5b49ddd3e20f5b18.jpg', '5baf06479b17cb30.jpg', '5bc56de197eb4de7.jpg', '5bcf8f029ea59d37.jpg', '5bd1b86e06c14ab9.jpg', '5be6e7deed02dc0a.jpg', '5c29b73b139c43dc.jpg', '5c47ce9efd50958e.jpg', '5c812b5bfb607272.jpg', '5c92ed30b4bb8230.jpg', '5ce531de775a69d9.jpg', '5cf4b9114bba2ee2.jpg', '5cfd57743d307b8c.jpg', '5d54888dcb10ce48.jpg', '5dbabf7fc0ece2c4.jpg', '5dc0139e472f0459.jpg', '5dca763a22592e4e.jpg', '5dd7f62df5572434.jpg', '5e00ad204675e4d9.jpg', '5e0c374e95ba3891.jpg', '5e106ee3f3e6118f.jpg', '5e19377fd0135e27.jpg', '5e222d0012e44673.jpg', '5e29ea2835490537.jpg', '5e3faf4fe4ff4cd6.jpg', '5e4ed5732bee9391.jpg', '5e94c996529139de.jpg', '5ea4e8c5f1148ddb.jpg', '5ed308c2ec58f0d1.jpg', '5f37e63197e38321.jpg', '5f512d7169a03da9.jpg', '5fe48c732a911c4a.jpg', '5fe52eb17a0036f9.jpg', '6044618174358b1f.jpg', '604c43f33b8a673c.jpg', '605a2d809d1e3dd5.jpg', '605bba979a091437.jpg', '60838408504c35ef.jpg', '608453ccc46f48f7.jpg', '60b8adbf1f042bb4.jpg', '60ba8cbde0db5a42.jpg', '60d1603720c5ba17.jpg', '60d3e864690d1193.jpg', '60fbdd68a0dce22c.jpg', '610755af5ebb681e.jpg', '61089e438f26bae1.jpg', '611449b9c6bb5b05.jpg', '611eb3ee073dfc1a.jpg', '6122cfe1448ae6c4.jpg', '615bc02d1a9be382.jpg', '615c25c9a52dc425.jpg', '6177bb7f38878082.jpg', '617fe87eeaf76dce.jpg', '61b78ea991e1cacc.jpg', '61cbbb8523b06cc0.jpg', '621c40fcb4346929.jpg', '627c5e0b07d99162.jpg', '627e783f4b2df759.jpg', '627ea549f5b1de49.jpg', '62b74d10db96c291.jpg', '62f14066a53b29b1.jpg', '63359b4cd0ac2ef4.jpg', '63365c2b207cb0f9.jpg', '6351b0d30e4b8dd5.jpg', '63525e8981b8852d.jpg', '6364aa7b2fd17de9.jpg', '63746e92920987ba.jpg', '63b506fc2c27802f.jpg', '63e88736ef7d0271.jpg', '63eb1e396571de9b.jpg', '63ed82d695449803.jpg', '63f9e467af9e443d.jpg', '63fb71c04f724848.jpg', '641a42cb7937a9c3.jpg', '642b173f721aad5f.jpg', '643f456b15ce23b1.jpg', '648324d88d8f073d.jpg', '64b0ab5ae2f8fb89.jpg', '64bbc1e8e80866e4.jpg', '64c20d7edac662a9.jpg', '65182ee9d923d2ba.jpg', '65267b11f3476966.jpg', '6528e18ea1d0b5db.jpg', '65561b04358dc4f6.jpg', '659f10da2ac9982e.jpg', '65b312c09f3d2a6d.jpg', '65c02bd04119c5d9.jpg', '65feed6712db2d62.jpg', '66340900cb904893.jpg', '664b4f2d36a3b854.jpg', '668e26ff54b59da9.jpg', '66a5031776240816.jpg', '66b0769020006122.jpg', '66db15a41dbd203e.jpg', '670267fe267296f1.jpg', '6702f16fbf71d437.jpg', '674543b90ec1989e.jpg', '674850a7abb7cee3.jpg', '676de509ca9eb3a2.jpg', '6776f9277cc6f26b.jpg', '677cf492773d4da6.jpg', '679bcfe75d5791a0.jpg', '67a55c158d266f10.jpg', '67c12ff53555a0b2.jpg', '68155bd42193d4d6.jpg', '68208807054db149.jpg', '687113218bb4e0b7.jpg', '68935147670a1930.jpg', '68beab6579106bee.jpg', '68c210c9029cb4c6.jpg', '68ed48fb57792e99.jpg', '6918133c025d7671.jpg', '691a209e5eaaf839.jpg', '699961f40b27b7c8.jpg', '69abf0d3e332ddd6.jpg', '69e5f0a7c74776d9.jpg', '6a60dcaa2deb0840.jpg', '6a6d4e9b7229a747.jpg', '6a6efe98a853b39d.jpg', '6a8f726e7638ba18.jpg', '6ab323be1d48e696.jpg', '6b3bf229d34c9292.jpg', '6b6496e9ee3cd3f3.jpg', '6b77ba0f1827fbab.jpg', '6b7c3d7ce37d0ea7.jpg', '6b93b3b62074b5b2.jpg', '6bc047333d28b599.jpg', '6c0bfcb4a58c05f6.jpg', '6c808352517369fc.jpg', '6cd8d34b8e38e6e6.jpg', '6d0fd0190d5ee524.jpg', '6d6fcf910f1d9dc2.jpg', '6de5cd557a33df65.jpg', '6dfb404c8fb48c81.jpg', '6e0bf60096a9d734.jpg', '6e1add9f6fa8ae82.jpg', '6e4ba2c0de3e1e1c.jpg', '6e59714248f130a5.jpg', '6e5fb002b09e2f93.jpg', '6e60ef1a377ba2f0.jpg', '6e71b31a82677976.jpg', '6e798dfa86c7e32a.jpg', '6ec0f31461e9147f.jpg', '6edb8d30db590ed7.jpg', '6ee3f9522fd8880b.jpg', '6efb13df104797ed.jpg', '6f0534934ddeefc1.jpg', '6f3ae1940def6414.jpg', '6f4a613f1feece41.jpg', '6f60c215b5609f7e.jpg', '6f615ba282fafa95.jpg', '6f7733f30ec27b4f.jpg', '6fa2840439e4ca1c.jpg', '6fb50a4b074ffc88.jpg', '6fb6791f2bb581d2.jpg', '6fbcf05f3992dbad.jpg', '6fbe292d36c3382a.jpg', '6fd97d42c3af300c.jpg', '6fe91a764cf91b00.jpg', '701b298d8f7bd725.jpg', '701f72799474c40a.jpg', '709776d47b5b03f6.jpg', '709ccc1ac6af3d2b.jpg', '70ca9d9f821c3405.jpg', '70d723bd16c58a91.jpg', '711a548aee4aed68.jpg', '712290979985db5a.jpg', '712cc30dced43423.jpg', '714138b1ec70fa50.jpg', '716563c17379fe90.jpg', '7185e656aa5ac65c.jpg', '71fe153495b224f3.jpg', '71fe3e2c3f093189.jpg', '721c2028d60fa3ac.jpg', '72887a23cdd710a4.jpg', '72bab2a42c2fab64.jpg', '72c161a477719b4a.jpg', '72e712a31c5216b1.jpg', '72fbfeca51d3a4e4.jpg', '72febd643fc14a95.jpg', '730d41760c00d6f0.jpg', '7331c85aec947d36.jpg', '7357c82dd0de5f12.jpg', '736fe98e33901ad6.jpg', '739b3414296787a8.jpg', '73f73157ac66f9c0.jpg', '743ea572551136c6.jpg', '749b34f05f44d584.jpg', '74ca60c8ba458f72.jpg', '74d3353d13b99b41.jpg', '74fe72f0985c4669.jpg', '752091920ad9cfe1.jpg', '753b7ecebae392e3.jpg', '757b02046f9fc2ef.jpg', '75984cc6c8fd45f1.jpg', '75cd8c6fd8fc001a.jpg', '75d5c5c5de9e0f1c.jpg', '75d9825a8f84c290.jpg', '7617ea90f13ef0bc.jpg', '762e56ff5bfc28fb.jpg', '764038d621b74cff.jpg', '7641ffefe8385d25.jpg', '76891a3155131487.jpg', '768caf4f7f9cd652.jpg', '76a9da6820bbf7b7.jpg', '76aaef9f2e0157b2.jpg', '76ac8a933c306fe2.jpg', '7707b6d308e7ccc8.jpg', '774145f3d054c708.jpg', '776155e1813a4cd8.jpg', '77828f2f9861e812.jpg', '77fdc2b9f43ffbcd.jpg', '7821c765f4c029be.jpg', '7833322f97e5c3c3.jpg', '784e8c966008a517.jpg', '789397cad867116e.jpg', '789d4a893094ef6c.jpg', '78a75a1892feb5ad.jpg', '78b773e7737ae854.jpg', '78f2af4d015a9846.jpg', '7924794011be0331.jpg', '793ff7ba4f3c512a.jpg', '79618a4521120980.jpg', '796a8d13b89173df.jpg', '7a127d8832c3c257.jpg', '7a26c84f384cb5cb.jpg', '7a475ce445b2c5f8.jpg', '7a540b05180f256c.jpg', '7a565fd79b93982f.jpg', '7aa72e822404fdd1.jpg', '7acf3b153a1fc659.jpg', '7ad6394c97dc1ced.jpg', '7b15f6bea096306f.jpg', '7b29340d3cefb161.jpg', '7b46a604f9643eeb.jpg', '7b707be148e9b932.jpg', '7be5c3911b87a1a7.jpg', '7be7a8b11ec330da.jpg', '7c28d5135833745f.jpg', '7c2c098ef57905a0.jpg', '7c45244e9cfb111f.jpg', '7c48e34757bb8878.jpg', '7c61281660f4bbc4.jpg', '7cb09d24eded8fe2.jpg', '7cbf64c85a5443f1.jpg', '7d7b10d5a970bf46.jpg', '7d8dc58596a9ab8a.jpg', '7dd0e4870c239f44.jpg', '7de42fd36856dad6.jpg', '7dfc3c0556b936ba.jpg', '7e0176e68339a67c.jpg', '7e26cfa1b5c06a6b.jpg', '7e689ee972c712a0.jpg', '7e7ac6b73472f9e7.jpg', '7e836a9387b01076.jpg', '7ea0a5a017897ce8.jpg', '7eb96b2ff8f6196f.jpg', '7f1b8230b7e53390.jpg', '7f476e4c51b434a9.jpg', '7f50deb65a6e9a2f.jpg', '7f515f41a7daa55c.jpg', '7f555252c70c502a.jpg', '7f9d037fabbfa120.jpg', '7fddba8150d5159d.jpg', '803d55d5f3d1a40c.jpg', '80a5976dd8be39f3.jpg', '80a6c35a7f2ecf2a.jpg', '80aa1cfafd90f7f2.jpg', '80c0081e95340086.jpg', '80cecb8e6c8a885e.jpg', '80d8f60012b66402.jpg', '811297abf6f2501e.jpg', '811ae2a0525b4786.jpg', '818ca38b737174bc.jpg', '81bc7a6230df1d50.jpg', '81eaa18eb24babac.jpg', '8229fef76c23f9d9.jpg', '825fcc1297944eaa.jpg', '828c5c8d9c766823.jpg', '82c7121145167961.jpg', '82c9c78d701a8a6a.jpg', '8378cd7c7e9bec5b.jpg', '83a24a39d1821adc.jpg', '83ae1ada1b990db2.jpg', '83c5d181f10ad4a5.jpg', '8427e8108d8c4c29.jpg', '847f2bd707a716ed.jpg', '84eca62fe98d1d67.jpg', '851e148c2a28525c.jpg', '85515124919b78e9.jpg', '856e2fbde77fcb67.jpg', '856e9210a50ecfc7.jpg', '85b0ef6c66c5c543.jpg', '85da371e5bb8ec1c.jpg', '85e2caf4b7809c30.jpg', '85f088ccdb7ae80b.jpg', '85f5b3071409e15c.jpg', '85f81cccf5baec13.jpg', '864081107a2d3d7e.jpg', '86863feb5a415faf.jpg', '86a9f8d507057573.jpg', '86b5323d8da38804.jpg', '86bebb7b34d01ed9.jpg', '86f617abc56543e8.jpg', '87042da7ae312eaa.jpg', '871229746e198ca3.jpg', '8722288b371dc30a.jpg', '873e922cade7feea.jpg', '875dc64b439fe6d3.jpg', '87a041669982742e.jpg', '87a612cc518811f2.jpg', '87c832bfdb842cf3.jpg', '87f34cfe231b60ef.jpg', '880a33612978140d.jpg', '88103382600f936a.jpg', '8819244a08712d0b.jpg', '8894efe3866a8ade.jpg', '88c4ca2c2f6d878a.jpg', '88ed36f0cf57a42c.jpg', '88fe526be72b78c2.jpg', '8909069bba582bfe.jpg', '890d89e281cac777.jpg', '8926fd307fd7b798.jpg', '893fe54aed8abbe7.jpg', '89809113126588fb.jpg', '899ad34add8d0bfe.jpg', '89ab2adfc70ed8d8.jpg', '89f45f88df7de471.jpg', '8a3e57d5a2be0e1c.jpg', '8a4252669b3db045.jpg', '8a79335d48b06140.jpg', '8a882a7e304df2ab.jpg', '8a8d9270e3fec2fe.jpg', '8a932be17914935d.jpg', '8abd0a9b9a49c50e.jpg', '8acab37e9afec6f5.jpg', '8ad4a98683750573.jpg', '8aedc6bfb90b4455.jpg', '8aef439067910bd8.jpg', '8b1c98e0ae616ed2.jpg', '8b42163b7c952e3d.jpg', '8b650367f6893ba2.jpg', '8b6f002db100ee9d.jpg', '8b8ebc18b57b796e.jpg', '8b8f933685259d4a.jpg', '8c15d0e6d35c5803.jpg', '8cc1722142d6e7d0.jpg', '8cd33b4b06defe34.jpg', '8ce3ba56be54160b.jpg', '8ce6472b80af5b60.jpg', '8cef54ddf9abf93e.jpg', '8cf156e866d24025.jpg', '8d1758f1f753b746.jpg', '8d2543db493f7e31.jpg', '8d387c64c023fd2c.jpg', '8d3ce64e5fffa246.jpg', '8d7701fcb46654a8.jpg', '8da4a35eee1741a6.jpg', '8e0841cc2ef0da52.jpg', '8e386ea34302e38f.jpg', '8e4423d08c6c0844.jpg', '8e79484090008dfa.jpg', '8e79cc793cd4f72f.jpg', '8e7d79a101050d55.jpg', '8e8148769aa15905.jpg', '8e9ab14184e02112.jpg', '8ece61d42540b3b7.jpg', '8ed2a04858372a79.jpg', '8ed80620b8871906.jpg', '8ee1575b92012ca5.jpg', '8f0ce0f591c97747.jpg', '8f2816fb2798d314.jpg', '8f3bb6f78969dbe9.jpg', '8f6604ab69661553.jpg', '8f75712af1f0c465.jpg', '8fa8b046ad414d3e.jpg', '8faf86610a94cb5c.jpg', '8fbb75b05773cf0f.jpg', '8fd7cd199b7a3826.jpg', '8ff748a16106d8d9.jpg', '90026f9c344eebfc.jpg', '9019b470c607d9ec.jpg', '90373867de496754.jpg', '905ebfba6b9eef16.jpg', '9060070313a9a6aa.jpg', '90653687309ab2ba.jpg', '90a8a33fe95edc58.jpg', '90ad6d358f5c8b76.jpg', '90e7629c8c942e14.jpg', '90fa216f831ae608.jpg', '911b2cb21dfc5cd1.jpg', '912461cda544a4f1.jpg', '912c718b40d82576.jpg', '9130c95d09d33dba.jpg', '913a3cb559e07733.jpg', '913fad0505578795.jpg', '914c7023a6e96362.jpg', '918ddea8079cca58.jpg', '91915541b3401e00.jpg', '91a5f35de49ebc5c.jpg', '91a6e01ccf0ed5b7.jpg', '91c8a8df4b98bcb2.jpg', '9229e921ed901a6e.jpg', '9275395064cdd360.jpg', '92756a0d5d8291a7.jpg', '9295113f222ab86e.jpg', '92c9104916a57210.jpg', '92d26087cc1c67f0.jpg', '92d7e986b5168646.jpg', '92dfbfa77349dd69.jpg', '93159965ac972493.jpg', '932d58692d9bd375.jpg', '9355006b1248e774.jpg', '93e8cd3fda5a657d.jpg', '949ded6dde8da730.jpg', '94bb494f7f8ee25f.jpg', '9507e7ac5bee02c1.jpg', '951025f7556f46b3.jpg', '953eb3ec1451ddeb.jpg', '9561d35fc59aa0ae.jpg', '956bff4c3789f106.jpg', '9586b3831423597b.jpg', '95fe4194b76ef849.jpg', '9621e00e85929f28.jpg', '963f2ac906c08587.jpg', '9676c3af7a4da257.jpg', '969ca12ad989bb65.jpg', '96c19d0f91a67ec0.jpg', '97474699271c3e26.jpg', '9747bfb9bac50a63.jpg', '976770982bf03cc2.jpg', '976ef546654e5ab5.jpg', '97845b6e6f166214.jpg', '97863a902f5369c0.jpg', '97bfc59af9d8e9ee.jpg', '97d24310afe9f69e.jpg', '97e1570c53e9f015.jpg', '97f37f6c608a9b93.jpg', '97fe6386c213d2b5.jpg', '980904400c9c7432.jpg', '987c041b07508c27.jpg', '98aef6720bb868f8.jpg', '98c22bd5c5c1ce56.jpg', '98e98c63696cc9e0.jpg', '999ab9cf014e7f50.jpg', '99b1b111dbf8f6c1.jpg', '99b85987c559e358.jpg', '99c4093903d7370b.jpg', '99d1171cdb84f2af.jpg', '99f6e8e04daec8c0.jpg', '9a147977d4db79a0.jpg', '9a6d1ccf1357231c.jpg', '9abef0ee2b91bb5a.jpg', '9aea2910d4e37d4e.jpg', '9af8cd2dc23b8827.jpg', '9b395d03eea53a93.jpg', '9b4c385e20b6b52d.jpg', '9b543c01a4b658ee.jpg', '9b54fd9a66a009c4.jpg', '9b5c2ce0d86d2515.jpg', '9b6729f687f677f1.jpg', '9b75ea7e73f25522.jpg', '9ba8d883404b12a9.jpg', '9bade34d81ee8e05.jpg', '9bbd772dbde8b314.jpg', '9bfb2f28ab7d471d.jpg', '9bfb344146e2d605.jpg', '9c1d577547b54a09.jpg', '9c6818ef491a763d.jpg', '9c769d38d9ab0ee3.jpg', '9c7adac16cb936e5.jpg', '9ca6bf5b506809df.jpg', '9cafee2202a75b23.jpg', '9cc3c459e947d898.jpg', '9ccd06ca49fbbd24.jpg', '9cf6ba8c70a52868.jpg', '9d142f5cb092749a.jpg', '9d204814d785f3e8.jpg', '9d3aadc80caf2d8e.jpg', '9d49dc1c8d1c065a.jpg', '9d8a26cd8c2dd7d5.jpg', '9dc947b3cfc5aa8e.jpg', '9ddec8ac240ecfdd.jpg', '9deefcc79853f182.jpg', '9e190c14345bfa85.jpg', '9e2ddc09f5e32ddd.jpg', '9e36d7a25c899d56.jpg', '9e44634fda000c41.jpg', '9e683ee7da6b9ad1.jpg', '9e71da7407876a05.jpg', '9ede07bded369036.jpg', '9efe4c8e45ed6389.jpg', '9f0740fd5350c313.jpg', '9f1ba6fcbcf1ff76.jpg', '9f290be395a63569.jpg', '9f88f0ceb99a9951.jpg', '9f9c39ab198ae0fd.jpg', '9fbb114819c08aa5.jpg', '9ffe3040559849ed.jpg', 'a00b89a8d35aa107.jpg', 'a00f2ce191050ece.jpg', 'a014b9f60dd83873.jpg', 'a06ba47dac110255.jpg', 'a0807942ccf0b282.jpg', 'a0ce57dc4aa45601.jpg', 'a0e427caa0404aaf.jpg', 'a0e445ed6960ed69.jpg', 'a0fb71d8ba244ba8.jpg', 'a189f799dfc51fd1.jpg', 'a196631c110ab258.jpg', 'a1aee9456fe4a612.jpg', 'a1d9478db96477e9.jpg', 'a1f692508d4704b1.jpg', 'a277d170f42b6079.jpg', 'a2b150beff8cc475.jpg', 'a3377b97cb0623bd.jpg', 'a35c60a21200fa76.jpg', 'a374472b90637e8c.jpg', 'a394771c8dc1f875.jpg', 'a3a50bb9c1249d8c.jpg', 'a3ad76f9e785de7a.jpg', 'a3d56807b746cc09.jpg', 'a430c8bec8527905.jpg', 'a467de4c6c07603d.jpg', 'a49b958acef595e1.jpg', 'a4b1edf33128ca34.jpg', 'a4fea2bd3a05fdfc.jpg', 'a524af979137cd2b.jpg', 'a54d1902b24f1893.jpg', 'a588346a3063be16.jpg', 'a59509f6eea659b8.jpg', 'a59a14ccf82c9447.jpg', 'a5a446e460895923.jpg', 'a5aefec8b7ae3036.jpg', 'a693e92000937919.jpg', 'a6a5cd4ad69ac49a.jpg', 'a6bc6746a08bb040.jpg', 'a6da0c2c2d501b8f.jpg', 'a6e36ac2a1fa485f.jpg', 'a70211c12db8824b.jpg', 'a73afbb5b2d0e7b8.jpg', 'a79bb019809bd078.jpg', 'a7af69d8fce800cf.jpg', 'a7bf66f53dca6d37.jpg', 'a7d76ca9f21d7503.jpg', 'a7ddffedbec8ee9c.jpg', 'a7eb858c22774dbd.jpg', 'a834150d52267c47.jpg', 'a8448bf1f016dc4e.jpg', 'a85be2eecc82784f.jpg', 'a86fc4ceab4f3f22.jpg', 'a8fc169df519b343.jpg', 'a91546da98a6a698.jpg', 'a9192e0a98418881.jpg', 'a93f0754e1cbb057.jpg', 'a95c38ccaff08445.jpg', 'a9644a41e427f9f9.jpg', 'a9695990fe739a4e.jpg', 'a96f057bbac595e1.jpg', 'a98e8893d330958c.jpg', 'a9b26dd7f536afae.jpg', 'aa3b5dbe738e6349.jpg', 'aa53b3fced4037ba.jpg', 'aa6249c28d2f7177.jpg', 'aa94f19da0f7d3a5.jpg', 'aab79b580e285490.jpg', 'aaf724b611c7027f.jpg', 'ab1260c28ae80b1f.jpg', 'ab5c1800d18019ed.jpg', 'ab89622e50b8fe9b.jpg', 'abb8aa7ad7eac917.jpg', 'abdf332be9fa5e6f.jpg', 'ac0a33576514d53a.jpg', 'ac24dc7afe42138a.jpg', 'ac348b1a029bd367.jpg', 'ac3c71da439a2a72.jpg', 'ac70fc66165da5e4.jpg', 'ac991a166742a2ca.jpg', 'acc59750b5b098ae.jpg', 'acf90c49a7f9e472.jpg', 'ad3beb8f9b9330fe.jpg', 'adba49055906bc64.jpg', 'addc5fd9092fcc23.jpg', 'ae47e60dda3e52d9.jpg', 'ae4f33da6327bc48.jpg', 'ae7f46b160835fa3.jpg', 'ae8cd14d40ec2ec3.jpg', 'aec1bc228dc5df04.jpg', 'aed3f88e17c85582.jpg', 'aef264ee90fe237c.jpg', 'af58252749f92990.jpg', 'af6df2fb3548f732.jpg', 'af7addd598dd1a83.jpg', 'af866036617840a1.jpg', 'af9c89626cb1916d.jpg', 'afc3fe8736f440d1.jpg', 'b04310faeff07cdd.jpg', 'b08a8feadbf4b4d8.jpg', 'b08fc69ead100a25.jpeg', 'b0948f41f0e918c3.jpg', 'b0a30214e2f417d7.jpg', 'b0ed44465389d3dd.jpg', 'b107d5f240b12bdf.jpg', 'b108eccee387a924.jpg', 'b12e23774d99795f.jpg', 'b12f3fc624b56aaf.jpg', 'b160315552438375.jpg', 'b178abfa25376e76.jpg', 'b1baf84c7e5897d1.jpg', 'b1dcd0a156ee58eb.jpg', 'b23a8cb1c1ffe279.jpg', 'b26040f48bb61168.jpg', 'b26ecc8e78945745.jpg', 'b29f92e3b92ead0e.jpg', 'b2a1269289aece37.jpg', 'b2ef09a184e9f2ce.jpg', 'b3378656f063cae3.jpg', 'b33b14c918000051.jpg', 'b3483dc2c27e61dc.jpg', 'b351a378370d541d.jpg', 'b375c7bed5a80fa5.jpg', 'b3774070bcbf3586.jpg', 'b3815b82febed56e.jpg', 'b3a93eafd3e7b004.jpg', 'b3b7f9219e4db22e.jpg', 'b3f0702d69a2f1e5.jpg', 'b3f8ae2769f4eb85.jpg', 'b40414aa958d26b8.jpg', 'b41c1e674ee76f63.jpg', 'b4499e3e3fcec20a.jpg', 'b458cab7baf999be.jpg', 'b46c1e139c1ab719.jpg', 'b4e994641948efe7.jpg', 'b4eb6ecebe782fb8.jpg', 'b5470ec0c5325381.jpg', 'b565c3b146820237.jpg', 'b587051d5d608740.jpg', 'b5d53cb6a244c559.jpg', 'b5f47ccc73703433.jpg', 'b62a55eb263cfcef.jpg', 'b636f28ffef9a076.jpg', 'b64a14972cb7be35.jpg', 'b650104523f83524.jpg', 'b6812af10f3649db.jpg', 'b70d286e8c935435.jpg', 'b7361632ca0a8258.jpg', 'b74a5cd1bba9b89e.jpg', 'b7666c439eee3e21.jpg', 'b7982c3ec8e8d0a9.jpg', 'b7a8ef10c21d72fe.jpg', 'b7cd7a4e3867e1d6.jpg', 'b7ec8ab8d9839e97.jpg', 'b85dd72b951650b4.jpg', 'b86ef6d0d3c62070.jpg', 'b880cbf18a2111a8.jpg', 'b8c161b3faa84c78.jpg', 'b9120086e286ceec.jpg', 'b94bea2aad2002ab.jpg', 'b953d4b530d2648c.jpg', 'b9931a98d2ae3c3f.jpg', 'b9a45b96d343e247.jpg', 'b9ae88bac82e7b09.jpg', 'b9cfa7774539b102.jpg', 'ba20fb8fb289fe01.jpg', 'ba3027fff77eced6.jpg', 'ba3197ce8d64e35f.jpg', 'ba3619c960579120.jpg', 'ba58f17b09dcf9a8.jpg', 'ba76d6194ba5db71.jpg', 'bab58a2420c2bf57.jpg', 'bacc1b6fb98a06d6.jpg', 'bae8011d751599f7.jpg', 'baeb4c3410dd39cf.jpg', 'baf01224fde0aae4.jpg', 'bb579f00428db6b3.jpg', 'bb7f5c8043e55c33.jpg', 'bbcb2ccd7d688b56.jpg', 'bbd1baf7bc11d629.jpg', 'bbda7387ddf0b546.jpg', 'bbdf716eb242858e.jpg', 'bbe781f5d527fb91.jpg', 'bc3471a59957a2a9.jpg', 'bc3d9fb4476f96ee.jpg', 'bc5cf00b2312d46d.jpg', 'bc617f46abd6cdc4.jpg', 'bcf88a2e5bc56410.jpg', 'bd60f8f8b721f357.jpg', 'bdb617f21593e91e.jpg', 'be22e5b93d972830.jpg', 'be49644e860d584b.jpg', 'be4e67d167fe1e04.jpg', 'be516d7f92aa5b5a.jpg', 'be5dc5d32e8b8c2e.jpg', 'be6d5c0d1c311ca9.jpg', 'be8b16bdc2f05ccb.jpg', 'be9509c124f4bfe8.jpg', 'beae7baaf3cb61ef.jpg', 'beb0716452b82c0f.jpg', 'beb6be77fc5ce57c.jpg', 'bedfb454d12044df.jpg', 'bee20f7e2ffcfa36.jpg', 'beea65520d2436f7.jpg', 'befb77a6c4bba10e.jpg', 'bf45dd4d405efdf1.jpg', 'bf8610a4cc199d6d.jpg', 'bfccce440314b6b2.jpg', 'bff4872f12a93f90.jpg', 'c01f013f2e7f7865.jpg', 'c03475759e6c5b85.jpg', 'c0597a0a3cc1bdfa.jpg', 'c094adb4f457f823.jpg', 'c0e3a18720d177ad.jpg', 'c11aaafee1ee6d81.jpg', 'c12ea9007ce98b26.jpg', 'c17e547483406cde.jpg', 'c18ca29a206e92fd.jpg', 'c1c8df4596d85c08.jpg', 'c1d1951eb8c8af39.jpg', 'c206a763f52c443e.jpg', 'c214e9d5f3cf8db4.jpg', 'c21f530145180d27.jpg', 'c241f1a97bae3075.jpg', 'c2581348013bdf58.jpg', 'c29166474230342f.jpg', 'c2a5cda02ae90224.jpg', 'c2ad19e8af9898eb.jpg', 'c2ad4213ca285b77.jpg', 'c2af4bce67db0c1a.jpg', 'c2d1bf963f66caf0.jpg', 'c2d81e246666e0a5.jpg', 'c30747cbad775ecb.jpg', 'c308fa766f008d76.jpg', 'c31add5430b0aefd.jpg', 'c354f1649cdedfe0.jpg', 'c35b644a4d7d80bd.jpg', 'c3fb3a2389ab8b48.jpeg', 'c40166ad7a4ca34e.jpg', 'c40feb3dfb389b4e.jpg', 'c4469f77b6a28fa4.jpg', 'c4688bbbf8553f4e.jpg', 'c4ab2bce62c126bc.jpg', 'c4eb7e2b410798a1.jpg', 'c4f720b8c60e87f8.jpg', 'c4f749c7719a8efe.jpg', 'c50518c19f516da4.jpg', 'c525a35be555f022.jpg', 'c5a1431495c98dbd.jpg', 'c5bdd4cfe96088d8.jpg', 'c5bf6d4d045bd7b2.jpg', 'c5c9a96407f0c450.jpg', 'c5fc2275123f4b96.jpg', 'c615f6db16b29a8a.jpg', 'c636814286b9a8ca.jpg', 'c64492aac7d65049.jpg', 'c6a66239a6a56074.jpg', 'c6b1bb46507903c5.jpg', 'c712f4f0646bab36.jpg', 'c74a4b84ef8f97c4.jpg', 'c7902243714f1c25.jpg', 'c791ddacad1af696.jpg', 'c7a532e36b79533a.jpg', 'c7df5cc5219d7340.jpg', 'c7f7d590cd18abaa.jpg', 'c7fb2ce4a9b3997e.jpg', 'c8435468ef1a0b30.jpg', 'c8722cc2566166da.jpg', 'c877c2043039ed61.jpg', 'c8849a40ff1bb003.jpg', 'c886ae6641739809.jpg', 'c890caa4f6237893.jpg', 'c89d69e9aa367aaa.jpg', 'c8b1ddeca05a123d.jpg', 'c8cc6d86f28ad6f8.jpg', 'c90a453dfc8a992e.jpg', 'c95f5b8c7fd2248e.jpg', 'c97534777e9e9cae.jpg', 'c977b2a33dd417b0.jpg', 'c98c4fdb88b6bcbd.jpg', 'c9a3d837005a6215.jpg', 'c9d48f402904a761.jpg', 'ca12bcb2ca9d5ff4.jpg', 'ca6484cf58784c83.jpg', 'ca8171ceaac0f832.jpg', 'ca8a272c79f79b33.jpg', 'ca8caf5fcb6ec178.jpg', 'ca9a78b7fb7a1158.jpg', 'cab3086f1ad0d4d9.jpg', 'cb22763d2fa34d30.jpg', 'cb3bce2f9b0a3cdf.jpg', 'cb426c07ef69486d.jpg', 'cb595614f439b2d7.jpg', 'cb5c8911b79c15c2.jpg', 'cb5edefb387e7f8e.jpg', 'cb70de3b5da9b61e.jpg', 'cb791497f1d0a33e.jpg', 'cb911339903e9443.jpg', 'cb9807710f66b025.jpg', 'cb9bb42d0ba1405b.jpg', 'cbc9df0a2125c406.jpg', 'cbca425e8fd4f3ce.jpg', 'cbede3157247d5ae.jpg', 'cc29a348951477d8.jpg', 'cc34a08ef4b7b479.jpg', 'cca3228c7043f232.jpg', 'ccf1a244951d1c64.jpg', 'ccf90db81e92c1e5.jpg', 'cd10cb22ce2f133a.jpg', 'cd6305a72ebee73a.jpg', 'cdfefdb5608e6e83.jpg', 'ce043b542cf0d529.jpg', 'ce1b6dc3118a8cc1.jpg', 'ce4ae4e064a7a6a7.jpg', 'ce78feda9d522a8f.jpg', 'ce915bedab86e1fb.jpg', 'ceb8a814d4dfec55.jpg', 'cebf7139deb1a0fa.jpg', 'cecc3d8a2afbe650.jpg', 'cee5ef1e01874138.jpg', 'cf139bd4165ce0e8.jpg', 'cf520f5f2468952b.jpg', 'cf667ea316f6e7a2.jpg', 'cf68c2b0f2f091c2.jpg', 'cf8dce440cfecac6.jpg', 'cff43ffd92c7ce17.jpg', 'd01ae1aba80a23fe.jpg', 'd0611c124fbcfb8b.jpg', 'd06f35a61ef2b1f6.jpg', 'd0dfdbcdcd777e17.jpg', 'd10dc959cb15588c.jpg', 'd19932319430a8f5.jpg', 'd1c6e452f792031b.jpg', 'd1e9514ee2f7c583.jpg', 'd218dc43baa07ff4.jpg', 'd2664c07eafe634c.jpg', 'd2b590829ffb4edb.jpg', 'd2c71ce2503842bf.jpg', 'd2df7915457079d1.jpg', 'd2eecd9c5b799663.jpg', 'd36502d0b89f6541.jpg', 'd38947723ea0ebbf.jpg', 'd3a72c2758e6cc24.jpg', 'd3b5acbc9149e943.jpg', 'd3bb1437597f1d41.jpg', 'd3cf9250e446ebc9.jpg', 'd3e7bbe19cb73b1f.jpg', 'd463b8ff123f0b21.jpg', 'd488891d992b9488.jpg', 'd4ccd225da41fd55.jpg', 'd4df6ca35c91e2cc.jpg', 'd4df8f4f118fe388.jpg', 'd4f54269597d64b6.jpg', 'd4fb1d2e7647ba7f.jpg', 'd5193554f51eb2ff.jpg', 'd53a06ca667c299e.jpg', 'd5434101982212c6.jpg', 'd552164af02d2f93.jpg', 'd55aa6b319168239.jpg', 'd56993b31e5f569b.jpg', 'd584115799f78363.jpg', 'd59c86afbb806f94.jpg', 'd5c38bc181fc11a7.jpg', 'd5ef04b0746f5dba.jpg', 'd6110129c9fe9ffe.jpg', 'd6187825ef3e8b8a.jpg', 'd61ab380dc42f97f.jpg', 'd622fae73388a004.jpg', 'd65626d94ca35c38.jpg', 'd671dea5f485b695.jpg', 'd6a7bee0e22813fc.jpg', 'd6d483f16efcfb2f.jpg', 'd6ffeff370f09937.jpg', 'd75914c303445b0d.jpg', 'd78b535da1a63aa8.jpg', 'd7945275aebcff95.jpg', 'd7bfd165bc615149.jpg', 'd7da633b35f964c1.jpg', 'd7e9228b840efd01.jpg', 'd80bf5287b05b3f8.jpg', 'd8195ff8f060cdc6.jpg', 'd836042649d4b08b.jpg', 'd8707e92c38532cf.jpg', 'd87e1b1b00d0b6d8.jpg', 'd886fb6eee1604bb.jpg', 'd88c2dd6019920f2.jpg', 'd8c5c56c0ac6bc9d.jpg', 'd949545b3a101821.jpg', 'd95e35fc38edd6d8.jpg', 'd9602361dbc557f3.jpg', 'd96a6947b72732d8.jpg', 'd97f93b1d482025f.jpg', 'da01093de5075be1.jpg', 'da0601ac26bba5b8.jpg', 'da50eb731b09b882.jpg', 'da6ea4a59822cef5.jpg', 'da7e8103e103735d.jpg', 'da91f178a6239dee.jpg', 'dada501057bedc47.jpg', 'dadb548e57c53d43.jpg', 'daf0d1cd3fd95206.jpg', 'daf5c34f24a04ac4.jpg', 'db0388f00efab83f.jpg', 'db12425fb93ac99c.jpg', 'db45fde09601ca34.jpg', 'db4835a419294cec.jpg', 'db63807e787954e8.jpg', 'db6a7aa626f24522.jpg', 'dba26769b2949ad0.jpg', 'dbd21981708c54a4.jpg', 'dbfd9315b3ce4225.jpg', 'dc177e473b847263.jpg', 'dc3d999eafb12511.jpg', 'dc59c186661ad4e2.jpg', 'dc653508c661a4c7.jpg', 'dc81e155e1d2aafd.jpg', 'dc846632f3539d14.jpg', 'dccb64198cc5202b.jpg', 'dced6297e849b33e.jpg', 'dcf4bab174ad6ce1.jpg', 'dcf791769e49be0a.jpg', 'dd1c614b883b0f5c.jpg', 'dd321f1642b7859e.jpg', 'dd4b9e182f00886d.jpg', 'dd50d319487cb38a.jpg', 'dd68e6af037ae526.jpg', 'dd6ec7451d3173d0.jpg', 'ddb35af841d5c426.jpg', 'dde8f4053a7a750f.jpg', 'de8153e5b8d9e8d0.jpg', 'deb50e0a6dd0bb27.jpg', 'debad22f8eb2bd6e.jpg', 'dec147d69a8b64c2.jpg', 'dec15ebd07951eec.jpg', 'df57f72704a47617.jpg', 'df829b86989d228f.jpg', 'df8b0cda3d2b7610.jpg', 'e073d694c3323888.jpg', 'e0a60ef10007f9dc.jpg', 'e0b4a4a358c1f0e0.jpg', 'e0ea7fe9744734e7.jpg', 'e12fc5fe66d965e1.jpg', 'e180773ee52f9481.jpg', 'e18dbcbf16e80d64.jpg', 'e195c8d2a1aba568.jpg', 'e1af6920e562da09.jpg', 'e1da763ceb713f52.jpg', 'e22bc6744d4de5b5.jpg', 'e241e7ae74c327f5.jpg', 'e2512e6c06db3ba7.jpg', 'e27307ddaeb139f9.jpg', 'e27687ab2d33dd68.jpg', 'e29cb35cb89f35ba.jpg', 'e2b665893693c36d.jpg', 'e2fb365378fd4943.jpg', 'e3868e104719af22.jpg', 'e39f24f75246fe9e.jpg', 'e3b5004208213132.jpg', 'e3c26cd26a4f5f75.jpg', 'e3cfad971accc88b.jpg', 'e3ede65d1f533f42.jpg', 'e40a10997f221fde.jpg', 'e40f67aeddeb760a.jpg', 'e42962a5417e9793.jpg', 'e4691e16aec3d9bb.jpg', 'e4a9e32a06ac1fa4.jpg', 'e4ac4cb68e9f23eb.jpg', 'e4af158af70e021f.jpg', 'e4e18bb025ba96e5.jpg', 'e4ecd24da0fbc75b.jpg', 'e5015f7be657b10a.jpg', 'e50bf2fbfcbf05d9.jpg', 'e526c117cbc014f1.jpg', 'e5288d8bdf3f9444.jpg', 'e53c85bc7b249927.jpg', 'e553575efd97ab1d.jpg', 'e5a55d48e10bfc7d.jpg', 'e5be2a536c95ff40.jpg', 'e5c1c4fd17a0177c.jpg', 'e5d19ba23a60a2b0.jpg', 'e61483beceaa48d3.jpg', 'e61d46bf2b364fe1.jpg', 'e638cedd0187400b.jpg', 'e66c7096ae8ee3c5.jpg', 'e6ea45734036579e.jpg', 'e723b99c32f50753.jpg', 'e73add2f9a49d3c5.jpg', 'e7a7b767713af54c.jpg', 'e7c2f9a692a25fe8.jpg', 'e7f044be27067dc3.jpg', 'e7f45aa7c4f59528.jpg', 'e7fd549f5f200c84.jpg', 'e80b9ac4b42d4307.jpg', 'e82dee103d8513f2.jpg', 'e83a4b0c60bf569f.jpg', 'e8474ad76ebcb27d.jpg', 'e882adac3652a005.jpg', 'e897559954f1ff18.jpg', 'e89a6333bb88c1f1.jpg', 'e8eb16219dad845d.jpg', 'e9414fe408a67aa7.jpg', 'e96fbe8c1b15f6d0.jpg', 'e9adb3875ba1230e.jpg', 'e9f71c88e55ad4b7.jpg', 'ea185900a4e92460.jpg', 'ea1f1742dbcd7c6b.jpg', 'ea9a29e52a6614f5.jpg', 'eaf1c06a349d12a7.jpg', 'eb14a019161dfc7a.jpg', 'eb41109473a65658.jpg', 'eb7cabf928145ae8.jpg', 'eb9e238d048e0a18.jpg', 'ebd97cb11a65f9eb.jpg', 'ec5441fa2369c871.jpg', 'ec6bb606bb0abb1a.jpg', 'ec7855788b5d9dec.jpg', 'ec821d2670c997df.jpg', 'ec921c849000140c.jpg', 'ecb79545285dabee.jpg', 'ecdb74df12b8ff4f.jpg', 'ed0b46e422d9e2e9.jpg', 'ed1ef2f6a43954d9.jpg', 'ed2022fcaa14e2b4.jpg', 'ed31813c5bc76e2a.jpg', 'ed6abcc93b3a3a6f.jpg', 'ed77f9dd52a15e45.jpg', 'ed7cf1fb7310e9a4.jpg', 'ed8c9da3f6bf5d52.jpg', 'ed90e3f2761f6d40.jpg', 'edb93d5078234faa.jpg', 'edc40a804a958de6.jpg', 'edd66cf17f729351.jpg', 'ee31853b0b52082f.jpg', 'ee4636255e344589.jpg', 'ee516188890bc435.jpg', 'ee5b2d71f39ebea4.jpg', 'ee704f3a7259b216.jpg', 'ee780808c625e2e5.jpg', 'eec1c44f1ec7b569.jpg', 'eec53bf1abc7da24.jpg', 'eefcbd83325147c2.jpg', 'ef206ed61875c6fc.jpg', 'ef303bf1cb7562bd.jpg', 'ef68fba5caf07043.jpg', 'ef6b8921178f5d59.jpg', 'ef8d241acb9bbe2c.jpg', 'efda726ce774adef.jpg', 'eff03c946c531dd1.jpg', 'f02eb9c508ee2341.jpg', 'f0ad76b3a7ec31ca.jpg', 'f0b7b4cbc312c9f7.jpg', 'f0d3101d85a773e2.jpg', 'f12d0444e0b83862.jpg', 'f163c1b494457b89.jpg', 'f1886f6a75529d41.jpg', 'f1a5ef5db247b0c4.jpg', 'f1b6fd6a86c1c0ef.jpg', 'f1d77028b0c1cccd.jpg', 'f1fbcfb92cf26d06.jpg', 'f23992a0eb12fd66.jpg', 'f2489f3847e3caf3.jpg', 'f251bb864c946c15.jpg', 'f2897181a746aece.jpg', 'f29344c8c69bb15d.jpg', 'f2a37580ba9596e5.jpg', 'f2a81c19dbcf660c.jpg', 'f2e0a52afe6ba09d.jpg', 'f2edd0917b7c51f9.jpg', 'f36da878845a60e3.jpg', 'f36f83c06040a9ff.jpg', 'f3736ca4799a85dd.jpg', 'f385947c4ce902d0.jpg', 'f39d62f147019dd7.jpg', 'f3d42a401b5055d7.jpg', 'f3f532c843e67707.jpg', 'f40d2e0b410ba0bf.jpg', 'f4762f4f731ee3bd.jpg', 'f4bd6b5cb61f48f0.jpg', 'f4c711c506114167.jpg', 'f4cad7bb580bcc94.jpg', 'f4cfcca00ecab409.jpg', 'f5245f567dcbd981.jpg', 'f55cda5dab959a10.jpg', 'f566cb38d3cc95f1.jpg', 'f5997e0dbef02e4b.jpg', 'f5ae8de5152d879b.jpg', 'f5e0ae9071085e39.jpg', 'f5ef184e92ba987e.jpg', 'f6238da04445840f.jpg', 'f63612a169f1c6b0.jpg', 'f66fc92d4b874400.jpg', 'f68d25c8ae3a1faa.jpg', 'f6a01b334ea599d2.jpg', 'f6f266994823a52a.jpg', 'f7106ad9afd7ad49.jpg', 'f775d3aae39937c6.jpg', 'f7a6c962c3c5a802.jpg', 'f7adc18ed221f17b.jpg', 'f7c77ce3aab256cf.jpg', 'f7cf98fc83bc4808.jpg', 'f7d4402e3d90e7d9.jpg', 'f81beb1961f3b413.jpg', 'f81e97fa4f652934.jpg', 'f821f277627ff528.jpg', 'f84357f2a0653440.jpg', 'f848dd66a132f0a7.jpg', 'f881c073866e34cb.jpg', 'f88b21c35aed0736.jpg', 'f8960d461a5fd02d.jpg', 'f89af3b7682fdedb.jpg', 'f8ceada257556834.jpg', 'f8d06d22e4566929.jpg', 'f8d54e63c186dd4d.jpg', 'f8dfc039a59c1ae7.jpg', 'f91c7373bbb16001.jpg', 'f94cec54a0a83f76.jpg', 'f97b50788893bea5.jpg', 'f985e37898ddc7e5.jpg', 'f9c4dc45c5936359.jpg', 'f9f7318d051c388b.jpg', 'fa2af97dff19eb73.jpg', 'fa60ef000370e804.jpg', 'faf0d68079bf4961.jpg', 'fb09dabf9541a712.jpg', 'fb1debdc52e72724.jpg', 'fb34ea2a6878d83f.jpg', 'fb46e78374dbbb21.jpg', 'fb4eedf2ae79b33c.jpg', 'fb6f7f6d530c22b8.jpg', 'fbdd6988f41d124c.jpg', 'fbdddb929c77aa65.jpg', 'fc15c82ec14d9de3.jpg', 'fc7df1f68e99e827.jpg', 'fc8576efed6b6443.jpg', 'fc99ad2e306e5de3.jpg', 'fca3fd34abb3198e.jpg', 'fca70bdfeda0e2bf.jpg', 'fcbc8c079064f93c.jpg', 'fcd3277959336e13.jpg', 'fcdf38cb51ac4def.jpg', 'fcf03e08568373b7.jpg', 'fcfc5ad7eed0fe7b.jpg', 'fd0d7e1365cdd378.jpg', 'fd69253d43440896.jpg', 'fd6f98d9a0db1ecb.jpg', 'fd792055c43cda1c.jpg', 'fd7b97d969759d0d.jpg', 'fd85a7d00f4a9a68.jpg', 'fd87a657d5602bc3.jpg', 'fd9bcf7d31bfca05.jpg', 'fdae39d37eb257d0.jpg', 'fdd47523e0c23e8a.jpg', 'fdd4b661370cb325.jpg', 'fe0a888ea2e2a514.jpg', 'fe26170f4f5b37ee.jpg', 'fe2bdd1f6fe54513.jpg', 'fe467add9b352b5a.jpg', 'fe88a3db72956871.jpg', 'fee63ecd033d68bd.jpg', 'ff1037c13eca9da4.jpg', 'ff433445f5d6e93e.jpg', 'ff6e24d938492ab3.jpg', 'ffcbd9e75d12d751.jpg', 'ffd454742a2d6e55.jpg', 'ffd93746c473dbec.jpg']
- size 16: ['06a17b977624912d.jpg', '115ebe16ee70bc47.jpg', '25ef80c8b4398073.jpg', '26b123b294288841.jpg', '2b288681f5ae8e81.jpg', '309bac2610d54211.jpg', '30d708310742c064.jpg', '40216dd3a7c8506e.jpg', '57a3daa976057da4.jpg', '59b1892413ad3b7e.jpg', '746a39a7329ea1f8.jpg', '8a2c5266239c435e.jpg', '99e4227ee0dc1ad0.jpg', 'dba5dbe6b6f82c73.jpg', 'dc54c63e70c3bddd.jpg', 'fbb7eb244fafce14.jpg']
- size 10: ['21750a1ee5aa9622.jpg', '56f07fa5ac5c7393.jpg', '71137ea449bcc567.jpg', '7983aa2d4726e3b7.jpg', '79eab56a16bdd23f.jpg', '81673365294c0680.jpg', '9717d4b8a6216bc0.jpg', 'ad841baf297326a1.jpg', 'e7a44c8f6b23a5d0.jpg', 'f523b5c1588d9655.jpg']
- size 7: ['1321916dfa54dfb2.jpg', '5a1b612a40bc6336.jpg', '6453b1008668657f.jpg', '84f4440e0b569541.jpg', '9c7598a7a397941e.jpg', 'd39fa61ef5fcff03.jpg', 'f382a1bc4bf05b58.jpg']
- size 7: ['185a443a9ae79db8.jpg', '262db4d5e0937a15.jpg', '764a47557f6c4a9f.jpg', 'b2b81dea971326c4.jpg', 'c9da15c4c1de9dbd.jpg', 'e34f3903f3475e14.jpg', 'ff1c64f80b2015d0.jpg']
- size 6: ['6e600cc4cff93c52.jpg', '82244e6332b10a80.jpg', '8ac24a2cf0777d2c.jpg', '8e46c174f0fe549f.jpg', 'a5ec04ec5949e9ca.jpg', 'cf1702fbd24b8f62.jpg']
- size 5: ['225932437675c372.jpg', '7a3f6382ea91ceab.jpg', 'c69b460a909e94c1.jpg', 'd3c9bedc9bf52dcf.jpg', 'd794ec879d47d8fa.jpg']
- size 5: ['8a3a3fea29d1d0c6.jpg', 'b33ff18a8967bb1c.jpg', 'b38191a49c60ac86.jpg', 'e42fcd65596f82c7.jpg', 'f4ede1fa7ff57d81.jpg']
- size 4: ['0401337c73ca83d1.jpg', '47eff516060f1b3e.jpg', 'b0d413d322a32916.jpg', 'cc6464159aafe5cc.jpg']
- size 4: ['06fecfd9e4377974.jpg', '4d78382054b3cef4.jpg', '678df373f3feeb85.jpg', 'b5611df4fa5059e8.jpg']

### EXIF coverage (all images)

- datetime: 2791 (18.5%)
- gps: 1219 (8.1%)
- camera_model: 2800 (18.5%)
- lens: 1120 (7.4%)
- maker_note: 2454 (16.2%)

### Timestamp bursts

- <60s gap: 235 groups, 2691 images (96.4% of timestamped)
- <300s gap: 93 groups, 2765 images (99.1% of timestamped)

### GPS proximity clusters (<100m)

- images with valid GPS: 1189 (30 dropped for non-finite/out-of-range EXIF GPS rationals), multi-image clusters: 39, total images in clusters: 1179

### phash cluster vs EXIF burst overlap

- Restricted to the 2791 images with both a valid phash and a parseable EXIF timestamp; phash clustering uses threshold=10, EXIF burst uses the 60s gap grouping.
- images with both signals: 2791
- in phash cluster: 314, in EXIF burst: 2691, in both: 311
- % of phash-clustered also in a burst: 99.0%
- % of burst images also phash-clustered: 11.6%

## 3. Resolution as a batch signal

151 distinct resolutions collapse into 125 buckets under +/-2px tolerance.

### Full resolution table

| width | height | count |
|---:|---:|---:|
| 385 | 294 | 1 |
| 469 | 565 | 1 |
| 520 | 867 | 1 |
| 530 | 811 | 1 |
| 545 | 859 | 1 |
| 546 | 699 | 1 |
| 554 | 683 | 1 |
| 558 | 809 | 1 |
| 563 | 374 | 1 |
| 572 | 386 | 1 |
| 572 | 1020 | 1 |
| 576 | 768 | 278 |
| 602 | 751 | 1 |
| 603 | 926 | 1 |
| 615 | 747 | 1 |
| 619 | 829 | 1 |
| 622 | 662 | 1 |
| 626 | 1152 | 1 |
| 639 | 446 | 1 |
| 640 | 825 | 1 |
| 642 | 1035 | 1 |
| 649 | 973 | 1 |
| 674 | 900 | 1 |
| 685 | 570 | 1 |
| 716 | 580 | 1 |
| 718 | 941 | 1 |
| 720 | 1280 | 119 |
| 722 | 1280 | 28 |
| 755 | 1004 | 1 |
| 758 | 951 | 1 |
| 760 | 529 | 1 |
| 811 | 1149 | 1 |
| 816 | 1025 | 1 |
| 820 | 547 | 835 |
| 829 | 566 | 1 |
| 829 | 1101 | 1 |
| 830 | 537 | 1 |
| 848 | 930 | 1 |
| 861 | 554 | 1 |
| 865 | 1134 | 1 |
| 871 | 672 | 1 |
| 872 | 1141 | 1 |
| 882 | 1012 | 1 |
| 925 | 542 | 1 |
| 936 | 790 | 1 |
| 940 | 707 | 1 |
| 951 | 984 | 1 |
| 957 | 659 | 1 |
| 960 | 1280 | 382 |
| 960 | 1705 | 1 |
| 960 | 1706 | 25 |
| 984 | 1185 | 1 |
| 984 | 1315 | 1 |
| 1005 | 851 | 1 |
| 1022 | 683 | 1 |
| 1022 | 823 | 1 |
| 1023 | 823 | 1 |
| 1024 | 682 | 244 |
| 1024 | 768 | 445 |
| 1030 | 822 | 1 |
| 1040 | 746 | 1 |
| 1085 | 841 | 1 |
| 1108 | 1185 | 1 |
| 1108 | 1204 | 1 |
| 1108 | 1476 | 112 |
| 1108 | 1477 | 3674 |
| 1108 | 1478 | 1674 |
| 1109 | 1479 | 1380 |
| 1136 | 1441 | 1 |
| 1156 | 816 | 1 |
| 1157 | 790 | 1 |
| 1159 | 812 | 1 |
| 1185 | 816 | 1 |
| 1200 | 800 | 217 |
| 1210 | 797 | 1 |
| 1216 | 834 | 1 |
| 1216 | 927 | 1 |
| 1280 | 720 | 136 |
| 1280 | 722 | 98 |
| 1280 | 853 | 131 |
| 1280 | 960 | 519 |
| 1280 | 1280 | 224 |
| 1361 | 1203 | 1 |
| 1375 | 1191 | 1 |
| 1420 | 1152 | 1 |
| 1474 | 1110 | 1 |
| 1476 | 1108 | 1 |
| 1477 | 813 | 1 |
| 1477 | 929 | 1 |
| 1477 | 1108 | 1651 |
| 1478 | 1108 | 184 |
| 1479 | 1109 | 300 |
| 1536 | 2048 | 93 |
| 1536 | 2730 | 6 |
| 1537 | 2048 | 208 |
| 1604 | 1022 | 1 |
| 1705 | 959 | 1 |
| 1706 | 960 | 73 |
| 2048 | 1536 | 73 |
| 2048 | 1537 | 142 |
| 2160 | 3840 | 15 |
| 2268 | 4032 | 34 |
| 2304 | 4096 | 7 |
| 2434 | 1366 | 1 |
| 2678 | 2008 | 1 |
| 2730 | 1536 | 32 |
| 2820 | 2115 | 1 |
| 2912 | 1699 | 1 |
| 2959 | 2219 | 1 |
| 3000 | 4000 | 2 |
| 3024 | 4032 | 1 |
| 3061 | 2296 | 1 |
| 3066 | 1843 | 1 |
| 3072 | 4080 | 25 |
| 3213 | 5712 | 14 |
| 3245 | 2437 | 1 |
| 3264 | 1840 | 8 |
| 3264 | 2448 | 1 |
| 3284 | 2463 | 1 |
| 3439 | 2579 | 1 |
| 3468 | 4624 | 20 |
| 3478 | 2608 | 1 |
| 3488 | 2616 | 1 |
| 3636 | 2727 | 1 |
| 3648 | 2736 | 3 |
| 3674 | 2756 | 1 |
| 3800 | 2850 | 1 |
| 3840 | 2160 | 22 |
| 3897 | 2922 | 1 |
| 4000 | 2256 | 250 |
| 4000 | 3000 | 127 |
| 4025 | 3019 | 1 |
| 4028 | 3021 | 2 |
| 4029 | 2266 | 3 |
| 4029 | 3022 | 1 |
| 4030 | 2267 | 1 |
| 4030 | 2686 | 1 |
| 4030 | 2687 | 6 |
| 4030 | 3022 | 23 |
| 4030 | 3023 | 4 |
| 4031 | 2267 | 110 |
| 4031 | 2687 | 2 |
| 4031 | 3023 | 39 |
| 4032 | 2256 | 6 |
| 4032 | 2267 | 1 |
| 4032 | 2268 | 284 |
| 4032 | 3024 | 709 |
| 4080 | 2296 | 8 |
| 4624 | 3468 | 1 |
| 5184 | 3888 | 14 |
| 5712 | 3213 | 10 |

### Buckets

| bucket | resolutions | images | distinct cameras | top camera | max dev (pp) | chi2 |
|---:|---|---:|---:|---|---:|---:|
| 60 | 1108x1476, 1108x1477, 1108x1478, 1109x1479 | 6840 | 0 | - | 2.91 | 370.9 |
| 77 | 1474x1110, 1476x1108, 1477x1108, 1478x1108, 1479x1109 | 2137 | 0 | - | 5.88 | 422.7 |
| 32 | 820x547 | 835 | 1 | DSC-RX100M5A | 9.65 | 475.9 |
| 117 | 4028x3021, 4029x3022, 4030x3022, 4030x3023, 4031x3023, 4032x3024 | 778 | 9 | iPhone 13 Pro Max | 15.00 | 2414.7 |
| 72 | 1280x960 | 519 | 0 | - | 8.10 | 345.0 |
| 54 | 1024x768 | 445 | 0 | - | 10.05 | 445.6 |
| 118 | 4029x2266, 4030x2267, 4031x2267, 4032x2267, 4032x2268 | 399 | 2 | iPhone 13 Pro Max | 11.42 | 347.6 |
| 47 | 960x1280 | 382 | 0 | - | 8.06 | 212.9 |
| 80 | 1536x2048, 1537x2048 | 301 | 0 | - | 15.50 | 214.0 |
| 11 | 576x768 | 278 | 0 | - | 9.44 | 447.2 |
| 114 | 4000x2256 | 250 | 1 | XQ-DC72 | 16.18 | 798.7 |
| 52 | 1022x683, 1024x682 | 245 | 0 | - | 15.16 | 215.3 |
| 70 | 1280x720, 1280x722 | 234 | 0 | - | 13.71 | 348.4 |
| 73 | 1280x1280 | 224 | 0 | - | 11.88 | 215.7 |
| 66 | 1200x800 | 217 | 1 | DSC-RX100M5A | 14.77 | 187.0 |
| 84 | 2048x1536, 2048x1537 | 215 | 0 | - | 8.73 | 127.3 |
| 26 | 720x1280, 722x1280 | 147 | 0 | - | - | - |
| 71 | 1280x853 | 131 | 1 | DSC-RX100M5A | - | - |
| 115 | 4000x3000 | 127 | 4 | OPPO A77 5G | - | - |
| 83 | 1705x959, 1706x960 | 74 | 0 | - | - | - |
| 86 | 2268x4032 | 34 | 2 | Pixel 6 | - | - |
| 90 | 2730x1536 | 32 | 0 | - | - | - |
| 48 | 960x1705, 960x1706 | 26 | 0 | - | - | - |
| 98 | 3072x4080 | 25 | 1 | Redmi 12 5G | - | - |
| 112 | 3840x2160 | 22 | 1 | Desire 12s | - | - |
| 105 | 3468x4624 | 20 | 1 | OPPO Reno6 Z 5G | - | - |
| 85 | 2160x3840 | 15 | 1 | Desire 12s | - | - |
| 99 | 3213x5712 | 14 | 1 | iPhone 16e | - | - |
| 123 | 5184x3888 | 14 | 1 | Canon PowerShot SX740 HS | - | - |
| 124 | 5712x3213 | 10 | 1 | iPhone 16e | - | - |
| 119 | 4030x2686, 4030x2687, 4031x2687 | 9 | 1 | iPhone 13 Pro Max | - | - |
| 101 | 3264x1840 | 8 | 1 | XQ-DC72 | - | - |
| 121 | 4080x2296 | 8 | 1 | Galaxy A55 5G | - | - |
| 87 | 2304x4096 | 7 | 1 | OPPO Reno12 5G | - | - |
| 120 | 4032x2256 | 6 | 1 | iPhone 13 Pro Max | - | - |
| 81 | 1536x2730 | 6 | 0 | - | - | - |
| 109 | 3648x2736 | 3 | 1 | motorola edge 50 pro | - | - |
| 53 | 1022x823, 1023x823 | 2 | 0 | - | - | - |
| 94 | 3000x4000 | 2 | 1 | OPPO A77 5G | - | - |
| 45 | 951x984 | 1 | 0 | - | - | - |
| 58 | 1108x1185 | 1 | 0 | - | - | - |
| 34 | 829x1101 | 1 | 0 | - | - | - |
| 4 | 545x859 | 1 | 0 | - | - | - |
| 0 | 385x294 | 1 | 0 | - | - | - |
| 95 | 3024x4032 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 79 | 1477x929 | 1 | 0 | - | - | - |
| 65 | 1185x816 | 1 | 0 | - | - | - |
| 7 | 558x809 | 1 | 0 | - | - | - |
| 78 | 1477x813 | 1 | 0 | - | - | - |
| 5 | 546x699 | 1 | 0 | - | - | - |
| 21 | 649x973 | 1 | 0 | - | - | - |
| 31 | 816x1025 | 1 | 0 | - | - | - |
| 29 | 760x529 | 1 | 0 | - | - | - |
| 51 | 1005x851 | 1 | 0 | - | - | - |
| 122 | 4624x3468 | 1 | 1 | OPPO Reno6 Z 5G | - | - |
| 22 | 674x900 | 1 | 0 | - | - | - |
| 43 | 936x790 | 1 | 0 | - | - | - |
| 68 | 1216x834 | 1 | 0 | - | - | - |
| 13 | 603x926 | 1 | 0 | - | - | - |
| 49 | 984x1185 | 1 | 0 | - | - | - |
| 103 | 3284x2463 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 100 | 3245x2437 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 44 | 940x707 | 1 | 0 | - | - | - |
| 82 | 1604x1022 | 1 | 0 | - | - | - |
| 111 | 3800x2850 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 8 | 563x374 | 1 | 0 | - | - | - |
| 96 | 3061x2296 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 63 | 1157x790 | 1 | 0 | - | - | - |
| 93 | 2959x2219 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 16 | 622x662 | 1 | 0 | - | - | - |
| 69 | 1216x927 | 1 | 0 | - | - | - |
| 9 | 572x386 | 1 | 0 | - | - | - |
| 108 | 3636x2727 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 17 | 626x1152 | 1 | 0 | - | - | - |
| 15 | 619x829 | 1 | 0 | - | - | - |
| 35 | 830x537 | 1 | 0 | - | - | - |
| 28 | 758x951 | 1 | 0 | - | - | - |
| 19 | 640x825 | 1 | 0 | - | - | - |
| 46 | 957x659 | 1 | 0 | - | - | - |
| 89 | 2678x2008 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 106 | 3478x2608 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 62 | 1156x816 | 1 | 0 | - | - | - |
| 88 | 2434x1366 | 1 | 0 | - | - | - |
| 2 | 520x867 | 1 | 0 | - | - | - |
| 56 | 1040x746 | 1 | 0 | - | - | - |
| 107 | 3488x2616 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 92 | 2912x1699 | 1 | 1 | XQ-DC72 | - | - |
| 74 | 1361x1203 | 1 | 0 | - | - | - |
| 59 | 1108x1204 | 1 | 0 | - | - | - |
| 64 | 1159x812 | 1 | 0 | - | - | - |
| 25 | 718x941 | 1 | 0 | - | - | - |
| 116 | 4025x3019 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 30 | 811x1149 | 1 | 0 | - | - | - |
| 24 | 716x580 | 1 | 0 | - | - | - |
| 102 | 3264x2448 | 1 | 1 | iPhone 6 | - | - |
| 41 | 882x1012 | 1 | 0 | - | - | - |
| 76 | 1420x1152 | 1 | 0 | - | - | - |
| 40 | 872x1141 | 1 | 0 | - | - | - |
| 38 | 865x1134 | 1 | 0 | - | - | - |
| 39 | 871x672 | 1 | 0 | - | - | - |
| 104 | 3439x2579 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 97 | 3066x1843 | 1 | 1 | iPhone 11 Pro | - | - |
| 10 | 572x1020 | 1 | 0 | - | - | - |
| 50 | 984x1315 | 1 | 0 | - | - | - |
| 14 | 615x747 | 1 | 0 | - | - | - |
| 23 | 685x570 | 1 | 0 | - | - | - |
| 42 | 925x542 | 1 | 0 | - | - | - |
| 33 | 829x566 | 1 | 0 | - | - | - |
| 91 | 2820x2115 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 110 | 3674x2756 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 75 | 1375x1191 | 1 | 0 | - | - | - |
| 37 | 861x554 | 1 | 0 | - | - | - |
| 12 | 602x751 | 1 | 0 | - | - | - |
| 27 | 755x1004 | 1 | 0 | - | - | - |
| 61 | 1136x1441 | 1 | 0 | - | - | - |
| 113 | 3897x2922 | 1 | 1 | iPhone 13 Pro Max | - | - |
| 20 | 642x1035 | 1 | 0 | - | - | - |
| 6 | 554x683 | 1 | 0 | - | - | - |
| 1 | 469x565 | 1 | 0 | - | - | - |
| 55 | 1030x822 | 1 | 0 | - | - | - |
| 3 | 530x811 | 1 | 0 | - | - | - |
| 36 | 848x930 | 1 | 0 | - | - | - |
| 18 | 639x446 | 1 | 0 | - | - | - |
| 57 | 1085x841 | 1 | 0 | - | - | - |
| 67 | 1210x797 | 1 | 0 | - | - | - |

### Bucket vs phash-cluster purity (threshold=10)

- non-singleton phash clusters: 167
- clusters entirely within one resolution bucket: 67 (40.1%)

## 4. Visual annotation audit

Pools: 10754 images with exactly 1 annotation, 3341 with 2-5, out of 15127 total images.

Contact sheets: `docs/audit/contact_sheet_overview.jpg`, `docs/audit/contact_sheet_single_annotation.jpg`, `docs/audit/contact_sheet_2_to_5_annotations.jpg`, `docs/audit/contact_sheet_most_annotations.jpg`

### single_annotation (15 images)

- `docs/audit/ac61c71b75f992e9_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/bcf88a2e5bc56410_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/37608217f4ec6b86_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/d50e36be9cb70080_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/0395f52721a29b6a_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/cbca425e8fd4f3ce_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/f1404febe2efff1c_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/962ef32f3351810a_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/a467de4c6c07603d_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/2e12365a052951e7_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/ea4a0361c7869a6e_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/670267fe267296f1_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/2693d4ca38fe06ee_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/4f21452d3761e4c1_1ann.jpg` — 1 annotation (bias class)
- `docs/audit/1370669b61b1477c_1ann.jpg` — 1 annotation (bias class)

### 2_to_5_annotations (15 images)

- `docs/audit/a82b6cf4e50026d0_3ann.jpg` — 3 annotations (bias class)
- `docs/audit/a53ac073a3aacad6_2ann.jpg` — 2 annotations (bias class)
- `docs/audit/7218a5d23e56fff9_4ann.jpg` — 4 annotations (bias class)
- `docs/audit/0608cacdca3d889a_4ann.jpg` — 4 annotations (bias class)
- `docs/audit/51f999ec8b80e7e5_2ann.jpg` — 2 annotations (bias class)
- `docs/audit/aebe5c2546a57e8b_4ann.jpg` — 4 annotations (bias class)
- `docs/audit/0a49010c74ccfcbb_3ann.jpg` — 3 annotations (bias class)
- `docs/audit/849e963057ca5de7_3ann.jpg` — 3 annotations (bias class)
- `docs/audit/a3067d80da7b305c_2ann.jpg` — 2 annotations (bias class)
- `docs/audit/d851234323d51aab_4ann.jpg` — 4 annotations (bias class)
- `docs/audit/d107bec480227ddf_2ann.jpg` — 2 annotations (bias class)
- `docs/audit/af1f5948c3e50ab7_4ann.jpg` — 4 annotations (bias class)
- `docs/audit/ed42171fe98e0323_2ann.jpg` — 2 annotations (bias class)
- `docs/audit/a8c2daa9ba6e43a4_2ann.jpg` — 2 annotations (bias class)
- `docs/audit/07d2e0c9931a4889_3ann.jpg` — 3 annotations (bias class)

### most_annotations (10 images)

- `docs/audit/0505048bf4d860e7_95ann.jpg` — 95 annotations (bias class)
- `docs/audit/9d7709f76d8993b2_82ann.jpg` — 82 annotations (bias class)
- `docs/audit/968c35388c527cf9_74ann.jpg` — 74 annotations (bias class)
- `docs/audit/137b024d68f6f7ef_71ann.jpg` — 71 annotations (bias class)
- `docs/audit/45bbed27ec2038b6_71ann.jpg` — 71 annotations (bias class)
- `docs/audit/6e1c971852fe608d_69ann.jpg` — 69 annotations (bias class)
- `docs/audit/eacab417a1b8d0c4_63ann.jpg` — 63 annotations (bias class)
- `docs/audit/4758e935c52abc87_59ann.jpg` — 59 annotations (bias class)
- `docs/audit/47f39dfacfdd3783_58ann.jpg` — 58 annotations (bias class)
- `docs/audit/95ea2737c6a9e124_57ann.jpg` — 57 annotations (bias class)

### r distribution for all 10754 single-annotation images

p5=0.1026, p25=0.2210, p50=0.3377, p75=0.4792, p95=0.7176

## 5. Detection cap headroom

Instances/image: min=1 median=1.0 max=95

| threshold | images over |
|---|---:|
| >20 | 97 |
| >33 | 33 |
| >50 | 13 |

### Images with >33 instances (33)

- `0505048bf4d860e7.jpg` (1536x2048, 95 instances): anthropogenic_fragment:83, soft_float:9, net_like_item:2, lighter:1
- `9d7709f76d8993b2.jpg` (4032x3024, 82 instances): plastic_bottle:62, foam_buoy_float:6, non_food_plastic_bottle:5, other:4, non_pet_food_beverage_container:3, soft_float:2
- `968c35388c527cf9.jpg` (4032x3024, 74 instances): plastic_bottle:55, foam_buoy_float:8, non_food_plastic_bottle:5, non_pet_food_beverage_container:2, anthropogenic_fragment:2, soft_float:2
- `137b024d68f6f7ef.jpg` (2048x1536, 71 instances): anthropogenic_fragment:49, soft_float:16, lighter:3, non_pet_food_beverage_container:1, fishing_buoy_float:1, other:1
- `45bbed27ec2038b6.jpg` (4000x3000, 71 instances): plastic_bottle:40, soft_float:11, plastic_bottle_cap:9, glass_bottle:4, food_wrapper:3, drink_carton:1, fishing_buoy_float:1, plastic_bag:1, anthropogenic_fragment:1
- `6e1c971852fe608d.jpg` (1536x2048, 69 instances): anthropogenic_fragment:49, soft_float:9, foam_buoy_float:7, other:2, metal_can:1, fishing_buoy_float:1
- `eacab417a1b8d0c4.jpg` (4032x3024, 63 instances): plastic_bottle:44, foam_buoy_float:11, foam_container:2, non_food_plastic_bottle:2, anthropogenic_fragment:2, non_food_plastic_container:1, textile:1
- `4758e935c52abc87.jpg` (1536x2048, 59 instances): anthropogenic_fragment:44, soft_float:8, fishing_buoy_float:2, foam_buoy_float:2, lighter:1, plastic_bottle_cap:1, textile:1
- `47f39dfacfdd3783.jpg` (1536x2048, 58 instances): anthropogenic_fragment:49, foam_buoy_float:4, lighter:2, fishing_buoy_float:1, net_like_item:1, soft_float:1
- `95ea2737c6a9e124.jpg` (1477x1108, 57 instances): anthropogenic_fragment:42, plastic_bottle:9, foam_buoy_float:3, soft_float:2, plastic_bottle_cap:1
- `24bf7ef4be2468fa.jpg` (4000x2256, 55 instances): anthropogenic_fragment:35, soft_float:13, fishing_buoy_float:6, fishing_gear:1
- `a464bfc6a580449c.jpg` (4032x3024, 54 instances): foam_buoy_float:40, anthropogenic_fragment:7, plastic_bottle:4, non_food_plastic_bottle:1, fishing_buoy_float:1, textile:1
- `944f9206aa0c28f9.jpg` (4000x2256, 53 instances): plastic_bottle:35, anthropogenic_fragment:12, foam_buoy_float:3, food_wrapper:1, other:1, textile:1
- `cf11505c14ae5b0b.jpg` (1108x1477, 49 instances): anthropogenic_fragment:38, soft_float:6, straw:2, foam_buoy_float:1, fishing_buoy_float:1, other:1
- `5195a133093f4e9a.jpg` (4000x3000, 47 instances): plastic_bottle:20, plastic_bottle_cap:8, anthropogenic_fragment:6, drink_carton:3, food_wrapper:3, glass_bottle:2, plastic_bag:1, fishing_buoy_float:1, other:1, straw:1, plastic_lid:1
- `ef6042bebd3a0009.jpg` (4032x3024, 45 instances): plastic_bottle:28, takeaway_beverage_cup:4, non_food_plastic_bottle:3, plastic_bottle_cap:3, other:1, non_pet_food_beverage_container:1, non_pet_food_container:1, plastic_lid:1, foam_buoy_float:1, disposable_food_container:1, drink_carton:1
- `32f4e50b7db1d1e0.jpg` (4032x3024, 43 instances): anthropogenic_fragment:18, foam_buoy_float:12, soft_float:9, plastic_bottle:3, non_food_plastic_bottle:1
- `00178fe98fb28616.jpg` (4000x2256, 42 instances): anthropogenic_fragment:33, soft_float:5, fishing_buoy_float:4
- `065682d7dea3e716.jpg` (1108x1477, 42 instances): anthropogenic_fragment:33, fishing_buoy_float:3, foam_buoy_float:3, soft_float:2, plastic_bottle_cap:1
- `b4a41da3c9a61a4f.jpg` (4000x2256, 42 instances): anthropogenic_fragment:31, plastic_bottle:6, plastic_bottle_cap:1, soft_float:1, fishing_buoy_float:1, net_like_item:1, straw:1
- `ccad8f1c01f97d20.jpg` (1108x1477, 42 instances): anthropogenic_fragment:41, plastic_bottle:1
- `54ca6900cc3a46a4.jpg` (1477x1108, 41 instances): anthropogenic_fragment:31, fishing_buoy_float:4, soft_float:4, foam_buoy_float:1, non_food_plastic_bottle:1
- `182208dc839e2a2d.jpg` (1477x1108, 38 instances): anthropogenic_fragment:19, foam_buoy_float:18, fishing_buoy_float:1
- `6878a6249d6707f3.jpg` (4032x3024, 37 instances): anthropogenic_fragment:29, foam_buoy_float:6, soft_float:1, fishing_buoy_float:1
- `f937557da59f3edf.jpg` (4032x3024, 37 instances): anthropogenic_fragment:15, foam_buoy_float:13, plastic_bottle:7, fishing_buoy_float:1, soft_float:1
- `454e0e79cca9b498.jpg` (4000x3000, 36 instances): plastic_bottle:30, foam_buoy_float:2, disposable_food_container:2, glass_bottle:1, other:1
- `72abd01fbd5bb822.jpg` (960x1280, 36 instances): anthropogenic_fragment:32, foam_buoy_float:2, other:1, non_pet_food_beverage_container:1
- `764c57ba34359117.jpg` (4032x3024, 36 instances): soft_float:16, anthropogenic_fragment:12, glass_bottle:2, textile:1, fishing_net_rope:1, plastic_bottle:1, non_food_plastic_bottle:1, other:1, plastic_bag:1
- `7472b76bdfa31bb4.jpg` (4032x2268, 35 instances): anthropogenic_fragment:11, plastic_bottle:9, foam_buoy_float:6, soft_float:4, foam_container:1, other:1, fishing_buoy_float:1, textile:1, non_food_plastic_bottle:1
- `aa8b65638e805c40.jpg` (4032x3024, 35 instances): plastic_bottle:23, foam_buoy_float:7, anthropogenic_fragment:2, fishing_buoy_float:1, non_food_plastic_container:1, foam_container:1
- `f73114afae24a385.jpg` (960x1280, 35 instances): anthropogenic_fragment:29, foam_buoy_float:3, soft_float:2, plastic_bottle:1
- `fb310249bbee9140.jpg` (4032x3024, 35 instances): plastic_bottle:25, foam_buoy_float:8, other:1, non_pet_food_beverage_container:1
- `71814370c7fd752f.jpg` (1108x1477, 34 instances): anthropogenic_fragment:12, fishing_buoy_float:7, foam_buoy_float:6, soft_float:3, foam_container:3, non_food_plastic_bottle:1, fishing_net_rope:1, plastic_bottle:1
