# RF-DETR Medium zero-shot (COCO-pretrained) class-agnostic recall baseline
- Val split: 2342 images, 4831 GT boxes
- Resolution: 1024, score threshold for parquet/recall: 0.01
- Mean boxes/image (at threshold 0.01): 284.89
- **Overall class-agnostic recall @ IoU 0.5: 0.8207** (3965/4831)

## Recall by COCO size bucket
| bucket | recall | matched | total |
|---|---|---|---|
| small_<32^2 | 0.4667 | 7 | 15 |
| medium_32^2-96^2 | 0.4932 | 291 | 590 |
| large_>96^2 | 0.8677 | 3667 | 4226 |

## Audit images
Green = GT, Red = predictions with score >= 0.3 (display threshold only, not used in any recall number above).

- `docs/audit/detector/00439c8b772e3d8a_audit.jpg`
- `docs/audit/detector/0101243674894aeb_audit.jpg`
- `docs/audit/detector/00088fbda38bff1f_audit.jpg`
- `docs/audit/detector/023d174d0c395300_audit.jpg`
- `docs/audit/detector/035e552ddf0312a7_audit.jpg`

---

# Detection-budget sweep (post zero-shot)

Headline 0.8207 was measured at 284.9 boxes/image (num_queries=300, essentially the whole proposal set). Real budget is 100 detections/image TOTAL, shared across k class hypotheses per box. Sweeps below find the operating-point recall.

## Sweep 1: recall @ IoU 0.5 vs score threshold

| threshold | recall | mean boxes/img | max boxes/img |
|---|---|---|---|
| 0.01 | 0.8207 | 284.89 | 300 |
| 0.05 | 0.6903 | 29.60 | 300 |
| 0.10 | 0.5933 | 6.81 | 108 |
| 0.20 | 0.4618 | 1.96 | 23 |
| 0.30 | 0.3693 | 1.11 | 16 |
| 0.50 | 0.2449 | 0.61 | 11 |
| 0.70 | 0.1755 | 0.42 | 10 |

## Sweep 2: recall @ IoU 0.5 vs top-N boxes/image (by objectness)

N=33/50/100 pair with k=3/2/1 against the 100-detection cap.

| N | recall | matched | total |
|---|---|---|---|
| 10 | 0.6104 | 2949 | 4831 |
| 20 | 0.6543 | 3161 | 4831 |
| 30 | 0.6816 | 3293 | 4831 |
| 33 | 0.6874 | 3321 | 4831 |
| 50 | 0.7174 | 3466 | 4831 |
| 100 | 0.7649 | 3695 | 4831 |
| 150 | 0.7899 | 3816 | 4831 |
| 300 | 0.8207 | 3965 | 4831 |

## Recall by RELATIVE size bucket (sqrt(area)/sqrt(image_area)), full 0.01-threshold set

Absolute-pixel COCO buckets put only 15/4831 GT instances in "small" (sources run to 4032x3024) -- that described dataset scale, not detector capability. This is the relative version; use it for all size reporting from here on.

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.4434 | 184 | 415 |
| medium_0.05-0.15 | 0.6856 | 1132 | 1651 |
| large_>=0.15 | 0.9580 | 2649 | 2765 |

## Recall by RELATIVE size bucket at N=33

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.2578 | 107 | 415 |
| medium_0.05-0.15 | 0.4924 | 813 | 1651 |
| large_>=0.15 | 0.8684 | 2401 | 2765 |

## Recall by RELATIVE size bucket at N=100

| bucket | recall | matched | total |
|---|---|---|---|
| small_<0.05 | 0.3590 | 149 | 415 |
| medium_0.05-0.15 | 0.6111 | 1009 | 1651 |
| large_>=0.15 | 0.9175 | 2537 | 2765 |

## Detection-budget estimate: recall(N) x oracle-box AP@50

recall(N) from Sweep 2 above; oracle-box AP@50 from docs/e2e-results.md (measured with perfect boxes at that k). Product is an ESTIMATE, not a measurement -- it assumes the classifier's oracle-box AP@50 transfers unchanged onto the live detector's boxes at that N.

| N | k | recall(N) | oracle AP@50 | product |
|---|---|---|---|---|
| 100 | 1 | 0.7649 | 0.7994 | 0.6114 |
| 50 | 2 | 0.7174 | 0.8400 | 0.6027 |
| 33 | 3 | 0.6874 | 0.8495 | 0.5840 |
| 10 | 10 | 0.6104 | 0.8595 | 0.5247 |

**Best product: N=100, k=1 -> 0.6114**
