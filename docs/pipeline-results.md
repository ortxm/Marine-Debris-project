
---

# run_pipeline.py: data/processed/boxes_checkpoint_best_ema.parquet, split=val, 4 config(s) in 2 pass(es)

| config | pass boxes | thr | k | tau | forced_group | note | AP@50 | mean det/img (post-cap) | max pre-cap det/img | n_images_capped |
|---|---|---|---|---|---|---|---|---|---|---|
| k3 | 30848 | 0.05 | 3 | 0.5 | [15, 19, 22, 26, 28, 29] |  | 0.7537 | 36.14 | 1228 | 417 |
| k6 | 30848 | 0.05 | 6 | 0.5 | [15, 19, 22, 26, 28, 29] | tau reused from k=3 -- no oracle tau tuned for k=6 | 0.7564 | 43.87 | 1470 | 544 |
| k10 | 30848 | 0.1 | 10 | 0.0 | [15, 22, 26, 28] |  | 0.7569 | 37.36 | 1231 | 378 |
| k1_top100 | 180339 | 0.01 | 1 | 0.0 | [15, 22, 26, 28] |  | 0.7153 | 88.05 | 400 | 1717 |

---

# run_pipeline.py: data/processed/boxes_checkpoint_best_ema.parquet, split=val, 2 config(s) in 1 pass(es)

| config | pass boxes | thr | k | tau | forced_group | note | AP@50 | mean det/img (post-cap) | max pre-cap det/img | n_images_capped |
|---|---|---|---|---|---|---|---|---|---|---|
| auto_thr05 | 30848 | 0.05 | auto | 0.5 | [15, 19, 22, 26, 28, 29] |  | 0.7525 | 52.28 | 1202 | 654 |
  - `auto_thr05` k_img distribution (images per k value): {1: np.int64(147), 2: np.int64(100), 3: np.int64(89), 4: np.int64(75), 5: np.int64(62), 6: np.int64(40), 7: np.int64(65), 8: np.int64(23), 9: np.int64(44), 10: np.int64(1697)}
| auto_thr10 | 30848 | 0.1 | auto | 0.5 | [15, 19, 22, 26, 28, 29] |  | 0.7549 | 38.13 | 715 | 366 |
  - `auto_thr10` k_img distribution (images per k value): {1: np.int64(41), 2: np.int64(44), 3: np.int64(38), 4: np.int64(45), 5: np.int64(54), 6: np.int64(37), 7: np.int64(29), 8: np.int64(18), 9: np.int64(35), 10: np.int64(2000)}

---

# run_pipeline.py: data/processed/boxes_checkpoint_best_ema_test.parquet, split=test, 1 config(s) in 1 pass(es)

| config | pass boxes | thr | k | tau | forced_group | note | mean det/img (post-cap) | max pre-cap det/img | n_images_capped | submission path |
|---|---|---|---|---|---|---|---|---|---|---|
| checkpoint_best_ema_k10 | 12262 | 0.1 | 10 | 0.0 | [15, 22, 26, 28] |  | 35.22 | 1090 | 295 | /root/project/docs/submission_checkpoint_best_ema_k10.csv |

Single test config: also copied to canonical `/root/project/docs/submission.csv`.
