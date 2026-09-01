
---

# run_pipeline.py: data/processed/boxes_checkpoint_best_ema.parquet, split=val, 4 config(s) in 2 pass(es)

| config | pass boxes | thr | k | tau | forced_group | note | AP@50 | mean det/img (post-cap) | max pre-cap det/img | n_images_capped |
|---|---|---|---|---|---|---|---|---|---|---|
| k3 | 30848 | 0.05 | 3 | 0.5 | [15, 19, 22, 26, 28, 29] |  | 0.7537 | 36.14 | 1228 | 417 |
| k6 | 30848 | 0.05 | 6 | 0.5 | [15, 19, 22, 26, 28, 29] | tau reused from k=3 -- no oracle tau tuned for k=6 | 0.7564 | 43.87 | 1470 | 544 |
| k10 | 30848 | 0.1 | 10 | 0.0 | [15, 22, 26, 28] |  | 0.7569 | 37.36 | 1231 | 378 |
| k1_top100 | 180339 | 0.01 | 1 | 0.0 | [15, 22, 26, 28] |  | 0.7153 | 88.05 | 400 | 1717 |
