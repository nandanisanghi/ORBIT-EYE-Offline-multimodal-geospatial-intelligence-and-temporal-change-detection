# LEVIR-CD benchmark: ORBIT-EYE

Generated 2026-12-03T20:21:50+00:00. Reproduce with `python run.py levir`.

LEVIR-CD, official test split, 256x256 crops (2,048 pairs, 0.5 m RGB). Source mirror: huggingface.co/datasets/ericyu/LEVIRCD_Cropped256 (imagery stored as JPEG).

| Method | Precision | Recall | F1 | IoU | OA |
|---|---|---|---|---|---|
| ORBIT-EYE RGB zero-shot (unsupervised, 2 params calibrated on train) | 9.69 | 13.96 | **11.44** | 6.07 | 88.99 |
| ORBIT-EYE trained baseline, raw pixels (GBDT, CPU) | 45.22 | 58.34 | 50.95 | 34.18 | 94.28 |
| ORBIT-EYE trained baseline + spatial consistency | 54.02 | 52.94 | **53.47** | 36.49 | 95.31 |
| *FC-Siam-diff (2018) (published, deep CNN/Transformer, GPU)* | 89.53 | 83.31 | 86.31 | 75.92 | – |
| *BIT (2021) (published, deep CNN/Transformer, GPU)* | 89.24 | 89.37 | 89.31 | 80.68 | – |
| *ChangeFormer (2022) (published, deep CNN/Transformer, GPU)* | 92.05 | 88.80 | 90.40 | 82.48 | – |

Building-object recall (objects with >= 50% of pixels detected): zero-shot 5.69%, trained 55.45%.

No-change crops (1113 of 2048): crops with a false detection of >= 50 px: zero-shot 1020, trained 487.

Trained baseline: 1,081,200 sampled pixels from 900 train crops, 107 features, fit in 329.8 s on CPU; threshold 0.5 and min area 80 px chosen on held-out *train* crops. Test labels were never used for tuning.

Runtime: 3058.0 ms per 256x256 crop (both methods, CPU).

Published rows (same cropped protocol, not re-run here): FC-Siam-diff and ChangeFormer from arXiv:2201.01293; BIT from arXiv:2402.06994.
