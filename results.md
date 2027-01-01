# Results log

Validation cities: mumbai, bordeaux, rennes (never used for training)
Train: 11 OSCD cities, 559 patches of 96x96 | Model: SiamUNet (FC-Siam-diff), 484,881 params

## Experiments

| Date | Run | What changed | Best val F1 | P | R | Notes |
|---|---|---|---|---|---|---|
| 2026-12-09 | differencing | classical baseline, top-5% threshold | ~0.26 (avg of 3 cities) | | | no learning |
| 2026-12-18 | v1 | weighted BCE (pos_weight 41), Adam 1e-3, flips/rot90, 50 epochs | 0.192 | ~0.10 | ~0.73 | flags almost everything; F1 unstable between epochs |
| 2026-12-22 | v2 | + per-band normalisation, pos_weight √41 ≈ 6.4, cosine LR | 0.283 (0.286 @ t=0.4) | 0.21 | 0.44 | stable; peak before epoch 40 (mild overfitting); P ~0.20 at every threshold |
| 2026-12-29 | v3 | v2 + per-date photometric aug (gain 0.8–1.2, band 0.95–1.05, bias ±0.02, p=0.8) | 0.263 (t=0.5) | 0.26 | 0.26 | LOST to v2 on val; more cautious (P up, R down) |

## Takeaways
- v1 → v2: class weight too strong was the main problem; cosine LR fixed epoch-to-epoch instability.
- False alarms are confident (precision does not rise with threshold) → need to look at maps.


## Whole-city comparison (fair, threshold 0.4, v2 checkpoint)

| City | Dates | Differencing F1 | Network F1 |
|---|---|---|---|
| mumbai | Nov 2015 → Mar 2018 | 0.251 | 0.437 |
| rennes | Aug 2015 → Jun 2017 | 0.399 | 0.490 |
| bordeaux | May 2016 → Oct 2017 | 0.132 | 0.098 |
| **all 3 pooled** | | **0.258** (P 0.18, R 0.43) | **0.270** (P 0.19, R 0.50) |

## Takeaways
- Network wins clearly on same-season pairs (Mumbai +0.19, Rennes +0.09), loses on Bordeaux (spring vs autumn).
- Hypothesis: false alarms come from seasonal vegetation change near buildings. To check: bordeaux.png false alarms on fields/trees?
- Network output is spatially smoother (blobby) than differencing (speckled).



## TEST SET (10 unseen cities, v2 checkpoint, threshold 0.4 fixed from val)

| City | Dates | Change % | Diff F1 | Net F1 |
|---|---|---|---|---|
| valencia | Jul 2016 → Nov 2017 | 0.44 | 0.033 | 0.011 |
| montpellier | Aug 2015 → Oct 2017 | 6.79 | 0.552 | 0.567 |
| lasvegas | Aug 2015 → Feb 2018 | 7.67 | 0.653 | 0.687 |
| dubai | Dec 2015 → Mar 2018 | 9.92 | 0.385 | 0.509 |
| rio | Apr 2016 → Oct 2017 | 5.69 | 0.316 | 0.458 |
| norcia | Jul 2015 → Oct 2017 | 1.32 | 0.035 | 0.200 |
| brasilia | Sep 2015 → Oct 2017 | 2.58 | 0.213 | 0.418 |
| chongqing | Apr 2017 → Apr 2018 | 7.21 | 0.389 | 0.595 |
| saclay_w | Mar 2016 → Aug 2017 | 1.14 | 0.021 | 0.238 |
| milano | Dec 2016 → Jan 2018 | 0.80 | 0.160 | 0.597 |
| **pooled** | | | **0.386** (P 0.39, R 0.38) | **0.407** (P 0.29, R 0.71) |

## Takeaways
- Network beats differencing on 9/10 unseen cities; pooled +0.021.
- Valencia failure: scene-wide false alarms from global illumination shift (Jul vs Nov); rank-based differencing immune.
- Season alone does not explain failures (saclay_w, norcia change season but network wins).
- Next: v3 = per-date photometric augmentation, selected on val.


## v3 whole-city validation (threshold 0.5)

| City | Differencing F1 | v2 F1 | v3 F1 |
|---|---|---|---|
| mumbai | 0.251 | 0.437 | 0.328 |
| rennes | 0.399 | 0.490 | 0.497 |
| bordeaux | 0.132 | 0.098 | 0.112 |
| **pooled** | **0.258** | **0.270** | 0.265 |

Decision: v3 NOT selected (pooled val 0.265 < 0.270). v2 remains the main model.

## v3 test set (run after v3 had lost on val; for the record only, NOT used for selection)
Pooled F1 0.411 (P 0.31, R 0.60) vs v2 0.407. Difference within noise. Valencia 0.012 (v2 0.011): photometric aug did not fix it.

## Takeaways
- Photometric augmentation (±20%) makes the model more conservative but does not improve F1 on val.
- Valencia failure is NOT explained by a moderate brightness shift → needs a different diagnosis.
- Lesson: decide on val, test once. Test results must not choose the model.


## LEVIR-CD (0.5 m RGB, Texas; 445 train / 64 val / 128 test pairs)

| Date | Run | What changed | Best val F1 | P | R | Notes |
|---|---|---|---|---|---|---|
| 2026-12-30 | levir_v1 | v2 recipe, in_ch=3, random 256 crops ×4/img, batch 8, 50 ep | 0.845 (t=0.5) | 0.84 | 0.85 | plateau from ep ~34; threshold-insensitive |

Test: _fill in after evaluate_levir_test.py_
Published reference: FC-Siam-Diff ≈ 0.87 F1 on LEVIR-CD test.

## Takeaways
- Same model: OSCD val 0.28 vs LEVIR val 0.845 → resolution, 26× more data, cleaner building-only labels, single region (Texas).
- LEVIR's train/val/test come from one region, so its score says less about worldwide generalisation than OSCD's.

LEVIR-CD TEST (levir_v1, threshold 0.5 from val, 128 pairs, pooled): F1 0.842, IoU 0.727, P 0.86, R 0.83
Published FC-Siam-Diff: F1 86.85, IoU 76.76, P 91.03, R 83.05 → recall matches, gap is precision (more false alarms).

## Takeaways
- Val 0.845 ≈ test 0.842 → no overfitting to val.
- Per-image F1 is undefined on no-change images (TP always 0) → use pooled F1; worst-5 list needs truth/pred pixel counts to interpret.

## LEVIR-CD (RGB, 0.5 m; 445 train / 64 val / 128 test pairs)

| Run | What changed | Val F1 | Test F1 | Test IoU | P | R |
|---|---|---|---|---|---|---|
| levir_v1 | OSCD v2 recipe, 256x256 crops, 50 epochs | 0.845 | 0.842 | 0.727 | 0.86 | 0.83 |
| levir_v2 | 100 epochs | 0.857 | 0.853 | 0.744 | 0.86 | 0.84 |

Decision: levir_v2 selected on validation F1.
- Four of the five lowest-scoring test pairs have no real change, and the model correctly predicts none (F1 is undefined there).
- The fifth (image 83) has a 230-pixel change that the model misses.