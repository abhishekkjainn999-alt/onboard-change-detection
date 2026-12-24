# Results log

Validation cities: mumbai, bordeaux, rennes (never used for training)
Train: 11 OSCD cities, 559 patches of 96x96 | Model: SiamUNet (FC-Siam-diff), 484,881 params

## Experiments

| Date | Run | What changed | Best val F1 | P | R | Notes |
|---|---|---|---|---|---|---|
| 2026-12-09 | differencing | classical baseline, top-5% threshold | ~0.26 (avg of 3 cities) | | | no learning |
| 2026-12-18 | v1 | weighted BCE (pos_weight 41), Adam 1e-3, flips/rot90, 50 epochs | 0.192 | ~0.10 | ~0.73 | flags almost everything; F1 unstable between epochs |
| 2026-12-22 | v2 | + per-band normalisation, pos_weight √41 ≈ 6.4, cosine LR | 0.283 (0.286 @ t=0.4) | 0.21 | 0.44 | stable; peak before epoch 40 (mild overfitting); P ~0.20 at every threshold |

## Takeaways
- v1 → v2: class weight too strong was the main problem; cosine LR fixed epoch-to-epoch instability.
- False alarms are confident (precision does not rise with threshold) → need to look at maps.