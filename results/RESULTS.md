# Results summary

All numbers: CASIA v2 source-disjoint split, per-image F1 over manipulated images, threshold 0.5 unless stated. Checkpoints and thresholds were chosen on validation only.

## CASIA v2 strict test

| Model | Params | Per-image F1 | IoU | Image AUC |
|---|---|---|---|---|
| C, MobileNetV3-Small, spatial (3 seeds) | 1.15 M | 0.331 ± 0.015 | 0.268 | 0.840 |
| D, MobileNetV3-Small + DCT (3 seeds) | 1.16 M | 0.337 ± 0.005 | 0.272 | 0.837 |
| D + ResNet-34 (3 seeds) | 21.5 M | 0.486 ± 0.006 | 0.435 | 0.934 |
| DSF-Net M0 (3 seeds) | 3.23 M | 0.453 ± 0.017 | 0.388 | 0.918 |
| DSF-Net M0 ensemble + flip TTA, validation threshold | 4 × 3.2 M | 0.498 | 0.421 | 0.950 |

## External datasets (no fine-tuning)

| Model | COVERAGE | Columbia | CASIA v1* |
|---|---|---|---|
| D, MobileNetV3-Small | 0.216 | 0.254 | 0.394 |
| D + ResNet-34 | 0.119 | 0.222 | 0.354 |
| DSF-Net M0 (3 seeds) | 0.132 | 0.301 | 0.442 |
| DSF-Net ensemble + TTA, validation threshold | 0.171 | 0.427 | 0.500 |

\*CASIA v1 shares source photographs with CASIA v2, so it is not a fully independent test.

## Main findings

1. The block-DCT frequency stream with plain concatenation helps, most on unseen datasets.
2. The proposed local adaptive gate does not beat concatenation; gate interventions show its local variation is not used.
3. A mid-size encoder (DSF-Net, 3.23 M) raises CASIA F1 by about a third and transfers better than ResNet-34; an SRM noise stream and a boundary loss gave no further gain.
4. Copy-move localization is the main weakness of every model.
5. A random (non source-disjoint) split inflates pixel F1 by about half without improving transfer.
