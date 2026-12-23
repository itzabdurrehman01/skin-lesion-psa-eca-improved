| Evaluation criterion | Original (baseline) | Improved w/o pretraining (ablation) | Improved |
|---|---|---|---|
| Architecture | PSA-ECA ResNet-style (Liu et al. 2025), random init | PSA-ECA ResNet-style (Liu et al. 2025), random init, dropout 0.3 | PSA-ECA ResNet-style (Liu et al. 2025), ImageNet-initialised, dropout 0.3 |
| Dataset | ISIC 2019, same split (8166/2722/2723) | ISIC 2019, same split (8166/2722/2723) | ISIC 2019, same split (8166/2722/2723) |
| Loss | CE | focal (g=2.0) + class-balanced weights | focal (g=2.0) + class-balanced weights |
| Augmentation | crop + h-flip | crop/scale, h+v flip, rotation, colour jitter | crop/scale, h+v flip, rotation, colour jitter |
| Accuracy | 0.4767 | 0.4781 | 0.5527 |
| Accuracy 95% CI | 0.458-0.495 | 0.460-0.497 | 0.533-0.571 |
| Macro precision | 0.3368 | 0.3755 | 0.4902 |
| Macro recall (sensitivity) | 0.3339 | 0.4126 | 0.5389 |
| Macro F1 | 0.3297 | 0.3865 | 0.5006 |
| Macro F1 95% CI | 0.307-0.353 | 0.362-0.410 | 0.474-0.523 |
| Balanced accuracy | 0.3339 | 0.4126 | 0.5389 |
| Macro AUC (OvR) | 0.7977 | 0.8195 | 0.8853 |
| Cohen kappa | 0.3443 | 0.3592 | 0.4548 |
| Malignant sensitivity | 0.6833 | 0.6713 | 0.6913 |
| Malignant specificity | 0.6607 | 0.6877 | 0.7931 |
| Classes with zero recall | SCC | none | none |
| Macro F1 with TTA | 0.3356 | 0.3889 | 0.5091 |
| Best epoch / selected by | 10 / val accuracy | 10 / val macro_f1 | 10 / val macro_f1 |
| Parameters (M) | 12.54 | 12.54 | 12.54 |
| GFLOPs / image | 5.07 | 5.07 | 5.07 |
| Training time (total) | 10.4 min (62 s/epoch) | 14.7 min (88 s/epoch) | 15.1 min (90 s/epoch) |
| Inference (ms/img, batched, GPU) | 3.30 | 2.54 | 3.52 |
| Latency (ms, 1 img, GPU) | 17.1 | 17.6 | 17.0 |
| Latency (ms, 1 img, CPU) | 105.3 | 147.6 | 110.1 |
| Checkpoint size (MB) | 48.2 | 48.2 | 48.2 |