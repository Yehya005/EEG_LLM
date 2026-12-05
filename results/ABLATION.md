# Pretraining ablation: DiffEEG V2 pretrained vs random-init encoder

Same architecture, data, splits and recipe; only the encoder's initial weights differ.
Delta = pretrained - random (positive means pretraining helps).

| Level | Encoder | TUAB ROC-AUC | TUAB AUC-PR | TUAB Bal.Acc | TUEV Bal.Acc | TUEV kappa | Siena ROC-AUC | Siena AUC-PR |
|---|---|---|---|---|---|---|---|---|
| Frozen linear probe | pretrained | 0.821 (n=1) | 0.811 (n=1) | 0.744 (n=1) | 0.466 (n=1) | 0.367 (n=1) | 0.822 (n=1) | 0.154 (n=1) |
| Frozen linear probe | random | 0.703 (n=1) | 0.674 (n=1) | 0.654 (n=1) | 0.386 (n=1) | 0.302 (n=1) | 0.701 (n=1) | 0.022 (n=1) |
| Frozen linear probe | **Delta** | +0.118 | +0.137 | +0.090 | +0.080 | +0.065 | +0.121 | +0.132 |
| Full fine-tune, paper recipe (backbone lr 1e-06) | pretrained | 0.873 ± 0.001 (n=3) | 0.868 ± 0.002 (n=3) | 0.791 ± 0.000 (n=3) | 0.344 ± 0.059 (n=3) | 0.425 ± 0.052 (n=3) | 0.757 ± 0.024 (n=3) | 0.191 ± 0.045 (n=3) |
| Full fine-tune, paper recipe (backbone lr 1e-06) | random | 0.794 ± 0.003 (n=3) | 0.780 ± 0.007 (n=3) | 0.721 ± 0.002 (n=3) | 0.362 ± 0.024 (n=3) | 0.339 ± 0.056 (n=3) | 0.619 ± 0.095 (n=3) | 0.029 ± 0.016 (n=3) |
| Full fine-tune, paper recipe (backbone lr 1e-06) | **Delta** | +0.078 | +0.087 | +0.070 | -0.018 | +0.085 | +0.138 | +0.162 |
| Full fine-tune, backbone lr 0.0001 | pretrained | 0.862 ± 0.016 (n=3) | 0.841 ± 0.026 (n=3) | 0.792 ± 0.013 (n=3) | 0.487 ± 0.007 (n=3) | 0.497 ± 0.006 (n=3) | 0.781 ± 0.055 (n=3) | 0.183 ± 0.049 (n=3) |
| Full fine-tune, backbone lr 0.0001 | random | 0.863 ± 0.007 (n=3) | 0.851 ± 0.009 (n=3) | 0.790 ± 0.007 (n=3) | 0.458 ± 0.008 (n=3) | 0.506 ± 0.019 (n=3) | 0.818 ± 0.029 (n=3) | 0.208 ± 0.070 (n=3) |
| Full fine-tune, backbone lr 0.0001 | **Delta** | -0.001 | -0.010 | +0.003 | +0.028 | -0.009 | -0.036 | -0.025 |
| Full fine-tune, backbone lr 1e-05 | pretrained | 0.870 ± 0.004 (n=3) | 0.862 ± 0.009 (n=3) | 0.798 ± 0.003 (n=3) | 0.450 ± 0.033 (n=3) | 0.471 ± 0.007 (n=3) |  |  |
| Full fine-tune, backbone lr 1e-05 | random | 0.850 ± 0.004 (n=3) | 0.839 ± 0.004 (n=3) | 0.772 ± 0.004 (n=3) | 0.411 ± 0.007 (n=3) | 0.373 ± 0.024 (n=3) |  |  |
| Full fine-tune, backbone lr 1e-05 | **Delta** | +0.020 | +0.023 | +0.026 | +0.039 | +0.098 |  |  |
