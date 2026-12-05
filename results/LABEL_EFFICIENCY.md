# Label efficiency: DiffEEG V2 pretrained vs random-init encoder

Class-stratified fraction of the training labels (subset drawn per seed); validation
and test unchanged. Fine-tunes keep the full-data step budget and schedule.
Delta = pretrained - random. Mean ± sd over seeds.

| Labels | Method | Encoder | TUAB ROC-AUC | TUAB AUC-PR | TUEV Bal.Acc | TUEV kappa |
|---|---|---|---|---|---|---|
| 1% | Frozen probe | pretrained | 0.711 ± 0.004 | 0.669 ± 0.004 | 0.300 ± 0.011 | 0.317 ± 0.032 |
| 1% | Frozen probe | random | 0.579 ± 0.010 | 0.528 ± 0.010 | 0.215 ± 0.002 | 0.112 ± 0.024 |
| 1% | Frozen probe | Delta | **+0.132** | **+0.141** | **+0.085** | **+0.205** |
| 1% | Fine-tune (lr 1e-4) | pretrained | 0.791 ± 0.005 | 0.769 ± 0.008 | 0.383 ± 0.012 | 0.454 ± 0.032 |
| 1% | Fine-tune (lr 1e-4) | random | 0.652 ± 0.032 | 0.612 ± 0.036 | 0.263 ± 0.019 | 0.247 ± 0.043 |
| 1% | Fine-tune (lr 1e-4) | Delta | **+0.139** | **+0.157** | **+0.120** | **+0.207** |
| 5% | Frozen probe | pretrained | 0.776 ± 0.002 | 0.747 ± 0.001 | 0.401 ± 0.013 | 0.382 ± 0.036 |
| 5% | Frozen probe | random | 0.641 ± 0.004 | 0.602 ± 0.005 | 0.299 ± 0.057 | 0.196 ± 0.084 |
| 5% | Frozen probe | Delta | **+0.135** | **+0.146** | **+0.102** | **+0.185** |
| 5% | Fine-tune (lr 1e-4) | pretrained | 0.850 ± 0.010 | 0.841 ± 0.012 | 0.446 ± 0.049 | 0.516 ± 0.032 |
| 5% | Fine-tune (lr 1e-4) | random | 0.776 ± 0.002 | 0.750 ± 0.014 | 0.345 ± 0.012 | 0.413 ± 0.055 |
| 5% | Fine-tune (lr 1e-4) | Delta | **+0.075** | **+0.091** | **+0.101** | **+0.103** |
| 10% | Frozen probe | pretrained | 0.797 ± 0.003 | 0.776 ± 0.003 | 0.383 ± 0.039 | 0.291 ± 0.092 |
| 10% | Frozen probe | random | 0.666 ± 0.002 | 0.633 ± 0.003 | 0.346 ± 0.014 | 0.266 ± 0.010 |
| 10% | Frozen probe | Delta | **+0.131** | **+0.143** | **+0.038** | **+0.025** |
| 10% | Fine-tune (lr 1e-4) | pretrained | 0.870 ± 0.002 | 0.866 ± 0.005 | 0.433 ± 0.023 | 0.484 ± 0.015 |
| 10% | Fine-tune (lr 1e-4) | random | 0.836 ± 0.009 | 0.821 ± 0.007 | 0.421 ± 0.014 | 0.419 ± 0.058 |
| 10% | Fine-tune (lr 1e-4) | Delta | **+0.033** | **+0.044** | **+0.012** | **+0.065** |
| 100% | Frozen probe | pretrained | 0.821 | 0.811 | 0.466 | 0.367 |
| 100% | Frozen probe | random | 0.703 | 0.674 | 0.386 | 0.302 |
| 100% | Frozen probe | Delta | **+0.118** | **+0.137** | **+0.080** | **+0.065** |
| 100% | Fine-tune (lr 1e-4) | pretrained | 0.862 ± 0.016 | 0.841 ± 0.026 | 0.487 ± 0.007 | 0.497 ± 0.006 |
| 100% | Fine-tune (lr 1e-4) | random | 0.863 ± 0.007 | 0.851 ± 0.009 | 0.458 ± 0.008 | 0.506 ± 0.019 |
| 100% | Fine-tune (lr 1e-4) | Delta | **-0.001** | **-0.010** | **+0.028** | **-0.009** |
