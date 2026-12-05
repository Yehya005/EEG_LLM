# DiffEEG V2 fine-tuning techniques (all training labels)

Same splits and protocol as Table IX; mean ± sd over seeds; best per column in bold.
Paper recipe: backbone lr 1e-6. Gentle: 1e-5. Strong: 1e-4 (random init catches up there).

| Method | n | TUAB ROC-AUC | TUAB AUC-PR | TUAB Bal.Acc | TUEV Bal.Acc | TUEV kappa |
|---|---|---|---|---|---|---|
| Frozen linear probe (reference) | 1 | 0.821 | 0.811 | 0.744 | 0.466 | 0.367 |
| Head only (frozen backbone) | 3 | 0.798 ± 0.004 | 0.792 ± 0.004 | 0.723 ± 0.003 | 0.272 ± 0.033 | 0.337 ± 0.055 |
| Partial, backbone lr 1e-6 | 3 | 0.867 ± 0.000 | 0.863 ± 0.001 | 0.789 ± 0.000 | 0.382 ± 0.009 | 0.444 ± 0.002 |
| Partial, backbone lr 1e-6 + SSL flip | 3 | 0.868 ± 0.001 | 0.866 ± 0.002 | 0.789 ± 0.001 | 0.384 ± 0.007 | 0.469 ± 0.016 |
| Full, backbone lr 1e-6 | 3 | **0.873 ± 0.001** | 0.868 ± 0.002 | 0.791 ± 0.000 | 0.344 ± 0.059 | 0.425 ± 0.052 |
| Partial, backbone lr 1e-5 | 3 | 0.872 ± 0.002 | **0.869 ± 0.001** | 0.795 ± 0.001 | 0.446 ± 0.008 | 0.468 ± 0.038 |
| Partial, backbone lr 1e-5 + SSL band | 3 | 0.868 ± 0.005 | 0.866 ± 0.006 | 0.791 ± 0.003 | 0.470 ± 0.051 | 0.458 ± 0.044 |
| Partial, backbone lr 1e-5 + SSL flip | 3 | 0.867 ± 0.004 | 0.861 ± 0.007 | 0.791 ± 0.004 | 0.417 ± 0.027 | 0.444 ± 0.036 |
| Full, backbone lr 1e-5 | 3 | 0.870 ± 0.004 | 0.862 ± 0.009 | **0.798 ± 0.003** | 0.450 ± 0.033 | 0.471 ± 0.007 |
| Full, backbone lr 1e-5 + LP-FT (3 head epochs) | 3 | 0.867 ± 0.003 | 0.859 ± 0.004 | 0.792 ± 0.003 | 0.444 ± 0.002 | 0.484 ± 0.009 |
| Full, backbone lr 1e-5 + SSL flip | 3 | 0.868 ± 0.001 | 0.861 ± 0.004 | 0.795 ± 0.001 | 0.433 ± 0.024 | 0.444 ± 0.007 |
| Full, backbone lr 1e-5 + layer-wise lr decay 0.5 | 3 | **0.873 ± 0.001** | 0.868 ± 0.002 | 0.796 ± 0.001 | 0.467 ± 0.025 | 0.448 ± 0.028 |
| Full, backbone lr 1e-4 | 3 | 0.862 ± 0.016 | 0.841 ± 0.026 | 0.792 ± 0.013 | **0.487 ± 0.007** | 0.497 ± 0.006 |
| Full, backbone lr 1e-6 [random init] | 3 | 0.794 ± 0.003 | 0.780 ± 0.007 | 0.721 ± 0.002 | 0.362 ± 0.024 | 0.339 ± 0.056 |
| Full, backbone lr 1e-5 [random init] | 3 | 0.850 ± 0.004 | 0.839 ± 0.004 | 0.772 ± 0.004 | 0.411 ± 0.007 | 0.373 ± 0.024 |
| Full, backbone lr 1e-4 [random init] | 3 | 0.863 ± 0.007 | 0.851 ± 0.009 | 0.790 ± 0.007 | 0.458 ± 0.008 | **0.506 ± 0.019** |
