# Table IX (re-run on identical splits) -- DiffEEG arm chosen on validation among paper-recipe AND gentle (lr 1e-5) arms

Every model trained/fine-tuned by us on the same TUAB (5 s) and TUEV (6-class, BIOT protocol) windows and splits, selected on validation, mean ± sd over seeds. Balanced accuracy for TUAB uses a decision threshold chosen on validation.
DiffEEG arm chosen on validation: {'mumtaz': 'Full, backbone lr 1e-5 + LP-FT (3 head epochs)', 'tuev': 'Full, backbone lr 1e-5 + LP-FT (3 head epochs)', 'eegmmidb': 'Full, backbone lr 1e-5 + layer-wise lr decay 0.5', 'tuab5s': 'Full, backbone lr 1e-5 + SSL flip', 'mumtaz_matched': 'Full, backbone lr 1e-5 + LP-FT (3 head epochs)', 'siena': 'Full, backbone lr 1e-6'}

| Model | Params (M) | seeds | TUAB Bal.Acc | TUAB ROC-AUC | TUAB AUC-PR | TUEV Bal.Acc | TUEV kappa |
|---|---|---|---|---|---|---|---|
| *Task-specific (trained from scratch)* | | | | | | | |
| EEGNet | 0.005 | 3 | 0.776 ± 0.003 | 0.854 ± 0.002 | 0.840 ± 0.004 | 0.206 ± 0.013 | 0.126 ± 0.056 |
| EEGConformer | 0.97 | 3 | **0.808 ± 0.005** | **0.884 ± 0.004** | **0.893 ± 0.003** | 0.451 ± 0.005 | 0.377 ± 0.034 |
| ST-Transformer | 3.43 | 3 | 0.800 ± 0.002 | 0.868 ± 0.003 | 0.823 ± 0.007 | 0.403 ± 0.025 | 0.316 ± 0.030 |
| SPaRCNet | 0.99 | 3 | 0.790 ± 0.007 | 0.866 ± 0.007 | 0.849 ± 0.008 | 0.480 ± 0.033 | 0.431 ± 0.023 |
| ContraWR | 1.57 | 3 | 0.772 ± 0.003 | 0.842 ± 0.006 | 0.833 ± 0.005 | 0.422 ± 0.031 | 0.372 ± 0.049 |
| CNN-Transformer | 3.16 | 3 | 0.780 ± 0.003 | 0.850 ± 0.002 | 0.841 ± 0.009 | 0.401 ± 0.010 | 0.341 ± 0.047 |
| FFCL | 2.42 | 3 | 0.774 ± 0.003 | 0.844 ± 0.004 | 0.842 ± 0.007 | 0.447 ± 0.026 | 0.358 ± 0.021 |
| *Foundation models (fine-tuned from released weights)* | | | | | | | |
| BIOT | 3.19 | 3 | 0.770 ± 0.010 | 0.845 ± 0.010 | 0.839 ± 0.012 | 0.532 ± 0.055 | 0.510 ± 0.034 |
| LaBraM-Base | 5.82 | 3 | 0.796 ± 0.002 | 0.873 ± 0.001 | 0.869 ± 0.003 | **0.612 ± 0.008** | **0.576 ± 0.038** |
| CBraMod | 4.88 | 3 | 0.798 ± 0.007 | 0.862 ± 0.006 | 0.854 ± 0.005 | 0.570 ± 0.013 | 0.499 ± 0.028 |
| REVE-Base | 69.19 | 3 | 0.792 ± 0.014 | 0.858 ± 0.015 | 0.860 ± 0.015 | 0.445 ± 0.049 | 0.443 ± 0.026 |
| *Ours* | | | | | | | |
| DiffEEG V2 | 40.70 | 3 | 0.795 ± 0.001 | 0.868 ± 0.001 | 0.861 ± 0.004 | 0.444 ± 0.002 | 0.484 ± 0.009 |
