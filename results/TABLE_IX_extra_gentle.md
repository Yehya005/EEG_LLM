# Table IX-b: additional datasets (gentle DiffEEG arms)

Same 12 models, recipes, selection and seeds as Table IX. DiffEEG arm chosen on validation: {'mumtaz_matched': 'Full, backbone lr 1e-5 + LP-FT (3 head epochs)', 'eegmmidb': 'Full, backbone lr 1e-5 + layer-wise lr decay 0.5'}

| Model | seeds | Mumtaz Bal.Acc | Mumtaz ROC-AUC | MMIDB Bal.Acc | MMIDB ROC-AUC |
|---|---|---|---|---|---|
| *Task-specific (trained from scratch)* | | | | | |
| EEGNet | 3 | **0.867 ± 0.037** | **0.969 ± 0.006** | 0.680 ± 0.016 | 0.748 ± 0.007 |
| EEGConformer | 3 | 0.781 ± 0.005 | 0.908 ± 0.076 | **0.730 ± 0.012** | **0.811 ± 0.010** |
| ST-Transformer | 3 | 0.792 ± 0.013 | 0.872 ± 0.047 | 0.688 ± 0.011 | 0.759 ± 0.003 |
| SPaRCNet | 3 | 0.792 ± 0.043 | 0.920 ± 0.054 | 0.660 ± 0.006 | 0.726 ± 0.010 |
| ContraWR | 3 | 0.783 ± 0.023 | 0.916 ± 0.002 | 0.514 ± 0.008 | 0.521 ± 0.009 |
| CNN-Transformer | 3 | 0.756 ± 0.013 | 0.923 ± 0.012 | 0.509 ± 0.024 | 0.506 ± 0.015 |
| FFCL | 3 | 0.758 ± 0.024 | 0.898 ± 0.009 | 0.624 ± 0.017 | 0.669 ± 0.023 |
| *Foundation models (fine-tuned from released weights)* | | | | | |
| BIOT | 3 | 0.833 ± 0.027 | 0.931 ± 0.007 | 0.496 ± 0.005 | 0.503 ± 0.005 |
| LaBraM-Base | 3 | 0.773 ± 0.001 | 0.905 ± 0.050 | 0.644 ± 0.121 | 0.700 ± 0.152 |
| CBraMod | 3 | 0.755 ± 0.013 | 0.905 ± 0.028 | 0.658 ± 0.011 | 0.715 ± 0.016 |
| REVE-Base | 3 | 0.772 ± 0.000 | 0.883 ± 0.034 | 0.658 ± 0.028 | 0.723 ± 0.024 |
| *Ours* | | | | | |
| DiffEEG V2 | 3 | 0.798 ± 0.015 | 0.939 ± 0.013 | 0.656 ± 0.021 | 0.716 ± 0.023 |
