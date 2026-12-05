# Comparison table

Primary metric: AUROC for the binary datasets, balanced accuracy for TUEV (6-class).
Best value per column in bold. Fine-tune rows are mean ± sd over seeds.

## Primary metric

| Method | Model | tusz | tuab5s | siena | bonn | tuev |
|---|---|---|---|---|---|---|
| Frozen linear probe | BIOT | 0.760 | 0.847 | 0.707 | 0.979 |  |
| Frozen linear probe | CBraMod | 0.855 |  | 0.850 | **0.996** |  |
| Frozen linear probe | DiffEEG V1 | 0.814 | 0.761 | 0.764 | 0.982 | 0.396 |
| Frozen linear probe | DiffEEG V1 (AH run) | 0.813 | 0.760 | 0.777 | 0.982 |  |
| Frozen linear probe | DiffEEG V1, noised input (AH run) | 0.748 |  |  |  |  |
| Frozen linear probe | DiffEEG V2 | 0.816 | 0.821 | 0.822 | 0.989 | 0.466 |
| Frozen linear probe | DiffEEG V2 (random init) |  | 0.703 | 0.701 |  | 0.386 |
| Frozen linear probe | EEGDM | **0.874** | 0.869 | **0.915** | 0.994 |  |
| Frozen linear probe | EEGMamba |  |  | 0.855 | 0.948 |  |
| Frozen linear probe | LaBraM | 0.845 | 0.788 | 0.797 | 0.995 |  |
| Fine-tune: full | DiffEEG V2 |  | 0.873 ± 0.001 (n=3) | 0.757 ± 0.024 (n=3) | 0.993 | 0.344 ± 0.059 (n=3) |
| Fine-tune: full | DiffEEG V2 (random init) |  | 0.794 ± 0.003 (n=3) | 0.619 ± 0.095 (n=3) | 0.992 | 0.362 ± 0.024 (n=3) |
| Fine-tune: full (backbone lr 0.0001) | DiffEEG V2 |  | 0.862 ± 0.016 (n=3) | 0.781 ± 0.055 (n=3) |  | **0.487 ± 0.007 (n=3)** |
| Fine-tune: full (backbone lr 0.0001) | DiffEEG V2 (random init) |  | 0.863 ± 0.007 (n=3) | 0.818 ± 0.029 (n=3) |  | 0.458 ± 0.008 (n=3) |
| Fine-tune: full (backbone lr 1e-05) | DiffEEG V2 |  | 0.870 ± 0.004 (n=3) |  |  | 0.450 ± 0.033 (n=3) |
| Fine-tune: full (backbone lr 1e-05) | DiffEEG V2 (random init) |  | 0.850 ± 0.004 (n=3) |  |  | 0.411 ± 0.007 (n=3) |
| Fine-tune: full (backbone lr 1e-05) + LLRD 0.5 | DiffEEG V2 |  | **0.873 ± 0.001 (n=3)** |  |  | 0.467 ± 0.025 (n=3) |
| Fine-tune: full (backbone lr 1e-05) + LP-FT | DiffEEG V2 |  | 0.867 ± 0.003 (n=3) |  |  | 0.444 ± 0.002 (n=3) |
| Fine-tune: full + SSL flip (backbone lr 1e-05) | DiffEEG V2 |  | 0.868 ± 0.001 (n=3) |  |  | 0.433 ± 0.024 (n=3) |
| Fine-tune: head | DiffEEG V2 |  | 0.798 ± 0.004 (n=3) | 0.602 | 0.989 | 0.272 ± 0.033 (n=3) |
| Fine-tune: partial | DiffEEG V2 |  | 0.867 ± 0.000 (n=3) | 0.740 | 0.983 | 0.382 ± 0.009 (n=3) |
| Fine-tune: partial (backbone lr 1e-05) | DiffEEG V2 |  | 0.872 ± 0.002 (n=3) |  |  | 0.446 ± 0.008 (n=3) |
| Fine-tune: partial + SSL band (backbone lr 1e-05) | DiffEEG V2 |  | 0.868 ± 0.005 (n=3) |  |  | 0.470 ± 0.051 (n=3) |
| Fine-tune: partial + SSL flip | DiffEEG V2 |  | 0.868 ± 0.001 (n=3) | 0.749 | 0.986 | 0.384 ± 0.007 (n=3) |
| Fine-tune: partial + SSL flip (backbone lr 1e-05) | DiffEEG V2 |  | 0.867 ± 0.004 (n=3) |  |  | 0.417 ± 0.027 (n=3) |

## Macro F1

| Method | Model | tusz | tuab5s | siena | bonn | tuev |
|---|---|---|---|---|---|---|
| Frozen linear probe | BIOT | 0.544 | 0.772 | 0.455 | 0.900 |  |
| Frozen linear probe | CBraMod | 0.586 |  | 0.502 | 0.903 |  |
| Frozen linear probe | DiffEEG V1 | 0.575 | 0.699 | 0.521 | 0.913 | 0.326 |
| Frozen linear probe | DiffEEG V1 (AH run) | 0.575 | 0.696 | 0.522 | 0.913 |  |
| Frozen linear probe | DiffEEG V1, noised input (AH run) | 0.541 |  |  |  |  |
| Frozen linear probe | DiffEEG V2 | 0.558 | 0.745 | 0.537 | 0.913 | 0.362 |
| Frozen linear probe | DiffEEG V2 (random init) |  | 0.654 | 0.463 |  | 0.319 |
| Frozen linear probe | EEGDM | **0.642** | 0.792 | 0.534 | **0.915** |  |
| Frozen linear probe | EEGMamba |  |  | 0.482 | 0.906 |  |
| Frozen linear probe | LaBraM | 0.589 | 0.714 | 0.478 | 0.890 |  |
| Fine-tune: full | DiffEEG V2 |  | 0.792 ± 0.000 (n=3) | 0.482 ± 0.010 (n=3) | 0.167 | 0.340 ± 0.076 (n=3) |
| Fine-tune: full | DiffEEG V2 (random init) |  | 0.722 ± 0.002 (n=3) | 0.396 ± 0.161 (n=3) | 0.410 | 0.323 ± 0.019 (n=3) |
| Fine-tune: full (backbone lr 0.0001) | DiffEEG V2 |  | 0.793 ± 0.014 (n=3) | 0.530 ± 0.003 (n=3) |  | 0.429 ± 0.019 (n=3) |
| Fine-tune: full (backbone lr 0.0001) | DiffEEG V2 (random init) |  | 0.791 ± 0.007 (n=3) | 0.529 ± 0.035 (n=3) |  | 0.429 ± 0.027 (n=3) |
| Fine-tune: full (backbone lr 1e-05) | DiffEEG V2 |  | **0.799 ± 0.003 (n=3)** |  |  | 0.427 ± 0.014 (n=3) |
| Fine-tune: full (backbone lr 1e-05) | DiffEEG V2 (random init) |  | 0.773 ± 0.004 (n=3) |  |  | 0.355 ± 0.017 (n=3) |
| Fine-tune: full (backbone lr 1e-05) + LLRD 0.5 | DiffEEG V2 |  | 0.796 ± 0.001 (n=3) |  |  | 0.428 ± 0.027 (n=3) |
| Fine-tune: full (backbone lr 1e-05) + LP-FT | DiffEEG V2 |  | 0.792 ± 0.003 (n=3) |  |  | 0.429 ± 0.010 (n=3) |
| Fine-tune: full + SSL flip (backbone lr 1e-05) | DiffEEG V2 |  | 0.795 ± 0.001 (n=3) |  |  | 0.400 ± 0.010 (n=3) |
| Fine-tune: head | DiffEEG V2 |  | 0.724 ± 0.004 (n=3) | 0.524 | 0.583 | 0.271 ± 0.044 (n=3) |
| Fine-tune: partial | DiffEEG V2 |  | 0.790 ± 0.001 (n=3) | **0.650** | 0.167 | 0.381 ± 0.006 (n=3) |
| Fine-tune: partial (backbone lr 1e-05) | DiffEEG V2 |  | 0.795 ± 0.002 (n=3) |  |  | 0.424 ± 0.013 (n=3) |
| Fine-tune: partial + SSL band (backbone lr 1e-05) | DiffEEG V2 |  | 0.792 ± 0.003 (n=3) |  |  | **0.440 ± 0.035 (n=3)** |
| Fine-tune: partial + SSL flip | DiffEEG V2 |  | 0.790 ± 0.001 (n=3) | 0.595 | 0.167 | 0.389 ± 0.009 (n=3) |
| Fine-tune: partial + SSL flip (backbone lr 1e-05) | DiffEEG V2 |  | 0.792 ± 0.004 (n=3) |  |  | 0.392 ± 0.038 (n=3) |
