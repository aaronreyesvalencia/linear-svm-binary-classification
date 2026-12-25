# Verified experimental results

This directory contains the experimental results obtained using the current implementation and the original Thoracic Surgery Data dataset. These results were compared with the reference values from the original project, stored in reference_results/.

## Environment

- Python: 3.13.5 (Linux)
- Direct dependencies and their versions: see requirements-verified.txt.
- ARFF SHA-256: `a92b446b681138619ac3e210d5641744fe77b039c2b7219456a21533e36f3015`
- Dataset: Lubicz et al., *Thoracic Surgery Data*, UCI Machine Learning Repository, https://doi.org/10.24432/C5Z60N.

## Checks

- All four reference cross-validation metrics agree to four decimal places for the 12 SVM configurations.
- The selected values of $C$ and the three test confusion matrices agree exactly with the reference results. All reference test metrics agree to four decimal places.
- All 20 linear separability tests agree with the reference results. The maximum equality residual is approximately $2.09 \times 10^{-14}$.
- All five unit tests passed.

## Contents

The CSV files contain individual and aggregated cross-validation results, final test metrics and linear separability results. The accompanying figures represent mean balanced accuracy and sensitivity as functions of $C$, together with the three test confusion matrices.

The CSV field `recall_positive` denotes sensitivity (recall for label +1).

The verification concerns the numerical results of the experiments, rather than the theoretical developments and illustrative examples presented in the report.