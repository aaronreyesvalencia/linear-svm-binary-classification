# Linear Support Vector Machines (SVMs) for Binary Classification

Collaborative undergraduate project developed for the Operations Research course at the University of Málaga (2026–2027). Our work explores the mathematical foundations of linear support vector machines and their application to an imbalanced binary classification problem, including an empirical comparison of standard and class-weighted models.

**Authors:** Marta Zambrana, Aarón Reyes, Pablo Gómez and Valentina Broggi.

## Dataset and methodology

The [Thoracic Surgery Data](https://doi.org/10.24432/C5Z60N) dataset contains 470 observations, each of which is described by 16 predictor variables and a binary response variable indicating whether the patient died within one year of surgery.

Death and survival were encoded as $+1$ and $-1$, respectively, with 70 observations in the positive class and 400 in the negative class. Binary predictors were encoded as 0 and 1, while the ordinal predictors `PRE6` and `PRE14` were mapped to consecutive integers preserving their natural ordering. The categorical predictor `DGN` was one-hot encoded using eight binary indicators. Each observation was thus represented by a feature vector $`\boldsymbol{x}_i \in \mathbb{R}^{23}`$ and a class label $`y_i \in \{-1,+1\}`$.

We conducted the experiments as follows:
1. We tested whether the convex hulls of the two classes intersected for 20 randomly extracted stratified training sets (seeds 0–19) by solving a linear programming feasibility problem for each choice. In all cases, the problem was feasible, indicating that none of the training sets was linearly separable. This ruled out the use of linear hard-margin SVMs and was the main motivation for introducing the soft-margin formulation.
2. We performed a stratified random split of the dataset, allocating 80% of the observations to training and 20% to testing (seed 42). We then applied stratified five-fold cross-validation to the 376 training observations (seed 42).
3. We compared standard and class-weighted linear soft-margin SVMs for values of the penalty parameter $`C\in\{0.001,0.01,0.1,1,10,100\}`$. At each iteration of cross-validation, the 15 predictor variables other than the one-hot indicators were standardised using only the corresponding training observations.
4. We selected the value of $C$ that maximised the mean balanced accuracy for each model. Ties were broken by choosing the highest mean positive-class $F_1$ score and, if necessary, the smallest value of $C$. We then retrained both models on the entire training set using their respective selected values of $C$. Finally, we evaluated both models on the test set and compared their performance with that of a baseline classifier that always predicts the majority class.

## Experimental results

| Model | Selected $C$ | Accuracy | Balanced Accuracy | Sensitivity | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Majority predictor | — | 0.851 | 0.500 | 0.000 | 0 | 0 | 80 | 14 |
| Unweighted soft-margin SVM | 0.001 | 0.851 | 0.500 | 0.000 | 0 | 0 | 80 | 14 |
| Class-weighted soft-margin SVM | 0.1 | 0.691 | 0.642 | 0.571 | 8 | 23 | 57 | 6 |

The unweighted SVM and the majority predictor predicted survival for all 94 patients. Both achieved 85.1% accuracy but missed all 14 deaths. The class-weighted SVM identified 8 of the 14 deaths and misclassified 23 of the 80 survivors. As a result, accuracy fell to 69.1% while balanced accuracy rose from 50.0% to 64.2%.

The original report contains the mathematical background and figures in Spanish. See [the report (PDF)](report/SVM_report.pdf), `reference_results/` for the rounded results from the original experiments, and `verified_results/` for the detailed numerical results and corresponding figures.

## Run locally

Python 3.12 or 3.13 is recommended. From the repository root, create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

- Windows (PowerShell): `.\.venv\Scripts\Activate.ps1`
- Windows (Command Prompt): `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

Install the dependencies and run the experiments:

```bash
python -m pip install -r requirements.txt
python -m src.separability
python -m src.experiment
```

Run the unit tests and compare the numerical results with the reference results:

```bash
python -m unittest discover -s tests -v
python -m src.verify
```

Both experiments use the original ARFF file included in `data/` by default. To use a different local copy, pass `--data path/to/ThoraricSurgery.arff` to either experiment.

The generated CSV files and figures are saved in `results/` by default. An alternative output directory can be specified using `--output PATH` and passed to the verification module using `--results PATH`.

To reproduce the computational environment used to obtain the results in `verified_results/`, install the direct dependencies listed in `requirements-verified.txt` in a fresh Python 3.13 environment.

## Layout

```text
data/                      original UCI dataset and attribution
src/data.py                data loading and encoding
src/separability.py        linear separability tests via linear programming
src/experiment.py          preprocessing, cross-validation, model selection
                           and test evaluation
src/verify.py              verification against reference results
tests/test_core.py         unit tests
reference_results/         reference results from the original project
verified_results/          detailed experimental results and figures
report/                    LaTeX source, figures and compiled PDF
requirements.txt           project dependencies
requirements-verified.txt  direct dependencies used for verification
```

## Attribution

The original dataset is redistributed unchanged under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence. See `data/README.md` for the dataset citation and further details.

No licence has been specified for the source code or the report.
