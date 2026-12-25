"""Compare unweighted and class-weighted linear soft-margin SVMs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from src.data import DIAGNOSES, NUMERIC, load_data

SEED = 42
C_VALUES = (0.001, 0.01, 0.1, 1, 10, 100)
METRICS = ['accuracy', 'balanced_accuracy', 'precision_positive',
           'recall_positive', 'f1_positive', 'specificity']


def make_svm(C, weighted=False):
    """Build a linear soft-margin SVM pipeline with optional
    class weighting."""
    preprocessing = ColumnTransformer([
        ('numeric', StandardScaler(), NUMERIC),
        ('diagnosis', OneHotEncoder(categories=[DIAGNOSES],
                                    handle_unknown='ignore', sparse_output=False), ['DGN']),
    ])
    return Pipeline([
        ('preprocessing', preprocessing),
        ('svm', SVC(kernel='linear', C=C,
                    class_weight='balanced' if weighted else None)),
    ])


def metrics(y_true, y_pred):
    """Compute binary classification metrics and confusion matrix counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[-1, 1]).ravel()
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'precision_positive': precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        'recall_positive': recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        'f1_positive': f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        'specificity': recall_score(y_true, y_pred, pos_label=-1, zero_division=0),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
    }


def cross_validate(factory, X, y, folds):
    """Fit a fresh model for each fold and return the corresponding metrics."""
    rows = []
    for fold, (train, validation) in enumerate(folds, start=1):
        model = factory()
        model.fit(X.iloc[train], y.iloc[train])
        rows.append({'fold': fold, **metrics(y.iloc[validation],
                                              model.predict(X.iloc[validation]))})
    return pd.DataFrame(rows)


def select_C(summary):
    """Rank by mean balanced accuracy, then positive F1, then smaller C."""
    return summary.sort_values(['balanced_accuracy', 'f1_positive', 'C'],
                               ascending=[False, False, True]).iloc[0]['C']


def plot_cv(summary, output):
    for metric, ylabel in [('balanced_accuracy', 'Balanced accuracy'),
                           ('recall_positive', 'Sensitivity')]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for name, group in summary.groupby('model', sort=False):
            group = group.sort_values('C')
            ax.plot(group['C'], group[metric], marker='o', label=name)
        if metric == 'balanced_accuracy':
            ax.axhline(0.5, linestyle='--', color='grey', label='Majority baseline')
        ax.set(xscale='log', xlabel='C', ylabel=ylabel, ylim=(-0.02, 1.02))
        ax.legend()
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(output / f'{metric}_by_C.pdf')
        plt.close(fig)


def run_experiment(X, y, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
                 .split(X_train, y_train))
    baseline_cv = cross_validate(lambda: DummyClassifier(strategy='most_frequent'),
                                 X_train, y_train, folds)
    baseline_cv.to_csv(output / 'baseline_cv.csv', index=False)

    fold_scores, summaries = [], []
    for name, weighted in [('unweighted', False), ('weighted', True)]:
        for C in C_VALUES:
            scores = cross_validate(lambda: make_svm(C, weighted), X_train, y_train, folds)
            fold_scores.append(scores.assign(model=name, C=C))
            means = scores[METRICS].mean().to_dict()
            std = {f'{key}_std': value for key, value in scores[METRICS].std().items()}
            summaries.append({'model': name, 'C': C, **means, **std})
    summary = pd.DataFrame(summaries)
    pd.concat(fold_scores, ignore_index=True).to_csv(output / 'cv_folds.csv', index=False)
    summary.to_csv(output / 'cv_summary.csv', index=False)
    plot_cv(summary, output)

    selected = {name: select_C(group) for name, group in summary.groupby('model')}
    models = [('majority', None, DummyClassifier(strategy='most_frequent'))]
    for name, weighted in [('unweighted', False), ('weighted', True)]:
        C = selected[name]
        models.append((name, C, make_svm(C, weighted)))
    results = []
    for name, C, model in models:
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        results.append({'model': name, 'C': C, **metrics(y_test, prediction)})
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            y_test, prediction, labels=[-1, 1],
            display_labels=['Survival', 'Death'], values_format='d', ax=ax)
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(output / f'confusion_{name}.pdf')
        plt.close(fig)
    test = pd.DataFrame(results)
    test.to_csv(output / 'test_metrics.csv', index=False)
    return summary, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Local original UCI ARFF file')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    summary, test = run_experiment(*load_data(args.data), args.output)
    print(summary[['model', 'C', 'accuracy', 'balanced_accuracy', 'recall_positive', 'f1_positive']]
          .round(4).to_string(index=False))
    print(test.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
