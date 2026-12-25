"""Convex hull intersection test for binary classification training sets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.model_selection import train_test_split

from src.data import load_data, encode_for_lp


def check_separability(X, y):
    """A feasible LP certifies intersecting convex hulls (non-separability).

    Note that the objective function is constant on the feasible set given that sum(alpha) = 1.
    """
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or set(y) != {-1, 1}:
        raise ValueError('Expected a matrix and labels from both classes.')
    positive, negative = X[y == 1], X[y == -1]
    k, dimension = positive.shape
    l = len(negative)
    A_eq = np.vstack([
        np.hstack([positive.T, -negative.T]),
        np.r_[np.ones(k), np.zeros(l)],
        np.r_[np.zeros(k), np.ones(l)],
    ])
    b_eq = np.r_[np.zeros(dimension), 1, 1]
    result = linprog(np.r_[-np.ones(k), np.zeros(l)], A_eq=A_eq,
                     b_eq=b_eq, bounds=(0, None), method='highs')
    return {
        'status': {0: 'feasible', 2: 'infeasible'}.get(result.status, 'inconclusive'),
        'separable': {0: False, 2: True}.get(result.status),
        'max_equality_residual': (np.max(np.abs(A_eq @ result.x - b_eq))
                                  if result.status == 0 else np.nan),
        'min_coefficient': np.min(result.x) if result.status == 0 else np.nan,
        'solver_message': result.message,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Local original UCI ARFF file')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    X, y = load_data(args.data)
    X = encode_for_lp(X)
    rows = []
    for seed in range(20):
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=seed)
        rows.append({'seed': seed, **check_separability(X_train, y_train)})
    table = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / 'separability.csv', index=False)
    print(table.drop(columns='solver_message').to_string(index=False))


if __name__ == '__main__':
    main()
