import io
from pathlib import Path

import pandas as pd
from scipy.io import arff

DATA_PATH = Path(__file__).resolve().parents[1] / 'data' / 'ThoraricSurgery.arff'
BINARY = ['PRE7', 'PRE8', 'PRE9', 'PRE10', 'PRE11', 'PRE17',
          'PRE19', 'PRE25', 'PRE30', 'PRE32']
CONTINUOUS = ['PRE4', 'PRE5', 'AGE']
ORDINAL = ['PRE6', 'PRE14']
NUMERIC = BINARY + CONTINUOUS + ORDINAL
DIAGNOSES = [f'DGN{i}' for i in range(1, 9)]


def load_data(path=None):
    """Load, encode and validate the UCI Thoracic Surgery data.

    Return a DataFrame containing the 16 predictor variables for each observation
    and a Series of class labels (-1 for survival, +1 for death).

    Binary and ordinal predictors are numerically encoded, while
    DGN maintains its original categorical representation.

    Use the original UCI ARFF file unless a path is supplied.
    """
    raw = (DATA_PATH if path is None else Path(path)).read_bytes()
    records, _ = arff.loadarff(io.StringIO(raw.decode('utf-8-sig')))
    df = pd.DataFrame(records)
    for column in df.select_dtypes(include=['object']).columns:
        df[column] = df[column].map(
            lambda value: value.decode('utf-8') if isinstance(value, bytes) else value
        )
    if df.shape != (470, 17):
        raise ValueError(f'Unexpected data shape: {df.shape}')
    y = df.pop('Risk1Yr').map({'T': 1, 'F': -1})
    X = df.copy()
    for column in BINARY:
        X[column] = X[column].map({'T': 1, 'F': 0})
    X['PRE6'] = X['PRE6'].map({'PRZ0': 0, 'PRZ1': 1, 'PRZ2': 2})
    X['PRE14'] = X['PRE14'].map({'OC11': 1, 'OC12': 2, 'OC13': 3, 'OC14': 4})
    for column in CONTINUOUS:
        X[column] = pd.to_numeric(X[column], errors='raise')
    if X.isna().any().any() or y.isna().any():
        raise ValueError('Missing data or unrecognised category.')
    if not set(X['DGN']).issubset(DIAGNOSES):
        raise ValueError('Unknown diagnosis code.')
    if y.value_counts().to_dict() != {-1: 400, 1: 70}:
        raise ValueError('Unexpected label distribution.')
    return X, y.astype(int)


def encode_for_lp(X):
    """Expand DGN into eight indicator columns"""
    indicators = pd.DataFrame(
        {f'DGN_{i}': (X['DGN'] == f'DGN{i}').astype(int) for i in range(1, 9)},
        index=X.index,
    )
    return pd.concat([indicators, X.drop(columns='DGN')], axis=1).to_numpy(float)
