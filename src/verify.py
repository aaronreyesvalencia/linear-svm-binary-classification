"""Compare newly generated results with the historical notebook summaries."""

import argparse
from pathlib import Path

import pandas as pd


def verify(results, reference):
    for name in ('cv_summary', 'test_metrics'):
        expected = pd.read_csv(reference / f'{name}.csv')
        actual = pd.read_csv(results / f'{name}.csv')
        pd.testing.assert_frame_equal(
            actual[expected.columns].round(4), expected, check_dtype=False)

    columns = ['seed', 'status', 'separable']
    expected = pd.read_csv(reference / 'separability.csv')
    actual = pd.read_csv(results / 'separability.csv')
    pd.testing.assert_frame_equal(actual[columns], expected[columns])
    if not ((actual['max_equality_residual'] < 1e-8).all()
            and (actual['min_coefficient'] >= -1e-8).all()):
        raise ValueError('LP certificate exceeds numerical tolerance.')
    print('All historical CV/test metrics and LP outcomes match.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--reference', type=Path, default=Path('reference_results'))
    args = parser.parse_args()
    verify(args.results, args.reference)


if __name__ == '__main__':
    main()
