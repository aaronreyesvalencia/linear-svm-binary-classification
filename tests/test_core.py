import unittest

import numpy as np
import pandas as pd

from src.data import NUMERIC, encode_for_lp
from src.experiment import make_svm, metrics, select_C
from src.separability import check_separability


class CoreTests(unittest.TestCase):
    def test_separable_hulls(self):
        X = np.array([[-2, 0], [-1, 0], [1, 0], [2, 0]])
        self.assertIs(check_separability(X, [-1, -1, 1, 1])['separable'], True)

    def test_intersecting_hulls(self):
        X = np.array([[-1, -1], [1, 1], [-1, 1], [1, -1]])
        result = check_separability(X, [-1, -1, 1, 1])
        self.assertIs(result['separable'], False)
        self.assertLess(result['max_equality_residual'], 1e-8)

    def test_report_confusion_matrix(self):
        y = [-1] * 80 + [1] * 14
        pred = [-1] * 57 + [1] * 23 + [-1] * 6 + [1] * 8
        result = metrics(y, pred)
        self.assertAlmostEqual(result['accuracy'], 65 / 94)
        self.assertAlmostEqual(result['balanced_accuracy'], (57/80 + 8/14)/2)
        self.assertEqual((result['TN'], result['FP'], result['FN'], result['TP']),
                         (57, 23, 6, 8))

    def test_selection_order(self):
        scores = pd.DataFrame({'C': [10, 1, 0.1, 0.01],
                               'balanced_accuracy': [0.6, 0.6, 0.6, 0.5],
                               'f1_positive': [0.2, 0.3, 0.3, 0.9]})
        self.assertEqual(select_C(scores), 0.1)

    def test_encoding_and_pipeline(self):
        X = pd.DataFrame({column: [0., 1., 2., 3.] for column in NUMERIC})
        X['DGN'] = ['DGN1', 'DGN2', 'DGN1', 'DGN2']
        y = [-1, -1, 1, 1]
        self.assertEqual(encode_for_lp(X).shape, (4, 23))
        model = make_svm(0.1, True).fit(X, y)
        transformed = model.named_steps['preprocessing'].transform(X)
        self.assertEqual(transformed.shape, (4, 23))
        self.assertTrue(np.all(np.isin(transformed[:, -8:], [0, 1])))


if __name__ == '__main__':
    unittest.main()
