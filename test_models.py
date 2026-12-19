"""Optional model checks use synthetic records only."""
import unittest

import numpy as np

from models import classify, group


class ModelChecks(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(8).uniform(0, 100, (60, 7))
        self.y = np.arange(60) % 3

    def test_imputation(self):
        self.x[8, 4] = np.nan
        out = group(self.x)
        self.assertEqual(out['filled'], 1)
        self.assertEqual(sum(g['size'] for g in out['groups']), 60)
        self.x[8, 4] = np.nanmedian(self.x[:, 4])
        self.assertEqual(group(self.x)['groups'], out['groups'])

    def test_constant_indicator(self):
        self.x[:, 2] = 0
        with self.assertRaises(ValueError):
            group(self.x)

    def test_tree_comparisons(self):
        paths = classify(self.x, self.y)
        self.assertEqual(len(paths), 4)
        for r in paths:
            self.assertIn(r['forest'], (0, 1, 2))
            self.assertIn(r['first'], (0, 1, 2))
            for k, threshold, left in r['branch']:
                self.assertEqual(r['example'][k] <= threshold, left)

    def test_missing_target_class(self):
        with self.assertRaises(ValueError):
            classify(self.x, self.y % 2)


if __name__ == '__main__':
    unittest.main()
