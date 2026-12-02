import unittest
import numpy as np

from utils.metrics import rmse_unique, localization_errors, pool_localization_errors


class LocalizationMetricsTest(unittest.TestCase):

    def test_legacy_equivalence(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            gt = rng.uniform(0, 5, size=(rng.integers(1, 20), 2))
            pt = gt[rng.permutation(len(gt))[:rng.integers(1, len(gt)+1)]] + rng.normal(0, .1, size=(1, 2))
            pt = np.concatenate([pt, rng.uniform(0, 5, size=(rng.integers(0, 5), 2))])
            legacy = rmse_unique(pt, gt)
            new = localization_errors(pt, gt, one_to_one=False)
            keys = ('mean_err', 'precision', 'recall', 'jaccard', 'tp', 'fp', 'fn')
            for value, key in zip(legacy, keys):
                if np.isnan(value):
                    self.assertTrue(np.isnan(new[key]), key)
                else:
                    self.assertAlmostEqual(value, new[key], places=10, msg=key)

    def test_rmse_values(self):
        gt = np.array([[0., 0.], [1., 0.]])
        pt = np.array([[.1, 0.], [1., .2]])
        res = localization_errors(pt, gt, one_to_one=True)
        self.assertAlmostEqual(res['mean_err'], .15)
        self.assertAlmostEqual(res['rmse'], np.sqrt(.025))
        self.assertAlmostEqual(res['rmse_lat'], np.sqrt(.005))
        self.assertAlmostEqual(res['rmse_ax'], np.sqrt(.02))
        self.assertEqual((res['tp'], res['fp'], res['fn']), (2, 0, 0))

    def test_double_matching(self):
        gt = np.array([[0., 0.], [.1, 0.]])
        pt = np.array([[.05, 0.]])
        legacy = localization_errors(pt, gt, one_to_one=False)
        unique = localization_errors(pt, gt, one_to_one=True)
        self.assertEqual((legacy['tp'], legacy['fp'], legacy['fn']), (2, 0, 0))
        self.assertEqual((unique['tp'], unique['fp'], unique['fn']), (1, 0, 1))
        self.assertAlmostEqual(unique['jaccard'], 50.)

    def test_empty_prediction(self):
        res = localization_errors(np.zeros((0, 2)), np.ones((3, 2)), one_to_one=True)
        self.assertEqual((res['tp'], res['fp'], res['fn']), (0, 0, 3))
        self.assertEqual(res['jaccard'], 0.)
        self.assertTrue(np.isnan(res['rmse']))

    def test_pooling(self):
        a = localization_errors(np.array([[.1, 0.]]), np.array([[0., 0.]]), one_to_one=True)
        b = localization_errors(np.array([[0., .2], [3., 3.]]), np.array([[0., 0.]]), one_to_one=True)
        pooled = pool_localization_errors([a, b])
        self.assertAlmostEqual(pooled['rmse'], np.sqrt((.01+.04)/2))
        self.assertAlmostEqual(pooled['frame_rmse_mean'], .15)
        self.assertEqual((pooled['tp'], pooled['fp'], pooled['fn']), (2, 1, 0))
        self.assertAlmostEqual(pooled['jaccard'], 200/3)


if __name__ == '__main__':
    unittest.main()
