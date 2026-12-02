import unittest
import numpy as np

from utils.bmode_metrics import gcnr, cnr, speckle_snr, contrast_ratio, fwhm_6db, round_half_away, picmus_resolution


class BmodeMetricsTest(unittest.TestCase):

    def test_gcnr_bounds(self):
        rng = np.random.default_rng(0)
        a = rng.rayleigh(1, 100000)
        # finite-sample histogram overlap of identical distributions is ~sqrt(bins/(pi*N)) ~ 0.03 below 1
        self.assertLess(gcnr(a, rng.rayleigh(1, 100000)), .05)
        self.assertAlmostEqual(gcnr(a, a + 100), 1.)

    def test_speckle_snr_rayleigh(self):
        # fully developed speckle: mean/std of a Rayleigh envelope is sqrt(pi/(4-pi)) ~ 1.91
        env = np.random.default_rng(1).rayleigh(1, 1000000)
        self.assertAlmostEqual(speckle_snr(env), np.sqrt(np.pi/(4-np.pi)), places=2)

    def test_contrast_and_cnr(self):
        inside, outside = np.array([1., 3.]), np.array([10., 12.])
        self.assertAlmostEqual(contrast_ratio(inside, outside), 20*np.log10(2/11))
        self.assertAlmostEqual(cnr(inside, outside), 9/np.sqrt(2))

    def test_fwhm_gaussian(self):
        # -6 dB width of an amplitude Gaussian is 2*sigma*sqrt(2*ln(10**(6/20)))
        sigma, axis = .2, np.linspace(-2, 2, 4001)
        profile_db = 20*np.log10(np.exp(-axis**2/(2*sigma**2)))
        self.assertAlmostEqual(fwhm_6db(axis, profile_db), 2*sigma*np.sqrt(2*np.log(10**(6/20))), places=3)

    def test_point_target_resolution(self):
        x_axis, z_axis = np.linspace(-5e-3, 5e-3, 401), np.linspace(10e-3, 20e-3, 401)
        x_grid, z_grid = np.meshgrid(x_axis, z_axis)
        sig_x, sig_z = .3e-3, .15e-3
        env = np.exp(-x_grid**2/(2*sig_x**2) - (z_grid-15e-3)**2/(2*sig_z**2)) + 1e-6
        res = picmus_resolution(env, x_axis, z_axis, [0.], [15e-3])[0]
        k = 2*np.sqrt(2*np.log(10**(6/20))) * 1e3
        np.testing.assert_allclose(res, [k*sig_z, k*sig_x], rtol=1e-2)

    def test_matlab_rounding(self):
        np.testing.assert_array_equal(round_half_away(np.array([.25, -.25, .35]), 1), [.3, -.3, .4])


if __name__ == '__main__':
    unittest.main()
