"""
Unit tests for plantecophys package.
"""

import unittest
import numpy as np
import pandas as pd
from plantecophys import (
    PhotosynthesisModel, ACiFitter,
    BBFitter, BBFitsFitter,
    C4PhotosynthesisModel,
    LeafEnergyBalance, PhotosynthesisEB, find_tleaf,
    FARAO, FARAO2,
    PhotosynTuzet,
    t_gamma_star, t_km, t_vcmax, t_jmax, jfun,
    esat, rh_to_vpd, vpd_to_rh,
    quad_p, quad_m
)


class TestConstants(unittest.TestCase):
    """Test physical constants and utility functions."""

    def test_t_gamma_star_25C(self):
        """GammaStar at 25C should be ~42.75 at standard pressure."""
        gs = t_gamma_star(25, 100)
        self.assertAlmostEqual(gs, 42.75, places=1)

    def test_t_km_positive(self):
        """Km should be positive."""
        km = t_km(25, 100)
        self.assertGreater(km, 0)

    def test_t_vcmax_25C(self):
        """Vcmax T-response at 25C should be 1."""
        tv = t_vcmax(25, 58550, 629.26, 200000)
        self.assertAlmostEqual(tv, 1.0, places=5)

    def test_t_jmax_25C(self):
        """Jmax T-response at 25C should be 1."""
        tj = t_jmax(25, 29680, 631.88, 200000)
        self.assertAlmostEqual(tj, 1.0, places=5)

    def test_jfun_zero_ppfd(self):
        """J should be 0 at zero PPFD."""
        j = jfun(0, 0.24, 100, 0.85)
        self.assertAlmostEqual(j, 0, places=5)

    def test_jfun_saturation(self):
        """J should approach Jmax at high PPFD."""
        j = jfun(10000, 0.24, 100, 0.85)
        self.assertAlmostEqual(j, 100, delta=1)

    def test_esat_increases_with_t(self):
        """Saturation vapor pressure increases with temperature."""
        e1 = esat(20)
        e2 = esat(30)
        self.assertGreater(e2, e1)

    def test_rh_vpd_conversion(self):
        """RH to VPD and back should be consistent."""
        rh = 60
        t = 25
        vpd = rh_to_vpd(rh, t)
        rh2 = vpd_to_rh(vpd, t)
        self.assertAlmostEqual(rh, rh2, places=5)

    def test_quad_p_real_roots(self):
        """Test quadratic with real roots."""
        root = quad_p(1, -5, 6)
        self.assertAlmostEqual(root, 3.0)

    def test_quad_m_real_roots(self):
        """Test quadratic smaller root."""
        root = quad_m(1, -5, 6)
        self.assertAlmostEqual(root, 2.0)

    def test_quad_imaginary(self):
        """Test quadratic with imaginary roots returns 0 with warning."""
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            root = quad_p(1, 0, 1)
            self.assertEqual(root, 0)
            self.assertEqual(len(w), 1)


class TestPhotosynthesisModel(unittest.TestCase):
    """Test PhotosynthesisModel core functionality."""

    def test_basic_run(self):
        """Basic run with default parameters."""
        model = PhotosynthesisModel()
        result = model.run()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('ALEAF', result.columns)
        self.assertIn('GS', result.columns)
        self.assertIn('Ci', result.columns)

    def test_single_value(self):
        """Run with single values returns one row."""
        model = PhotosynthesisModel(vpd=2, g1=4, ca=500)
        result = model.run()
        self.assertEqual(len(result), 1)
        self.assertGreater(result['ALEAF'].iloc[0], 0)

    def test_vectorized_run(self):
        """Run with multiple VPD values."""
        model = PhotosynthesisModel(vpd=[1, 2, 3], g1=4)
        result = model.run()
        self.assertEqual(len(result), 3)
        self.assertGreater(result['ALEAF'].iloc[0], result['ALEAF'].iloc[-1])

    def test_aci_curve(self):
        """Calculate A-Ci curve."""
        model = PhotosynthesisModel(vcmax=50, jmax=100)
        ci_values = np.arange(50, 1200, 50)
        aci = model.aci(ci_values=ci_values)
        self.assertEqual(len(aci), len(ci_values))
        self.assertLess(aci['ALEAF'].iloc[0], aci['ALEAF'].iloc[-1])

    def test_ci_provided(self):
        """When Ci is provided, calculate photosynthesis directly."""
        model = PhotosynthesisModel(ci=300, vcmax=50, jmax=100)
        result = model.run()
        self.assertAlmostEqual(result['Ci'].iloc[0], 300)

    def test_gs_provided(self):
        """When GS is provided, calculate intersection."""
        model = PhotosynthesisModel(gs=0.2, ca=400)
        result = model.run()
        self.assertAlmostEqual(result['GS'].iloc[0], 0.2, places=5)

    def test_mesophyll_conductance(self):
        """Test with mesophyll conductance."""
        model = PhotosynthesisModel(gmeso=0.15, vcmax=40, jmax=85)
        result = model.run()
        self.assertIn('Cc', result.columns)
        self.assertLess(result['Cc'].iloc[0], result['Ci'].iloc[0])

    def test_temperature_correction(self):
        """Test Tcorrect=True vs False."""
        model_on = PhotosynthesisModel(tleaf=30, tcorrect=True, vcmax=50, jmax=100)
        model_off = PhotosynthesisModel(tleaf=30, tcorrect=False, vcmax=50, jmax=100)
        result_on = model_on.run()
        result_off = model_off.run()
        self.assertNotAlmostEqual(
            result_on['ALEAF'].iloc[0],
            result_off['ALEAF'].iloc[0]
        )

    def test_different_gs_models(self):
        """Test different stomatal conductance models."""
        for gsmodel in ['BBOpti', 'BBLeuning', 'BallBerry']:
            if gsmodel == 'BallBerry':
                model = PhotosynthesisModel(gsmodel=gsmodel, rh=60)
            else:
                model = PhotosynthesisModel(gsmodel=gsmodel)
            result = model.run()
            self.assertGreater(result['GS'].iloc[0], 0)

    def test_invalid_gsmodel(self):
        """Invalid gsmodel should raise error."""
        with self.assertRaises(ValueError):
            PhotosynthesisModel(gsmodel='InvalidModel')

    def test_both_ci_and_gs(self):
        """Providing both Ci and GS should raise error."""
        with self.assertRaises(ValueError):
            PhotosynthesisModel(ci=300, gs=0.2)

    def test_missing_vpd_and_rh(self):
        """Missing both VPD and RH should raise error."""
        with self.assertRaises(ValueError):
            PhotosynthesisModel(vpd=None, rh=None)


class TestACiFitter(unittest.TestCase):
    """Test A-Ci curve fitting."""

    def _generate_aci_data(self, vcmax=50, jmax=100, rd=1.5, noise=0.5):
        """Generate synthetic A-Ci curve data."""
        np.random.seed(42)
        ci = np.array([50, 80, 100, 150, 200, 300, 400, 600, 800, 1000, 1200])

        model = PhotosynthesisModel(ci=ci, vcmax=vcmax, jmax=jmax, rd=rd, tcorrect=False)
        result = model.run()
        photo = result['ALEAF'].values + np.random.normal(0, noise, len(ci))

        return pd.DataFrame({
            'Ci': ci,
            'Photo': photo,
            'Tleaf': np.full(len(ci), 25)
        })

    def test_fit_default(self):
        """Test default nonlinear fitting method."""
        data = self._generate_aci_data()
        fitter = ACiFitter(data, quiet=True)
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertIsNotNone(result.vcmax)
        self.assertIsNotNone(result.jmax)
        self.assertIsNotNone(result.rd)
        self.assertAlmostEqual(result.vcmax, 50, delta=10)
        self.assertAlmostEqual(result.jmax, 100, delta=15)

    def test_fit_bilinear(self):
        """Test bilinear fitting method."""
        data = self._generate_aci_data()
        fitter = ACiFitter(data, fitmethod='bilinear', quiet=True)
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertIsNotNone(result.vcmax)
        self.assertIsNotNone(result.jmax)

    def test_fit_with_measured_rd(self):
        """Test fitting with provided Rd."""
        data = self._generate_aci_data()
        data['Rd'] = 1.5
        fitter = ACiFitter(data, use_rd=True, quiet=True)
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.rd, 1.5, places=5)

    def test_fit_onepoint(self):
        """Test one-point method."""
        data = self._generate_aci_data()
        data['Rd'] = 1.5
        fitter = ACiFitter(data, fitmethod='onepoint', quiet=True)
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertIsNotNone(result.df)

    def test_rmse_calculation(self):
        """RMSE should be calculated."""
        data = self._generate_aci_data(noise=0)
        fitter = ACiFitter(data, quiet=True)
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertLess(result.rmse, 1.0)

    def test_predict_method(self):
        """Test prediction with fitted model."""
        data = self._generate_aci_data()
        fitter = ACiFitter(data, quiet=True)
        result = fitter.fit()
        pred = result.predict(ci=np.array([200, 400, 600]))
        self.assertEqual(len(pred), 3)

    def test_find_ci_for_a(self):
        """Test finding Ci for given A."""
        data = self._generate_aci_data()
        fitter = ACiFitter(data, quiet=True)
        result = fitter.fit()
        ci = result.find_ci_for_a(20)
        self.assertTrue(np.isfinite(ci))
        self.assertGreater(ci, 0)

    def test_temperature_correction(self):
        """Test Tcorrect parameter."""
        data = self._generate_aci_data()
        data['Tleaf'] = 30

        fitter_on = ACiFitter(data, tcorrect=True, quiet=True)
        result_on = fitter_on.fit()

        fitter_off = ACiFitter(data, tcorrect=False, quiet=True)
        result_off = fitter_off.fit()

        self.assertTrue(result_on.success)
        self.assertTrue(result_off.success)
        self.assertNotAlmostEqual(result_on.vcmax, result_off.vcmax, delta=5)


class TestBBFitter(unittest.TestCase):
    """Test Ball-Berry model fitting."""

    def _generate_bb_data(self, g0=0, g1=4, gsmodel='BBOpti', n=50):
        """Generate synthetic Ball-Berry data."""
        np.random.seed(42)

        aleaf = np.random.uniform(5, 30, n)
        vpd = np.random.uniform(0.5, 3, n)
        ca = np.full(n, 400)

        if gsmodel == 'BBOpti':
            gs = g0 + 1.6 * (1 + g1 / np.sqrt(vpd)) * (aleaf / ca)
        elif gsmodel == 'BBLeuning':
            gs = g0 + aleaf * g1 / ca / (1 + vpd / 1.5)
        elif gsmodel == 'BallBerry':
            rh = np.random.uniform(40, 80, n)
            gs = g0 + g1 * aleaf * (rh / 100) / ca
            return pd.DataFrame({
                'Photo': aleaf, 'Cond': gs, 'VpdL': vpd,
                'CO2S': ca, 'RH': rh
            })

        return pd.DataFrame({
            'Photo': aleaf, 'Cond': gs, 'VpdL': vpd, 'CO2S': ca
        })

    def test_fit_bbopti(self):
        """Fit BBOpti model."""
        data = self._generate_bb_data(g0=0, g1=4, gsmodel='BBOpti')
        fitter = BBFitter(data, gsmodel='BBOpti')
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.g1, 4, delta=0.5)
        self.assertAlmostEqual(result.g0, 0, delta=0.1)

    def test_fit_bbopti_with_g0(self):
        """Fit BBOpti with g0 estimation."""
        data = self._generate_bb_data(g0=0.01, g1=4, gsmodel='BBOpti')
        fitter = BBFitter(data, gsmodel='BBOpti', fit_g0=True)
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.g0, 0.01, delta=0.01)
        self.assertAlmostEqual(result.g1, 4, delta=0.5)

    def test_fit_bbleuning(self):
        """Fit BBLeuning model."""
        data = self._generate_bb_data(g0=0, g1=4, gsmodel='BBLeuning')
        fitter = BBFitter(data, gsmodel='BBLeuning')
        result = fitter.fit()
        self.assertTrue(result.success)

    def test_fit_ballberry(self):
        """Fit BallBerry model."""
        data = self._generate_bb_data(g0=0, g1=4, gsmodel='BallBerry')
        fitter = BBFitter(data, gsmodel='BallBerry')
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.g1, 4, delta=0.5)

    def test_fit_bboptifull(self):
        """Fit BBOptiFull model."""
        data = self._generate_bb_data(g0=0, g1=4, gsmodel='BBOpti')
        fitter = BBFitter(data, gsmodel='BBOptiFull')
        result = fitter.fit()
        self.assertTrue(result.success)
        self.assertIsNotNone(result.gk)

    def test_multiple_groups(self):
        """Fit multiple groups at once."""
        np.random.seed(42)
        data1 = self._generate_bb_data(g1=3, n=30)
        data1['species'] = 'A'
        data2 = self._generate_bb_data(g1=5, n=30)
        data2['species'] = 'B'
        data = pd.concat([data1, data2], ignore_index=True)

        fitter = BBFitsFitter(data, group='species', gsmodel='BBOpti')
        result = fitter.fit()
        coefs = result.coef()
        self.assertEqual(len(coefs), 2)
        self.assertLess(
            coefs[coefs['group'] == 'A']['g1'].values[0],
            coefs[coefs['group'] == 'B']['g1'].values[0]
        )


class TestC4Photosynthesis(unittest.TestCase):
    """Test C4 photosynthesis model."""

    def test_basic_run(self):
        """Basic C4 run."""
        model = C4PhotosynthesisModel()
        result = model.run()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('ALEAF', result.columns)
        self.assertGreater(result['ALEAF'].iloc[0], 0)

    def test_ci_response(self):
        """A should increase with Ci."""
        ci = np.array([50, 100, 200, 400])
        model = C4PhotosynthesisModel(ci=ci)
        result = model.run()
        self.assertLess(result['ALEAF'].iloc[0], result['ALEAF'].iloc[-1])

    def test_temperature_response(self):
        """A should respond to temperature."""
        model1 = C4PhotosynthesisModel(tleaf=20)
        model2 = C4PhotosynthesisModel(tleaf=35)
        r1 = model1.run()
        r2 = model2.run()
        self.assertNotAlmostEqual(r1['ALEAF'].iloc[0], r2['ALEAF'].iloc[0])

    def test_ppfd_response(self):
        """A should increase with PPFD."""
        model1 = C4PhotosynthesisModel(ppfd=500)
        model2 = C4PhotosynthesisModel(ppfd=1500)
        r1 = model1.run()
        r2 = model2.run()
        self.assertLess(r1['ALEAF'].iloc[0], r2['ALEAF'].iloc[0])


class TestEnergyBalance(unittest.TestCase):
    """Test leaf energy balance."""

    def test_energy_balance_zero(self):
        """At Tleaf=Tair with no radiation and no VPD, energy balance should be close to zero."""
        eb = LeafEnergyBalance(tleaf=25, tair=25, gs=0.15, ppfd=0, leaf_abs=0, vpd=0)
        bal = eb.calculate(return_what='balance')
        self.assertAlmostEqual(bal, 0, delta=1)

    def test_fluxes_output(self):
        """Test flux components output."""
        eb = LeafEnergyBalance(tleaf=25, tair=20, gs=0.15, ppfd=1500)
        fluxes = eb.calculate(return_what='fluxes')
        self.assertIsInstance(fluxes, pd.DataFrame)
        self.assertIn('ELEAFeb', fluxes.columns)
        self.assertIn('H', fluxes.columns)

    def test_find_tleaf(self):
        """Test finding Tleaf from energy balance."""
        tleaf = find_tleaf(gs=0.15, tair=25, ppfd=1500)
        self.assertIsInstance(tleaf, float)
        self.assertNotAlmostEqual(tleaf, 25, places=0)

    def test_photosyn_eb(self):
        """Test coupled photosynthesis-energy balance."""
        model = PhotosynthesisEB(tair=25, vpd=1.5, ppfd=1500)
        result = model.run()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('Tleaf', result.columns)
        self.assertNotAlmostEqual(result['Tleaf'].iloc[0], 25, places=0)


class TestFARAO(unittest.TestCase):
    """Test optimal stomatal conductance."""

    def test_basic_run(self):
        """Basic FARAO run."""
        farao = FARAO(lambda_=0.002, ca=400, vpd=1)
        result = farao.run()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('ALEAF', result.columns)
        self.assertIn('GS', result.columns)
        self.assertGreater(result['ALEAF'].iloc[0], 0)
        self.assertGreater(result['GS'].iloc[0], 0)

    def test_lambda_effect(self):
        """Higher lambda should give lower gs."""
        farao1 = FARAO(lambda_=0.001, ca=400, vpd=1)
        farao2 = FARAO(lambda_=0.01, ca=400, vpd=1)
        r1 = farao1.run()
        r2 = farao2.run()
        self.assertGreater(r1['GS'].iloc[0], r2['GS'].iloc[0])

    def test_c4_option(self):
        """Test with C4 photosynthesis."""
        farao = FARAO(lambda_=0.002, ca=400, vpd=1, c4=True)
        result = farao.run()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertGreater(result['ALEAF'].iloc[0], 0)


class TestTuzet(unittest.TestCase):
    """Test Tuzet stomatal conductance model."""

    def test_basic_run(self):
        """Basic Tuzet run."""
        model = PhotosynTuzet(g1=8, ca=400, psis=0, kl=2)
        result = model.run()
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('PSIL', result.columns)
        self.assertIn('ALEAF', result.columns)

    def test_water_stress(self):
        """More negative psis should reduce photosynthesis."""
        model1 = PhotosynTuzet(g1=8, ca=400, psis=0, kl=2)
        model2 = PhotosynTuzet(g1=8, ca=400, psis=-2, kl=2)
        r1 = model1.run()
        r2 = model2.run()
        self.assertGreater(r1['ALEAF'].iloc[0], r2['ALEAF'].iloc[0])


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def test_zero_ppfd(self):
        """Zero PPFD should give zero or very low A."""
        model = PhotosynthesisModel(ppfd=0)
        result = model.run()
        self.assertLessEqual(result['ALEAF'].iloc[0], 1)

    def test_very_high_ci(self):
        """Very high Ci should not cause errors."""
        model = PhotosynthesisModel(ci=2000)
        result = model.run()
        self.assertTrue(np.isfinite(result['ALEAF'].iloc[0]))

    def test_very_low_vpd(self):
        """Very low VPD should use vpdmin."""
        model = PhotosynthesisModel(vpd=0.1, vpdmin=0.5)
        result = model.run()
        self.assertTrue(np.isfinite(result['ALEAF'].iloc[0]))

    def test_negative_gs(self):
        """Negative g0 should be handled."""
        model = PhotosynthesisModel(g0=-0.01)
        result = model.run()
        self.assertGreaterEqual(result['GS'].iloc[0], 0)


def run_tests():
    """Run all tests and return results."""
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(__import__(__name__))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return result


if __name__ == '__main__':
    unittest.main()
