'''
Cross-validation: Python plantecophys_py vs R plantecophys (v1.4.6).
'''
import os, sys
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plantecophys import (
    PhotosynthesisModel, ACiFitter, FARAO,
    PhotosynthesisEB
)

REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_ref")
TOL = 0.05
TOL_LOOSE = 0.15


def load(name):
    return pd.read_csv(os.path.join(REF_DIR, name))


def rd(a, b):
    if abs(b) < 1e-10:
        return abs(a - b)
    return abs((a - b) / b)


def test_photosyn_default():
    ref = load("photosyn_default.csv")
    py = PhotosynthesisModel(vpd=1.5, ca=400, ppfd=1500, tleaf=25, g1=4, g0=0)
    r = py.run()
    for col in ['Ci', 'ALEAF', 'GS']:
        d = rd(r[col].iloc[0], ref[col].iloc[0])
        assert d < TOL, f"{col}: py={r[col].iloc[0]:.4f} R={ref[col].iloc[0]:.4f}"


def test_photosyn_tcorrect():
    r_on = PhotosynthesisModel(vpd=1.5, ca=400, tleaf=30, g1=4, tcorrect=True).run()
    r_off = PhotosynthesisModel(vpd=1.5, ca=400, tleaf=30, g1=4, tcorrect=False).run()
    ref_on = load("photosyn_tcorrect_on.csv")
    ref_off = load("photosyn_tcorrect_off.csv")
    assert rd(r_on['ALEAF'].iloc[0], ref_on['ALEAF'].iloc[0]) < TOL
    assert rd(r_off['ALEAF'].iloc[0], ref_off['ALEAF'].iloc[0]) < TOL


def test_photosyn_aci():
    ref = load("photosyn_aci.csv")
    py = PhotosynthesisModel(ci=[50, 100, 200, 400, 600, 800],
                              vcmax=50, jmax=100, rd=1.5, tcorrect=False)
    r = py.run()
    for i in range(6):
        assert rd(r['ALEAF'].iloc[i], ref['ALEAF'].iloc[i]) < TOL


def test_photosyn_gs_provided():
    ref = load("photosyn_gs_provided.csv")
    py = PhotosynthesisModel(g0=0.01, g1=5, vpd=1.5, ca=400, gs=0.2)
    r = py.run()
    for col in ['Ci', 'ALEAF']:
        assert rd(r[col].iloc[0], ref[col].iloc[0]) < TOL


def test_photosyn_ballberry():
    ref = load("photosyn_ballberry.csv")
    py = PhotosynthesisModel(vpd=1.5, ca=400, g1=4, g0=0.01,
                              gsmodel="BallBerry", rh=60)
    assert rd(py.run()['ALEAF'].iloc[0], ref['ALEAF'].iloc[0]) < TOL


def test_photosyn_bleuning():
    ref = load("photosyn_bleuning.csv")
    py = PhotosynthesisModel(vpd=1.5, ca=400, g1=4, g0=0.01,
                              gsmodel="BBLeuning", d0=5)
    assert rd(py.run()['ALEAF'].iloc[0], ref['ALEAF'].iloc[0]) < TOL


def test_photosyn_gmeso():
    ref = load("photosyn_gmeso.csv")
    py = PhotosynthesisModel(vpd=1.5, ca=400, g1=4,
                              gmeso=0.15, vcmax=40, jmax=85)
    r = py.run()
    for col in ['Ci', 'ALEAF', 'Cc']:
        assert rd(r[col].iloc[0], ref[col].iloc[0]) < TOL


def test_photosyn_vectorized():
    ref = load("photosyn_vectorized.csv")
    py = PhotosynthesisModel(vpd=[1, 2, 3], ca=400, g1=4)
    r = py.run()
    for i in range(3):
        assert rd(r['ALEAF'].iloc[i], ref['ALEAF'].iloc[i]) < TOL


def test_fitaci_default():
    rp = load("fitaci_default_pars.csv")
    rd_df = load("fitaci_default_df.csv")
    fd = pd.DataFrame({'Ci': rd_df['Ci'], 'Photo': rd_df['Ameas'],
                       'Tleaf': rd_df['Tleaf'], 'PARi': rd_df['PPFD']})
    res = ACiFitter(fd, patm=100, fitmethod='default', tcorrect=True,
                    quiet=True).fit()
    assert res.success
    for par, ri in [('Vcmax', 0), ('Jmax', 1), ('Rd', 2)]:
        assert rd(getattr(res, par.lower()), rp.iloc[ri, 1]) < TOL_LOOSE


def test_fitaci_bilinear():
    rp = load("fitaci_bilinear_pars.csv")
    rd_df = load("fitaci_bilinear_df.csv")
    fd = pd.DataFrame({'Ci': rd_df['Ci'], 'Photo': rd_df['Ameas'],
                       'Tleaf': rd_df['Tleaf'], 'PARi': rd_df['PPFD']})
    res = ACiFitter(fd, patm=100, fitmethod='bilinear', tcorrect=True,
                    quiet=True).fit()
    assert res.success
    for par, ri in [('Vcmax', 0), ('Jmax', 1), ('Rd', 2)]:
        assert rd(getattr(res, par.lower()), rp.iloc[ri, 1]) < TOL_LOOSE


def test_fitaci_de():
    """Differential evolution fit vs R reference (fitaci_default_pars.csv).

    DE is a global optimizer; with sufficient population it should match
    the R nls reference within loose tolerance.  popsize=50 gives reliable
    convergence on the acidata1 dataset used by the R plantecophys package.
    """
    rp = load("fitaci_default_pars.csv")
    rd_df = load("fitaci_default_df.csv")
    fd = pd.DataFrame({'Ci': rd_df['Ci'], 'Photo': rd_df['Ameas'],
                       'Tleaf': rd_df['Tleaf'], 'PARi': rd_df['PPFD']})
    res = ACiFitter(fd, patm=100, fitmethod='default', tcorrect=True,
                    quiet=True, use_de=True,
                    de_popsize=50, de_maxiter=500).fit()
    assert res.success, f"DE fit failed: {res.message}"
    for par, ri in [('Vcmax', 0), ('Jmax', 1), ('Rd', 2)]:
        assert rd(getattr(res, par.lower()), rp.iloc[ri, 1]) < TOL_LOOSE


def test_farao_default():
    ref = load("farao_default.csv")
    r = FARAO(lambda_=0.002, ca=400, vpd=1).run()
    for col in ['Ci', 'ALEAF', 'GS']:
        assert rd(r[col].iloc[0], ref[col].iloc[0]) < TOL


def test_photosyn_eb():
    r = PhotosynthesisEB(tair=25, vpd=1.5, ppfd=1500).run()
    tl = r['Tleaf'].iloc[0]
    assert 20 < tl < 40


def run_all():
    tests = [
        ("Default Photosyn", test_photosyn_default),
        ("Temp correction", test_photosyn_tcorrect),
        ("A-Ci curve", test_photosyn_aci),
        ("GS provided", test_photosyn_gs_provided),
        ("BallBerry", test_photosyn_ballberry),
        ("BBLeuning", test_photosyn_bleuning),
        ("Mesophyll", test_photosyn_gmeso),
        ("Vectorized VPD", test_photosyn_vectorized),
        ("fitaci default", test_fitaci_default),
        ("fitaci bilinear", test_fitaci_bilinear),
        ("fitaci DE", test_fitaci_de),
        ("FARAO", test_farao_default),
        ("PhotosynEB", test_photosyn_eb),
    ]
    passed = 0
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {e}")
            failed += 1
    print(f"\n{'='*40}\nResults: {passed} passed, {failed} failed out of {len(tests)}")


if __name__ == '__main__':
    run_all()
