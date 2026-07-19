"""
plantecophys - Python implementation of coupled leaf gas exchange models.

A Python package for analyzing and modeling leaf gas exchange data,
based on the R package plantecophys by Remko Duursma.

Main classes:
-------------
- PhotosynthesisModel : Coupled photosynthesis-stomatal conductance model
- ACiFitter : Fit A-Ci curves
- BBFitter : Fit Ball-Berry stomatal conductance models
- C4PhotosynthesisModel : C4 photosynthesis model
- PhotosynthesisEB : Photosynthesis with energy balance
- FARAO : Optimal stomatal conductance (Cowan-Farquhar)
- PhotosynTuzet : Tuzet stomatal conductance model

Example usage:
--------------
>>> from plantecophys import PhotosynthesisModel
>>> model = PhotosynthesisModel(vpd=2, g1=4, ca=500)
>>> result = model.run()
>>> print(result[['ALEAF', 'GS', 'Ci']])

>>> from plantecophys import ACiFitter
>>> import pandas as pd
>>> data = pd.DataFrame({'Ci': [50, 100, 200, 400, 600, 800],
...                      'Photo': [5, 10, 20, 25, 28, 30],
...                      'Tleaf': [25]*6})
>>> fitter = ACiFitter(data)
>>> result = fitter.fit()
>>> print(result)
"""

__version__ = "0.1.0"
__author__ = "plantecophys-python"

from .constants import (
    R_GAS, GC_TO_GW,
    tk, arrhenius, t_gamma_star, t_km, t_vcmax, t_jmax,
    jfun, inverse_jfun, esat, rh_to_vpd, vpd_to_rh,
    quad_p, quad_m
)

from .photosyn import PhotosynthesisModel

from .fitaci import ACiFitter, ACiFitResult

from .fitbb import BBFitter, BBFitsFitter, BBFitResult, BBFitsResult

from .acic4 import C4PhotosynthesisModel

from .constants import (
    R_GAS, GC_TO_GW,
    tk, arrhenius, t_gamma_star, t_km, t_vcmax, t_jmax,
    jfun, inverse_jfun, esat, rh_to_vpd, vpd_to_rh,
    quad_p, quad_m
)

from .energybalance import (
    LeafEnergyBalance,
    PhotosynthesisEB,
    find_tleaf
)

from .farao import FARAO, FARAO2

from .tuzet import PhotosynTuzet, psil_e, fsig_tuzet

__all__ = [
    'R_GAS', 'GC_TO_GW',
    'tk', 'arrhenius', 't_gamma_star', 't_km', 't_vcmax', 't_jmax',
    'jfun', 'inverse_jfun', 'esat', 'rh_to_vpd', 'vpd_to_rh',
    'quad_p', 'quad_m',
    'PhotosynthesisModel',
    'ACiFitter', 'ACiFitResult',
    'BBFitter', 'BBFitsFitter', 'BBFitResult', 'BBFitsResult',
    'C4PhotosynthesisModel',
    'LeafEnergyBalance', 'PhotosynthesisEB', 'find_tleaf',
    'FARAO', 'FARAO2',
    'PhotosynTuzet', 'psil_e', 'fsig_tuzet'
]


