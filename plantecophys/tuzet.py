"""
Tuzet et al. (2003) stomatal conductance model coupled with photosynthesis.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from typing import Union, Optional

from .photosyn import PhotosynthesisModel


def psil_e(eleaf: float, kl: float, psis: float) -> float:
    """
    Calculate leaf water potential from transpiration.
    
    Parameters
    ----------
    eleaf : float
        Transpiration rate (mmol m-2 s-1)
    kl : float
        Leaf-specific hydraulic conductance (mmol m-2 s-1 MPa-1)
    psis : float
        Soil water potential (MPa)
    
    Returns
    -------
    float
        Leaf water potential (MPa)
    """
    psil = psis - eleaf / kl
    if not np.isfinite(psil):
        psil = psis
    return psil


def fsig_tuzet(psil: float, sf: float = 3.2, psif: float = -1.9) -> float:
    """
    Sigmoidal function of leaf water potential.
    
    Parameters
    ----------
    psil : float
        Leaf water potential (MPa)
    sf : float
        Shape parameter
    psif : float
        Leaf water potential at 50% stomatal conductance
    
    Returns
    -------
    float
        Stomatal conductance multiplier
    """
    return (1 + np.exp(sf * psif)) / (1 + np.exp(sf * (psif - psil)))


class PhotosynTuzet:
    """
    Coupled leaf gas exchange model with Tuzet stomatal conductance.
    
    Parameters
    ----------
    g1 : float or array
        Slope parameter (note: should be higher than Medlyn model)
    ca : float or array
        Atmospheric CO2 concentration (ppm)
    psis : float or array
        Soil water potential (MPa)
    kl : float or array
        Leaf-specific hydraulic conductance
    sf : float or array
        Shape parameter of sigmoidal function
    psif : float or array
        Leaf water potential at 50% of maximum gs (MPa)
    **kwargs
        Additional arguments passed to PhotosynthesisModel
    """
    
    def __init__(self,
                 g1: Union[float, np.ndarray] = 8.0,
                 ca: Union[float, np.ndarray] = 400.0,
                 psis: Union[float, np.ndarray] = 0.0,
                 kl: Union[float, np.ndarray] = 2.0,
                 sf: Union[float, np.ndarray] = 3.0,
                 psif: Union[float, np.ndarray] = -2.0,
                 **kwargs):
        
        if 'gsmodel' in kwargs:
            raise ValueError("Cannot define gsmodel with PhotosynTuzet.")
        
        self.g1 = np.atleast_1d(g1)
        self.ca = np.atleast_1d(ca)
        self.psis = np.atleast_1d(psis)
        self.kl = np.atleast_1d(kl)
        self.sf = np.atleast_1d(sf)
        self.psif = np.atleast_1d(psif)
        self.kwargs = kwargs
        
        self._n = max(len(x) for x in [
            self.g1, self.ca, self.psis, self.kl, self.sf, self.psif
        ])
        self._broadcast_params()
    
    def _broadcast_params(self):
        def broadcast(x):
            if len(x) == 1:
                return np.repeat(x, self._n)
            return x
        
        self.g1 = broadcast(self.g1)
        self.ca = broadcast(self.ca)
        self.psis = broadcast(self.psis)
        self.kl = broadcast(self.kl)
        self.sf = broadcast(self.sf)
        self.psif = broadcast(self.psif)
    
    def _solve_psil(self, i: int) -> float:
        """
        Solve for leaf water potential that balances the system.
        
        Uses Brent's method for robust root finding.
        """
        def objective(psil):
            # Calculate fsig at this psil
            fsig = fsig_tuzet(psil, self.sf[i], self.psif[i])
            
            # Calculate BBmult
            bbmult = (self.g1[i] / self.ca[i]) * fsig
            
            # Run Photosyn with this BBmult
            model = PhotosynthesisModel(
                g1=self.g1[i], ca=self.ca[i],
                gsmodel="BBdefine", bbmult=bbmult,
                **self.kwargs
            )
            p = model.run()
            
            # Calculate psil from transpiration
            eleaf = p['ELEAF'].iloc[0]
            psil_out = psil_e(eleaf, self.kl[i], self.psis[i])
            
            # Objective: psil_in = psil_out
            return psil - psil_out
        
        # Find root in reasonable range
        try:
            return brentq(objective, -20, 0)
        except ValueError:
            # If no sign change, use minimize
            from scipy.optimize import minimize_scalar
            res = minimize_scalar(
                lambda x: objective(x) ** 2,
                bounds=(-20, 0),
                method='bounded'
            )
            return res.x
    
    def run(self) -> pd.DataFrame:
        """
        Run coupled Tuzet model.
        
        Returns
        -------
        pd.DataFrame
            Results including PSIL
        """
        results = []
        
        for i in range(self._n):
            psil = self._solve_psil(i)
            fsig = fsig_tuzet(psil, self.sf[i], self.psif[i])
            bbmult = (self.g1[i] / self.ca[i]) * fsig
            
            model = PhotosynthesisModel(
                g1=self.g1[i], ca=self.ca[i],
                gsmodel="BBdefine", bbmult=bbmult,
                **self.kwargs
            )
            p = model.run()
            p['PSIL'] = psil
            results.append(p)
        
        return pd.concat(results, ignore_index=True)