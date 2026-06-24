"""
C4 Photosynthesis model based on von Caemmerer et al. (2000).
"""
import numpy as np
import pandas as pd
from typing import Union, Optional

from .constants import R_GAS


class C4PhotosynthesisModel:
    """
    C4 photosynthesis model.
    
    Parameters
    ----------
    ci : float or array
        Intercellular CO2 concentration (ppm)
    ppfd : float or array
        Photosynthetic photon flux density (umol m-2 s-1)
    tleaf : float or array
        Leaf temperature (C)
    vpmax25 : float or array
        Maximum rate of PEP carboxylation at 25C
    jmax25 : float or array
        Maximum electron transport rate at 25C
    vcmax : float or array
        Maximum rate of carboxylation at 25C
    vpr : float or array
        PEP regeneration rate
    alpha : float or array
        Fraction of PSII activity in bundle sheath
    gbs : float or array
        Bundle sheath conductance (mol m-2 s-1)
    o2 : float or array
        Mesophyll O2 concentration (mmol mol-1)
    x : float or array
        Partitioning factor for electron transport
    theta : float or array
        Shape parameter of non-rectangular hyperbola
    q10 : float
        T-dependence parameter for Michaelis-Menten coefficients
    rd0 : float or array
        Respiration at base temperature
    rtemp : float
        Base leaf temperature for respiration
    tbelow : float
        Below this T, respiration is zero
    dayresp : float
        Fraction respiration in light vs. dark
    q10f : float
        T-dependence parameter of respiration
    frm : float
        Fraction of day respiration that is mesophyll respiration
    """
    
    def __init__(self,
                 ci: Union[float, np.ndarray] = None,
                 ppfd: Union[float, np.ndarray] = 1500.0,
                 tleaf: Union[float, np.ndarray] = 25.0,
                 vpmax25: Union[float, np.ndarray] = 120.0,
                 jmax25: Union[float, np.ndarray] = 400.0,
                 vcmax: Union[float, np.ndarray] = 60.0,
                 vpr: Union[float, np.ndarray] = 80.0,
                 alpha: Union[float, np.ndarray] = 0.0,
                 gbs: Union[float, np.ndarray] = 3e-3,
                 o2: Union[float, np.ndarray] = 210.0,
                 x: Union[float, np.ndarray] = 0.4,
                 theta: Union[float, np.ndarray] = 0.7,
                 q10: float = 2.3,
                 rd0: Union[float, np.ndarray] = 1.0,
                 rtemp: float = 25.0,
                 tbelow: float = 0.0,
                 dayresp: float = 1.0,
                 q10f: float = 2.0,
                 frm: float = 0.5):
        
        self.ci = np.atleast_1d(ci) if ci is not None else np.array([400.0])
        self.ppfd = np.atleast_1d(ppfd)
        self.tleaf = np.atleast_1d(tleaf)
        self.vpmax25 = np.atleast_1d(vpmax25)
        self.jmax25 = np.atleast_1d(jmax25)
        self.vcmax = np.atleast_1d(vcmax)
        self.vpr = np.atleast_1d(vpr)
        self.alpha = np.atleast_1d(alpha)
        self.gbs = np.atleast_1d(gbs)
        self.o2 = np.atleast_1d(o2)
        self.x = np.atleast_1d(x)
        self.theta = np.atleast_1d(theta)
        self.q10 = q10
        self.rd0 = np.atleast_1d(rd0)
        self.rtemp = rtemp
        self.tbelow = tbelow
        self.dayresp = dayresp
        self.q10f = q10f
        self.frm = frm
        
        self._n = max(len(x) for x in [
            self.ci, self.ppfd, self.tleaf, self.vpmax25, self.jmax25,
            self.vcmax, self.vpr, self.alpha, self.gbs, self.o2, self.x, self.theta, self.rd0
        ])
        self._broadcast_params()
    
    def _broadcast_params(self):
        """Broadcast all parameters to same length."""
        def broadcast(x):
            if len(x) == 1:
                return np.repeat(x, self._n)
            return x
        
        self.ci = broadcast(self.ci)
        self.ppfd = broadcast(self.ppfd)
        self.tleaf = broadcast(self.tleaf)
        self.vpmax25 = broadcast(self.vpmax25)
        self.jmax25 = broadcast(self.jmax25)
        self.vcmax = broadcast(self.vcmax)
        self.vpr = broadcast(self.vpr)
        self.alpha = broadcast(self.alpha)
        self.gbs = broadcast(self.gbs)
        self.o2 = broadcast(self.o2)
        self.x = broadcast(self.x)
        self.theta = broadcast(self.theta)
        self.rd0 = broadcast(self.rd0)
    
    def _arrhenius_c4(self, tk: float, ea: float, hd: float, ds: float) -> float:
        """Temperature response function for C4 (Massad et al. 2007)."""
        return (np.exp(ea * (tk - 298) / (298 * R_GAS * tk)) *
                (1 + np.exp((298 * ds - hd) / (298 * R_GAS))) /
                (1 + np.exp((tk * ds - hd) / (tk * R_GAS))))
    
    def run(self) -> pd.DataFrame:
        """
        Run the C4 photosynthesis model.
        
        Returns
        -------
        pd.DataFrame
            Results with columns: Ci, ALEAF, An, Ac, Aj, Vp, Rd, Tleaf, PPFD
        """
        tk = self.tleaf + 273.15
        
        # Half the reciprocal for Rubisco specificity
        low_gammastar = 1.93e-4
        
        # Michaelis-Menten coefficients
        kc = 650 * self.q10 ** ((self.tleaf - 25) / 10)
        kp = 80 * self.q10 ** ((self.tleaf - 25) / 10)
        ko = 450 * self.q10 ** ((self.tleaf - 25) / 10)
        k = kc * (1 + self.o2 / ko)
        
        # Temperature effects (Massad et al. 2007)
        vcmax = self.vcmax * self._arrhenius_c4(tk, 67294, 144568, 472)
        vpmax = self.vpmax25 * self._arrhenius_c4(tk, 70373, 117910, 376)
        jmax = self.jmax25 * self._arrhenius_c4(tk, 77900, 191929, 627)
        
        # Day leaf respiration
        rd = np.where(self.tleaf > self.tbelow,
                      self.rd0 * self.q10f ** ((self.tleaf - self.rtemp) / 10) * self.dayresp,
                      0.0)
        rm = self.frm * rd
        
        # PEP carboxylation rate
        vp = np.minimum(self.ci * vpmax / (self.ci + kp), self.vpr)
        
        # Enzyme-limited C4 assimilation (quadratic solution)
        a_c = 1 - (self.alpha * kc) / (0.047 * ko)
        b_c = -((vp - rm + self.gbs * self.ci) + (vcmax - rd) + self.gbs * k +
                self.alpha * low_gammastar / 0.047 * (low_gammastar * vcmax + rd * kc / ko))
        c_c = (vcmax - rd) * (vp - rm + self.gbs * self.ci) - \
              (vcmax * self.gbs * low_gammastar * self.o2 + rd * self.gbs * k)
        
        discriminant = b_c ** 2 - 4 * a_c * c_c
        a_enzyme = np.where(discriminant >= 0,
                           (-b_c - np.sqrt(discriminant)) / (2 * a_c),
                           0)
        
        # Light-limited electron transport rate
        qp2 = self.ppfd * (1 - 0.15) / 2
        j = (1 / (2 * self.theta)) * (qp2 + jmax - np.sqrt((qp2 + jmax) ** 2 - 4 * self.theta * qp2 * jmax))
        
        # Light-limited C4 assimilation
        a_j = 1 - 7 * low_gammastar * self.alpha / (3 * 0.047)
        b_j = -((self.x * j / 2 - rm + self.gbs * self.ci) + ((1 - self.x) * j / 3 - rd) +
                self.gbs * (7 * low_gammastar * self.o2 / 3) +
                self.alpha * low_gammastar / 0.047 * ((1 - self.x) * j / 3 + rd))
        c_j = ((self.x * j / 2 - rm + self.gbs * self.ci) * ((1 - self.x) * j / 3 - rd) -
               self.gbs * low_gammastar * self.o2 * ((1 - self.x) * j / 3 - 7 * rd / 3))
        
        discriminant_j = b_j ** 2 - 4 * a_j * c_j
        a_light = np.where(discriminant_j >= 0,
                          (-b_j - np.sqrt(discriminant_j)) / (2 * a_j),
                          0)
        
        # Actual assimilation rate
        an = np.minimum(a_enzyme, a_light)
        ac = a_enzyme
        aj = a_light
        
        # Hyperbolic minimum to avoid discontinuity
        shape2 = 0.999
        ad = (ac + aj - np.sqrt((ac + aj) ** 2 - 4 * shape2 * ac * aj)) / (2 * shape2) - rd
        ac = ac - rd
        aj = aj - rd
        
        return pd.DataFrame({
            'Ci': self.ci,
            'ALEAF': ad,
            'An': an,
            'Ac': ac,
            'Aj': aj,
            'Vp': vp,
            'Rd': rd,
            'Tleaf': self.tleaf,
            'PPFD': self.ppfd
        })