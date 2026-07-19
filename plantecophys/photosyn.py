"""
Coupled leaf gas exchange model - Python implementation of Photosyn.
"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from typing import Union, Optional, Tuple, List
import warnings

from .constants import (
    R_GAS, GC_TO_GW, tk, arrhenius, t_gamma_star, t_km, 
    t_vcmax, t_jmax, jfun, inverse_jfun, quad_p, quad_m,
    esat, rh_to_vpd, vpd_to_rh
)


class PhotosynthesisModel:
    """
    Coupled photosynthesis - stomatal conductance model.
    
    Based on the Farquhar model of photosynthesis and Ball-Berry type
    models of stomatal conductance.
    
    Parameters
    ----------
    vpd : float or array
        Vapour pressure deficit (kPa)
    ca : float or array
        Atmospheric CO2 concentration (ppm)
    ppfd : float or array
        Photosynthetic photon flux density (umol m-2 s-1)
    tleaf : float or array
        Leaf temperature (degrees C)
    patm : float or array
        Atmospheric pressure (kPa)
    rh : float or array, optional
        Relative humidity (%). If provided, VPD is calculated from RH.
    gsmodel : str
        Stomatal conductance model: 'BBOpti', 'BBLeuning', 'BallBerry', 'BBdefine'
    g1 : float or array
        Slope parameter of stomatal conductance model
    g0 : float or array
        Intercept (residual conductance) of stomatal conductance model
    gk : float or array
        Exponent of VPD in gs model (for BBOptiFull)
    vpdmin : float
        Minimum VPD to avoid very high gs
    d0 : float
        Parameter for BBLeuning model
    gs : float or array, optional
        If provided, stomatal conductance is fixed and Ci is calculated
    bbmult : float or array, optional
        User-defined multiplier for BBdefine model
    alpha : float
        Quantum yield of electron transport (mol mol-1)
    theta : float
        Shape of light response curve
    jmax : float or array
        Maximum rate of electron transport at 25C
    vcmax : float or array
        Maximum carboxylation rate at 25C
    gmeso : float or array, optional
        Mesophyll conductance (mol m-2 s-1)
    tpu : float or array
        Triose-phosphate utilization rate
    alphag : float
        Fraction of glycolate not returned to chloroplast
    rd0 : float
        Day respiration rate at reference temperature
    q10 : float
        Temperature sensitivity of Rd
    rd : float or array, optional
        Day respiration rate (if provided, overrides temperature calculation)
    trefr : float
        Reference temperature for Rd (C)
    rdayfrac : float
        Ratio of Rd in light vs. dark
    eav, edvc, delsc : float
        Vcmax temperature response parameters
    eaj, edvj, delsj : float
        Jmax temperature response parameters
    gamma_star : float or array, optional
        CO2 compensation point (if not provided, calculated from Tleaf)
    km : float or array, optional
        Michaelis-Menten coefficient (if not provided, calculated from Tleaf)
    ci : float or array, optional
        Intercellular CO2 concentration (if provided, calculates A-Ci curve)
    tcorrect : bool
        If True, corrects Vcmax and Jmax for actual Tleaf
    which_a : str
        Which assimilation rate gs responds to: 'Ah', 'Amin', 'Ac', 'Aj'
    """
    
    def __init__(self,
                 vpd: Optional[Union[float, np.ndarray]] = 1.5,
                 ca: Union[float, np.ndarray] = 400.0,
                 ppfd: Union[float, np.ndarray] = 1500.0,
                 tleaf: Union[float, np.ndarray] = 25.0,
                 patm: Union[float, np.ndarray] = 100.0,
                 rh: Optional[Union[float, np.ndarray]] = None,
                 gsmodel: str = "BBOpti",
                 g1: Union[float, np.ndarray] = 4.0,
                 g0: Union[float, np.ndarray] = 0.0,
                 gk: Union[float, np.ndarray] = 0.5,
                 vpdmin: float = 0.5,
                 d0: float = 5.0,
                 gs: Optional[Union[float, np.ndarray]] = None,
                 bbmult: Optional[Union[float, np.ndarray]] = None,
                 alpha: float = 0.24,
                 theta: float = 0.85,
                 jmax: Union[float, np.ndarray] = 100.0,
                 vcmax: Union[float, np.ndarray] = 50.0,
                 gmeso: Optional[Union[float, np.ndarray]] = None,
                 tpu: Union[float, np.ndarray] = 1000.0,
                 alphag: float = 0.0,
                 rd0: float = 0.92,
                 q10: float = 1.92,
                 rd: Optional[Union[float, np.ndarray]] = None,
                 trefr: float = 25.0,
                 rdayfrac: float = 1.0,
                 eav: float = 58550.0,
                 edvc: float = 200000.0,
                 delsc: float = 629.26,
                 eaj: float = 29680.0,
                 edvj: float = 200000.0,
                 delsj: float = 631.88,
                 gamma_star: Optional[Union[float, np.ndarray]] = None,
                 km: Optional[Union[float, np.ndarray]] = None,
                 ci: Optional[Union[float, np.ndarray]] = None,
                 tcorrect: bool = True,
                 which_a: str = "Ah"):
        
        # Validate gsmodel
        valid_gsmodels = ["BBOpti", "BBLeuning", "BallBerry", "BBdefine"]
        if gsmodel not in valid_gsmodels:
            raise ValueError(f"gsmodel must be one of {valid_gsmodels}")
        
        if gsmodel == "BBdefine" and bbmult is None:
            raise ValueError("When defining your own BB multiplier, set bbmult.")
        
        # Validate Ci and GS not both provided
        if ci is not None and gs is not None:
            raise ValueError("Cannot provide both Ci and GS.")
        
        # Handle VPD/RH
        if vpd is None and rh is None:
            raise ValueError("Need one of VPD or RH.")
        
        if vpd is None and rh is not None:
            vpd = rh_to_vpd(rh, tleaf)
        
        # Store parameters
        self.vpd = np.atleast_1d(vpd)
        self.ca = np.atleast_1d(ca)
        self.ppfd = np.atleast_1d(ppfd)
        self.tleaf = np.atleast_1d(tleaf)
        self.patm = np.atleast_1d(patm)
        self.rh = rh
        self.gsmodel = gsmodel
        self.g1 = np.atleast_1d(g1)
        self.g0 = np.atleast_1d(g0)
        self.gk = np.atleast_1d(gk)
        self.vpdmin = vpdmin
        self.d0 = d0
        self.gs_input = np.atleast_1d(gs) if gs is not None else None
        self.bbmult = bbmult
        self.alpha = alpha
        self.theta = theta
        self.jmax_input = np.atleast_1d(jmax)
        self.vcmax_input = np.atleast_1d(vcmax)
        self.gmeso = np.atleast_1d(gmeso) if gmeso is not None else None
        self.tpu = np.atleast_1d(tpu)
        self.alphag = alphag
        self.rd0 = rd0
        self.q10 = q10
        self.rd_input = np.atleast_1d(rd) if rd is not None else None
        self.trefr = trefr
        self.rdayfrac = rdayfrac
        self.eav = eav
        self.edvc = edvc
        self.delsc = delsc
        self.eaj = eaj
        self.edvj = edvj
        self.delsj = delsj
        self.gamma_star_input = np.atleast_1d(gamma_star) if gamma_star is not None else None
        self.km_input = np.atleast_1d(km) if km is not None else None
        self.ci_input = np.atleast_1d(ci) if ci is not None else None
        self.tcorrect = tcorrect
        self.which_a = which_a
        
        # Determine lengths (include ci_input if provided, for A-Ci curve mode)
        _lengths = [
            self.vpd, self.ca, self.ppfd, self.tleaf, self.patm,
            self.g1, self.g0, self.jmax_input, self.vcmax_input, self.tpu
        ]
        if self.ci_input is not None:
            _lengths.append(self.ci_input)
        self._n = max(len(x) for x in _lengths)
        
        # Broadcast all to same length
        self._broadcast_params()
    
    def _broadcast_params(self):
        """Broadcast all parameters to the same length."""
        def broadcast(x):
            if len(x) == 1:
                return np.repeat(x, self._n)
            return x
        
        self.vpd = broadcast(self.vpd)
        self.ca = broadcast(self.ca)
        self.ppfd = broadcast(self.ppfd)
        self.tleaf = broadcast(self.tleaf)
        self.patm = broadcast(self.patm)
        self.g1 = broadcast(self.g1)
        self.g0 = broadcast(self.g0)
        self.gk = broadcast(self.gk)
        self.jmax_input = broadcast(self.jmax_input)
        self.vcmax_input = broadcast(self.vcmax_input)
        self.tpu = broadcast(self.tpu)
    
    def _calculate_temperature_params(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Calculate temperature-dependent parameters."""
        # Leaf respiration
        if self.rd_input is not None:
            rd = np.repeat(self.rd_input, self._n) if len(self.rd_input) == 1 else self.rd_input
        else:
            rd = self.rdayfrac * self.rd0 * self.q10 ** ((self.tleaf - self.trefr) / 10)
        
        # CO2 compensation point
        if self.gamma_star_input is not None:
            gamma_star = np.repeat(self.gamma_star_input, self._n) if len(self.gamma_star_input) == 1 else self.gamma_star_input
        else:
            gamma_star = t_gamma_star(self.tleaf, self.patm)
        
        # Michaelis-Menten coefficient
        if self.km_input is not None:
            km = np.repeat(self.km_input, self._n) if len(self.km_input) == 1 else self.km_input
        else:
            km = t_km(self.tleaf, self.patm)
        
        # Temperature corrections for Vcmax and Jmax
        if self.tcorrect:
            vcmax = self.vcmax_input * t_vcmax(self.tleaf, self.eav, self.delsc, self.edvc)
            jmax = self.jmax_input * t_jmax(self.tleaf, self.eaj, self.delsj, self.edvj)
        else:
            vcmax = self.vcmax_input
            jmax = self.jmax_input
        
        return rd, gamma_star, km, vcmax, jmax
    
    def _calculate_gsdiva(self) -> np.ndarray:
        """Calculate the gs/A ratio based on the stomatal conductance model."""
        if self.gsmodel == "BBOpti":
            vpduse = np.maximum(self.vpd, self.vpdmin)
            gsdiva = (1 + self.g1 / (vpduse ** (1 - self.gk))) / self.ca
        
        elif self.gsmodel == "BBLeuning":
            gsdiva = self.g1 / self.ca / (1 + self.vpd / self.d0)
            gsdiva = gsdiva / GC_TO_GW  # convert to conductance to CO2
        
        elif self.gsmodel == "BallBerry":
            if self.rh is None:
                rh_use = vpd_to_rh(self.vpd, self.tleaf)
            else:
                rh_use = np.atleast_1d(self.rh)
            rh_use = rh_use / 100.0
            gsdiva = self.g1 * rh_use / self.ca
            gsdiva = gsdiva / GC_TO_GW
        
        elif self.gsmodel == "BBdefine":
            bbmult = np.atleast_1d(self.bbmult)
            if len(bbmult) == 1:
                bbmult = np.repeat(bbmult, self._n)
            gsdiva = bbmult / GC_TO_GW
        
        return gsdiva
    
    def _get_ci_supply_demand(self, i: int, rd: float, gamma_star: float, km: float,
                               vcmax: float, jmax: float, gsdiva: float) -> Tuple[float, float]:
        """
        Calculate Ci from intersection of supply and demand for a single point.
        Uses Brent's method for robust root finding.
        """
        g0_co2 = self.g0[i] / GC_TO_GW
        
        if self.ppfd[i] == 0:
            return self.ca[i], self.ca[i]
        
        vj = jfun(self.ppfd[i], self.alpha, jmax, self.theta) / 4
        
        # Rubisco-limited Ci
        a = g0_co2 + gsdiva * (vcmax - rd)
        b = (1 - self.ca[i] * gsdiva) * (vcmax - rd) + g0_co2 * (km - self.ca[i]) - \
            gsdiva * (vcmax * gamma_star + km * rd)
        c = -(1 - self.ca[i] * gsdiva) * (vcmax * gamma_star + km * rd) - g0_co2 * km * self.ca[i]
        cic = quad_p(a, b, c)
        
        # Electron transport-limited Ci
        a = g0_co2 + gsdiva * (vj - rd)
        b = (1 - self.ca[i] * gsdiva) * (vj - rd) + g0_co2 * (2 * gamma_star - self.ca[i]) - \
            gsdiva * (vj * gamma_star + 2 * gamma_star * rd)
        c = -(1 - self.ca[i] * gsdiva) * gamma_star * (vj + 2 * rd) - g0_co2 * 2 * gamma_star * self.ca[i]
        cij = quad_p(a, b, c)
        
        return cij, cic
    
    def run(self) -> pd.DataFrame:
        """
        Run the coupled photosynthesis - stomatal conductance model.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with columns: Ci, ALEAF, GS, ELEAF, Ac, Aj, Ap, Rd, VPD, Tleaf, Ca, Cc, PPFD, Patm
        """
        rd, gamma_star, km, vcmax, jmax = self._calculate_temperature_params()
        
        # Electron transport rate
        j = jfun(self.ppfd, self.alpha, jmax, self.theta)
        vj = j / 4
        
        input_ci = self.ci_input is not None
        input_gs = self.gs_input is not None
        
        if input_ci and input_gs:
            raise ValueError("Cannot provide both Ci and GS.")
        
        # Calculate gsdiva
        if not input_gs:
            gsdiva = self._calculate_gsdiva()
        
        # Initialize arrays
        ci = np.zeros(self._n)
        ac = np.zeros(self._n)
        aj = np.zeros(self._n)
        ap = np.zeros(self._n)
        am = np.zeros(self._n)
        gs = np.zeros(self._n)
        
        if input_gs:
            # Fixed gs mode
            gc = self.gs_input / GC_TO_GW
            for i in range(self._n):
                if self.gs_input[i] > 0:
                    # Rubisco-limited
                    a = 1.0 / gc[i]
                    b = (rd[i] - vcmax[i]) / gc[i] - self.ca[i] - km[i]
                    c = vcmax[i] * (self.ca[i] - gamma_star[i]) - rd[i] * (self.ca[i] + km[i])
                    ac[i] = quad_m(a, b, c) + rd[i]
                    
                    # Electron transport-limited
                    b = (rd[i] - vj[i]) / gc[i] - self.ca[i] - 2 * gamma_star[i]
                    c = vj[i] * (self.ca[i] - gamma_star[i]) - rd[i] * (self.ca[i] + 2 * gamma_star[i])
                    aj[i] = quad_m(a, b, c) + rd[i]
                else:
                    ac[i] = aj[i] = 0
            ci = self.ca - am / gc
        
        elif input_ci:
            # A-Ci curve mode
            ci = self.ci_input
            if len(ci) == 1:
                ci = np.repeat(ci, self._n)
            
            # Ensure Ci > GammaStar
            ci = np.maximum(ci, gamma_star + 1e-10)
            
            if self.gmeso is None or np.any(self.gmeso < 0):
                ac = vcmax * (ci - gamma_star) / (ci + km)
                aj = vj * (ci - gamma_star) / (ci + 2 * gamma_star)
            else:
                # With mesophyll conductance (Ethier & Livingston 2004)
                for i in range(self._n):
                    a = -1 / self.gmeso[i]
                    bc = (vcmax[i] - rd[i]) / self.gmeso[i] + ci[i] + km[i]
                    cc = rd[i] * (ci[i] + km[i]) - vcmax[i] * (ci[i] - gamma_star[i])
                    ac[i] = quad_p(a, bc, cc) + rd[i]
                    
                    bj = (vj[i] - rd[i]) / self.gmeso[i] + ci[i] + 2.0 * gamma_star[i]
                    cj = rd[i] * (ci[i] + 2.0 * gamma_star[i]) - vj[i] * (ci[i] - gamma_star[i])
                    aj[i] = quad_p(a, bj, cj) + rd[i]
        
        else:
            # Standard coupled model
            for i in range(self._n):
                cij, cic = self._get_ci_supply_demand(
                    i, rd[i], gamma_star[i], km[i], vcmax[i], jmax[i], gsdiva[i]
                )
                
                if self.gmeso is None or self.gmeso[i] < 0:
                    ac_i = vcmax[i] * (cic - gamma_star[i]) / (cic + km[i])
                    aj_i = vj[i] * (cij - gamma_star[i]) / (cij + 2 * gamma_star[i])
                else:
                    a = -1 / self.gmeso[i]
                    bc = (vcmax[i] - rd[i]) / self.gmeso[i] + cic + km[i]
                    cc = rd[i] * (cic + km[i]) - vcmax[i] * (cic - gamma_star[i])
                    ac_i = quad_p(a, bc, cc) + rd[i]
                    
                    bj = (vj[i] - rd[i]) / self.gmeso[i] + cij + 2.0 * gamma_star[i]
                    cj = rd[i] * (cij + 2.0 * gamma_star[i]) - vj[i] * (cij - gamma_star[i])
                    aj_i = quad_p(a, bj, cj) + rd[i]
                
                # Below light compensation point
                if aj_i <= rd[i] + 1e-9:
                    cij = self.ca[i]
                    aj_i = vj[i] * (cij - gamma_star[i]) / (cij + 2 * gamma_star[i])
                
                ci[i] = cij if aj_i < ac_i else cic
                ac[i] = ac_i
                aj[i] = aj_i
        
        # Calculate photosynthetic rates if not already done
        if not input_gs:
            if self.gmeso is None or np.any(self.gmeso < 0):
                ac = vcmax * (ci - gamma_star) / (ci + km)
                aj = vj * (ci - gamma_star) / (ci + 2 * gamma_star)
        
        # TPU limitation
        if not input_gs:
            ap = 3 * self.tpu * (ci - gamma_star) / (ci - (1 + 3 * self.alphag) * gamma_star)
            ap[ci < 400] = 1000  # avoid nonsense at low Ci
        else:
            ap = np.full(self._n, 1000)
        
        # Hyperbolic minimum of Ac and Aj
        am = -np.array([quad_p(1 - 1e-4, ac[i] + aj[i], ac[i] * aj[i]) for i in range(self._n)])
        
        # Hyperbolic minimum with TPU
        tpulim = np.any(ap < am)
        if tpulim:
            am = -np.array([quad_p(1 - 1e-7, am[i] + ap[i], am[i] * ap[i]) for i in range(self._n)])
        
        # Net photosynthesis
        am = am - rd
        
        # Calculate conductance
        if not input_ci and not input_gs:
            g0_co2 = self.g0 / GC_TO_GW
            if self.which_a == "Ah":
                gs = g0_co2 + gsdiva * am
            elif self.which_a == "Aj":
                gs = g0_co2 + gsdiva * (aj - rd)
            elif self.which_a == "Ac":
                gs = g0_co2 + gsdiva * (ac - rd)
        
        if input_ci:
            if self.which_a == "Ah":
                gs = am / (self.ca - ci)
            elif self.which_a == "Aj":
                gs = (aj - rd) / (self.ca - ci)
            elif self.which_a == "Ac":
                gs = (ac - rd) / (self.ca - ci)
        
        # Ensure gs >= g0
        g0_co2 = self.g0 / GC_TO_GW
        gs = np.maximum(gs, g0_co2)
        
        # Convert to H2O conductance
        if not input_gs:
            gs = gs * GC_TO_GW
        
        # Calculate Ci if GS was provided
        if input_gs:
            ci = self.ca - am / (self.gs_input / GC_TO_GW)
            ci[~np.isfinite(ci)] = self.ca[~np.isfinite(ci)]
            gs = self.gs_input.copy()
        
        # Chloroplastic CO2
        if self.gmeso is not None and np.all(self.gmeso > 0):
            cc = ci - am / self.gmeso
        else:
            cc = ci
        
        # Transpiration rate (mmol m-2 s-1)
        e = 1000 * gs * self.vpd / self.patm
        
        return pd.DataFrame({
            'Ci': ci,
            'ALEAF': am,
            'GS': gs,
            'ELEAF': e,
            'Ac': ac,
            'Aj': aj,
            'Ap': ap,
            'Rd': rd,
            'VPD': self.vpd,
            'Tleaf': self.tleaf,
            'Ca': self.ca,
            'Cc': cc,
            'PPFD': self.ppfd,
            'Patm': self.patm
        })
    
    def aci(self, ci_values: Union[float, np.ndarray], **kwargs) -> pd.DataFrame:
        """
        Calculate A-Ci curve for given Ci values.
        
        Parameters
        ----------
        ci_values : float or array
            Intercellular CO2 concentrations (ppm)
        **kwargs
            Additional parameters to override
        
        Returns
        -------
        pd.DataFrame
            Results DataFrame
        """
        # Build constructor kwargs from current instance, mapping internal names to parameter names
        attr_to_param = {
            'gs_input': 'gs',
            'ci_input': 'ci',
            'rd_input': 'rd',
            'gamma_star_input': 'gamma_star',
            'km_input': 'km',
            'jmax_input': 'jmax',
            'vcmax_input': 'vcmax',
        }
        
        params = {}
        for key, val in self.__dict__.items():
            if key.startswith('_') or callable(val):
                continue
            param_name = attr_to_param.get(key, key)
            params[param_name] = val
        
        # Override for Ci curve
        params['ci'] = ci_values
        params['gs'] = None
        
        # Apply additional overrides
        params.update(kwargs)
        
        return self.__class__(**params).run()