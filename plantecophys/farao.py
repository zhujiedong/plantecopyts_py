"""
FARquhar And Opti - numerical solution of optimal stomatal conductance.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from typing import Union, Optional

from .photosyn import PhotosynthesisModel
from .acic4 import C4PhotosynthesisModel
from .energybalance import PhotosynthesisEB


class FARAO:
    """
    Numerical solution of the optimal stomatal conductance model.
    
    Finds the Ci that maximizes A - lambda*E (Cowan & Farquhar 1977).
    
    Parameters
    ----------
    lambda_ : float or array
        Marginal cost of water (mol mol-1)
    ca : float or array
        CO2 concentration (ppm)
    vpd : float or array
        Vapor pressure deficit (kPa)
    photo : str
        Which photosynthesis rate: 'BOTH', 'VCMAX', 'JMAX'
    energybalance : bool
        Whether to calculate leaf temperature from energy balance
    c4 : bool
        Whether to use C4 photosynthesis model
    tair : float or array
        Air temperature (C)
    wind : float or array
        Wind speed (m s-1)
    wleaf : float or array
        Leaf width (m)
    stomatal_ratio : float or array
        Stomatal ratio
    leaf_abs : float or array
        Leaf absorptance
    **kwargs
        Additional arguments passed to PhotosynthesisModel
    """
    
    def __init__(self,
                 lambda_: Union[float, np.ndarray] = 0.002,
                 ca: Union[float, np.ndarray] = 400.0,
                 vpd: Union[float, np.ndarray] = 1.0,
                 photo: str = "BOTH",
                 energybalance: bool = False,
                 c4: bool = False,
                 tair: Union[float, np.ndarray] = 25.0,
                 wind: Union[float, np.ndarray] = 2.0,
                 wleaf: Union[float, np.ndarray] = 0.02,
                 stomatal_ratio: Union[float, np.ndarray] = 1.0,
                 leaf_abs: Union[float, np.ndarray] = 0.86,
                 **kwargs):
        
        self.lambda_ = np.atleast_1d(lambda_)
        self.ca = np.atleast_1d(ca)
        self.vpd = np.atleast_1d(vpd)
        self.photo = photo
        self.energybalance = energybalance
        self.c4 = c4
        self.tair = np.atleast_1d(tair)
        self.wind = np.atleast_1d(wind)
        self.wleaf = np.atleast_1d(wleaf)
        self.stomatal_ratio = np.atleast_1d(stomatal_ratio)
        self.leaf_abs = np.atleast_1d(leaf_abs)
        self.kwargs = kwargs
        
        self._n = max(len(x) for x in [
            self.lambda_, self.ca, self.vpd, self.tair,
            self.wind, self.wleaf, self.stomatal_ratio, self.leaf_abs
        ])
        self._broadcast_params()
    
    def _broadcast_params(self):
        def broadcast(x):
            if len(x) == 1:
                return np.repeat(x, self._n)
            return x
        
        self.lambda_ = broadcast(self.lambda_)
        self.ca = broadcast(self.ca)
        self.vpd = broadcast(self.vpd)
        self.tair = broadcast(self.tair)
        self.wind = broadcast(self.wind)
        self.wleaf = broadcast(self.wleaf)
        self.stomatal_ratio = broadcast(self.stomatal_ratio)
        self.leaf_abs = broadcast(self.leaf_abs)
    
    def _optfun(self, ci: float, ca: float, vpd: float, lambda_: float,
                patm: float = 101.0, **kwargs) -> float:
        """
        Objective function: A - lambda*E.
        To be maximized.
        """
        gc_to_gw = 1.57
        vpd_mol = vpd / patm
        
        # Calculate photosynthesis
        if not self.c4:
            model = PhotosynthesisModel(ci=ci, vpd=vpd, ca=ca, **kwargs)
            run = model.run()
        else:
            model = C4PhotosynthesisModel(ci=ci, **kwargs)
            run = model.run()
        
        if self.photo == "BOTH":
            a = run['ALEAF'].iloc[0]
        elif self.photo == "VCMAX":
            a = run['Ac'].iloc[0]
        elif self.photo == "JMAX":
            a = run['Aj'].iloc[0]
        else:
            a = run['ALEAF'].iloc[0]
        
        # Calculate gs from diffusion constraint
        gs = gc_to_gw * a / (ca - ci)
        
        # Transpiration rate
        e = gs * vpd_mol
        
        # Objective function (to maximize)
        return 1e-6 * a - lambda_ * e
    
    def run(self) -> pd.DataFrame:
        """
        Run FARAO optimization.
        
        Returns
        -------
        pd.DataFrame
            Optimal Ci, A, gs, E, and other variables
        """
        results = []
        
        for i in range(self._n):
            # Optimize Ci
            def objective(ci):
                return -self._optfun(
                    ci, self.ca[i], self.vpd[i], self.lambda_[i],
                    patm=self.kwargs.get('patm', 101.0),
                    **self.kwargs
                )
            
            result = minimize_scalar(
                objective,
                bounds=(0, self.ca[i]),
                method='bounded'
            )
            optimal_ci = result.x
            
            # Get full results at optimal Ci
            opt_result = self._optfun_detailed(
                optimal_ci, self.ca[i], self.vpd[i], self.lambda_[i],
                patm=self.kwargs.get('patm', 101.0),
                retobjfun=False,
                **self.kwargs
            )
            
            results.append(opt_result)
        
        return pd.DataFrame(results)
    
    def _optfun_detailed(self, ci: float, ca: float, vpd: float, lambda_: float,
                         patm: float = 101.0, retobjfun: bool = True,
                         **kwargs) -> Union[float, dict]:
        """Detailed version returning all variables."""
        gc_to_gw = 1.57
        vpd_mol = vpd / patm
        
        if not self.c4:
            model = PhotosynthesisModel(ci=ci, vpd=vpd, ca=ca, **kwargs)
            run = model.run()
        else:
            model = C4PhotosynthesisModel(ci=ci, **kwargs)
            run = model.run()
        
        if self.photo == "BOTH":
            a = run['ALEAF'].iloc[0]
        elif self.photo == "VCMAX":
            a = run['Ac'].iloc[0]
        elif self.photo == "JMAX":
            a = run['Aj'].iloc[0]
        else:
            a = run['ALEAF'].iloc[0]
        
        gs = gc_to_gw * a / (ca - ci)
        e = gs * vpd_mol
        
        objfun = 1e-6 * a - lambda_ * e
        
        if retobjfun:
            return objfun
        
        return {
            'Ci': ci,
            'ALEAF': a,
            'GS': gs,
            'ELEAF': e * 1000,
            'Ac': run['Ac'].iloc[0],
            'Aj': run['Aj'].iloc[0],
            'Rd': run['Rd'].iloc[0],
            'VPD': vpd,
            'Tleaf': run['Tleaf'].iloc[0],
            'Ca': ca,
            'PPFD': run['PPFD'].iloc[0]
        }


class FARAO2:
    """
    Simplified implementation of FARAO based on Buckley et al. 2014.
    
    Finds Ci where dA/dE = lambda.
    """
    
    def __init__(self,
                 lambda_: Union[float, np.ndarray] = 0.002,
                 ca: Union[float, np.ndarray] = 400.0,
                 energybalance: bool = False,
                 **kwargs):
        
        self.lambda_ = np.atleast_1d(lambda_)
        self.ca = np.atleast_1d(ca)
        self.energybalance = energybalance
        self.kwargs = kwargs
        
        self._n = max(len(self.lambda_), len(self.ca))
        if len(self.lambda_) == 1:
            self.lambda_ = np.repeat(self.lambda_, self._n)
        if len(self.ca) == 1:
            self.ca = np.repeat(self.ca, self._n)
    
    def _get_dade(self, ci: float, delta: float = 1e-3, **kwargs) -> float:
        """Calculate dA/dE numerically."""
        if self.energybalance:
            # This would require PhotosynthesisEB implementation
            raise NotImplementedError("Energy balance not yet implemented for FARAO2")
        else:
            model1 = PhotosynthesisModel(ci=ci, **kwargs)
            r1 = model1.run()
            
            model2 = PhotosynthesisModel(ci=ci + delta, **kwargs)
            r2 = model2.run()
        
        da = r2['ALEAF'].iloc[0] - r1['ALEAF'].iloc[0]
        de = r2['ELEAF'].iloc[0] - r1['ELEAF'].iloc[0]
        
        return da / de if de != 0 else 0
    
    def run(self) -> pd.DataFrame:
        """Run FARAO2 optimization."""
        results = []
        
        for i in range(self._n):
            def objective(ci):
                dade = self._get_dade(ci, **self.kwargs)
                return (dade - self.lambda_[i] * 1000) ** 2
            
            result = minimize_scalar(
                objective,
                bounds=(80, self.ca[i] - 0.1),
                method='bounded'
            )
            
            if result.fun > 1:
                results.append(None)
                continue
            
            ci_opt = result.x
            model = PhotosynthesisModel(ci=ci_opt, **self.kwargs)
            p = model.run()
            results.append(p)
        
        valid = [r for r in results if r is not None]
        if not valid:
            return pd.DataFrame()
        
        return pd.concat(valid, ignore_index=True)