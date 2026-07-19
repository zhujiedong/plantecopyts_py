"""
Fit Ball-Berry type models of stomatal conductance.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from typing import Optional, Dict, List, Union
import warnings


class BBFitResult:
    """Container for Ball-Berry fitting results."""
    
    def __init__(self):
        self.g0: Optional[float] = None
        self.g1: Optional[float] = None
        self.gk: Optional[float] = None
        self.d0: Optional[float] = None
        self.gsmodel: str = ""
        self.fit_g0: bool = False
        self.success: bool = False
        self.message: str = ""
        self.n: int = 0
        self.pcov: Optional[np.ndarray] = None
    
    def __repr__(self):
        if not self.success:
            return f"BBFitResult(success=False, message={self.message})"
        if self.gsmodel == "BBOptiFull":
            return f"BBFitResult(g0={self.g0:.4f}, g1={self.g1:.4f}, gk={self.gk:.4f})"
        elif self.gsmodel == "BBLeuning":
            return f"BBFitResult(g0={self.g0:.4f}, g1={self.g1:.4f}, D0={self.d0:.4f})"
        return f"BBFitResult(g0={self.g0:.4f}, g1={self.g1:.4f})"
    
    @property
    def coef(self) -> Dict[str, float]:
        """Return coefficients as dictionary."""
        coefs = {'g0': self.g0, 'g1': self.g1}
        if self.gk is not None:
            coefs['gk'] = self.gk
        if self.d0 is not None:
            coefs['D0'] = self.d0
        return coefs


class BBFitter:
    """
    Fit Ball-Berry type models of stomatal conductance.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input dataframe with measurements
    varnames : dict
        Dictionary mapping variable names to column names
    gsmodel : str
        Model type: 'BBOpti', 'BBLeuning', 'BallBerry', 'BBOptiFull'
    fit_g0 : bool
        Whether to fit the intercept term
    d0 : float, optional
        Fixed D0 for BBLeuning model
    """
    
    def __init__(self,
                 data: pd.DataFrame,
                 varnames: Optional[Dict[str, str]] = None,
                 gsmodel: str = "BBOpti",
                 fit_g0: bool = False,
                 d0: Optional[float] = None):
        
        self.data = data.copy()
        self.varnames = varnames or {
            'ALEAF': 'Photo',
            'GS': 'Cond',
            'VPD': 'VpdL',
            'Ca': 'CO2S',
            'RH': 'RH'
        }
        self.gsmodel = gsmodel
        self.fit_g0 = fit_g0
        self.d0 = d0
        
        # Validate columns
        required = ['ALEAF', 'GS', 'VPD', 'Ca']
        if gsmodel == 'BallBerry':
            required.append('RH')
        
        for col in required:
            if self.varnames[col] not in self.data.columns:
                raise ValueError(f"{self.varnames[col]} column not in data provided.")
        
        # Extract data
        self.gs = self.data[self.varnames['GS']].values
        self.vpd = self.data[self.varnames['VPD']].values
        self.aleaf = self.data[self.varnames['ALEAF']].values
        self.ca = self.data[self.varnames['Ca']].values
        
        if gsmodel == 'BallBerry':
            self.rh = self.data[self.varnames['RH']].values
            if np.max(self.rh) > 1:
                warnings.warn("RH provided in % converted to relative units.")
                self.rh = self.rh / 100.0
        
        self.n = len(self.gs)
    
    def fit(self) -> BBFitResult:
        """Fit the stomatal conductance model."""
        result = BBFitResult()
        result.gsmodel = self.gsmodel
        result.fit_g0 = self.fit_g0
        result.n = self.n
        
        try:
            if self.gsmodel == "BBOpti":
                result = self._fit_bbopti(result)
            elif self.gsmodel == "BBOptiFull":
                result = self._fit_bboptifull(result)
            elif self.gsmodel == "BBLeuning":
                result = self._fit_bbleuning(result)
            elif self.gsmodel == "BallBerry":
                result = self._fit_ballberry(result)
            else:
                raise ValueError(f"Unknown gsmodel: {self.gsmodel}")
        except Exception as e:
            result.success = False
            result.message = str(e)
        
        return result
    
    def _fit_bbopti(self, result: BBFitResult) -> BBFitResult:
        """Fit BBOpti (Medlyn et al. 2011) model."""
        if not self.fit_g0:
            def model(vpd, g1):
                return 1.6 * (1 + g1 / np.sqrt(vpd)) * (self.aleaf / self.ca)
            
            popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[4.0],
                                   bounds=([0], [100]))
            result.g1 = popt[0]
            result.g0 = 0.0
        else:
            def model(vpd, g0, g1):
                return g0 + 1.6 * (1 + g1 / np.sqrt(vpd)) * (self.aleaf / self.ca)
            
            popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[0.005, 4.0],
                                   bounds=([0, 0], [1, 100]))
            result.g0 = popt[0]
            result.g1 = popt[1]
        
        result.pcov = pcov
        result.success = True
        return result
    
    def _fit_bboptifull(self, result: BBFitResult) -> BBFitResult:
        """Fit BBOptiFull model (with gk parameter)."""
        if not self.fit_g0:
            def model(vpd, g1, gk):
                return 1.6 * (1 + g1 / (vpd ** (1 - gk))) * (self.aleaf / self.ca)
            
            popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[4.0, 0.5],
                                   bounds=([0, 0], [100, 1]))
            result.g1 = popt[0]
            result.gk = popt[1]
            result.g0 = 0.0
        else:
            def model(vpd, g0, g1, gk):
                return g0 + 1.6 * (1 + g1 / (vpd ** (1 - gk))) * (self.aleaf / self.ca)
            
            popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[0.005, 4.0, 0.5],
                                   bounds=([0, 0, 0], [1, 100, 1]))
            result.g0 = popt[0]
            result.g1 = popt[1]
            result.gk = popt[2]
        
        result.pcov = pcov
        result.success = True
        return result
    
    def _fit_bbleuning(self, result: BBFitResult) -> BBFitResult:
        """Fit BBLeuning model."""
        if self.d0 is None:
            if not self.fit_g0:
                def model(vpd, g1, d0):
                    return self.aleaf * g1 / self.ca / (1 + vpd / d0)
                
                popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[4.0, 1.5],
                                       bounds=([0, 0.1], [100, 20]))
                result.g1 = popt[0]
                result.d0 = popt[1]
                result.g0 = 0.0
            else:
                def model(vpd, g0, g1, d0):
                    return g0 + self.aleaf * g1 / self.ca / (1 + vpd / d0)
                
                popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[0.005, 4.0, 1.5],
                                       bounds=([0, 0, 0.1], [1, 100, 20]))
                result.g0 = popt[0]
                result.g1 = popt[1]
                result.d0 = popt[2]
        else:
            if not self.fit_g0:
                def model(vpd, g1):
                    return self.aleaf * g1 / self.ca / (1 + vpd / self.d0)
                
                popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[4.0],
                                       bounds=([0], [100]))
                result.g1 = popt[0]
                result.g0 = 0.0
            else:
                def model(vpd, g0, g1):
                    return g0 + self.aleaf * g1 / self.ca / (1 + vpd / self.d0)
                
                popt, pcov = curve_fit(model, self.vpd, self.gs, p0=[0.005, 4.0],
                                       bounds=([0, 0], [1, 100]))
                result.g0 = popt[0]
                result.g1 = popt[1]
        
        result.pcov = pcov
        result.success = True
        return result
    
    def _fit_ballberry(self, result: BBFitResult) -> BBFitResult:
        """Fit BallBerry model."""
        if not self.fit_g0:
            def model(rh, g1):
                return g1 * self.aleaf * rh / self.ca
            
            popt, pcov = curve_fit(model, self.rh, self.gs, p0=[4.0],
                                   bounds=([0], [100]))
            result.g1 = popt[0]
            result.g0 = 0.0
        else:
            def model(rh, g0, g1):
                return g0 + g1 * self.aleaf * rh / self.ca
            
            popt, pcov = curve_fit(model, self.rh, self.gs, p0=[0.005, 4.0],
                                   bounds=([0, 0], [1, 100]))
            result.g0 = popt[0]
            result.g1 = popt[1]
        
        result.pcov = pcov
        result.success = True
        return result


class BBFitsResult:
    """Container for multiple Ball-Berry fits."""
    
    def __init__(self):
        self.fits: Dict[str, BBFitResult] = {}
        self.gsmodel: str = ""
        self.fit_g0: bool = False
    
    def coef(self) -> pd.DataFrame:
        """Return coefficients for all groups."""
        rows = []
        for group, fit in self.fits.items():
            row = {'group': group}
            row.update(fit.coef)
            rows.append(row)
        return pd.DataFrame(rows)


class BBFitsFitter:
    """
    Fit Ball-Berry models for multiple groups at once.
    
    Parameters
    ----------
    data : pd.DataFrame
        Input dataframe
    group : str
        Name of grouping variable
    varnames : dict, optional
        Variable name mappings
    gsmodel : str
        Model type
    fit_g0 : bool
        Whether to fit g0
    d0 : float, optional
        Fixed D0
    """
    
    def __init__(self, data: pd.DataFrame, group: str,
                 varnames: Optional[Dict[str, str]] = None,
                 gsmodel: str = "BBOpti",
                 fit_g0: bool = False,
                 d0: Optional[float] = None):
        
        self.data = data.copy()
        self.group = group
        self.varnames = varnames
        self.gsmodel = gsmodel
        self.fit_g0 = fit_g0
        self.d0 = d0
    
    def fit(self) -> BBFitsResult:
        """Fit model for each group."""
        result = BBFitsResult()
        result.gsmodel = self.gsmodel
        result.fit_g0 = self.fit_g0
        
        groups = self.data[self.group].unique()
        
        for g in groups:
            subset = self.data[self.data[self.group] == g]
            try:
                fitter = BBFitter(subset, varnames=self.varnames,
                                  gsmodel=self.gsmodel,
                                  fit_g0=self.fit_g0, d0=self.d0)
                fit = fitter.fit()
                result.fits[g] = fit
            except Exception as e:
                warnings.warn(f"Failed to fit group {g}: {e}")
                failed = BBFitResult()
                failed.success = False
                failed.message = str(e)
                result.fits[g] = failed
        
        return result