"""
Fit A-Ci curves using the Farquhar-Berry-von Caemmerer model.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize, differential_evolution
from typing import Optional, Union, Tuple, List, Dict, Callable
import warnings

from .constants import (
    t_gamma_star, t_km, t_vcmax, t_jmax, jfun, inverse_jfun,
    quad_p, quad_m
)
from .photosyn import PhotosynthesisModel


class ACiFitResult:
    """Container for A-Ci curve fitting results."""
    
    def __init__(self):
        self.df: Optional[pd.DataFrame] = None
        self.pars: Optional[pd.DataFrame] = None
        self.vcmax: Optional[float] = None
        self.jmax: Optional[float] = None
        self.rd: Optional[float] = None
        self.tpu: Optional[float] = None
        self.vcmax_se: Optional[float] = None
        self.jmax_se: Optional[float] = None
        self.rd_se: Optional[float] = None
        self.rmse: Optional[float] = None
        self.ci_transition: Optional[float] = None
        self.ci_transition2: Optional[float] = None
        self.tcorrect: bool = True
        self.fitmethod: str = "default"
        self.patm: float = 100.0
        self.gamma_star: Optional[float] = None
        self.km: Optional[float] = None
        self.photosyn_func: Optional[Callable] = None
        self.success: bool = False
        self.message: str = ""
    
    def __repr__(self):
        if not self.success:
            return f"ACiFitResult(success=False, message={self.message})"
        return (f"ACiFitResult(Vcmax={self.vcmax:.2f}, Jmax={self.jmax:.2f}, "
                f"Rd={self.rd:.2f}, RMSE={self.rmse:.4f})")
    
    def predict(self, ci: Union[float, np.ndarray]) -> pd.DataFrame:
        """Predict photosynthesis at given Ci values using fitted parameters."""
        if self.photosyn_func is None:
            raise ValueError("No fitted model available")
        return self.photosyn_func(ci=ci)
    
    def find_ci_for_a(self, aleaf: float) -> float:
        """Find Ci where net photosynthesis equals aleaf."""
        if self.photosyn_func is None:
            raise ValueError("No fitted model available")
        
        def objective(ci):
            df = self.photosyn_func(ci=ci)
            return (df['ALEAF'].iloc[0] - aleaf) ** 2
        
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(objective, bounds=(1, 10000), method='bounded')
        return result.x if result.fun < 1e-2 else np.nan


class ACiFitter:
    """
    Fit the Farquhar-Berry-von Caemmerer model to A-Ci curve data.
    
    Parameters
    ----------
    data : pd.DataFrame
        DataFrame containing A-Ci curve measurements
    varnames : dict
        Dictionary mapping variable names to column names
    tcorrect : bool
        If True, correct Vcmax and Jmax to 25C
    patm : float
        Atmospheric pressure (kPa)
    fitmethod : str
        Fitting method: 'default' (nonlinear), 'bilinear', 'onepoint'
    fit_tpu : bool
        Whether to fit TPU limitation
    use_rd : bool
        Whether to use measured Rd from data
    alpha, theta : float
        Photosynthesis parameters
    gmeso : float, optional
        Mesophyll conductance
    eav, edvc, delsc : float
        Vcmax temperature response parameters
    eaj, edvj, delsj : float
        Jmax temperature response parameters
    gamma_star, km : float, optional
        Fixed values for GammaStar and Km
    """
    
    def __init__(self,
                 data: pd.DataFrame,
                 varnames: Optional[Dict[str, str]] = None,
                 tcorrect: bool = True,
                 patm: float = 100.0,
                 fitmethod: str = "default",
                 fit_tpu: bool = False,
                 use_rd: bool = False,
                 alpha: float = 0.24,
                 theta: float = 0.85,
                 gmeso: Optional[float] = None,
                 eav: float = 82620.87,
                 edvc: float = 0.0,
                 delsc: float = 645.1013,
                 eaj: float = 39676.89,
                 edvj: float = 200000.0,
                 delsj: float = 641.3615,
                 gamma_star: Optional[float] = None,
                 km: Optional[float] = None,
                 ppfd: Optional[float] = None,
                 tleaf: Optional[float] = None,
                 quiet: bool = False):
        
        self.data = data.copy()
        self.varnames = varnames or {
            'ALEAF': 'Photo',
            'Tleaf': 'Tleaf',
            'Ci': 'Ci',
            'PPFD': 'PARi',
            'Rd': 'Rd'
        }
        self.tcorrect = tcorrect
        self.patm = patm
        self.fitmethod = fitmethod
        self.fit_tpu = fit_tpu
        self.use_rd = use_rd
        self.alpha = alpha
        self.theta = theta
        self.gmeso = gmeso
        self.eav = eav
        self.edvc = edvc
        self.delsc = delsc
        self.eaj = eaj
        self.edvj = edvj
        self.delsj = delsj
        self.gamma_star_input = gamma_star
        self.km_input = km
        self.ppfd = ppfd
        self.tleaf = tleaf
        self.quiet = quiet
        
        # Validate
        if fitmethod == "onepoint":
            use_rd = True
            self.use_rd = True
        
        if fit_tpu and fitmethod == "default":
            fitmethod = "bilinear"
            self.fitmethod = fitmethod
        
        self._prepare_data()
    
    def _prepare_data(self):
        """Prepare data for fitting."""
        # Extract variables
        self.ci_original = self.data[self.varnames['Ci']].values
        self.ci = self.ci_original * self.patm / 100.0
        self.aleaf = self.data[self.varnames['ALEAF']].values
        
        # Tleaf
        if self.varnames['Tleaf'] in self.data.columns:
            self.tleaf_data = self.data[self.varnames['Tleaf']].values
        elif self.tleaf is not None:
            self.tleaf_data = np.full(len(self.data), self.tleaf)
        else:
            self.tleaf_data = np.full(len(self.data), 25.0)
            if not self.quiet:
                warnings.warn("Tleaf not in dataset; assumed Tleaf = 25.")
        
        # PPFD
        if self.varnames['PPFD'] in self.data.columns:
            self.ppfd_data = self.data[self.varnames['PPFD']].values
        elif self.ppfd is not None:
            self.ppfd_data = np.full(len(self.data), self.ppfd)
        else:
            self.ppfd_data = np.full(len(self.data), 1800.0)
            if not self.quiet:
                warnings.warn("PARi not in dataset; assumed PARi = 1800.")
        
        # Rd
        self.rd_meas = None
        if self.use_rd and self.varnames['Rd'] in self.data.columns:
            rd_vals = self.data[self.varnames['Rd']].values
            rd_unique = np.unique(rd_vals)
            if len(rd_unique) == 1:
                self.rd_meas = abs(rd_unique[0])
            else:
                raise ValueError("If Rd provided as measured, it must be a single unique value.")
        
        # Calculate temperature-dependent parameters
        if self.gamma_star_input is None:
            self.gamma_star_vec = t_gamma_star(self.tleaf_data, self.patm)
        else:
            self.gamma_star_vec = np.full(len(self.data), self.gamma_star_input)
        
        if self.km_input is None:
            self.km_vec = t_km(self.tleaf_data, self.patm)
        else:
            self.km_vec = np.full(len(self.data), self.km_input)
        
        self.gamma_star_mean = np.mean(self.gamma_star_vec)
        self.km_mean = np.mean(self.km_vec)
    
    def _guess_parameters(self) -> Tuple[float, float, float]:
        """Generate initial guesses for Vcmax, Jmax, Rd."""
        # Guess Rd
        if self.rd_meas is not None:
            rd_guess = self.rd_meas
        else:
            rd_guess = 1.5
        
        # Guess Jmax from max A
        max_idx = np.argmax(self.ci)
        max_ci = self.ci[max_idx]
        max_photo = self.aleaf[max_idx]
        tl = self.tleaf_data[max_idx]
        
        gamma_star = t_gamma_star(tl, self.patm)
        vj = (max_photo + rd_guess) / ((max_ci - gamma_star) / (max_ci + 2 * gamma_star))
        jmax_guess = vj * 4
        
        if self.tcorrect:
            teffect = t_jmax(tl, self.eaj, self.delsj, self.edvj)
            jmax_guess = jmax_guess / teffect
        
        # Guess Vcmax
        mask = (self.ci < 150) & (self.ci > 60) & (self.aleaf > 0)
        if np.any(mask):
            km_sub = t_km(self.tleaf_data[mask], self.patm)
            gs_sub = t_gamma_star(self.tleaf_data[mask], self.patm)
            vcmax_vals = (self.aleaf[mask] + rd_guess) / ((self.ci[mask] - gs_sub) / (self.ci[mask] + km_sub))
            vcmax_guess = np.median(vcmax_vals)
        else:
            vcmax_guess = jmax_guess / 1.8
        
        if self.tcorrect:
            teffect = t_vcmax(np.mean(self.tleaf_data), self.eav, self.delsc, self.edvc)
            vcmax_guess = vcmax_guess / teffect
        
        return vcmax_guess, jmax_guess, rd_guess
    
    def _photosyn_for_fit(self, ci: np.ndarray, vcmax: float, jmax: float, rd: float,
                          ppfd: float, tleaf: float, patm: float) -> np.ndarray:
        """
        Wrapper for Photosyn to use in fitting.
        Returns net photosynthesis rate.
        """
        model = PhotosynthesisModel(
            ci=ci, ppfd=ppfd, tleaf=tleaf, patm=patm,
            vcmax=vcmax, jmax=jmax, rd=rd,
            tcorrect=self.tcorrect,
            alpha=self.alpha, theta=self.theta,
            gmeso=self.gmeso,
            eav=self.eav, edvc=self.edvc, delsc=self.delsc,
            eaj=self.eaj, edvj=self.edvj, delsj=self.delsj,
            gamma_star=t_gamma_star(tleaf, patm),
            km=t_km(tleaf, patm)
        )
        return model.run()['ALEAF'].values
    
    def fit(self) -> ACiFitResult:
        """
        Fit the A-Ci curve.
        
        Returns
        -------
        ACiFitResult
            Fitting results
        """
        result = ACiFitResult()
        result.tcorrect = self.tcorrect
        result.fitmethod = self.fitmethod
        result.patm = self.patm
        result.gamma_star = self.gamma_star_mean
        result.km = self.km_mean
        
        if self.fitmethod == "default":
            return self._fit_default(result)
        elif self.fitmethod == "bilinear":
            return self._fit_bilinear(result)
        elif self.fitmethod == "onepoint":
            return self._fit_onepoint(result)
        else:
            raise ValueError(f"Unknown fitmethod: {self.fitmethod}")
    
    def _fit_default(self, result: ACiFitResult) -> ACiFitResult:
        """Fit using nonlinear least squares (scipy.optimize.curve_fit)."""
        vcmax_guess, jmax_guess, rd_guess = self._guess_parameters()
        
        # Use robust global optimization for starting values
        def objective(params):
            vcmax, jmax, rd = params
            if vcmax <= 0 or jmax <= 0 or rd < 0:
                return 1e10
            try:
                pred = self._photosyn_for_fit(
                    self.ci, vcmax, jmax, rd,
                    np.mean(self.ppfd_data), np.mean(self.tleaf_data), self.patm
                )
                return np.sum((self.aleaf - pred) ** 2)
            except:
                return 1e10
        
        # Grid search for better starting values
        d = 0.4
        n = 15
        if self.rd_meas is None:
            vcmax_grid = np.linspace(vcmax_guess * (1 - d), vcmax_guess * (1 + d), n)
            rd_grid = np.linspace(max(0.1, rd_guess * (1 - d)), rd_guess * (1 + d), n)
            best_ss = 1e10
            best_params = (vcmax_guess, jmax_guess, rd_guess)
            for v in vcmax_grid:
                for r in rd_grid:
                    ss = objective((v, jmax_guess, r))
                    if ss < best_ss:
                        best_ss = ss
                        best_params = (v, jmax_guess, r)
            vcmax_guess, jmax_guess, rd_guess = best_params
        else:
            vcmax_grid = np.linspace(vcmax_guess * (1 - d), vcmax_guess * (1 + d), n)
            best_ss = 1e10
            best_v = vcmax_guess
            for v in vcmax_grid:
                ss = objective((v, jmax_guess, self.rd_meas))
                if ss < best_ss:
                    best_ss = ss
                    best_v = v
            vcmax_guess = best_v
            rd_guess = self.rd_meas
        
        # Nonlinear fit with curve_fit
        if self.rd_meas is None:
            def fit_func(ci, vcmax, jmax, rd):
                return self._photosyn_for_fit(ci, vcmax, jmax, rd,
                                              np.mean(self.ppfd_data),
                                              np.mean(self.tleaf_data),
                                              self.patm)
            
            p0 = [vcmax_guess, jmax_guess, rd_guess]
            bounds = ([0.1, 0.1, 0.0], [1000, 1000, 50])
            
            try:
                popt, pcov = curve_fit(fit_func, self.ci, self.aleaf, p0=p0,
                                       bounds=bounds, maxfev=10000)
                perr = np.sqrt(np.diag(pcov))
                
                result.vcmax = popt[0]
                result.jmax = popt[1]
                result.rd = popt[2]
                result.vcmax_se = perr[0]
                result.jmax_se = perr[1]
                result.rd_se = perr[2]
                result.success = True
                
            except Exception as e:
                if not self.quiet:
                    warnings.warn(f"Default fit failed: {e}. Try fitmethod='bilinear'.")
                result.success = False
                result.message = str(e)
                return result
        else:
            def fit_func(ci, vcmax, jmax):
                return self._photosyn_for_fit(ci, vcmax, jmax, self.rd_meas,
                                              np.mean(self.ppfd_data),
                                              np.mean(self.tleaf_data),
                                              self.patm)
            
            p0 = [vcmax_guess, jmax_guess]
            bounds = ([0.1, 0.1], [1000, 1000])
            
            try:
                popt, pcov = curve_fit(fit_func, self.ci, self.aleaf, p0=p0,
                                       bounds=bounds, maxfev=10000)
                perr = np.sqrt(np.diag(pcov))
                
                result.vcmax = popt[0]
                result.jmax = popt[1]
                result.rd = self.rd_meas
                result.vcmax_se = perr[0]
                result.jmax_se = perr[1]
                result.rd_se = np.nan
                result.success = True
                
            except Exception as e:
                if not self.quiet:
                    warnings.warn(f"Default fit failed: {e}. Try fitmethod='bilinear'.")
                result.success = False
                result.message = str(e)
                return result
        
        return self._finalize_result(result)
    
    def _fit_bilinear(self, result: ACiFitResult) -> ACiFitResult:
        """Fit using bilinear method (linearized regions)."""
        # This is a simplified bilinear approach
        # Find best Ci transition by trying different splits
        ci_sorted = np.sort(self.ci)
        n = len(ci_sorted)
        
        best_ss = 1e10
        best_vcmax = None
        best_jmax = None
        best_rd = None
        best_citrans = None
        
        # Possible transitions (need at least 2 points on each side)
        for i in range(2, n - 2):
            citrans = (ci_sorted[i] + ci_sorted[i+1]) / 2
            
            # Vcmax-limited region
            mask_v = self.ci < citrans
            if np.sum(mask_v) < 2:
                continue
            
            # Linearize: A + Rd = Vcmax * (Ci - GammaStar) / (Ci + Km)
            # => A = Vcmax * pred - Rd
            pred_v = (self.ci[mask_v] - self.gamma_star_vec[mask_v]) / \
                     (self.ci[mask_v] + self.km_vec[mask_v])
            
            if self.rd_meas is not None:
                y_v = self.aleaf[mask_v] + self.rd_meas
                # Fit through origin
                if len(y_v) > 1:
                    vcmax_fit = np.sum(pred_v * y_v) / np.sum(pred_v ** 2)
                    rd_fit = -self.rd_meas
                else:
                    continue
            else:
                # Fit with intercept
                if len(pred_v) > 1:
                    A = np.vstack([pred_v, np.ones(len(pred_v))]).T
                    vcmax_fit, intercept = np.linalg.lstsq(A, self.aleaf[mask_v], rcond=None)[0]
                    rd_fit = -intercept
                else:
                    continue
            
            # Jmax-limited region
            mask_j = self.ci >= citrans
            if np.sum(mask_j) < 1:
                continue
            
            pred_j = (self.ci[mask_j] - self.gamma_star_vec[mask_j]) / \
                     (self.ci[mask_j] + 2 * self.gamma_star_vec[mask_j])
            
            # Gross photosynthesis
            agross = self.aleaf[mask_j] - rd_fit
            
            if np.sum(mask_j) == 1:
                j_fit = 4 * agross[0] / pred_j[0]
            else:
                j_fit = 4 * np.sum(pred_j * agross) / np.sum(pred_j ** 2)
            
            jmax_fit = inverse_jfun(np.mean(self.ppfd_data), self.alpha, j_fit, self.theta)
            
            # Temperature correct
            if self.tcorrect:
                jmax_fit = jmax_fit / t_jmax(np.mean(self.tleaf_data), self.eaj, self.delsj, self.edvj)
                vcmax_fit = vcmax_fit / t_vcmax(np.mean(self.tleaf_data), self.eav, self.delsc, self.edvc)
            
            # Evaluate fit
            pred_all = self._photosyn_for_fit(
                self.ci, vcmax_fit, jmax_fit, rd_fit,
                np.mean(self.ppfd_data), np.mean(self.tleaf_data), self.patm
            )
            ss = np.sum((self.aleaf - pred_all) ** 2)
            
            if ss < best_ss:
                best_ss = ss
                best_vcmax = vcmax_fit
                best_jmax = jmax_fit
                best_rd = rd_fit
                best_citrans = citrans
        
        if best_vcmax is None:
            result.success = False
            result.message = "Bilinear fit failed"
            return result
        
        result.vcmax = best_vcmax
        result.jmax = best_jmax
        result.rd = best_rd
        result.ci_transition = best_citrans
        result.success = True
        
        return self._finalize_result(result)
    
    def _fit_onepoint(self, result: ACiFitResult) -> ACiFitResult:
        """One-point method: estimate Vcmax and Jmax for each point."""
        if self.rd_meas is None:
            raise ValueError("Must provide Rd for one-point method")
        
        # Calculate for each point
        pred_v = (self.ci - self.gamma_star_vec) / (self.ci + self.km_vec)
        vcmax_vals = (self.aleaf + self.rd_meas) / pred_v
        
        j_vals = (self.aleaf + self.rd_meas) / ((self.ci - self.gamma_star_vec) / 
                                                  (self.ci + 2 * self.gamma_star_vec))
        jmax_vals = inverse_jfun(self.ppfd_data, self.alpha, 4 * j_vals, self.theta)
        
        if self.tcorrect:
            jmax_vals = jmax_vals / t_jmax(self.tleaf_data, self.eaj, self.delsj, self.edvj)
            vcmax_vals = vcmax_vals / t_vcmax(self.tleaf_data, self.eav, self.delsc, self.edvc)
        
        result.df = pd.DataFrame({
            'Ci_original': self.ci_original,
            'Ci': self.ci,
            'ALEAF': self.aleaf,
            'Vcmax': vcmax_vals,
            'Jmax': jmax_vals
        })
        result.success = True
        result.vcmax = np.mean(vcmax_vals)
        result.jmax = np.mean(jmax_vals)
        result.rd = self.rd_meas
        
        return result
    
    def _finalize_result(self, result: ACiFitResult) -> ACiFitResult:
        """Finalize result with predictions and RMSE."""
        if not result.success:
            return result
        
        # Create prediction function
        mean_ppfd = np.mean(self.ppfd_data)
        mean_tleaf = np.mean(self.tleaf_data)
        
        def photosyn_func(**kwargs):
            ci = kwargs.get('ci', 400)
            return PhotosynthesisModel(
                ci=ci, ppfd=mean_ppfd, tleaf=mean_tleaf, patm=self.patm,
                vcmax=result.vcmax, jmax=result.jmax, rd=result.rd,
                tcorrect=self.tcorrect,
                alpha=self.alpha, theta=self.theta,
                gmeso=self.gmeso,
                eav=self.eav, edvc=self.edvc, delsc=self.delsc,
                eaj=self.eaj, edvj=self.edvj, delsj=self.delsj,
                gamma_star=self.gamma_star_mean,
                km=self.km_mean
            ).run()
        
        result.photosyn_func = photosyn_func
        
        # Predictions
        pred = photosyn_func(ci=self.ci_original)
        result.df = pd.DataFrame({
            'Ci_original': self.ci_original,
            'Ci': self.ci,
            'Ameas': self.aleaf,
            'Amodel': pred['ALEAF'].values,
            'Tleaf': self.tleaf_data,
            'PPFD': self.ppfd_data,
            'Patm': self.patm
        })
        
        result.rmse = np.sqrt(np.mean((self.aleaf - pred['ALEAF'].values) ** 2))
        
        # Parameter table
        result.pars = pd.DataFrame({
            'Estimate': [result.vcmax, result.jmax, result.rd],
            'Std. Error': [result.vcmax_se, result.jmax_se, result.rd_se]
        }, index=['Vcmax', 'Jmax', 'Rd'])
        
        # Find transition point
        try:
            def trans_obj(ci):
                df = photosyn_func(ci=ci)
                ac = df['Ac'].iloc[0] - df['Rd'].iloc[0]
                aj = df['Aj'].iloc[0] - df['Rd'].iloc[0]
                return (ac - aj) ** 2
            
            from scipy.optimize import minimize_scalar
            res = minimize_scalar(trans_obj, bounds=(25, 2000), method='bounded')
            result.ci_transition = res.x
        except:
            result.ci_transition = np.nan
        
        return result