"""
Leaf energy balance and coupled photosynthesis-energy balance model.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar, brentq
from typing import Union, Optional

from .constants import tk, esat, GC_TO_GW
from .photosyn import PhotosynthesisModel


class LeafEnergyBalance:
    """
    Calculate leaf energy balance.
    
    Parameters
    ----------
    tleaf : float
        Leaf temperature (C)
    tair : float
        Air temperature (C)
    gs : float
        Stomatal conductance (mol m-2 s-1)
    ppfd : float
        Photosynthetic photon flux density
    vpd : float
        Vapour pressure deficit (kPa)
    patm : float
        Atmospheric pressure (kPa)
    wind : float
        Wind speed (m s-1)
    wleaf : float
        Leaf width (m)
    stomatal_ratio : float
        Stomatal ratio (1 = hypostomatous, 2 = amphistomatous)
    leaf_abs : float
        Leaf absorptance of solar radiation (0-1)
    """
    
    def __init__(self,
                 tleaf: float = 21.5,
                 tair: float = 20.0,
                 gs: float = 0.15,
                 ppfd: float = 1500.0,
                 vpd: float = 2.0,
                 patm: float = 101.0,
                 wind: float = 2.0,
                 wleaf: float = 0.02,
                 stomatal_ratio: float = 1.0,
                 leaf_abs: float = 0.5):
        
        self.tleaf = tleaf
        self.tair = tair
        self.gs = gs
        self.ppfd = ppfd
        self.vpd = vpd
        self.patm = patm
        self.wind = wind
        self.wleaf = wleaf
        self.stomatal_ratio = stomatal_ratio
        self.leaf_abs = leaf_abs
    
    def calculate(self, return_what: str = "balance") -> Union[float, pd.DataFrame]:
        """
        Calculate energy balance.
        
        Parameters
        ----------
        return_what : str
            'balance' returns energy imbalance, 'fluxes' returns all flux components
        
        Returns
        -------
        float or pd.DataFrame
            Energy imbalance or flux components
        """
        # Constants
        boltz = 5.67e-8  # W m-2 K-4
        emissivity = 0.95
        lat_evap = 2.54  # MJ kg-1
        cpair = 1010.0  # J kg-1 K-1
        h2olv0 = 2.501e6  # J kg-1
        h2omw = 18e-3  # kg mol-1
        airmass = 29e-3  # mol mass air (kg/mol)
        umol_per_j = 4.57
        dheat = 21.5e-6  # molecular diffusivity for heat
        
        # Density of dry air
        air_dens = self.patm * 1000 / (287.058 * tk(self.tair))
        
        # Latent heat of water vapour at air temperature (J mol-1)
        lhv = (h2olv0 - 2.365e3 * self.tair) * h2omw
        
        # Slope of saturation vapor pressure curve (Pa K-1)
        slope = (esat(self.tair + 0.1, self.patm) - esat(self.tair, self.patm)) / 0.1
        
        # Radiation conductance (mol m-2 s-1)
        g_radiation = 4.0 * boltz * tk(self.tair) ** 3 * emissivity / (cpair * airmass)
        
        # Boundary layer conductance for heat - forced convection
        c_molar = self.patm * 1000 / (8.314 * tk(self.tair))
        gbh_forced = 0.003 * np.sqrt(self.wind / self.wleaf) * c_molar
        
        # Free convection
        grashof = 1.6e8 * abs(self.tleaf - self.tair) * (self.wleaf ** 3)
        gbh_free = 0.5 * dheat * (grashof ** 0.25) / self.wleaf * c_molar
        
        # Total conductance to heat (both leaf sides)
        gbh = 2 * (gbh_free + gbh_forced)
        
        # Heat and radiative conductance
        gbhr = gbh + 2 * g_radiation
        
        # Boundary layer conductance for water
        gbw = self.stomatal_ratio * 1.075 * gbh
        gw = self.gs * gbw / (self.gs + gbw)
        
        # Longwave radiation
        r_long_up = emissivity * boltz * tk(self.tleaf) ** 4
        
        # Net solar radiation
        r_sol = 2 * self.ppfd / umol_per_j  # W m-2
        r_net = self.leaf_abs * r_sol - r_long_up
        
        # Isothermal net radiation
        ea = esat(self.tair, self.patm) - 1000 * self.vpd
        ema = 0.642 * (ea / tk(self.tair)) ** (1 / 7)
        r_net_iso = self.leaf_abs * r_sol - (1 - ema) * boltz * tk(self.tair) ** 4
        
        # Penman-Monteith equation
        gamma = cpair * airmass * self.patm * 1000 / lhv
        et = (1 / lhv) * (slope * r_net_iso + 1000 * self.vpd * gbh * cpair * airmass) / \
             (slope + gamma * gbhr / gw)
        
        # Latent heat loss
        lambda_et = lhv * et
        
        # Heat flux (isothermal version)
        y = 1 / (1 + g_radiation / gbh)
        h2 = y * (r_net_iso - lambda_et)
        
        # Heat flux from leaf-air T difference
        h = -cpair * air_dens * (gbh / c_molar) * (self.tair - self.tleaf)
        
        # Recalculated leaf temperature
        tleaf2 = self.tair + h2 / (cpair * air_dens * (gbh / c_molar))
        
        energy_bal = self.tleaf - tleaf2
        
        if return_what == "balance":
            return energy_bal
        
        if return_what == "fluxes":
            return pd.DataFrame({
                'ELEAFeb': 1000 * et,
                'Gradiation': g_radiation,
                'Rsol': r_sol,
                'Rnetiso': r_net_iso,
                'Rlongup': r_long_up,
                'H': h,
                'lambdaET': lambda_et,
                'gw': gw,
                'Gbh': gbh,
                'H2': h2,
                'Tleaf2': tleaf2
            }, index=[0])
        
        raise ValueError("return_what must be 'balance' or 'fluxes'")


class PhotosynthesisEB:
    """
    Coupled leaf gas exchange model with energy balance.
    
    Calculates leaf temperature from energy balance and runs Photosyn.
    """
    
    def __init__(self,
                 tair: Union[float, np.ndarray] = 25.0,
                 vpd: Union[float, np.ndarray] = 1.5,
                 wind: Union[float, np.ndarray] = 2.0,
                 wleaf: Union[float, np.ndarray] = 0.02,
                 stomatal_ratio: Union[float, np.ndarray] = 1.0,
                 leaf_abs: Union[float, np.ndarray] = 0.86,
                 rh: Optional[Union[float, np.ndarray]] = None,
                 **photosyn_kwargs):
        
        self.tair = np.atleast_1d(tair)
        self.vpd = np.atleast_1d(vpd)
        self.wind = np.atleast_1d(wind)
        self.wleaf = np.atleast_1d(wleaf)
        self.stomatal_ratio = np.atleast_1d(stomatal_ratio)
        self.leaf_abs = np.atleast_1d(leaf_abs)
        self.rh = rh
        self.photosyn_kwargs = photosyn_kwargs
        
        if 'tleaf' in photosyn_kwargs:
            raise ValueError("Cannot pass Tleaf to PhotosynthesisEB - it is calculated from energy balance.")
        
        self._n = max(len(x) for x in [
            self.tair, self.vpd, self.wind, self.wleaf,
            self.stomatal_ratio, self.leaf_abs
        ])
        self._broadcast_params()
    
    def _broadcast_params(self):
        def broadcast(x):
            if len(x) == 1:
                return np.repeat(x, self._n)
            return x
        
        self.tair = broadcast(self.tair)
        self.vpd = broadcast(self.vpd)
        self.wind = broadcast(self.wind)
        self.wleaf = broadcast(self.wleaf)
        self.stomatal_ratio = broadcast(self.stomatal_ratio)
        self.leaf_abs = broadcast(self.leaf_abs)
    
    def _find_tleaf(self, i: int, **kwargs) -> float:
        """Find leaf temperature that satisfies energy balance."""
        def objective(tleaf):
            # Run Photosyn at this Tleaf to get gs
            model = PhotosynthesisModel(tleaf=tleaf, vpd=self.vpd[i], **kwargs)
            gs = model.run()['GS'].iloc[0]
            
            # Calculate energy balance
            eb = LeafEnergyBalance(
                tleaf=tleaf, tair=self.tair[i], gs=gs,
                ppfd=kwargs.get('ppfd', 1500),
                vpd=self.vpd[i],
                patm=kwargs.get('patm', 100),
                wind=self.wind[i],
                wleaf=self.wleaf[i],
                stomatal_ratio=self.stomatal_ratio[i],
                leaf_abs=self.leaf_abs[i]
            )
            return eb.calculate(return_what="balance") ** 2
        
        result = minimize_scalar(
            objective,
            bounds=(max(1, self.tair[i] - 15), self.tair[i] + 15),
            method='bounded'
        )
        return result.x
    
    def run(self) -> pd.DataFrame:
        """
        Run coupled photosynthesis-energy balance model.
        
        Returns
        -------
        pd.DataFrame
            Results including energy balance components
        """
        results = []
        
        for i in range(self._n):
            try:
                tleaf = self._find_tleaf(i, **self.photosyn_kwargs)
                failed = False
            except Exception:
                tleaf = self.tair[i]
                failed = True
            
            # Run Photosyn at solved Tleaf
            model = PhotosynthesisModel(
                tleaf=tleaf, vpd=self.vpd[i],
                **self.photosyn_kwargs
            )
            p = model.run()
            
            # Energy balance components
            gs = p['GS'].iloc[0]
            eb = LeafEnergyBalance(
                tleaf=tleaf, tair=self.tair[i], gs=gs,
                ppfd=self.photosyn_kwargs.get('ppfd', 1500),
                vpd=self.vpd[i],
                patm=self.photosyn_kwargs.get('patm', 100),
                wind=self.wind[i],
                wleaf=self.wleaf[i],
                stomatal_ratio=self.stomatal_ratio[i],
                leaf_abs=self.leaf_abs[i]
            )
            e = eb.calculate(return_what="fluxes")
            
            # Combine results
            p['ELEAF'] = e['ELEAFeb'].values[0]
            p['Tair'] = self.tair[i]
            p['Wind'] = self.wind[i]
            p['failed'] = failed
            
            results.append(p)
        
        return pd.concat(results, ignore_index=True)


def find_tleaf(gs: float, tair: float, **kwargs) -> float:
    """
    Find leaf temperature given stomatal conductance.
    
    Parameters
    ----------
    gs : float
        Stomatal conductance (mol m-2 s-1)
    tair : float
        Air temperature (C)
    **kwargs
        Additional arguments for LeafEnergyBalance
    
    Returns
    -------
    float
        Leaf temperature (C)
    """
    def objective(tleaf):
        eb = LeafEnergyBalance(tleaf=tleaf, tair=tair, gs=gs, **kwargs)
        return eb.calculate(return_what="balance")
    
    try:
        return brentq(objective, tair - 15, tair + 15)
    except ValueError:
        # If no root found, minimize squared error
        result = minimize_scalar(
            lambda x: objective(x) ** 2,
            bounds=(tair - 15, tair + 15),
            method='bounded'
        )
        return result.x