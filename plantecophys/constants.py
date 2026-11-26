"""
Physical constants and utility functions for plantecophys.
"""
import numpy as np
from typing import Union
import warnings

# Physical constants
R_GAS = 8.314  # J mol-1 K-1
GC_TO_GW = 1.57  # conversion from conductance to CO2 to H2O


def tk(tleaf: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert Celsius to Kelvin."""
    return tleaf + 273.15


def arrhenius(tleaf: Union[float, np.ndarray], ea: float) -> Union[float, np.ndarray]:
    """
    Arrhenius temperature response function.
    
    Parameters
    ----------
    tleaf : float or array
        Leaf temperature (C)
    ea : float
        Activation energy (J mol-1)
    
    Returns
    -------
    float or array
        Temperature response factor
    """
    return np.exp((ea * (tk(tleaf) - 298.15)) / (298.15 * R_GAS * tk(tleaf)))


def t_gamma_star(tleaf: Union[float, np.ndarray], patm: float = 100.0,
                 e_gamma: float = 37830.0, value25: float = 42.75) -> Union[float, np.ndarray]:
    """
    CO2 compensation point in absence of photorespiration.
    
    Parameters
    ----------
    tleaf : float or array
        Leaf temperature (C)
    patm : float
        Atmospheric pressure (kPa)
    e_gamma : float
        Activation energy for GammaStar (J mol-1)
    value25 : float
        Value at 25C (ubar)
    
    Returns
    -------
    float or array
        GammaStar at given temperature and pressure
    """
    return value25 * arrhenius(tleaf, e_gamma) * patm / 100.0


def t_km(tleaf: Union[float, np.ndarray], patm: float = 100.0,
         oi: float = 210.0, ec: float = 79430.0, eo: float = 36380.0,
         kc25: float = 404.9, ko25: float = 278.4) -> Union[float, np.ndarray]:
    """
    Michaelis-Menten coefficient for Rubisco.
    
    Parameters
    ----------
    tleaf : float or array
        Leaf temperature (C)
    patm : float
        Atmospheric pressure (kPa)
    oi : float
        O2 concentration (mmol mol-1)
    ec, eo : float
        Activation energies for Kc and Ko
    kc25, ko25 : float
        Kc and Ko at 25C
    
    Returns
    -------
    float or array
        Km at given temperature
    """
    oi_eff = oi * patm / 100.0
    ko = ko25 * arrhenius(tleaf, eo)
    kc = kc25 * arrhenius(tleaf, ec)
    return kc * (1.0 + oi_eff / ko)


def t_vcmax(tleaf: Union[float, np.ndarray], eav: float, delsc: float, edvc: float) -> Union[float, np.ndarray]:
    """
    Temperature response of Vcmax.
    
    Parameters
    ----------
    tleaf : float or array
        Leaf temperature (C)
    eav : float
        Activation energy (J mol-1)
    delsc : float
        Entropy term (J mol-1 K-1)
    edvc : float
        Deactivation energy (J mol-1)
    
    Returns
    -------
    float or array
        Temperature response factor
    """
    if edvc > 0:
        v1 = 1 + np.exp((delsc * (25 + 273.15) - edvc) / (R_GAS * (25 + 273.15)))
        v2 = 1 + np.exp((delsc * tk(tleaf) - edvc) / (R_GAS * tk(tleaf)))
        f = v1 / v2
    else:
        f = 1.0
    
    return np.exp((tleaf - 25) * eav / (R_GAS * tk(tleaf) * tk(25))) * f


def t_jmax(tleaf: Union[float, np.ndarray], eaj: float, delsj: float, edvj: float) -> Union[float, np.ndarray]:
    """
    Temperature response of Jmax.
    
    Parameters
    ----------
    tleaf : float or array
        Leaf temperature (C)
    eaj : float
        Activation energy (J mol-1)
    delsj : float
        Entropy term (J mol-1 K-1)
    edvj : float
        Deactivation energy (J mol-1)
    
    Returns
    -------
    float or array
        Temperature response factor
    """
    j1 = 1 + np.exp((298.15 * delsj - edvj) / R_GAS / 298.15)
    j2 = 1 + np.exp((tk(tleaf) * delsj - edvj) / R_GAS / tk(tleaf))
    return np.exp(eaj / R_GAS * (1 / 298.15 - 1 / tk(tleaf))) * j1 / j2


def jfun(ppfd: Union[float, np.ndarray], alpha: float, jmax: float, theta: float) -> Union[float, np.ndarray]:
    """
    Non-rectangular hyperbola for electron transport rate.
    
    Parameters
    ----------
    ppfd : float or array
        Photosynthetic photon flux density
    alpha : float
        Quantum yield (mol mol-1)
    jmax : float
        Maximum electron transport rate
    theta : float
        Shape parameter
    
    Returns
    -------
    float or array
        Electron transport rate J
    """
    return (alpha * ppfd + jmax - 
            np.sqrt((alpha * ppfd + jmax)**2 - 4 * alpha * theta * ppfd * jmax)) / (2 * theta)


def inverse_jfun(ppfd: float, alpha: float, j: float, theta: float) -> float:
    """
    Inverse non-rectangular hyperbola: given PPFD and J, calculate Jmax.
    
    Parameters
    ----------
    ppfd : float
        Photosynthetic photon flux density
    alpha : float
        Quantum yield
    j : float
        Electron transport rate
    theta : float
        Shape parameter
    
    Returns
    -------
    float
        Jmax
    """
    return j * (j * theta - alpha * ppfd) / (j - alpha * ppfd)


def esat(tdegc: Union[float, np.ndarray], pa: float = 101.0) -> Union[float, np.ndarray]:
    """
    Saturation vapor pressure (Pa).
    
    Parameters
    ----------
    tdegc : float or array
        Temperature (C)
    pa : float
        Atmospheric pressure (kPa)
    
    Returns
    -------
    float or array
        Saturation vapor pressure (Pa)
    """
    a = 611.21
    b = 17.502
    c = 240.97
    f = 1.0007 + 3.46e-8 * pa * 1000
    return f * a * np.exp(b * tdegc / (c + tdegc))


def rh_to_vpd(rh: float, tdegc: float, pa: float = 101.0) -> float:
    """Convert relative humidity to VPD (kPa)."""
    esat_val = esat(tdegc, pa)
    e = (rh / 100.0) * esat_val
    return (esat_val - e) / 1000.0


def vpd_to_rh(vpd: float, tdegc: float, pa: float = 101.0) -> float:
    """Convert VPD to relative humidity (%)."""
    esat_val = esat(tdegc, pa)
    e = np.maximum(0, esat_val - vpd * 1000)
    return 100.0 * e / esat_val


def _quad(a, b, c, sign):
    """
    Solve quadratic equation elementwise, return larger (sign=+1) or
    smaller (sign=-1) root. Accepts scalars or arrays; warns once if any
    element has imaginary roots (those elements return 0.0).
    """
    a, b, c = np.broadcast_arrays(np.asarray(a, dtype=float),
                                  np.asarray(b, dtype=float),
                                  np.asarray(c, dtype=float))
    discriminant = b**2 - 4 * a * c
    if np.any(discriminant < 0):
        warnings.warn("IMAGINARY ROOTS IN QUADRATIC")
    with np.errstate(invalid='ignore', divide='ignore'):
        sqrt_disc = np.sqrt(discriminant)
        result = np.where(
            discriminant < 0, 0.0,
            np.where(np.isclose(a, 0),
                     np.where(np.isclose(b, 0), 0.0, -c / b),
                     (-b + sign * sqrt_disc) / (2 * a)))
    if result.ndim == 0:
        return float(result)
    return result


def quad_p(a, b, c):
    """
    Solve quadratic equation, return larger root.
    
    Parameters
    ----------
    a, b, c : float or array
        Coefficients of ax^2 + bx + c = 0
    
    Returns
    -------
    float or np.ndarray
        Larger root
    """
    return _quad(a, b, c, 1.0)


def quad_m(a, b, c):
    """
    Solve quadratic equation, return smaller root.
    
    Parameters
    ----------
    a, b, c : float or array
        Coefficients of ax^2 + bx + c = 0
    
    Returns
    -------
    float or np.ndarray
        Smaller root
    """
    return _quad(a, b, c, -1.0)