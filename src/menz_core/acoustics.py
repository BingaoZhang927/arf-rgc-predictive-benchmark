"""
acoustics.py 鈥?Minimal acoustic physics primitives for Menz 2019.

All formulas are extracted from:
    legacy acoustic conversion implementation
    legacy ultrasound neural-model implementation

No CLI logic, no path helpers, no unused scan helpers are included.

References
----------
Menz MD et al. (2019) J. Neuroscience 39(32):6251-6264.
Rudenko OV et al. (1996) cited in Menz 2019.
de Korte CL et al. (1994) cited in Menz 2019 for retina attenuation.
"""

from __future__ import annotations

import math

from menz_core.config import (
    TISSUE_C_M_S,
    TISSUE_RHO_KG_M3,
    TISSUE_ALPHA_DB_CM_MHZ,
)

_EPS: float = 1e-12


# 鈹€鈹€ Unit conversions 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def dB_cm_to_Np_m(alpha_dB_cm: float) -> float:
    """Convert attenuation from dB/cm to Np/m.

    Formula: 伪 [Np/m] = 伪 [dB/cm] 脳 100 / 8.686
    """
    return alpha_dB_cm * 100.0 / 8.686


def pressure_to_intensity(
    P_MPa: float,
    rho: float = TISSUE_RHO_KG_M3,
    c: float = TISSUE_C_M_S,
) -> float:
    """Convert peak pressure [MPa] to intensity [W/cm虏].

    Formula (plane wave): I = P虏 / (2 蟻 c)
    """
    P_Pa = P_MPa * 1e6
    I_W_m2 = P_Pa ** 2 / (2.0 * rho * c)
    return I_W_m2 / 1e4  # 鈫?W/cm虏


def intensity_to_pressure(
    I_W_cm2: float,
    rho: float = TISSUE_RHO_KG_M3,
    c: float = TISSUE_C_M_S,
) -> float:
    """Convert intensity [W/cm虏] to peak pressure [MPa].

    Formula: P = sqrt(2 蟻 c I)
    """
    I_W_m2 = I_W_cm2 * 1e4
    P_Pa = math.sqrt(2.0 * rho * c * I_W_m2)
    return P_Pa / 1e6  # 鈫?MPa


# 鈹€鈹€ Frequency-dependent attenuation 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def alpha_db_cm(freq_mhz: float) -> float:
    """Retinal attenuation [dB/cm] at *freq_mhz* using Menz 2019 power law.

    Formula: 伪(f) = 22.02 脳 (f / 43)^1.18   (from de Korte 1994 fit)
    """
    return 22.02 * (freq_mhz / 43.0) ** 1.18


def alpha_Np_m(freq_mhz: float) -> float:
    """Retinal attenuation [Np/m] at *freq_mhz*."""
    return dB_cm_to_Np_m(alpha_db_cm(freq_mhz))


# 鈹€鈹€ Radiation force density 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def radiation_force_density(
    I_W_cm2: float,
    freq_mhz: float,
    c: float = TISSUE_C_M_S,
) -> float:
    """Traveling-wave radiation force density [N/m鲁].

    Formula: F = 2 伪 I / c
    (Plane-wave approximation, valid at focus on-axis, Rudenko 1996.)

    Args:
        I_W_cm2:   Intensity [W/cm虏]
        freq_mhz:  Frequency [MHz] (used to look up 伪)
        c:         Speed of sound [m/s]

    Returns:
        Radiation force density [N/m鲁]
    """
    alpha_np = alpha_Np_m(freq_mhz)
    I_W_m2 = I_W_cm2 * 1e4
    return 2.0 * alpha_np * I_W_m2 / max(c, _EPS)


# 鈹€鈹€ Safety metrics 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def mechanical_index(PNP_MPa: float, freq_mhz: float) -> float:
    """Mechanical Index = PNP [MPa] / sqrt(f [MHz])."""
    return PNP_MPa / math.sqrt(max(freq_mhz, _EPS))


def ispta_from_isppa(isppa_W_cm2: float, duty_factor: float) -> float:
    """I_SPTA = I_SPPA 脳 duty factor."""
    return isppa_W_cm2 * duty_factor

