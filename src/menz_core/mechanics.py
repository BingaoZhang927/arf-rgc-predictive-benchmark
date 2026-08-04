"""
mechanics.py 鈥?Mechanical pathway: acoustic force 鈫?stress 鈫?strain 鈫?displacement.

Extracted from ``the validated legacy neural-model implementation``
(class UltrasoundStimulus.generate, lowpass_1st_order).

References
----------
Menz MD et al. (2019) J. Neuroscience 39(32):6251-6264.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from menz_core.config import (
    RETINA_ELASTIC_MOD_PA,
    RETINA_THICKNESS_M,
    SIM_DT_MS,
    TISSUE_C_M_S,
)

ArrayF = NDArray[np.float64]
_EPS: float = 1e-12


# 鈹€鈹€ Utilities 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def lowpass_1st_order(x: ArrayF, dt_s: float, tau_s: float) -> ArrayF:
    """First-order causal low-pass filter (IIR Euler integration).

    Represents mechanical relaxation / membrane time constant.
    蟿 鈮?0 鈫?identity (no filtering).
    """
    if tau_s <= 0.0:
        return x.copy()
    y = np.zeros_like(x)
    alpha = dt_s / max(tau_s, dt_s)
    for i in range(1, x.size):
        y[i] = y[i - 1] + alpha * (x[i] - y[i - 1])
    return y


# 鈹€鈹€ Pulse envelope 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def cw_envelope(
    t_s: ArrayF,
    start_s: float,
    duration_s: float,
    edge_tau_s: float = 5e-5,
    dt_s: float | None = None,
) -> ArrayF:
    """Generate a CW (continuous-wave) trapezoidal on-off envelope.

    The pulse is 1.0 during [start_s, start_s + duration_s) and 0 elsewhere,
    with optional ramp edges smoothed by lowpass_1st_order.
    """
    env = np.zeros_like(t_s)
    end_s = start_s + duration_s
    env[(t_s >= start_s) & (t_s < end_s)] = 1.0
    if edge_tau_s > 0.0:
        _dt = dt_s if dt_s is not None else (float(t_s[1] - t_s[0]) if t_s.size > 1 else 1e-5)
        env = lowpass_1st_order(env, _dt, edge_tau_s)
        env = np.clip(env, 0.0, 1.0)
    return env


# 鈹€鈹€ ARF 鈫?stress 鈫?strain pipeline 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def compute_stress_strain(
    t_s: ArrayF,
    isppa_W_cm2: float,
    freq_mhz: float,
    envelope: ArrayF,
    mech_tau_s: float = 1.5e-3,
    dt_s: float | None = None,
    retina_thickness_m: float = RETINA_THICKNESS_M,
    elastic_mod_pa: float = RETINA_ELASTIC_MOD_PA,
    c_m_s: float = TISSUE_C_M_S,
) -> tuple[ArrayF, ArrayF]:
    """Compute retinal stress [Pa] and strain [dimensionless].

    Pipeline:
        I(t) = envelope(t) 脳 Isppa  [W/m虏]
        F_raw(t) = 2伪 I(t) / c      [N/m鲁]  (Rudenko ARF)
        F(t) = lowpass(F_raw, 蟿)    [N/m鲁]  (mechanical relaxation)
        stress(t) = F(t) 脳 L        [Pa]    (L = retina thickness)
        strain(t) = stress(t) / E   [鈥揮

    Args:
        t_s:              Time axis [s]
        isppa_W_cm2:      Spatial-peak pulse-average intensity [W/cm虏]
        freq_mhz:         Ultrasound frequency [MHz]
        envelope:         Dimensionless on/off envelope, same shape as t_s
        mech_tau_s:       ARF low-pass time constant [s]
        dt_s:             Time step [s]; inferred from t_s if None
        retina_thickness_m: Retina thickness [m]
        elastic_mod_pa:   Retina elastic modulus [Pa]
        c_m_s:            Speed of sound [m/s]

    Returns:
        (stress_pa, strain) arrays, same shape as t_s.
    """
    _dt = dt_s if dt_s is not None else (float(t_s[1] - t_s[0]) if t_s.size > 1 else 1e-5)
    I_W_m2 = envelope * (isppa_W_cm2 * 1e4)
    # Vectorised: F(t) = 2 * alpha_Np_m * I(t) / c
    from menz_core.acoustics import alpha_Np_m as _alpha
    alpha = _alpha(freq_mhz)
    force_arr = 2.0 * alpha * I_W_m2 / max(c_m_s, _EPS)
    force_filt = lowpass_1st_order(force_arr, _dt, mech_tau_s)
    stress_pa = force_filt * retina_thickness_m
    strain = stress_pa / max(elastic_mod_pa, _EPS)
    return stress_pa, strain


# 鈹€鈹€ Displacement proxy (used by Fig5c) 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def max_displacement_um(
    isppa_W_cm2: float,
    freq_mhz: float,
    sim_dur_ms: float = 150.0,
    pulse_start_ms: float = 20.0,
    pulse_on_ms: float = 100.0,
    dt_ms: float = SIM_DT_MS,
    retina_thickness_m: float = RETINA_THICKNESS_M,
    elastic_mod_pa: float = RETINA_ELASTIC_MOD_PA,
    mech_tau_ms: float = 1.5,
) -> float:
    """Peak retinal displacement [碌m] for a CW pulse at given Isppa.

    displacement_um = max(strain) 脳 retina_thickness_m 脳 1e6
    """
    dt_s = dt_ms * 1e-3
    t_s = np.arange(0.0, sim_dur_ms * 1e-3, dt_s)
    env = cw_envelope(
        t_s,
        start_s=pulse_start_ms * 1e-3,
        duration_s=pulse_on_ms * 1e-3,
        edge_tau_s=5e-5,
        dt_s=dt_s,
    )
    _, strain = compute_stress_strain(
        t_s, isppa_W_cm2, freq_mhz, env,
        mech_tau_s=mech_tau_ms * 1e-3,
        dt_s=dt_s,
        retina_thickness_m=retina_thickness_m,
        elastic_mod_pa=elastic_mod_pa,
    )
    return float(np.max(strain)) * retina_thickness_m * 1e6

