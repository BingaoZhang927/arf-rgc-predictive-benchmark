"""
hh_model.py 鈥?Hodgkin-Huxley retinal ganglion cell (RGC) model.

Ported from ``the validated legacy neural-model implementation``
(classes RGCNeuron, SynapticPathway, MechChannelPathway, Simulator).

Only the pieces needed for Fig7c network-mode population response are kept.
COMSOL ingestion, mode-triplet helpers, and parameter-scan helpers are omitted.

References
----------
Hodgkin AL & Huxley AF (1952) J. Physiol. 117:500-544.
Menz MD et al. (2019) J. Neuroscience 39(32):6251-6264.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from menz_core.acoustics import dB_cm_to_Np_m
from menz_core.config import (
    MECH_CAT_E_MV,
    MECH_CAT_G_MAX_MS_CM2,
    MECH_CAT_RATIO,
    MECH_CAT_SLOPE_RATIO,
    MECH_E_MV,
    MECH_G_MAX,
    MECH_K_PA,
    MECH_K_G_MAX_MS_CM2,
    MECH_K_RATIO,
    MECH_K_SLOPE_RATIO,
    MECH_S_HALF_PA,
    NOISE_OU_TAU_MS,
    RETINA_ELASTIC_MOD_PA,
    RETINA_THICKNESS_M,
    RGC_C_M,
    RGC_E_K,
    RGC_E_L,
    RGC_E_NA,
    RGC_G_K,
    RGC_G_L,
    RGC_G_NA,
    RGC_REFRAC_MS,
    RGC_V_INIT,
    RGC_V_THRESH,
    SIM_DT_MS,
    SYN_A_E,
    SYN_A_I,
    SYN_E_E_MV,
    SYN_E_I_MV,
    SYN_K_SLOPE_RATIO,
    SYN_S_HALF_PA,
    SYN_TAU_E_MS,
    SYN_TAU_I_MS,
    TISSUE_C_M_S,
    TISSUE_RHO_KG_M3,
)
from menz_core.mechanics import cw_envelope, lowpass_1st_order

ArrayF = NDArray[np.float64]
_EPS: float = 1e-12

try:
    from numba import njit as _njit
except Exception:  # pragma: no cover - optional acceleration dependency
    _njit = None


# 鈹€鈹€ Shared math helpers 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

def _logistic(x: ArrayF, x_half: float, k: float) -> ArrayF:
    k_eff = k if abs(k) > _EPS else _EPS
    z = np.clip((x - x_half) / k_eff, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _alpha_kernel(dt_s: float, tau_s: float, window_s: float) -> ArrayF:
    t = np.arange(0.0, max(window_s, dt_s) + dt_s, dt_s)
    tau_eff = max(tau_s, dt_s)
    h = t / tau_eff ** 2 * np.exp(-t / tau_eff)
    area = np.trapezoid(h, t)
    if area > _EPS:
        h /= area
    return h


def _causal_conv(signal: ArrayF, kernel: ArrayF, dt_s: float) -> ArrayF:
    y = np.convolve(signal, kernel, mode="full")[: signal.size]
    return y * dt_s


def generate_ou_noise(
    *,
    n_steps: int,
    dt_ms: float,
    tau_ms: float,
    stationary_std: float,
    rng: np.random.Generator,
) -> ArrayF:
    """Generate stationary Ornstein-Uhlenbeck current noise.

    The exact discrete transition makes ``stationary_std`` independent of the
    integration step. The first sample is drawn from the stationary law.
    """
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative")
    if dt_ms <= 0.0:
        raise ValueError("dt_ms must be positive")
    if tau_ms <= 0.0:
        raise ValueError("tau_ms must be positive")
    if stationary_std < 0.0:
        raise ValueError("stationary_std must be non-negative")
    if n_steps == 0 or stationary_std == 0.0:
        return np.zeros(n_steps, dtype=float)

    decay = float(np.exp(-dt_ms / tau_ms))
    innovation_std = stationary_std * float(np.sqrt(max(1.0 - decay * decay, 0.0)))
    noise = np.empty(n_steps, dtype=float)
    noise[0] = float(rng.normal(0.0, stationary_std))
    for idx in range(1, n_steps):
        noise[idx] = decay * noise[idx - 1] + float(rng.normal(0.0, innovation_std))
    return noise


def count_spikes_in_window(
    spike_times_ms: list[float] | ArrayF,
    *,
    pulse_start_ms: float,
    pulse_on_ms: float,
) -> int:
    """Count spikes in the half-open active window ``[start, start + on)``."""
    if pulse_on_ms <= 0.0:
        raise ValueError("pulse_on_ms must be positive")
    pulse_end_ms = pulse_start_ms + pulse_on_ms
    return sum(pulse_start_ms <= float(t) < pulse_end_ms for t in spike_times_ms)


def spike_count_to_hz(mean_spike_count: float, *, pulse_on_ms: float) -> float:
    """Convert a mean active-window spike count to firing rate in hertz."""
    if pulse_on_ms <= 0.0:
        raise ValueError("pulse_on_ms must be positive")
    return float(mean_spike_count) / (pulse_on_ms * 1e-3)


# 鈹€鈹€ Synaptic pathway 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

@dataclass
class SynapticConfig:
    s_half_pa: float = SYN_S_HALF_PA
    k_pa: float = SYN_S_HALF_PA * SYN_K_SLOPE_RATIO
    a_e_ms_cm2: float = SYN_A_E
    a_i_ms_cm2: float = SYN_A_I
    tau_e_ms: float = SYN_TAU_E_MS
    tau_i_ms: float = SYN_TAU_I_MS
    e_e_mv: float = SYN_E_E_MV
    e_i_mv: float = SYN_E_I_MV
    kernel_window_ms: float = 50.0


class SynapticPathway:
    def __init__(self, cfg: SynapticConfig) -> None:
        self.cfg = cfg

    def compute(
        self, stress_pa: ArrayF, dt_s: float
    ) -> tuple[ArrayF, ArrayF, ArrayF]:
        p_rel = _logistic(stress_pa, self.cfg.s_half_pa, self.cfg.k_pa)
        h_e = _alpha_kernel(dt_s, self.cfg.tau_e_ms * 1e-3, self.cfg.kernel_window_ms * 1e-3)
        h_i = _alpha_kernel(dt_s, self.cfg.tau_i_ms * 1e-3, self.cfg.kernel_window_ms * 1e-3)
        drive_e = _causal_conv(p_rel, h_e, dt_s)
        drive_i = _causal_conv(p_rel, h_i, dt_s)
        g_e = np.maximum(self.cfg.a_e_ms_cm2 * drive_e, 0.0)
        g_i = np.maximum(self.cfg.a_i_ms_cm2 * drive_i, 0.0)
        return p_rel, g_e, g_i


# 鈹€鈹€ Mechanosensitive channel pathway 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

@dataclass
class MechChannelConfig:
    s_half_pa: float = MECH_S_HALF_PA
    k_pa: float = MECH_K_PA
    g_max_ms_cm2: float = MECH_G_MAX
    e_mech_mv: float = MECH_E_MV
    # TREK/TRAAK-like inhibitory K+ branch (hypothesis; default OFF)
    g_K_mech_max_ms_cm2: float = 0.0   # 0 = disabled
    s_half_K_pa: float = 0.10
    k_K_pa: float = 0.04
    # TRPV-like excitatory cation branch (competing hypothesis; default OFF)
    g_cat_mech_max_ms_cm2: float = 0.0   # 0 = disabled
    s_half_cat_pa: float = 0.10
    k_cat_pa: float = 0.04
    e_cat_mv: float = MECH_CAT_E_MV


class MechChannelPathway:
    def __init__(self, cfg: MechChannelConfig) -> None:
        self.cfg = cfg

    def compute(self, stress_pa: ArrayF) -> tuple[ArrayF, ArrayF, ArrayF, ArrayF]:
        p_open = _logistic(stress_pa, self.cfg.s_half_pa, self.cfg.k_pa)
        g_mech = self.cfg.g_max_ms_cm2 * p_open
        # K+ inhibitory branch (TREK/TRAAK-like): activates at higher stress -> hyperpolarises
        if self.cfg.g_K_mech_max_ms_cm2 > 0.0:
            p_K = _logistic(stress_pa, self.cfg.s_half_K_pa, self.cfg.k_K_pa)
            g_K_mech = self.cfg.g_K_mech_max_ms_cm2 * p_K
        else:
            g_K_mech = np.zeros_like(stress_pa)
        # TRPV-like cation branch: activates at higher stress -> depolarises (excitatory)
        if self.cfg.g_cat_mech_max_ms_cm2 > 0.0:
            p_cat = _logistic(stress_pa, self.cfg.s_half_cat_pa, self.cfg.k_cat_pa)
            g_cat_mech = self.cfg.g_cat_mech_max_ms_cm2 * p_cat
        else:
            g_cat_mech = np.zeros_like(stress_pa)
        return (p_open, g_mech, g_K_mech, g_cat_mech)

# 鈹€鈹€ Hodgkin-Huxley RGC neuron 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

@dataclass
class HHState:
    v: float
    m: float
    h: float
    n: float


class RGCNeuron:
    def __init__(self) -> None:
        pass

    def init_state(self) -> HHState:
        v = RGC_V_INIT
        am, bm = self._am(v), self._bm(v)
        ah, bh = self._ah(v), self._bh(v)
        an, bn = self._an(v), self._bn(v)
        return HHState(
            v=v,
            m=am / max(am + bm, _EPS),
            h=ah / max(ah + bh, _EPS),
            n=an / max(an + bn, _EPS),
        )

    def step(
        self,
        s: HHState,
        dt_ms: float,
        g_e: float,
        g_i: float,
        g_mech: float,
        g_K_mech: float,
        syn_cfg: SynapticConfig,
        mech_cfg: MechChannelConfig,
        i_bias: float,
        noise: float = 0.0,
        g_cat_mech: float = 0.0,
    ) -> HHState:
        v = s.v
        i_na = RGC_G_NA * s.m ** 3 * s.h * (v - RGC_E_NA)
        i_k  = RGC_G_K  * s.n ** 4         * (v - RGC_E_K)
        i_l  = RGC_G_L                      * (v - RGC_E_L)
        i_syn  = g_e * (v - syn_cfg.e_e_mv) + g_i * (v - syn_cfg.e_i_mv)
        i_mech = g_mech * (v - mech_cfg.e_mech_mv)
        i_K_mech = g_K_mech * (v - RGC_E_K)           # outward hyperpolarising; E_K = -77 mV
        i_cat_mech = g_cat_mech * (v - mech_cfg.e_cat_mv)  # inward depolarising; E_cat = 0 mV
        dv_dt = (-i_na - i_k - i_l - i_syn - i_mech - i_K_mech - i_cat_mech + i_bias + noise) / max(RGC_C_M, _EPS)
        v2 = v + dt_ms * dv_dt
        am, bm = self._am(v), self._bm(v)
        ah, bh = self._ah(v), self._bh(v)
        an, bn = self._an(v), self._bn(v)
        m2 = float(np.clip(s.m + dt_ms * (am * (1.0 - s.m) - bm * s.m), 0.0, 1.0))
        h2 = float(np.clip(s.h + dt_ms * (ah * (1.0 - s.h) - bh * s.h), 0.0, 1.0))
        n2 = float(np.clip(s.n + dt_ms * (an * (1.0 - s.n) - bn * s.n), 0.0, 1.0))
        return HHState(v=v2, m=m2, h=h2, n=n2)

    @staticmethod
    def _am(v: float) -> float:
        x = v + 40.0
        if abs(x) < 1e-6:
            return 1.0
        return 0.1 * x / (1.0 - np.exp(-x / 10.0))

    @staticmethod
    def _bm(v: float) -> float:
        return 4.0 * np.exp(-(v + 65.0) / 18.0)

    @staticmethod
    def _ah(v: float) -> float:
        return 0.07 * np.exp(-(v + 65.0) / 20.0)

    @staticmethod
    def _bh(v: float) -> float:
        return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))

    @staticmethod
    def _an(v: float) -> float:
        x = v + 55.0
        if abs(x) < 1e-6:
            return 0.1
        return 0.01 * x / (1.0 - np.exp(-x / 10.0))

    @staticmethod
    def _bn(v: float) -> float:
        return 0.125 * np.exp(-(v + 65.0) / 80.0)


# 鈹€鈹€ Single-neuron simulation 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

@dataclass(frozen=True)
class NeuronDiagnostics:
    """Read-only voltage trace and active-window response diagnostics."""

    time_ms: ArrayF
    voltage_mv: ArrayF
    spike_times_ms: tuple[float, ...]
    active_window_spike_count: int
    active_window_peak_voltage_mv: float


def simulate_neuron_diagnostics(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_pa: float,
    rng: np.random.Generator,
    noise_std: float = 0.0,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    pulse_start_ms: float = 20.0,
    dt_ms: float = SIM_DT_MS,
    mech_tau_ms: float = 1.5,
    g_K_mech_max_ms_cm2: float = 0.0,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    g_cat_mech_max_ms_cm2: float = 0.0,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> NeuronDiagnostics:
    """Simulate one RGC neuron and return read-only numerical diagnostics.

    s_half_pa controls the sensitivity threshold.  k_pa = s_half_pa / 2
    (following the frozen model convention). ``noise_std`` is the stationary
    standard deviation of exact-discrete OU current noise. The direct
    depolarising mechanosensitive current is disabled unless its comparator
    conductance is passed explicitly.
    """
    from menz_core.acoustics import alpha_Np_m as _alpha

    k_pa = float(s_half_pa) / 2.0
    # K+ per-neuron thresholds scale from excitatory s_half
    s_half_K_pa = float(s_half_pa) * k_mech_ratio
    k_K_pa = max(s_half_K_pa * k_mech_slope_ratio, 1e-12)
    # Cation per-neuron thresholds scale from excitatory s_half
    s_half_cat_pa = float(s_half_pa) * cat_mech_ratio
    k_cat_pa = max(s_half_cat_pa * cat_mech_slope_ratio, 1e-12)
    syn_cfg = SynapticConfig(
        s_half_pa=float(s_half_pa),
        k_pa=k_pa,
        a_e_ms_cm2=float(synaptic_a_e),
        a_i_ms_cm2=float(synaptic_a_i),
    )
    mech_cfg = MechChannelConfig(
        s_half_pa=float(s_half_pa), k_pa=k_pa,
        g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        g_K_mech_max_ms_cm2=g_K_mech_max_ms_cm2,
        s_half_K_pa=s_half_K_pa,
        k_K_pa=k_K_pa,
        g_cat_mech_max_ms_cm2=g_cat_mech_max_ms_cm2,
        s_half_cat_pa=s_half_cat_pa,
        k_cat_pa=k_cat_pa,
    )
    dt_s = dt_ms * 1e-3
    t_s = np.arange(0.0, sim_dur_ms * 1e-3, dt_s)
    n = t_s.size

    env = cw_envelope(t_s, pulse_start_ms * 1e-3, pulse_on_ms * 1e-3, edge_tau_s=5e-5, dt_s=dt_s)
    I_W_m2 = env * (isppa_W_cm2 * 1e4)
    alpha = _alpha(freq_mhz)
    force_raw = 2.0 * alpha * I_W_m2 / max(TISSUE_C_M_S, _EPS)
    force_filt = lowpass_1st_order(force_raw, dt_s, mech_tau_ms * 1e-3)
    stress_pa = force_filt * RETINA_THICKNESS_M
    strain = stress_pa / max(RETINA_ELASTIC_MOD_PA, _EPS)

    syn = SynapticPathway(syn_cfg)
    mech = MechChannelPathway(mech_cfg)
    neuron = RGCNeuron()

    p_rel, g_e, g_i = syn.compute(stress_pa, dt_s)
    p_open, g_mech, g_K_mech, g_cat_mech = mech.compute(stress_pa)
    state = neuron.init_state()
    voltage_mv = np.empty(n, dtype=float)
    voltage_mv[0] = state.v
    spikes: list[float] = []
    last_spk = -1e9
    t_ms_arr = t_s * 1e3
    noise_trace = generate_ou_noise(
        n_steps=n,
        dt_ms=dt_ms,
        tau_ms=noise_tau_ms,
        stationary_std=noise_std,
        rng=rng,
    )

    for i in range(n - 1):
        nxt = neuron.step(
            state, dt_ms,
            g_e=float(g_e[i]), g_i=float(g_i[i]), g_mech=float(g_mech[i]),
            g_K_mech=float(g_K_mech[i]),
            syn_cfg=syn_cfg, mech_cfg=mech_cfg,
            i_bias=i_bias, noise=float(noise_trace[i]),
            g_cat_mech=float(g_cat_mech[i]),
        )
        crossed = state.v < RGC_V_THRESH <= nxt.v
        ready = t_ms_arr[i + 1] - last_spk >= RGC_REFRAC_MS
        if crossed and ready:
            spikes.append(t_ms_arr[i + 1])
            last_spk = t_ms_arr[i + 1]
        state = nxt
        voltage_mv[i + 1] = state.v

    active_window_spike_count = count_spikes_in_window(
        spikes,
        pulse_start_ms=pulse_start_ms,
        pulse_on_ms=pulse_on_ms,
    )
    active_mask = (t_ms_arr >= pulse_start_ms) & (t_ms_arr < pulse_start_ms + pulse_on_ms)
    active_window_peak_voltage_mv = float(np.max(voltage_mv[active_mask]))
    t_ms_arr.setflags(write=False)
    voltage_mv.setflags(write=False)
    return NeuronDiagnostics(
        time_ms=t_ms_arr,
        voltage_mv=voltage_mv,
        spike_times_ms=tuple(float(value) for value in spikes),
        active_window_spike_count=active_window_spike_count,
        active_window_peak_voltage_mv=active_window_peak_voltage_mv,
    )


def simulate_neuron(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_pa: float,
    rng: np.random.Generator,
    noise_std: float = 0.0,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    pulse_start_ms: float = 20.0,
    dt_ms: float = SIM_DT_MS,
    mech_tau_ms: float = 1.5,
    g_K_mech_max_ms_cm2: float = 0.0,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    g_cat_mech_max_ms_cm2: float = 0.0,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> int:
    """Compatibility API returning active-window spike count only."""
    diagnostics = simulate_neuron_diagnostics(
        isppa_W_cm2=isppa_W_cm2,
        freq_mhz=freq_mhz,
        s_half_pa=s_half_pa,
        rng=rng,
        noise_std=noise_std,
        i_bias=i_bias,
        pulse_on_ms=pulse_on_ms,
        sim_dur_ms=sim_dur_ms,
        pulse_start_ms=pulse_start_ms,
        dt_ms=dt_ms,
        mech_tau_ms=mech_tau_ms,
        g_K_mech_max_ms_cm2=g_K_mech_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        g_cat_mech_max_ms_cm2=g_cat_mech_max_ms_cm2,
        cat_mech_ratio=cat_mech_ratio,
        cat_mech_slope_ratio=cat_mech_slope_ratio,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        noise_tau_ms=noise_tau_ms,
        synaptic_a_e=synaptic_a_e,
        synaptic_a_i=synaptic_a_i,
    )
    return diagnostics.active_window_spike_count


if _njit is not None:
    @_njit(cache=True)
    def _am_fast(v: float) -> float:
        x = v + 40.0
        if abs(x) < 1e-6:
            return 1.0
        return 0.1 * x / (1.0 - np.exp(-x / 10.0))


    @_njit(cache=True)
    def _bm_fast(v: float) -> float:
        return 4.0 * np.exp(-(v + 65.0) / 18.0)


    @_njit(cache=True)
    def _ah_fast(v: float) -> float:
        return 0.07 * np.exp(-(v + 65.0) / 20.0)


    @_njit(cache=True)
    def _bh_fast(v: float) -> float:
        return 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))


    @_njit(cache=True)
    def _an_fast(v: float) -> float:
        x = v + 55.0
        if abs(x) < 1e-6:
            return 0.1
        return 0.01 * x / (1.0 - np.exp(-x / 10.0))


    @_njit(cache=True)
    def _bn_fast(v: float) -> float:
        return 0.125 * np.exp(-(v + 65.0) / 80.0)


    @_njit(cache=True)
    def _generate_ou_noise_fast_impl(
        n_steps: int,
        dt_ms: float,
        tau_ms: float,
        stationary_std: float,
        noise_seed: int,
    ) -> ArrayF:
        seed_eff = noise_seed % 2147483647
        if seed_eff <= 0:
            seed_eff += 1
        np.random.seed(seed_eff)
        noise = np.zeros(n_steps, dtype=np.float64)
        if n_steps == 0 or stationary_std == 0.0:
            return noise
        decay = np.exp(-dt_ms / tau_ms)
        innovation_std = stationary_std * np.sqrt(max(1.0 - decay * decay, 0.0))
        noise[0] = np.random.normal(0.0, stationary_std)
        for idx in range(1, n_steps):
            noise[idx] = decay * noise[idx - 1] + np.random.normal(0.0, innovation_std)
        return noise


    @_njit(cache=True)
    def _simulate_conductance_fast(
        g_e: ArrayF,
        g_i: ArrayF,
        g_mech: ArrayF,
        g_K_mech: ArrayF,
        g_cat_mech: ArrayF,
        noise_trace: ArrayF,
        dt_ms: float,
        i_bias: float,
        pulse_start_ms: float,
        pulse_on_ms: float,
        e_e_mv: float,
        e_i_mv: float,
        e_mech_mv: float,
        e_cat_mv: float,
    ) -> int:
        v = RGC_V_INIT
        am = _am_fast(v)
        bm = _bm_fast(v)
        ah = _ah_fast(v)
        bh = _bh_fast(v)
        an = _an_fast(v)
        bn = _bn_fast(v)
        m = am / max(am + bm, _EPS)
        h = ah / max(ah + bh, _EPS)
        n_gate = an / max(an + bn, _EPS)

        spike_count = 0
        last_spk = -1e9
        n_steps = g_e.size

        pulse_end_ms = pulse_start_ms + pulse_on_ms

        for i in range(n_steps - 1):
            noise_i = noise_trace[i]
            i_na = RGC_G_NA * m ** 3 * h * (v - RGC_E_NA)
            i_k = RGC_G_K * n_gate ** 4 * (v - RGC_E_K)
            i_l = RGC_G_L * (v - RGC_E_L)
            i_syn = g_e[i] * (v - e_e_mv) + g_i[i] * (v - e_i_mv)
            i_mech = g_mech[i] * (v - e_mech_mv)
            i_K_mech = g_K_mech[i] * (v - RGC_E_K)
            i_cat_mech = g_cat_mech[i] * (v - e_cat_mv)
            dv_dt = (
                -i_na
                - i_k
                - i_l
                - i_syn
                - i_mech
                - i_K_mech
                - i_cat_mech
                + i_bias
                + noise_i
            ) / max(RGC_C_M, _EPS)
            v2 = v + dt_ms * dv_dt

            am = _am_fast(v)
            bm = _bm_fast(v)
            ah = _ah_fast(v)
            bh = _bh_fast(v)
            an = _an_fast(v)
            bn = _bn_fast(v)
            m2 = m + dt_ms * (am * (1.0 - m) - bm * m)
            h2 = h + dt_ms * (ah * (1.0 - h) - bh * h)
            n2 = n_gate + dt_ms * (an * (1.0 - n_gate) - bn * n_gate)
            if m2 < 0.0:
                m2 = 0.0
            elif m2 > 1.0:
                m2 = 1.0
            if h2 < 0.0:
                h2 = 0.0
            elif h2 > 1.0:
                h2 = 1.0
            if n2 < 0.0:
                n2 = 0.0
            elif n2 > 1.0:
                n2 = 1.0

            t_next_ms = (i + 1) * dt_ms
            if v < RGC_V_THRESH <= v2 and t_next_ms - last_spk >= RGC_REFRAC_MS:
                if pulse_start_ms <= t_next_ms < pulse_end_ms:
                    spike_count += 1
                last_spk = t_next_ms

            v = v2
            m = m2
            h = h2
            n_gate = n2

        return spike_count
else:
    _generate_ou_noise_fast_impl = None
    _simulate_conductance_fast = None


def generate_ou_noise_fast(
    *,
    n_steps: int,
    dt_ms: float,
    tau_ms: float,
    stationary_std: float,
    noise_seed: int,
) -> ArrayF:
    """Generate exact-discrete OU noise with the accelerated RNG backend."""
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative")
    if dt_ms <= 0.0:
        raise ValueError("dt_ms must be positive")
    if tau_ms <= 0.0:
        raise ValueError("tau_ms must be positive")
    if stationary_std < 0.0:
        raise ValueError("stationary_std must be non-negative")
    if _generate_ou_noise_fast_impl is None:
        return generate_ou_noise(
            n_steps=n_steps,
            dt_ms=dt_ms,
            tau_ms=tau_ms,
            stationary_std=stationary_std,
            rng=np.random.default_rng(noise_seed),
        )
    return np.asarray(
        _generate_ou_noise_fast_impl(
            n_steps,
            dt_ms,
            tau_ms,
            stationary_std,
            int(noise_seed),
        ),
        dtype=float,
    )


def _conductance_arrays(
    *,
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_pa: float,
    pulse_on_ms: float,
    sim_dur_ms: float,
    pulse_start_ms: float,
    dt_ms: float,
    mech_tau_ms: float,
    g_K_mech_max_ms_cm2: float,
    k_mech_ratio: float,
    k_mech_slope_ratio: float,
    g_cat_mech_max_ms_cm2: float,
    cat_mech_ratio: float,
    cat_mech_slope_ratio: float,
    direct_mech_g_max_ms_cm2: float = 0.0,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> tuple[ArrayF, ArrayF, ArrayF, ArrayF, ArrayF, SynapticConfig, MechChannelConfig]:
    from menz_core.acoustics import alpha_Np_m as _alpha

    dt_s = dt_ms * 1e-3
    t_s = np.arange(0.0, sim_dur_ms * 1e-3, dt_s)
    env = cw_envelope(t_s, pulse_start_ms * 1e-3, pulse_on_ms * 1e-3, edge_tau_s=5e-5, dt_s=dt_s)
    I_W_m2 = env * (isppa_W_cm2 * 1e4)
    alpha = _alpha(freq_mhz)
    force_raw = 2.0 * alpha * I_W_m2 / max(TISSUE_C_M_S, _EPS)
    force_filt = lowpass_1st_order(force_raw, dt_s, mech_tau_ms * 1e-3)
    stress_pa = force_filt * RETINA_THICKNESS_M

    k_pa = float(s_half_pa) / 2.0
    s_half_K_pa = float(s_half_pa) * k_mech_ratio
    k_K_pa = max(s_half_K_pa * k_mech_slope_ratio, 1e-12)
    s_half_cat_pa = float(s_half_pa) * cat_mech_ratio
    k_cat_pa = max(s_half_cat_pa * cat_mech_slope_ratio, 1e-12)
    syn_cfg = SynapticConfig(
        s_half_pa=float(s_half_pa),
        k_pa=k_pa,
        a_e_ms_cm2=float(synaptic_a_e),
        a_i_ms_cm2=float(synaptic_a_i),
    )
    mech_cfg = MechChannelConfig(
        s_half_pa=float(s_half_pa),
        k_pa=k_pa,
        g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        g_K_mech_max_ms_cm2=g_K_mech_max_ms_cm2,
        s_half_K_pa=s_half_K_pa,
        k_K_pa=k_K_pa,
        g_cat_mech_max_ms_cm2=g_cat_mech_max_ms_cm2,
        s_half_cat_pa=s_half_cat_pa,
        k_cat_pa=k_cat_pa,
    )
    syn = SynapticPathway(syn_cfg)
    mech = MechChannelPathway(mech_cfg)
    _, g_e, g_i = syn.compute(stress_pa, dt_s)
    _, g_mech, g_K_mech, g_cat_mech = mech.compute(stress_pa)
    return g_e, g_i, g_mech, g_K_mech, g_cat_mech, syn_cfg, mech_cfg


def simulate_neuron_fast(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_pa: float,
    noise_seed: int,
    noise_std: float = 0.0,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    pulse_start_ms: float = 20.0,
    dt_ms: float = SIM_DT_MS,
    mech_tau_ms: float = 1.5,
    g_K_mech_max_ms_cm2: float = 0.0,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    g_cat_mech_max_ms_cm2: float = 0.0,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> int:
    """Numba-accelerated active-window count with identical model semantics."""
    if noise_tau_ms <= 0.0:
        raise ValueError("noise_tau_ms must be positive")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")
    if _simulate_conductance_fast is None:
        rng = np.random.default_rng(noise_seed)
        return simulate_neuron(
            isppa_W_cm2=isppa_W_cm2,
            freq_mhz=freq_mhz,
            s_half_pa=s_half_pa,
            rng=rng,
            noise_std=noise_std,
            noise_tau_ms=noise_tau_ms,
            i_bias=i_bias,
            pulse_on_ms=pulse_on_ms,
            sim_dur_ms=sim_dur_ms,
            pulse_start_ms=pulse_start_ms,
            dt_ms=dt_ms,
            mech_tau_ms=mech_tau_ms,
            g_K_mech_max_ms_cm2=g_K_mech_max_ms_cm2,
            k_mech_ratio=k_mech_ratio,
            k_mech_slope_ratio=k_mech_slope_ratio,
            g_cat_mech_max_ms_cm2=g_cat_mech_max_ms_cm2,
            cat_mech_ratio=cat_mech_ratio,
            cat_mech_slope_ratio=cat_mech_slope_ratio,
            direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
            synaptic_a_e=synaptic_a_e,
            synaptic_a_i=synaptic_a_i,
        )

    g_e, g_i, g_mech, g_K_mech, g_cat_mech, syn_cfg, mech_cfg = _conductance_arrays(
        isppa_W_cm2=isppa_W_cm2,
        freq_mhz=freq_mhz,
        s_half_pa=s_half_pa,
        pulse_on_ms=pulse_on_ms,
        sim_dur_ms=sim_dur_ms,
        pulse_start_ms=pulse_start_ms,
        dt_ms=dt_ms,
        mech_tau_ms=mech_tau_ms,
        g_K_mech_max_ms_cm2=g_K_mech_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        g_cat_mech_max_ms_cm2=g_cat_mech_max_ms_cm2,
        cat_mech_ratio=cat_mech_ratio,
        cat_mech_slope_ratio=cat_mech_slope_ratio,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        synaptic_a_e=synaptic_a_e,
        synaptic_a_i=synaptic_a_i,
    )
    noise_trace = generate_ou_noise_fast(
        n_steps=g_e.size,
        dt_ms=dt_ms,
        tau_ms=noise_tau_ms,
        stationary_std=noise_std,
        noise_seed=int(noise_seed),
    )
    return int(
        _simulate_conductance_fast(
            g_e,
            g_i,
            g_mech,
            g_K_mech,
            g_cat_mech,
            noise_trace,
            dt_ms,
            i_bias,
            pulse_start_ms,
            pulse_on_ms,
            syn_cfg.e_e_mv,
            syn_cfg.e_i_mv,
            mech_cfg.e_mech_mv,
            mech_cfg.e_cat_mv,
        )
    )


# 鈹€鈹€ Population response 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€

@dataclass(frozen=True)
class PopulationResponseMetrics:
    """Named population response metrics for one dose-frequency condition."""

    mean_spike_count: float
    firing_rate_hz: float
    exception_count: int


def population_response_metrics(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_arr: ArrayF,
    rng: np.random.Generator,
    noise_std: float = 0.0,
    k_trials: int = 3,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    dt_ms: float = SIM_DT_MS,
    enable_k_mech: bool = False,
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    mech_type: str = "k_inhib",
    cat_mech_g_max_ms_cm2: float = MECH_CAT_G_MAX_MS_CM2,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> PopulationResponseMetrics:
    """Mean active-window spike count per neuron-trial.

    Mirrors ``fig4b_multifreq._pop_frac`` in the reference implementation.

    Parameters
    ----------
    mech_type:
        'k_inhib'   鈥?Model A: TREK/TRAAK-like inhibitory K+ branch (enable_k_mech must be True)
        'cat_excite' 鈥?Model B: TRPV-like excitatory cation branch
        'none'      鈥?Model C: no extra mechanosensitive channel
    """
    g_K_eff = k_mech_g_max_ms_cm2 if (enable_k_mech and mech_type == "k_inhib") else 0.0
    g_cat_eff = cat_mech_g_max_ms_cm2 if mech_type == "cat_excite" else 0.0
    total_spikes = 0
    total_trials = 0
    exception_count = 0
    for sh in s_half_arr:
        for _ in range(k_trials):
            try:
                spikes = simulate_neuron(
                    isppa_W_cm2=isppa_W_cm2,
                    freq_mhz=freq_mhz,
                    s_half_pa=float(sh),
                    rng=rng,
                    noise_std=noise_std,
                    noise_tau_ms=noise_tau_ms,
                    i_bias=i_bias,
                    pulse_on_ms=pulse_on_ms,
                    sim_dur_ms=sim_dur_ms,
                    dt_ms=dt_ms,
                    g_K_mech_max_ms_cm2=g_K_eff,
                    k_mech_ratio=k_mech_ratio,
                    k_mech_slope_ratio=k_mech_slope_ratio,
                    g_cat_mech_max_ms_cm2=g_cat_eff,
                    cat_mech_ratio=cat_mech_ratio,
                    cat_mech_slope_ratio=cat_mech_slope_ratio,
                    direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
                    synaptic_a_e=synaptic_a_e,
                    synaptic_a_i=synaptic_a_i,
                )
                total_spikes += spikes
            except Exception as exc:
                exception_count += 1
                if exception_count == 1:
                    import warnings
                    warnings.warn(f"simulate_neuron exception (first): {exc}", stacklevel=2)
            total_trials += 1
    mean_spike_count = total_spikes / max(total_trials, 1)
    return PopulationResponseMetrics(
        mean_spike_count=mean_spike_count,
        firing_rate_hz=spike_count_to_hz(mean_spike_count, pulse_on_ms=pulse_on_ms),
        exception_count=exception_count,
    )


def population_response_metrics_fast(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_arr: ArrayF,
    base_seed: int,
    noise_std: float = 0.0,
    k_trials: int = 3,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    dt_ms: float = SIM_DT_MS,
    enable_k_mech: bool = False,
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    mech_type: str = "k_inhib",
    cat_mech_g_max_ms_cm2: float = MECH_CAT_G_MAX_MS_CM2,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> PopulationResponseMetrics:
    """Accelerated mean active-window spike count for methodology studies."""
    g_K_eff = k_mech_g_max_ms_cm2 if (enable_k_mech and mech_type == "k_inhib") else 0.0
    g_cat_eff = cat_mech_g_max_ms_cm2 if mech_type == "cat_excite" else 0.0
    total_spikes = 0
    total_trials = 0
    exception_count = 0
    for neuron_idx, sh in enumerate(s_half_arr):
        for trial_idx in range(k_trials):
            try:
                noise_seed = int(base_seed + neuron_idx * 1009 + trial_idx * 9176)
                spikes = simulate_neuron_fast(
                    isppa_W_cm2=isppa_W_cm2,
                    freq_mhz=freq_mhz,
                    s_half_pa=float(sh),
                    noise_seed=noise_seed,
                    noise_std=noise_std,
                    noise_tau_ms=noise_tau_ms,
                    i_bias=i_bias,
                    pulse_on_ms=pulse_on_ms,
                    sim_dur_ms=sim_dur_ms,
                    dt_ms=dt_ms,
                    g_K_mech_max_ms_cm2=g_K_eff,
                    k_mech_ratio=k_mech_ratio,
                    k_mech_slope_ratio=k_mech_slope_ratio,
                    g_cat_mech_max_ms_cm2=g_cat_eff,
                    cat_mech_ratio=cat_mech_ratio,
                    cat_mech_slope_ratio=cat_mech_slope_ratio,
                    direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
                    synaptic_a_e=synaptic_a_e,
                    synaptic_a_i=synaptic_a_i,
                )
                total_spikes += spikes
            except Exception as exc:
                exception_count += 1
                if exception_count == 1:
                    import warnings
                    warnings.warn(f"simulate_neuron_fast exception (first): {exc}", stacklevel=2)
            total_trials += 1
    mean_spike_count = total_spikes / max(total_trials, 1)
    return PopulationResponseMetrics(
        mean_spike_count=mean_spike_count,
        firing_rate_hz=spike_count_to_hz(mean_spike_count, pulse_on_ms=pulse_on_ms),
        exception_count=exception_count,
    )


def population_response(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_arr: ArrayF,
    rng: np.random.Generator,
    noise_std: float = 0.0,
    k_trials: int = 3,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    dt_ms: float = SIM_DT_MS,
    enable_k_mech: bool = False,
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    mech_type: str = "k_inhib",
    cat_mech_g_max_ms_cm2: float = MECH_CAT_G_MAX_MS_CM2,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> tuple[float, int]:
    """Compatibility layer returning ``(mean_spike_count, exception_count)``."""
    metrics = population_response_metrics(
        isppa_W_cm2=isppa_W_cm2,
        freq_mhz=freq_mhz,
        s_half_arr=s_half_arr,
        rng=rng,
        noise_std=noise_std,
        k_trials=k_trials,
        i_bias=i_bias,
        pulse_on_ms=pulse_on_ms,
        sim_dur_ms=sim_dur_ms,
        dt_ms=dt_ms,
        enable_k_mech=enable_k_mech,
        k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        mech_type=mech_type,
        cat_mech_g_max_ms_cm2=cat_mech_g_max_ms_cm2,
        cat_mech_ratio=cat_mech_ratio,
        cat_mech_slope_ratio=cat_mech_slope_ratio,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        noise_tau_ms=noise_tau_ms,
        synaptic_a_e=synaptic_a_e,
        synaptic_a_i=synaptic_a_i,
    )
    return metrics.mean_spike_count, metrics.exception_count


def population_response_fast(
    isppa_W_cm2: float,
    freq_mhz: float,
    s_half_arr: ArrayF,
    base_seed: int,
    noise_std: float = 0.0,
    k_trials: int = 3,
    i_bias: float = 3.5,
    pulse_on_ms: float = 100.0,
    sim_dur_ms: float = 150.0,
    dt_ms: float = SIM_DT_MS,
    enable_k_mech: bool = False,
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    mech_type: str = "k_inhib",
    cat_mech_g_max_ms_cm2: float = MECH_CAT_G_MAX_MS_CM2,
    cat_mech_ratio: float = MECH_CAT_RATIO,
    cat_mech_slope_ratio: float = MECH_CAT_SLOPE_RATIO,
    direct_mech_g_max_ms_cm2: float = 0.0,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    synaptic_a_e: float = SYN_A_E,
    synaptic_a_i: float = SYN_A_I,
) -> tuple[float, int]:
    """Accelerated compatibility layer returning the historical tuple."""
    metrics = population_response_metrics_fast(
        isppa_W_cm2=isppa_W_cm2,
        freq_mhz=freq_mhz,
        s_half_arr=s_half_arr,
        base_seed=base_seed,
        noise_std=noise_std,
        k_trials=k_trials,
        i_bias=i_bias,
        pulse_on_ms=pulse_on_ms,
        sim_dur_ms=sim_dur_ms,
        dt_ms=dt_ms,
        enable_k_mech=enable_k_mech,
        k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        mech_type=mech_type,
        cat_mech_g_max_ms_cm2=cat_mech_g_max_ms_cm2,
        cat_mech_ratio=cat_mech_ratio,
        cat_mech_slope_ratio=cat_mech_slope_ratio,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        noise_tau_ms=noise_tau_ms,
        synaptic_a_e=synaptic_a_e,
        synaptic_a_i=synaptic_a_i,
    )
    return metrics.mean_spike_count, metrics.exception_count

