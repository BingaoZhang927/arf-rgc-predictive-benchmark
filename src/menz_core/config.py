"""
config.py — Centralised defaults for all run parameters.

Importing this module never triggers I/O.  All values are plain Python
literals so the module is safe to import at test time without a live
data directory.

scipy is optional.  Code that needs curve fitting must call
``scipy_available()`` and fall back to ``PREFIT_*`` constants when False.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# ── scipy availability ────────────────────────────────────────────────────────

def scipy_available() -> bool:
    """Return True when scipy.optimize.curve_fit can be imported."""
    try:
        import scipy.optimize  # noqa: F401
        return True
    except ImportError:
        return False


# ── Random seed ───────────────────────────────────────────────────────────────
SEED: int = 42

# ── Fig7c HH population model defaults ───────────────────────────────────────
#  Smoke mode: small N and K for quick CI/sanity runs.
SMOKE_N_NEURONS: int = 2
SMOKE_K_TRIALS: int = 1
SMOKE_N_DENSE: int = 8   # dense-grid points per freq in smoke mode (faster CI)

#  Full mode: matches the reference Menz 2019 replication run.
FULL_N_NEURONS: int = 60
FULL_K_TRIALS: int = 3

#  Bias current [µA/cm²]
HH_BIAS_UA_CM2: float = 3.5

#  Pulse-on duration [ms] — matches Menz 2019 CW protocol
HH_PULSE_ON_MS: float = 100.0

#  Simulation total duration [ms]  (start_ms=20 + pulse=100 + tail=30)
HH_SIM_DUR_MS: float = 150.0

#  Frequencies to simulate [MHz]
FREQ_LIST_MHZ: list[float] = [1.9, 15.0, 43.0]

#  Per-frequency noise amplitude [µA/cm²] (Ornstein-Uhlenbeck)
NOISE_BY_FREQ: dict[float, float] = {1.9: 0.5, 15.0: 0.3, 43.0: 0.3}

# Exact-discrete Ornstein-Uhlenbeck current noise. ``NOISE_BY_FREQ`` is the
# stationary standard deviation [uA/cm^2]; this is the correlation time [ms].
NOISE_MODEL: str = "ornstein_uhlenbeck_exact"
NOISE_OU_TAU_MS: float = 5.0

#  Per-frequency s_half distribution: LogNormal(mu_log, sigma_log)
#  Calibrated against Menz 2019 Fig.7c shapes (see docs/guidance.md).
#  2019-03-10: 1.9 MHz sigma recalibrated from 3.0 to 1.0 to match
#  run_fig4b_prod.py (sigma=1.0 was used in the validated N=50 K+ run).
#  sigma=3.0 was tuned at N=10/K=1 (noisy) and does not generalise to N=40.
#  2026-03-13: 15 MHz mu_log recalibrated from 0.54->0.64, sigma_log 2.0->1.4.
#  Validated: seeds {42,43,44} all pass thresholds at N=60 K_ON
#  (15 MHz R2 mean=0.853, min=0.823; 43 MHz mean=0.894, min=0.821).
LEGACY_S_HALF_LOGNORMAL: dict[float, tuple[float, float]] = {
    43.0: (-0.01, 1.5),
    15.0: (0.50, 0.80),  # locked 2026-04-09: grid search mu=0.50 sigma=0.80, mean R²=0.919 seeds {42,43,44}
    1.9:  (0.56,  1.0),  # recalibrated: was 3.0 (overfit at N=10)
}

LOCKED_THRESHOLD_PROFILE: dict[float, tuple[float, float]] = {
    43.0: (-0.25, 1.00),
    15.0: (-0.25, 1.00),
    1.9:  (-0.25, 1.00),
}

S_HALF_LOGNORMAL: dict[float, tuple[float, float]] = dict(LEGACY_S_HALF_LOGNORMAL)


def resolve_threshold_profile(profile: str = "locked") -> tuple[dict[float, tuple[float, float]], str]:
    """Return log-normal threshold parameters and an auditable source label."""
    if profile == "locked":
        return dict(LOCKED_THRESHOLD_PROFILE), "locked_threshold_profile"
    if profile in {"legacy", "legacy_frequency_specific"}:
        return dict(LEGACY_S_HALF_LOGNORMAL), "legacy_frequency_specific"
    raise ValueError(f"Unknown threshold profile: {profile!r}")

#  Intensity scan grids [W/cm²] — log-spaced
ISPPA_DENSE_BY_FREQ: dict[float, tuple[float, float, int]] = {
    # (log10_lo, log10_hi, n_points)
    43.0: (-1.40, 2.00, 50),   # 0.04 – 100 W/cm²
    15.0: (-1.00, 1.78, 50),   # 0.10 – 60  W/cm²
    1.9:  (0.699, 2.30, 50),   # 5    – 200 W/cm²
}

# ── Fig7c acceptance thresholds (per-frequency normalisation) ─────────────────
R2_THRESH_43: float = 0.80
R2_THRESH_15: float = 0.75
R2_THRESH_1P9: float = 0.55

# ── Fig5c acceptance threshold ────────────────────────────────────────────────
R2_THRESH_FIG5C_FIT: float = 0.95

# ── Medium / tissue parameters (Menz 2019) ────────────────────────────────────
TISSUE_RHO_KG_M3: float = 1050.0
TISSUE_C_M_S: float = 1540.0
TISSUE_ALPHA_DB_CM_MHZ: float = 22.02 / 43.0   # ~0.512 dB/cm/MHz
RETINA_THICKNESS_M: float = 150e-6              # 150 µm
RETINA_ELASTIC_MOD_PA: float = 500.0            # 0.5 kPa

# ── HH neuron defaults (Hodgkin-Huxley classic, squid axon) ──────────────────
RGC_C_M: float = 1.0          # µF/cm²
RGC_G_NA: float = 120.0       # mS/cm²
RGC_G_K: float = 36.0         # mS/cm²
RGC_G_L: float = 0.3          # mS/cm²
RGC_E_NA: float = 50.0        # mV
RGC_E_K: float = -77.0        # mV
RGC_E_L: float = -54.4        # mV
RGC_V_INIT: float = -65.0     # mV
RGC_V_THRESH: float = 0.0     # mV  (spike threshold for counting)
RGC_REFRAC_MS: float = 1.2    # ms

# ── Synaptic pathway defaults ─────────────────────────────────────────────────
SYN_S_HALF_PA: float = 0.02
SYN_K_SLOPE_RATIO: float = 0.5  # k = s_half * ratio
SYN_A_E: float = 0.35         # mS/cm²
SYN_A_I: float = 0.14         # mS/cm²
SYN_TAU_E_MS: float = 2.5
SYN_TAU_I_MS: float = 9.0
SYN_E_E_MV: float = 0.0
SYN_E_I_MV: float = -72.0

# ── Mechanosensitive channel defaults ─────────────────────────────────────────
MECH_S_HALF_PA: float = 0.005
MECH_K_PA: float = 0.0025       # comparator default: s_half / 2
MECH_G_MAX: float = 0.0       # mS/cm²; OFF in the frozen primary model
# Historical direct depolarising current, retained only as an explicit
# mechanistic comparator rather than silently included in the primary model.
DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2: float = 0.15
MECH_E_MV: float = 0.0

# ── Mechanosensitive K+ channel (TREK/TRAAK-like inhibitory branch) ──────────
#  Default OFF (g_K=0) so existing runs remain reproducible.
#  Enable with --enable-k-mech CLI flag or enable_k_mech=True in run_fig7c_hh().
#  Per-neuron thresholds scale from excitatory s_half: s_half_K = s_half * K_RATIO
#  Hypothesis: TREK/TRAAK family, see Kubanek 2016/2018, Lengyel et al. 2021 IJMS.
MECH_K_ENABLE_DEFAULT: bool = False
MECH_K_G_MAX_MS_CM2: float = 0.20   # mS/cm² — exploratory K2P-like reference
MECH_K_RATIO: float = 30.0           # s_half_K = s_half_excitatory * K_RATIO
MECH_K_SLOPE_RATIO: float = 0.08     # k_K_pa = s_half_K * K_SLOPE_RATIO

# ── Mechanosensitive cation channel (TRPV-like excitatory branch) ────────────
#  Default OFF (g_cat=0).  Enable with mech_type='cat_excite' in population_response().
#  E_cat = 0 mV (non-selective cation; depolarising at resting ~-65 mV).
#  Per-neuron thresholds scale from excitatory s_half: s_half_cat = s_half * CAT_RATIO
#  Hypothesis: TRPV-like channel, contrast to K+ inhibitory (TREK/TRAAK) Model A.
MECH_CAT_G_MAX_MS_CM2: float = 0.35  # mS/cm² — legacy explicit cation-comparator setting
MECH_CAT_RATIO: float = 30.0          # s_half_cat = s_half_excitatory * CAT_RATIO
MECH_CAT_SLOPE_RATIO: float = 0.08    # k_cat = s_half_cat * CAT_SLOPE_RATIO
MECH_CAT_E_MV: float = 0.0            # reversal potential [mV] — depolarising

# ── Simulation time step ──────────────────────────────────────────────────────
SIM_DT_MS: float = 0.02

# ── Pre-fitted phenomenological parameters (fallback when scipy absent) ───────
#  Fit is to 43 MHz data using sigmoid × exp model.
#  Format: (f_half, k, f_inh)  where proxy F = alpha_dB_cm * Isppa
PREFIT_PHENOM_43: tuple[float, float, float] = (21.27, 0.097, 4792.0)

# ── QC tolerance ─────────────────────────────────────────────────────────────
QC_INTENSITY_MIN_1P9_W_CM2: float = 1.0   # below this → anomaly flag
QC_NUMERIC_DELTA_TOLERANCE: float = 0.05  # 5% relative tolerance

# ── Output filename registry ──────────────────────────────────────────────────
#  Keeping these in one place makes it easier to find all output artifacts.
OUT_FIG7C_QC_JSON: str = "fig7c_qc.json"
OUT_FIG7C_CANON_CSV: str = "fig7c_canonicalized.csv"
OUT_FIG7C_METRICS: str = "metrics.json"
OUT_FIG7C_CURVES_PF: str = "curves_per_frequency.csv"
OUT_FIG7C_CURVES_GL: str = "curves_global.csv"
OUT_FIG7C_PNG: str = "fig7c_hh.png"
OUT_FIG7C_PHENOM_PNG: str = "fig7c_phenom.png"
OUT_FIG7C_PHENOM_METRICS: str = "metrics.json"
OUT_FIG5C_METRICS: str = "metrics.json"
OUT_FIG5C_FIT_CSV: str = "fit_curve.csv"
OUT_FIG5C_MODEL_CSV: str = "model_curve.csv"
OUT_FIG5C_PNG: str = "fig5c.png"
