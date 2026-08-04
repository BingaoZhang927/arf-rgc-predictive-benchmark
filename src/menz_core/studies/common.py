"""Shared utilities for supplementary methodology studies."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from menz_core.config import (
    HH_BIAS_UA_CM2,
    HH_PULSE_ON_MS,
    HH_SIM_DUR_MS,
    MECH_CAT_G_MAX_MS_CM2,
    MECH_K_G_MAX_MS_CM2,
    MECH_K_RATIO,
    MECH_K_SLOPE_RATIO,
    NOISE_BY_FREQ,
    NOISE_OU_TAU_MS,
    resolve_threshold_profile,
)
from menz_core.data_io import load_fig7c_raw
from menz_core.hh_model import population_response_fast
from menz_core.metrics import r2_score

FREQS: list[float] = [43.0, 15.0, 1.9]
FREQ_KEYS: dict[float, str] = {43.0: "43", 15.0: "15", 1.9: "1.9"}


@dataclass(frozen=True)
class MenzSimulationResult:
    """Raw predictions plus fail-closed population exception accounting."""

    predictions: dict[str, np.ndarray]
    exception_count_by_frequency: dict[str, int]
    total_exception_count: int


def load_menz_data() -> dict[float, tuple[np.ndarray, np.ndarray]]:
    raw = load_fig7c_raw()
    out: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for fkey, freq in {"43": 43.0, "15": 15.0, "1.9": 1.9}.items():
        pts = [(x, y) for x, y in raw[fkey] if x is not None and y is not None]
        out[freq] = (
            np.array([p[0] for p in pts], dtype=float),
            np.array([p[1] for p in pts], dtype=float),
        )
    return out


def menz_norm_by_freq() -> dict[str, np.ndarray]:
    data = load_menz_data()
    return {
        FREQ_KEYS[f]: y / (float(np.max(y)) if float(np.max(y)) > 1e-12 else 1.0)
        for f, (_, y) in data.items()
    }


def draw_thresholds(
    seed: int,
    n_neurons: int,
    s_half_params: dict[float, tuple[float, float]] | None = None,
    threshold_profile: str = "locked",
) -> dict[float, np.ndarray]:
    params, _ = resolve_threshold_profile(threshold_profile)
    if s_half_params:
        params.update(s_half_params)
    rng = np.random.default_rng(seed)
    return {
        f: np.exp(rng.normal(params[f][0], params[f][1], n_neurons))
        for f in FREQS
    }


def simulate_hh_at_menz_with_diagnostics(
    *,
    seed: int,
    n_neurons: int,
    k_trials: int,
    s_half_params: dict[float, tuple[float, float]] | None = None,
    threshold_profile: str = "locked",
    enable_k_mech: bool = True,
    mech_type: str = "k_inhib",
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    direct_mech_g_max_ms_cm2: float = 0.0,
    frequencies: Iterable[float] | None = None,
    synaptic_a_e: float | None = None,
    synaptic_a_i: float | None = None,
    shared_noise_std: float | None = None,
    noise_std_by_frequency: Mapping[float, float] | None = None,
) -> MenzSimulationResult:
    """Evaluate HH model and retain every swallowed population exception count."""
    menz_data = load_menz_data()
    thresholds = draw_thresholds(seed, n_neurons, s_half_params, threshold_profile)
    pred: dict[str, np.ndarray] = {}
    exception_count_by_frequency: dict[str, int] = {}

    selected_frequencies = FREQS if frequencies is None else [float(f) for f in frequencies]
    unknown = [freq for freq in selected_frequencies if freq not in FREQS]
    if unknown:
        raise ValueError(f"unsupported frequencies: {unknown}")
    if shared_noise_std is not None and noise_std_by_frequency is not None:
        raise ValueError(
            "shared_noise_std and noise_std_by_frequency are mutually exclusive"
        )
    if shared_noise_std is not None and (
        not np.isfinite(shared_noise_std) or shared_noise_std < 0.0
    ):
        raise ValueError("shared_noise_std must be finite and non-negative")
    explicit_noise = (
        {float(freq): float(value) for freq, value in noise_std_by_frequency.items()}
        if noise_std_by_frequency is not None
        else None
    )
    if explicit_noise is not None:
        missing = [freq for freq in selected_frequencies if freq not in explicit_noise]
        if missing:
            raise ValueError(f"noise_std_by_frequency is missing frequencies: {missing}")
        if any(not np.isfinite(value) or value < 0.0 for value in explicit_noise.values()):
            raise ValueError("noise amplitudes must be finite and non-negative")
    for freq in selected_frequencies:
        rates: list[float] = []
        frequency_exception_count = 0
        for dose_idx, isppa_val in enumerate(menz_data[freq][0]):
            mean_rate, exception_count = population_response_fast(
                isppa_W_cm2=float(isppa_val),
                freq_mhz=freq,
                s_half_arr=thresholds[freq],
                base_seed=seed * 1_000_000 + int(freq * 1000) + dose_idx * 10_000,
                noise_std=(
                    float(shared_noise_std)
                    if shared_noise_std is not None
                    else (
                        explicit_noise[freq]
                        if explicit_noise is not None
                        else NOISE_BY_FREQ[freq]
                    )
                ),
                k_trials=k_trials,
                i_bias=HH_BIAS_UA_CM2,
                pulse_on_ms=HH_PULSE_ON_MS,
                sim_dur_ms=HH_SIM_DUR_MS,
                enable_k_mech=enable_k_mech,
                k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
                k_mech_ratio=k_mech_ratio,
                k_mech_slope_ratio=k_mech_slope_ratio,
                mech_type=mech_type,
                cat_mech_g_max_ms_cm2=MECH_CAT_G_MAX_MS_CM2,
                noise_tau_ms=noise_tau_ms,
                direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
                **(
                    {"synaptic_a_e": float(synaptic_a_e)}
                    if synaptic_a_e is not None
                    else {}
                ),
                **(
                    {"synaptic_a_i": float(synaptic_a_i)}
                    if synaptic_a_i is not None
                    else {}
                ),
            )
            rates.append(mean_rate)
            frequency_exception_count += int(exception_count)
        frequency_key = FREQ_KEYS[freq]
        pred[frequency_key] = np.array(rates, dtype=float)
        exception_count_by_frequency[frequency_key] = frequency_exception_count

    return MenzSimulationResult(
        predictions=pred,
        exception_count_by_frequency=exception_count_by_frequency,
        total_exception_count=sum(exception_count_by_frequency.values()),
    )


def simulate_hh_at_menz(
    *,
    seed: int,
    n_neurons: int,
    k_trials: int,
    s_half_params: dict[float, tuple[float, float]] | None = None,
    threshold_profile: str = "locked",
    enable_k_mech: bool = True,
    mech_type: str = "k_inhib",
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    direct_mech_g_max_ms_cm2: float = 0.0,
    frequencies: Iterable[float] | None = None,
    synaptic_a_e: float | None = None,
    synaptic_a_i: float | None = None,
    shared_noise_std: float | None = None,
    noise_std_by_frequency: Mapping[float, float] | None = None,
) -> dict[str, np.ndarray]:
    """Compatibility wrapper returning raw mean spike counts only."""

    return simulate_hh_at_menz_with_diagnostics(
        seed=seed,
        n_neurons=n_neurons,
        k_trials=k_trials,
        s_half_params=s_half_params,
        threshold_profile=threshold_profile,
        enable_k_mech=enable_k_mech,
        mech_type=mech_type,
        k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        noise_tau_ms=noise_tau_ms,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        frequencies=frequencies,
        synaptic_a_e=synaptic_a_e,
        synaptic_a_i=synaptic_a_i,
        shared_noise_std=shared_noise_std,
        noise_std_by_frequency=noise_std_by_frequency,
    ).predictions


def simulate_hh_norm_at_menz(
    *,
    seed: int,
    n_neurons: int,
    k_trials: int,
    s_half_params: dict[float, tuple[float, float]] | None = None,
    threshold_profile: str = "locked",
    enable_k_mech: bool = True,
    mech_type: str = "k_inhib",
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    direct_mech_g_max_ms_cm2: float = 0.0,
) -> dict[str, np.ndarray]:
    """Legacy wrapper returning per-frequency-normalised simulator curves."""

    raw = simulate_hh_at_menz(
        seed=seed,
        n_neurons=n_neurons,
        k_trials=k_trials,
        s_half_params=s_half_params,
        threshold_profile=threshold_profile,
        enable_k_mech=enable_k_mech,
        mech_type=mech_type,
        k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        noise_tau_ms=noise_tau_ms,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
    )
    normalized: dict[str, np.ndarray] = {}
    for frequency_key, values in raw.items():
        denom = float(np.max(values)) if float(np.max(values)) > 1e-12 else 1.0
        normalized[frequency_key] = values / denom
    return normalized


def evaluate_hh_seed(
    *,
    seed: int,
    n_neurons: int,
    k_trials: int,
    s_half_params: dict[float, tuple[float, float]] | None = None,
    threshold_profile: str = "locked",
    enable_k_mech: bool = True,
    mech_type: str = "k_inhib",
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    target_norm: dict[str, np.ndarray] | None = None,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    direct_mech_g_max_ms_cm2: float = 0.0,
) -> dict[str, float]:
    target = target_norm or menz_norm_by_freq()
    pred = simulate_hh_norm_at_menz(
        seed=seed,
        n_neurons=n_neurons,
        k_trials=k_trials,
        s_half_params=s_half_params,
        threshold_profile=threshold_profile,
        enable_k_mech=enable_k_mech,
        mech_type=mech_type,
        k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
        k_mech_ratio=k_mech_ratio,
        k_mech_slope_ratio=k_mech_slope_ratio,
        noise_tau_ms=noise_tau_ms,
        direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
    )
    return {fk: r2_score(target[fk], pred[fk]) for fk in ("43", "15", "1.9")}


def mean_norm_prediction(
    *,
    seeds: list[int],
    n_neurons: int,
    k_trials: int,
    s_half_params: dict[float, tuple[float, float]] | None = None,
    threshold_profile: str = "locked",
    enable_k_mech: bool = True,
    mech_type: str = "k_inhib",
    k_mech_g_max_ms_cm2: float = MECH_K_G_MAX_MS_CM2,
    k_mech_ratio: float = MECH_K_RATIO,
    k_mech_slope_ratio: float = MECH_K_SLOPE_RATIO,
    noise_tau_ms: float = NOISE_OU_TAU_MS,
    direct_mech_g_max_ms_cm2: float = 0.0,
) -> dict[str, np.ndarray]:
    curves: dict[str, list[np.ndarray]] = {"43": [], "15": [], "1.9": []}
    for seed in seeds:
        pred = simulate_hh_norm_at_menz(
            seed=seed,
            n_neurons=n_neurons,
            k_trials=k_trials,
            s_half_params=s_half_params,
            threshold_profile=threshold_profile,
            enable_k_mech=enable_k_mech,
            mech_type=mech_type,
            k_mech_g_max_ms_cm2=k_mech_g_max_ms_cm2,
            k_mech_ratio=k_mech_ratio,
            k_mech_slope_ratio=k_mech_slope_ratio,
            noise_tau_ms=noise_tau_ms,
            direct_mech_g_max_ms_cm2=direct_mech_g_max_ms_cm2,
        )
        for fk, arr in pred.items():
            curves[fk].append(arr)
    return {fk: np.mean(np.vstack(vals), axis=0) for fk, vals in curves.items()}


def summarise_r2(records: list[dict[str, Any]], group_key: str = "model_id") -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for group in sorted({str(r[group_key]) for r in records}):
        rows = [r for r in records if str(r[group_key]) == group]
        base = {group_key: group, "n_runs": len(rows)}
        first = rows[0]
        for key in ("model_label", "branch", "frequency_specific_thresholds", "notes"):
            if key in first:
                base[key] = first[key]
        for fk in ("43", "15", "1.9"):
            vals = np.array([float(r[f"r2_{fk}"]) for r in rows], dtype=float)
            base[f"r2_{fk}_mean"] = round(float(np.mean(vals)), 6)
            base[f"r2_{fk}_std"] = round(float(np.std(vals, ddof=1)), 6) if vals.size > 1 else 0.0
        summaries.append(base)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def paired_wilcoxon_summary(off_vals: np.ndarray, on_vals: np.ndarray, n_comparisons: int = 3) -> dict[str, Any]:
    delta = on_vals - off_vals
    p_value = None
    stat = None
    try:
        from scipy.stats import wilcoxon  # type: ignore[import-untyped]
        stat_raw, p_raw = wilcoxon(on_vals, off_vals, alternative="two-sided")
        stat = round(float(stat_raw), 6)
        p_value = float(p_raw)
    except Exception:
        pass

    p_adj = min(p_value * n_comparisons, 1.0) if p_value is not None else None
    return {
        "n_seeds": int(len(off_vals)),
        "r2_off_mean": round(float(np.mean(off_vals)), 6),
        "r2_on_mean": round(float(np.mean(on_vals)), 6),
        "delta_mean": round(float(np.mean(delta)), 6),
        "delta_std": round(float(np.std(delta, ddof=1)), 6) if len(delta) > 1 else 0.0,
        "wilcoxon_stat": stat,
        "p_value_raw": round(p_value, 6) if p_value is not None else None,
        "p_value_bonferroni": round(p_adj, 6) if p_adj is not None else None,
        "significant_bonferroni_005": bool(p_adj is not None and p_adj < 0.05),
    }
