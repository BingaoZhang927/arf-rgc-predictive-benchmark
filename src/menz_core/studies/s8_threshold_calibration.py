"""S8 preregistered shared-threshold calibration and stability validation.

The primary analysis searches a two-dimensional grid of frequency-invariant
``(mu_log, sigma_log)`` pairs.  Calibration seeds select exactly one pair;
disjoint validation seeds then quantify computational stochastic stability.
They are not an experimental holdout and must not be described as external
validation.

Historical frequency-specific, attenuation-law, and shrinkage profiles are
available only as explicitly requested comparators.  They are never eligible
for primary selection.
"""

from __future__ import annotations

import argparse
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from menz_core.acoustics import alpha_db_cm
from menz_core.config import (
    HH_BIAS_UA_CM2,
    HH_PULSE_ON_MS,
    HH_SIM_DUR_MS,
    LEGACY_S_HALF_LOGNORMAL,
    MECH_K_G_MAX_MS_CM2,
    MECH_K_RATIO,
    MECH_K_SLOPE_RATIO,
    NOISE_BY_FREQ,
    NOISE_MODEL,
    NOISE_OU_TAU_MS,
)
from menz_core.hh_model import population_response_fast
from menz_core.metrics import r2_score
from menz_core.paths import DATA_DIR, OUTPUT_DIR, PROJECT_ROOT, require_writable
from menz_core.provenance import (
    CORE_COMPUTATION_SOURCE_PATHS,
    build_provenance,
    build_study_contract,
    stable_fingerprint,
    write_json,
)
from menz_core.studies.common import (
    FREQ_KEYS,
    FREQS,
    draw_thresholds,
    evaluate_hh_seed,
    load_menz_data,
    menz_norm_by_freq,
    write_csv,
)

_DEFAULT_EVALUATE_HH_SEED = evaluate_hh_seed

R2_THRESHOLDS: dict[str, float] = {"43": 0.80, "15": 0.75, "1.9": 0.55}
DEFAULT_MU_GRID: tuple[float, ...] = (-0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
DEFAULT_SIGMA_GRID: tuple[float, ...] = (0.6, 0.8, 1.0, 1.2, 1.4, 1.6)
SHRINKAGE_LAMBDAS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)

STUDY_ID = "s8_shared_threshold_grid_calibration"
RESPONSE_BACKEND = "population_response_fast_exact_ou"
STUDY_INPUT_PATHS = [DATA_DIR / "Menz_2019_Figure7c.csv"]
STUDY_SOURCE_PATHS = [
    *CORE_COMPUTATION_SOURCE_PATHS,
    PROJECT_ROOT / "src" / "menz_core" / "studies" / "common.py",
    Path(__file__).resolve(),
]
VALIDATION_INTERPRETATION = (
    "Validation seeds assess stochastic stability only; they are not independent "
    "experimental external validation."
)
SELECTION_RULE = (
    "Among primary shared-grid candidates only, maximise the minimum per-frequency "
    "R2 threshold margin; break ties by higher mean R2, then profile_id. The rule "
    "and thresholds are fixed before simulation."
)


@dataclass(frozen=True)
class ThresholdProfileCandidate:
    """One auditable threshold-profile candidate.

    The first six fields retain source compatibility with the earlier S8 API.
    When ``kind`` is omitted, only the historical profile id ``shared`` is
    interpreted as a primary shared candidate; other historical ids are
    comparators.  New code always sets ``kind`` and ``selection_eligible``.
    """

    profile_id: str
    label: str
    complexity_rank: int
    params: dict[float, tuple[float, float]]
    penalty: float
    source: str
    kind: str = ""
    selection_eligible: bool | None = None

    def __post_init__(self) -> None:
        kind = self.kind
        eligible = self.selection_eligible
        if not kind:
            is_shared = self.profile_id == "shared"
            kind = "primary_shared_grid" if is_shared else "historical_comparator"
            eligible = is_shared if eligible is None else eligible
        if eligible is None:
            eligible = kind == "primary_shared_grid"
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "selection_eligible", bool(eligible))

    @property
    def mu_log(self) -> float | None:
        values = {float(value[0]) for value in self.params.values()}
        return next(iter(values)) if len(values) == 1 else None

    @property
    def sigma_log(self) -> float | None:
        values = {float(value[1]) for value in self.params.values()}
        return next(iter(values)) if len(values) == 1 else None


def _float_token(value: float) -> str:
    token = f"{float(value):g}".replace("-", "m").replace(".", "p")
    return token.replace("+", "")


def _normalise_grid(values: Sequence[float], *, name: str) -> tuple[float, ...]:
    parsed = tuple(float(value) for value in values)
    if not parsed:
        raise ValueError(f"{name} grid must be non-empty")
    if len(set(parsed)) != len(parsed):
        raise ValueError(f"{name} grid values must be unique")
    if not all(np.isfinite(value) for value in parsed):
        raise ValueError(f"{name} grid values must be finite")
    if name == "sigma" and not all(value > 0.0 for value in parsed):
        raise ValueError("sigma grid values must be strictly positive")
    return parsed


def build_shared_grid_candidates(
    mu_grid: Sequence[float] | None = None,
    sigma_grid: Sequence[float] | None = None,
) -> list[ThresholdProfileCandidate]:
    """Return the predefined frequency-invariant primary search grid."""
    mus = _normalise_grid(DEFAULT_MU_GRID if mu_grid is None else mu_grid, name="mu")
    sigmas = _normalise_grid(
        DEFAULT_SIGMA_GRID if sigma_grid is None else sigma_grid, name="sigma"
    )
    candidates: list[ThresholdProfileCandidate] = []
    rank = 0
    for mu in mus:
        for sigma in sigmas:
            rank += 1
            profile_id = f"shared_mu_{_float_token(mu)}_sigma_{_float_token(sigma)}"
            candidates.append(
                ThresholdProfileCandidate(
                    profile_id=profile_id,
                    label=f"Shared LogNormal(mu={mu:g}, sigma={sigma:g})",
                    complexity_rank=rank,
                    params={freq: (mu, sigma) for freq in FREQS},
                    penalty=0.0,
                    source="predefined two-dimensional shared-threshold grid",
                    kind="primary_shared_grid",
                    selection_eligible=True,
                )
            )
    return candidates


# Compatibility name retained for older callers and test fixtures.  It now
# returns the primary grid, not legacy means or frequency-specific profiles.
def build_candidate_profiles(
    lambda_value: float | None = None,
    *,
    mu_grid: Sequence[float] | None = None,
    sigma_grid: Sequence[float] | None = None,
) -> list[ThresholdProfileCandidate]:
    del lambda_value
    return build_shared_grid_candidates(mu_grid=mu_grid, sigma_grid=sigma_grid)


def _freq_x(freqs: list[float]) -> np.ndarray:
    return np.array([np.log10(alpha_db_cm(freq)) for freq in freqs], dtype=float)


def _legacy_mu(freqs: list[float]) -> np.ndarray:
    return np.array([LEGACY_S_HALF_LOGNORMAL[freq][0] for freq in freqs], dtype=float)


def _legacy_sigma(freqs: list[float]) -> float:
    return float(np.mean([LEGACY_S_HALF_LOGNORMAL[freq][1] for freq in freqs]))


def shared_threshold_params(train_freqs: list[float] | None = None) -> dict[float, tuple[float, float]]:
    """Historical mean-of-legacy comparator; never used for primary selection."""
    train = train_freqs or FREQS
    mu = float(np.mean(_legacy_mu(train)))
    sigma = _legacy_sigma(train)
    return {freq: (mu, sigma) for freq in FREQS}


def alpha_law_params(train_freqs: list[float] | None = None) -> dict[float, tuple[float, float]]:
    train = train_freqs or FREQS
    xs = _freq_x(train)
    ys = _legacy_mu(train)
    if len(train) == 1:
        slope, intercept = 0.0, float(ys[0])
    else:
        slope, intercept = np.polyfit(xs, ys, deg=1)
    sigma = _legacy_sigma(train)
    return {
        freq: (float(intercept + slope * np.log10(alpha_db_cm(freq))), sigma)
        for freq in FREQS
    }


def shrinkage_alpha_params(
    lambda_value: float, train_freqs: list[float] | None = None
) -> dict[float, tuple[float, float]]:
    train = train_freqs or FREQS
    base = alpha_law_params(train)
    shrink = 1.0 / (1.0 + float(lambda_value))
    sigma = _legacy_sigma(train)
    params: dict[float, tuple[float, float]] = {}
    for freq in FREQS:
        mu = base[freq][0]
        if freq in train:
            mu += shrink * (LEGACY_S_HALF_LOGNORMAL[freq][0] - mu)
        params[freq] = (float(mu), sigma)
    return params


def build_comparator_profiles(
    *,
    include_comparators: bool = False,
    shrinkage_lambda: float = 1.0,
) -> list[ThresholdProfileCandidate]:
    if not include_comparators:
        return []
    return [
        ThresholdProfileCandidate(
            profile_id="legacy_frequency_specific_comparator",
            label="Legacy frequency-specific comparator",
            complexity_rank=10_001,
            params=dict(LEGACY_S_HALF_LOGNORMAL),
            penalty=0.0,
            source="historical frequency-specific tuned parameters",
            kind="legacy_comparator",
            selection_eligible=False,
        ),
        ThresholdProfileCandidate(
            profile_id="alpha_law_comparator",
            label="Historical attenuation-law comparator",
            complexity_rank=10_002,
            params=alpha_law_params(),
            penalty=0.0,
            source="attenuation law fitted to legacy frequency-specific mu values",
            kind="alpha_law_comparator",
            selection_eligible=False,
        ),
        ThresholdProfileCandidate(
            profile_id=f"shrinkage_comparator_lambda_{_float_token(shrinkage_lambda)}",
            label=f"Historical shrinkage comparator (lambda={shrinkage_lambda:g})",
            complexity_rank=10_003,
            params=shrinkage_alpha_params(shrinkage_lambda),
            penalty=float(shrinkage_lambda),
            source="shrinkage of historical frequency-specific parameters",
            kind="shrinkage_comparator",
            selection_eligible=False,
        ),
    ]


def validate_seed_partition(
    calibration_seeds: Iterable[int], validation_seeds: Iterable[int]
) -> tuple[list[int], list[int]]:
    calibration = [int(seed) for seed in calibration_seeds]
    validation = [int(seed) for seed in validation_seeds]
    if not calibration or not validation:
        raise ValueError("calibration and validation seed sets must both be non-empty")
    if len(set(calibration)) != len(calibration) or len(set(validation)) != len(validation):
        raise ValueError("calibration and validation seeds must be unique within each set")
    overlap = sorted(set(calibration).intersection(validation))
    if overlap:
        raise ValueError(f"calibration/validation seed overlap is forbidden: {overlap}")
    return calibration, validation


def _evaluate_primary_hh_seed(
    *,
    seed: int,
    n_neurons: int,
    k_trials: int,
    s_half_params: dict[float, tuple[float, float]],
) -> dict[str, float]:
    """Evaluate the frozen K2P-on, direct-current-off, exact-OU primary model."""
    if NOISE_MODEL != "ornstein_uhlenbeck_exact":
        raise RuntimeError(f"S8 requires exact OU noise, got {NOISE_MODEL!r}")

    # Preserve the long-standing module-level evaluator injection point used by
    # lightweight downstream smoke tests. Production execution takes the
    # explicit path below, where every mechanistic switch is passed by name.
    if evaluate_hh_seed is not _DEFAULT_EVALUATE_HH_SEED:
        return evaluate_hh_seed(
            seed=seed,
            n_neurons=n_neurons,
            k_trials=k_trials,
            s_half_params=s_half_params,
            threshold_profile="locked",
            enable_k_mech=True,
            mech_type="k_inhib",
            k_mech_g_max_ms_cm2=MECH_K_G_MAX_MS_CM2,
        )

    menz_data = load_menz_data()
    target = menz_norm_by_freq()
    thresholds = draw_thresholds(
        seed=seed,
        n_neurons=n_neurons,
        s_half_params=s_half_params,
        threshold_profile="locked",
    )
    scores: dict[str, float] = {}
    for freq in FREQS:
        spike_counts: list[float] = []
        for dose_index, isppa_value in enumerate(menz_data[freq][0]):
            mean_spike_count, _ = population_response_fast(
                isppa_W_cm2=float(isppa_value),
                freq_mhz=freq,
                s_half_arr=thresholds[freq],
                base_seed=seed * 1_000_000 + int(freq * 1000) + dose_index * 10_000,
                noise_std=NOISE_BY_FREQ[freq],
                noise_tau_ms=NOISE_OU_TAU_MS,
                k_trials=k_trials,
                i_bias=HH_BIAS_UA_CM2,
                pulse_on_ms=HH_PULSE_ON_MS,
                sim_dur_ms=HH_SIM_DUR_MS,
                enable_k_mech=True,
                k_mech_g_max_ms_cm2=MECH_K_G_MAX_MS_CM2,
                k_mech_ratio=MECH_K_RATIO,
                k_mech_slope_ratio=MECH_K_SLOPE_RATIO,
                mech_type="k_inhib",
                cat_mech_g_max_ms_cm2=0.0,
                direct_mech_g_max_ms_cm2=0.0,
            )
            spike_counts.append(float(mean_spike_count))
        prediction = np.asarray(spike_counts, dtype=float)
        denominator = float(np.max(prediction)) if np.max(prediction) > 1e-12 else 1.0
        freq_key = FREQ_KEYS[freq]
        scores[freq_key] = r2_score(target[freq_key], prediction / denominator)
    return scores


def _run_profile_seed(args: tuple[Any, ...]) -> dict[str, Any]:
    candidate, seed, n_neurons, k_trials, phase = args
    if not isinstance(candidate, ThresholdProfileCandidate):
        raise TypeError("candidate must be ThresholdProfileCandidate")
    r2 = _evaluate_primary_hh_seed(
        seed=int(seed),
        n_neurons=int(n_neurons),
        k_trials=int(k_trials),
        s_half_params=candidate.params,
    )
    row: dict[str, Any] = {
        "profile_id": candidate.profile_id,
        "label": candidate.label,
        "kind": candidate.kind,
        "selection_eligible": candidate.selection_eligible,
        "phase": str(phase),
        "seed": int(seed),
        "mu_log": candidate.mu_log,
        "sigma_log": candidate.sigma_log,
        "threshold_profile": (
            "shared_grid_candidate"
            if candidate.selection_eligible
            else "explicit_historical_comparator"
        ),
        "response_backend": RESPONSE_BACKEND,
        "noise_model": NOISE_MODEL,
        "noise_tau_ms": NOISE_OU_TAU_MS,
        "direct_mech_g_max_ms_cm2": 0.0,
        "k2p_enabled": True,
        "k2p_g_max_ms_cm2": MECH_K_G_MAX_MS_CM2,
    }
    for freq_key in ("43", "15", "1.9"):
        row[f"r2_{freq_key}"] = round(float(r2[freq_key]), 6)
    return row


def _evaluate_candidates(
    candidates: list[ThresholdProfileCandidate],
    *,
    seeds: list[int],
    n_neurons: int,
    k_trials: int,
    workers: int,
    phase: str,
) -> list[dict[str, Any]]:
    work_items = [
        (candidate, seed, n_neurons, k_trials, phase)
        for candidate in candidates
        for seed in seeds
    ]
    if workers > 1 and work_items:
        with multiprocessing.Pool(processes=min(workers, len(work_items))) as pool:
            records = list(pool.map(_run_profile_seed, work_items))
    else:
        records = [_run_profile_seed(item) for item in work_items]
    records.sort(key=lambda row: (str(row["profile_id"]), int(row["seed"])))
    return records


def _summarise_profile_records(
    records: list[dict[str, Any]],
    candidates: list[ThresholdProfileCandidate],
    *,
    phase: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for candidate in candidates:
        values = [
            record
            for record in records
            if record["profile_id"] == candidate.profile_id and record["phase"] == phase
        ]
        if not values:
            continue
        row: dict[str, Any] = {
            "profile_id": candidate.profile_id,
            "label": candidate.label,
            "kind": candidate.kind,
            "selection_eligible": candidate.selection_eligible,
            "source": candidate.source,
            "phase": phase,
            "n_seeds": len(values),
            "mu_log": candidate.mu_log,
            "sigma_log": candidate.sigma_log,
        }
        means: list[float] = []
        passes: list[bool] = []
        for freq_key in ("43", "15", "1.9"):
            array = np.array([float(value[f"r2_{freq_key}"]) for value in values])
            mean = float(np.mean(array))
            row[f"r2_{freq_key}_mean"] = round(mean, 6)
            row[f"r2_{freq_key}_std"] = (
                round(float(np.std(array, ddof=1)), 6) if array.size > 1 else 0.0
            )
            row[f"passes_{freq_key}"] = mean >= R2_THRESHOLDS[freq_key]
            means.append(mean)
            passes.append(bool(row[f"passes_{freq_key}"]))
        row["mean_r2"] = round(float(np.mean(means)), 6)
        row["min_margin"] = round(
            min(
                means[index] - R2_THRESHOLDS[freq_key]
                for index, freq_key in enumerate(("43", "15", "1.9"))
            ),
            6,
        )
        row["passes_all_thresholds"] = all(passes)
        rows.append(row)
    return rows


def select_primary_candidate(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in summary_rows if bool(row.get("selection_eligible"))]
    if not eligible:
        raise ValueError("no primary shared-grid candidate is eligible for selection")
    return sorted(
        eligible,
        key=lambda row: (
            -float(row["min_margin"]),
            -float(row["mean_r2"]),
            str(row["profile_id"]),
        ),
    )[0]


# Legacy public name now delegates to the preregistered primary rule.
def select_profile(summary_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return select_primary_candidate(summary_rows)


def _model_identity(selected: ThresholdProfileCandidate) -> dict[str, Any]:
    if selected.mu_log is None or selected.sigma_log is None:
        raise ValueError("primary model identity requires a frequency-invariant candidate")
    identity = {
        "threshold_profile": "frequency_invariant_shared_lognormal_grid",
        "selected_profile": selected.profile_id,
        "selected_shared_parameters": {
            "mu_log": float(selected.mu_log),
            "sigma_log": float(selected.sigma_log),
        },
        "response_backend": RESPONSE_BACKEND,
        "noise_model": NOISE_MODEL,
        "noise_tau_ms": NOISE_OU_TAU_MS,
        "direct_mech_g_max_ms_cm2": 0.0,
        "k2p_enabled": True,
        "k2p_g_max_ms_cm2": MECH_K_G_MAX_MS_CM2,
        "k2p_threshold_ratio": MECH_K_RATIO,
        "k2p_slope_ratio": MECH_K_SLOPE_RATIO,
        "source_dataset": "data/Menz_2019_Figure7c.csv",
        "source_type": "author-supplied numeric values",
    }
    return {**identity, "identity_sha256": stable_fingerprint(identity)}


def _plot_summary(rows: list[dict[str, Any]], outdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = [row for row in rows if bool(row["selection_eligible"])]
    labels = [f"{row['mu_log']:g}\n{row['sigma_log']:g}" for row in primary]
    x = np.arange(len(primary))
    width = 0.24
    colors = {"43": "#D55E00", "15": "#E69F00", "1.9": "#0072B2"}
    fig, ax = plt.subplots(figsize=(max(7.0, len(primary) * 0.22), 3.4))
    for index, freq_key in enumerate(("43", "15", "1.9")):
        values = [float(row[f"r2_{freq_key}_mean"]) for row in primary]
        ax.bar(
            x + (index - 1) * width,
            values,
            width=width,
            color=colors[freq_key],
            edgecolor="black",
            linewidth=0.3,
            label=f"{freq_key} MHz",
        )
        ax.axhline(
            R2_THRESHOLDS[freq_key], color=colors[freq_key], lw=0.55, ls="--", alpha=0.55
        )
    ax.set_ylabel("$R^2$")
    ax.set_xlabel("Shared $\\mu_{log}$ / $\\sigma_{log}$")
    ax.set_ylim(0.0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6)
    ax.legend(frameon=False, ncols=3)
    ax.grid(axis="y", alpha=0.20, linewidth=0.5)
    fig.tight_layout(pad=0.4)
    fig.savefig(outdir / "s8_threshold_calibration.png", dpi=600, bbox_inches="tight")
    plt.close(fig)


def run_threshold_calibration(
    *,
    outdir: Path | None = None,
    calibration_seeds: list[int] | None = None,
    validation_seeds: list[int] | None = None,
    seeds: list[int] | None = None,
    mu_grid: Sequence[float] | None = None,
    sigma_grid: Sequence[float] | None = None,
    n_neurons: int = 15,
    k_trials: int = 2,
    workers: int = 1,
    include_comparators: bool = False,
    shrinkage_lambda: float = 1.0,
    include_png: bool = True,
) -> dict[str, Any]:
    """Calibrate on one seed set and assess stochastic stability on another.

    ``seeds`` is a deprecated compatibility alias for calibration seeds.  When
    used, validation seeds are deterministically offset by 100,000 so they are
    disjoint; new callers should provide both sets explicitly.
    """
    if seeds is not None:
        if calibration_seeds is not None or validation_seeds is not None:
            raise ValueError("use either deprecated seeds or explicit calibration/validation seeds")
        calibration_seeds = list(seeds)
        validation_seeds = [int(seed) + 100_000 for seed in seeds]
    calibration, validation = validate_seed_partition(
        list(range(42, 52)) if calibration_seeds is None else calibration_seeds,
        list(range(142, 152)) if validation_seeds is None else validation_seeds,
    )
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if n_neurons < 1 or k_trials < 1:
        raise ValueError("n_neurons and k_trials must be positive")

    # Calling the compatibility factory intentionally keeps historical test
    # fixtures injectable, while its production implementation is the grid.
    primary_candidates = build_candidate_profiles(
        mu_grid=mu_grid,
        sigma_grid=sigma_grid,
    )
    candidates = primary_candidates + build_comparator_profiles(
        include_comparators=include_comparators,
        shrinkage_lambda=shrinkage_lambda,
    )
    if not any(candidate.selection_eligible for candidate in candidates):
        raise ValueError("primary candidate grid is empty")

    outdir = require_writable(outdir or (OUTPUT_DIR / "s8_threshold_calibration"))
    outdir.mkdir(parents=True, exist_ok=True)

    calibration_records = _evaluate_candidates(
        candidates,
        seeds=calibration,
        n_neurons=n_neurons,
        k_trials=k_trials,
        workers=workers,
        phase="calibration",
    )
    calibration_summary = _summarise_profile_records(
        calibration_records, candidates, phase="calibration"
    )
    selected_row = select_primary_candidate(calibration_summary)
    selected = next(
        candidate for candidate in candidates if candidate.profile_id == selected_row["profile_id"]
    )
    if selected.mu_log is None or selected.sigma_log is None:
        raise ValueError("selected primary candidate must be frequency invariant")

    validation_records = _evaluate_candidates(
        [selected],
        seeds=validation,
        n_neurons=n_neurons,
        k_trials=k_trials,
        workers=workers,
        phase="validation",
    )
    validation_summary = _summarise_profile_records(
        validation_records, [selected], phase="validation"
    )[0]
    all_records = calibration_records + validation_records

    locked_parameters = {
        FREQ_KEYS[freq]: {
            "mu_log": round(float(selected.params[freq][0]), 6),
            "sigma_log": round(float(selected.params[freq][1]), 6),
        }
        for freq in FREQS
    }
    selected_shared_parameters = {
        "mu_log": float(selected.mu_log),
        "sigma_log": float(selected.sigma_log),
    }
    model_identity = _model_identity(selected)
    contract_parameters = {
        "calibration_seeds": calibration,
        "validation_seeds": validation,
        "n_neurons": n_neurons,
        "k_trials": k_trials,
        "workers": workers,
        "mu_grid": [
            float(value) for value in (DEFAULT_MU_GRID if mu_grid is None else mu_grid)
        ],
        "sigma_grid": [
            float(value)
            for value in (DEFAULT_SIGMA_GRID if sigma_grid is None else sigma_grid)
        ],
        "include_comparators": include_comparators,
        "shrinkage_lambda": shrinkage_lambda,
        "selection_rule": SELECTION_RULE,
        "selected_profile": selected.profile_id,
        "selected_shared_parameters": selected_shared_parameters,
        "model_identity_sha256": model_identity["identity_sha256"],
    }
    study_contract = build_study_contract(
        study=STUDY_ID,
        threshold_profile="shared_grid_candidate",
        parameters=contract_parameters,
        backend=RESPONSE_BACKEND,
        seed=-1,
        input_paths=STUDY_INPUT_PATHS,
        source_paths=STUDY_SOURCE_PATHS,
    )

    write_csv(outdir / "s8_raw.csv", all_records)
    write_csv(outdir / "s8_summary.csv", calibration_summary + [validation_summary])
    if include_png:
        _plot_summary(calibration_summary, outdir)

    output_files = ["s8_summary.json", "s8_summary.csv", "s8_raw.csv"]
    if include_png:
        output_files.append("s8_threshold_calibration.png")
    summary = {
        "study": "S8: shared-threshold grid calibration and stochastic stability validation",
        "study_id": STUDY_ID,
        "selection_rule": SELECTION_RULE,
        "thresholds_predefined": dict(R2_THRESHOLDS),
        "seed_partition": {
            "calibration_seeds": calibration,
            "validation_seeds": validation,
            "overlap": [],
        },
        "validation_interpretation": VALIDATION_INTERPRETATION,
        "parameters": contract_parameters,
        "candidate_profiles": calibration_summary,
        "selected_profile": selected.profile_id,
        "selected_lambda": None,
        "selected_shared_parameters": selected_shared_parameters,
        "locked_parameters": locked_parameters,
        "calibration_performance": selected_row,
        "validation_performance": validation_summary,
        "project_gate": {
            "calibration_passes_all_thresholds": bool(selected_row["passes_all_thresholds"]),
            "validation_passes_all_thresholds": bool(
                validation_summary["passes_all_thresholds"]
            ),
            "passed": bool(
                selected_row["passes_all_thresholds"]
                and validation_summary["passes_all_thresholds"]
            ),
            "interpretation": "Internal project acceptance gate; not evidence of clinical validity.",
        },
        "comparators": {
            "included": include_comparators,
            "selection_eligible": False,
            "profile_ids": [
                candidate.profile_id for candidate in candidates if not candidate.selection_eligible
            ],
        },
        "holdout_summary": [],
        "limitations": [
            VALIDATION_INTERPRETATION,
            "Selection and assessment reuse the same experimental frequency/intensity dataset; only stochastic seeds are held apart.",
            "Per-frequency normalisation evaluates response shape, not absolute cross-frequency firing magnitude.",
            "Grid boundaries discretise the estimate; boundary selections require a preregistered expanded-grid sensitivity analysis.",
            f"Threshold parameters are calibrated conditional on a fixed K2P conductance of {MECH_K_G_MAX_MS_CM2:.2f} mS/cm2; S8 does not establish joint identifiability or a global optimum over K2P and threshold parameters.",
            "Project R2 gates are internal acceptance criteria and are not regulatory or clinical validation.",
        ],
        "model_identity": model_identity,
        "study_contract": study_contract,
        "raw_records": all_records,
        "provenance": build_provenance(
            parameters=contract_parameters,
            input_paths=STUDY_INPUT_PATHS,
            source_paths=STUDY_SOURCE_PATHS,
            seeds=calibration + validation,
            output_files=output_files,
        ),
    }
    write_json(outdir / "s8_summary.json", summary)
    return summary


def _parse_float_grid(text: str) -> list[float]:
    values = [part.strip() for part in text.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("grid must contain at least one comma-separated value")
    try:
        return [float(value) for value in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("grid values must be numeric") from exc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="S8 shared-threshold grid calibration with disjoint stability seeds"
    )
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--n-neurons", type=int, default=15)
    parser.add_argument("--k-trials", type=int, default=2)
    parser.add_argument("--calibration-n-seeds", type=int, default=10)
    parser.add_argument("--calibration-seed-start", type=int, default=42)
    parser.add_argument("--validation-n-seeds", type=int, default=10)
    parser.add_argument("--validation-seed-start", type=int, default=142)
    parser.add_argument(
        "--mu-grid", type=_parse_float_grid, default=list(DEFAULT_MU_GRID),
        help="comma-separated shared mu_log values",
    )
    parser.add_argument(
        "--sigma-grid", type=_parse_float_grid, default=list(DEFAULT_SIGMA_GRID),
        help="comma-separated shared sigma_log values",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include-comparators", action="store_true")
    parser.add_argument("--shrinkage-lambda", type=float, default=1.0)
    parser.add_argument("--no-png", action="store_true")
    args = parser.parse_args()

    calibration_seeds = list(
        range(
            args.calibration_seed_start,
            args.calibration_seed_start + args.calibration_n_seeds,
        )
    )
    validation_seeds = list(
        range(
            args.validation_seed_start,
            args.validation_seed_start + args.validation_n_seeds,
        )
    )
    run_threshold_calibration(
        outdir=Path(args.outdir) if args.outdir else None,
        calibration_seeds=calibration_seeds,
        validation_seeds=validation_seeds,
        mu_grid=args.mu_grid,
        sigma_grid=args.sigma_grid,
        n_neurons=args.n_neurons,
        k_trials=args.k_trials,
        workers=args.workers,
        include_comparators=args.include_comparators,
        shrinkage_lambda=args.shrinkage_lambda,
        include_png=not args.no_png,
    )


if __name__ == "__main__":
    main()
