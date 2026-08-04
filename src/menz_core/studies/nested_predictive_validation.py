"""Nested leave-one-frequency-out model-selection assessment.

Every adjustable parameter in the approved finite library is selected using
the two training frequencies of each fold.  The held-out frequency is used
only once, after block-coordinate search and shared observation-map fitting
have completed.  The historical S10 implementation and its outputs are left
unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from menz_core.data_io import load_fig7c_sem
from menz_core.observation_model import (
    ObservationFit,
    fit_intercept_null,
    fit_shared_observation_model,
    gaussian_nll,
    predict_observation,
    prediction_diagnostics,
    predictive_q2,
)
from menz_core.paths import DATA_DIR, OUTPUT_DIR, PROJECT_ROOT, require_writable
from menz_core.provenance import (
    CORE_COMPUTATION_SOURCE_PATHS,
    build_provenance,
    build_study_contract,
    stable_fingerprint,
    write_json,
)
from menz_core.studies.common import (
    MenzSimulationResult,
    load_menz_data,
    simulate_hh_at_menz_with_diagnostics,
    write_csv,
)
from menz_core.studies.s8_threshold_calibration import (
    ThresholdProfileCandidate,
    build_shared_grid_candidates,
)


FREQUENCY_KEYS: tuple[str, ...] = ("43", "15", "1.9")
FREQUENCY_BY_KEY: dict[str, float] = {"43": 43.0, "15": 15.0, "1.9": 1.9}
RESPONSE_METRIC = "mean_active_window_spike_count_per_neuron_trial"
BACKEND_ID = "population_response_fast_exact_ou_explicit_parameters_v1"
STUDY_ID = "nested_leave_one_frequency_out_model_selection"
DEFAULT_FULL_OUTDIR = OUTPUT_DIR / "nested_predictive_validation_v1"
DEFAULT_SMOKE_OUTDIR = OUTPUT_DIR / "nested_predictive_validation_smoke"
CANONICAL_K_THRESHOLD_RATIO = 30.0
CANONICAL_K_SLOPE_RATIO = 0.080
BLOCK_ORDER: tuple[str, ...] = ("threshold", "synaptic", "ou", "k")
NESTED_NUMERICAL_SOURCE_PATHS: tuple[Path, ...] = tuple(
    dict.fromkeys(
        (
            *CORE_COMPUTATION_SOURCE_PATHS,
            PROJECT_ROOT / "src" / "menz_core" / "observation_model.py",
            PROJECT_ROOT / "src" / "menz_core" / "studies" / "common.py",
            Path(__file__).resolve(),
        )
    )
)


@dataclass(frozen=True)
class ModelParameters:
    """All simulator parameters eligible for nested selection."""

    threshold_profile_id: str
    threshold_mu_log: float
    threshold_sigma_log: float
    synaptic_a_e: float
    synaptic_a_i: float
    shared_ou_std: float
    k_enabled: bool
    k_g_max: float
    k_threshold_ratio: float
    k_slope_ratio: float

    @property
    def candidate_id(self) -> str:
        canonical = canonicalize_parameters(self)
        parts = [
            canonical.threshold_profile_id,
            f"ae_{_float_token(canonical.synaptic_a_e)}",
            f"ai_{_float_token(canonical.synaptic_a_i)}",
            f"ou_{_float_token(canonical.shared_ou_std)}",
        ]
        if canonical.k_enabled:
            parts.extend(
                [
                    f"kon_g_{_float_token(canonical.k_g_max)}",
                    f"r_{_float_token(canonical.k_threshold_ratio)}",
                    f"s_{_float_token(canonical.k_slope_ratio)}",
                ]
            )
        else:
            parts.append("koff")
        return "__".join(parts)


def canonicalize_parameters(parameters: ModelParameters) -> ModelParameters:
    """Collapse all disabled/zero-conductance K variants to one identity."""

    if not parameters.k_enabled or float(parameters.k_g_max) <= 0.0:
        return replace(
            parameters,
            k_enabled=False,
            k_g_max=0.0,
            k_threshold_ratio=CANONICAL_K_THRESHOLD_RATIO,
            k_slope_ratio=CANONICAL_K_SLOPE_RATIO,
        )
    return replace(parameters, k_enabled=True)


@dataclass(frozen=True)
class PredictionCacheKey:
    """Complete identity of one raw simulator prediction tensor."""

    threshold_profile_id: str
    threshold_mu_log: float
    threshold_sigma_log: float
    synaptic_a_e: float
    synaptic_a_i: float
    shared_ou_std: float
    k_enabled: bool
    k_g_max: float
    k_threshold_ratio: float
    k_slope_ratio: float
    seeds: tuple[int, ...]
    frequencies: tuple[str, ...]
    n_neurons: int
    k_trials: int
    cache_context_sha256: str
    response_metric: str = RESPONSE_METRIC
    backend: str = BACKEND_ID

    @classmethod
    def from_parameters(
        cls,
        parameters: ModelParameters,
        *,
        seeds: Sequence[int],
        frequencies: Sequence[str],
        n_neurons: int,
        k_trials: int,
        cache_context_sha256: str,
    ) -> "PredictionCacheKey":
        canonical = canonicalize_parameters(parameters)
        return cls(
            **asdict(canonical),
            seeds=tuple(int(seed) for seed in seeds),
            frequencies=tuple(str(key) for key in frequencies),
            n_neurons=int(n_neurons),
            k_trials=int(k_trials),
            cache_context_sha256=str(cache_context_sha256),
        )

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["seeds"] = list(self.seeds)
        payload["frequencies"] = list(self.frequencies)
        return payload

    def digest(self) -> str:
        encoded = json.dumps(
            self.as_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class NestedRunConfiguration:
    mode: str
    threshold_candidates: tuple[ThresholdProfileCandidate, ...]
    a_e_grid: tuple[float, ...]
    a_i_grid: tuple[float, ...]
    shared_ou_grid: tuple[float, ...]
    k_g_grid: tuple[float, ...]
    k_threshold_ratio_grid: tuple[float, ...]
    k_slope_ratio_grid: tuple[float, ...]
    selection_seeds: tuple[int, ...]
    validation_seeds_by_frequency: dict[str, tuple[int, ...]]
    final_seeds: tuple[int, ...]
    selection_n_neurons: int
    selection_k_trials: int
    final_n_neurons: int
    final_k_trials: int
    maximum_rounds: int

    @property
    def initial_parameters(self) -> ModelParameters:
        threshold = self.threshold_candidates[len(self.threshold_candidates) // 2]
        if threshold.mu_log is None or threshold.sigma_log is None:
            raise ValueError("nested search requires shared threshold candidates")
        return ModelParameters(
            threshold_profile_id=threshold.profile_id,
            threshold_mu_log=float(threshold.mu_log),
            threshold_sigma_log=float(threshold.sigma_log),
            synaptic_a_e=self.a_e_grid[len(self.a_e_grid) // 2],
            synaptic_a_i=self.a_i_grid[len(self.a_i_grid) // 2],
            shared_ou_std=self.shared_ou_grid[len(self.shared_ou_grid) // 2],
            k_enabled=False,
            k_g_max=0.0,
            k_threshold_ratio=CANONICAL_K_THRESHOLD_RATIO,
            k_slope_ratio=CANONICAL_K_SLOPE_RATIO,
        )


def configuration_for_mode(mode: str) -> NestedRunConfiguration:
    thresholds = tuple(build_shared_grid_candidates())
    common = dict(
        a_e_grid=(0.28, 0.35, 0.42),
        a_i_grid=(0.112, 0.14, 0.168),
        shared_ou_grid=(0.30, 0.40, 0.50),
        k_g_grid=(0.1, 0.2, 0.35, 0.5, 1.0),
        k_threshold_ratio_grid=(24.0, 30.0, 36.0),
        k_slope_ratio_grid=(0.064, 0.080, 0.096),
        validation_seeds_by_frequency={
            "43": tuple(range(142, 152)),
            "15": tuple(range(152, 162)),
            "1.9": tuple(range(162, 172)),
        },
    )
    if mode == "full":
        return NestedRunConfiguration(
            mode=mode,
            threshold_candidates=thresholds,
            selection_seeds=tuple(range(42, 52)),
            final_seeds=tuple(range(242, 272)),
            selection_n_neurons=15,
            selection_k_trials=2,
            final_n_neurons=60,
            final_k_trials=3,
            maximum_rounds=3,
            **common,
        )
    if mode == "smoke":
        # Non-authoritative CI exercise of every search block.  Full mode alone
        # uses the complete approved library and seed/population settings.
        middle = len(thresholds) // 2
        smoke_thresholds = (thresholds[middle - 1], thresholds[middle])
        return NestedRunConfiguration(
            mode=mode,
            threshold_candidates=smoke_thresholds,
            a_e_grid=(0.28, 0.35),
            a_i_grid=(0.112, 0.14),
            shared_ou_grid=(0.30, 0.40),
            k_g_grid=(0.2,),
            k_threshold_ratio_grid=(30.0,),
            k_slope_ratio_grid=(0.080,),
            selection_seeds=(42, 43),
            validation_seeds_by_frequency={
                "43": (142, 143),
                "15": (152, 153),
                "1.9": (162, 163),
            },
            final_seeds=(242, 243),
            selection_n_neurons=2,
            selection_k_trials=1,
            final_n_neurons=2,
            final_k_trials=1,
            maximum_rounds=1,
        )
    raise ValueError("mode must be 'smoke' or 'full'")


def validate_seed_partition(configuration: NestedRunConfiguration) -> None:
    groups: list[tuple[str, tuple[int, ...]]] = [
        ("selection", configuration.selection_seeds)
    ]
    groups.extend(
        (
            f"validation_{frequency_key}",
            configuration.validation_seeds_by_frequency[frequency_key],
        )
        for frequency_key in FREQUENCY_KEYS
    )
    groups.append(("final", configuration.final_seeds))
    seen: dict[int, str] = {}
    overlaps: list[str] = []
    for group_name, seeds in groups:
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"{group_name} seeds must be non-empty and unique")
        for seed in seeds:
            previous = seen.get(seed)
            if previous is None:
                seen[seed] = group_name
            else:
                overlaps.append(f"seed {seed}: {previous} and {group_name}")
    if overlaps:
        raise ValueError("seed overlap is forbidden: " + "; ".join(overlaps))


def _float_token(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p").replace("+", "")


def _threshold_parameters(candidate: ThresholdProfileCandidate) -> tuple[float, float]:
    if candidate.mu_log is None or candidate.sigma_log is None:
        raise ValueError("candidate must be frequency invariant")
    return float(candidate.mu_log), float(candidate.sigma_log)


def block_candidates(
    block: str,
    current: ModelParameters,
    configuration: NestedRunConfiguration,
) -> tuple[ModelParameters, ...]:
    """Return the finite candidate set for one coordinate-search block."""

    if block == "threshold":
        candidates = [
            replace(
                current,
                threshold_profile_id=candidate.profile_id,
                threshold_mu_log=_threshold_parameters(candidate)[0],
                threshold_sigma_log=_threshold_parameters(candidate)[1],
            )
            for candidate in configuration.threshold_candidates
        ]
    elif block == "synaptic":
        candidates = [
            replace(current, synaptic_a_e=a_e, synaptic_a_i=a_i)
            for a_e in configuration.a_e_grid
            for a_i in configuration.a_i_grid
        ]
    elif block == "ou":
        candidates = [
            replace(current, shared_ou_std=value)
            for value in configuration.shared_ou_grid
        ]
    elif block == "k":
        candidates = [replace(current, k_enabled=False, k_g_max=0.0)]
        candidates.extend(
            replace(
                current,
                k_enabled=True,
                k_g_max=g_max,
                k_threshold_ratio=threshold_ratio,
                k_slope_ratio=slope_ratio,
            )
            for g_max in configuration.k_g_grid
            for threshold_ratio in configuration.k_threshold_ratio_grid
            for slope_ratio in configuration.k_slope_ratio_grid
        )
    else:
        raise ValueError(f"unknown coordinate-search block: {block!r}")

    unique: dict[str, ModelParameters] = {}
    for candidate in candidates:
        canonical = canonicalize_parameters(candidate)
        unique[canonical.candidate_id] = canonical
    return tuple(unique[key] for key in sorted(unique))


def deterministic_best(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    if not rows:
        raise ValueError("at least one scored candidate is required")
    return sorted(
        rows,
        key=lambda row: (
            not bool(row.get("fit_success", False)),
            float(row["training_nll"]),
            bool(row.get("k_enabled", False)),
            str(row["candidate_id"]),
        ),
    )[0]


def _experimental_data() -> tuple[
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
]:
    menz = load_menz_data()
    sem_raw = load_fig7c_sem()
    intensities: dict[str, NDArray[np.float64]] = {}
    observed: dict[str, NDArray[np.float64]] = {}
    sems: dict[str, NDArray[np.float64]] = {}
    for key in FREQUENCY_KEYS:
        frequency = FREQUENCY_BY_KEY[key]
        x, y = menz[frequency]
        sem = np.asarray(sem_raw[key], dtype=float)
        if x.shape != y.shape or y.shape != sem.shape:
            raise ValueError(f"Menz response/SEM mismatch at {key} MHz")
        intensities[key] = np.asarray(x, dtype=float)
        observed[key] = np.asarray(y, dtype=float)
        sems[key] = sem
    return intensities, observed, sems


def build_prediction_cache_context(
    intensities: Mapping[str, NDArray[np.float64]],
    observed: Mapping[str, NDArray[np.float64]],
    sems: Mapping[str, NDArray[np.float64]],
) -> dict[str, Any]:
    """Bind raw caches to numerical sources, inputs, backend, and environment."""

    experimental_payload = {
        key: {
            "intensity": np.asarray(intensities[key], dtype=float).tolist(),
            "mean": np.asarray(observed[key], dtype=float).tolist(),
            "sem": np.asarray(sems[key], dtype=float).tolist(),
        }
        for key in FREQUENCY_KEYS
    }
    context = build_study_contract(
        study="nested_raw_prediction_cache_context",
        threshold_profile="candidate_specific_shared_lognormal",
        parameters={
            "response_metric": RESPONSE_METRIC,
            "backend": BACKEND_ID,
            "experimental_payload_sha256": stable_fingerprint(experimental_payload),
        },
        backend=BACKEND_ID,
        seed=-1,
        input_paths=[DATA_DIR / "Menz_2019_Figure7c.csv"],
        source_paths=list(NESTED_NUMERICAL_SOURCE_PATHS),
    )
    return {
        **context,
        "experimental_payload_sha256": stable_fingerprint(experimental_payload),
    }


def _aggregate_seed_predictions(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[0] < 1 or not np.all(np.isfinite(array)):
        raise ValueError("prediction array must be finite seed x intensity data")
    mean = np.mean(array, axis=0)
    if array.shape[0] == 1:
        return mean, np.zeros(array.shape[1], dtype=float)
    return mean, np.std(array, axis=0, ddof=1) / np.sqrt(array.shape[0])


def fit_training_frequencies(
    predictions_by_frequency: Mapping[str, NDArray[np.float64]],
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
    *,
    training_frequency_keys: Sequence[str],
) -> ObservationFit:
    """Fit the shared map using only explicitly declared training frequencies."""

    keys = tuple(str(key) for key in training_frequency_keys)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("training frequencies must be non-empty and unique")
    missing = [key for key in keys if key not in predictions_by_frequency]
    if missing:
        raise ValueError(f"prediction cache is missing training frequencies: {missing}")
    means: list[NDArray[np.float64]] = []
    sim_ses: list[NDArray[np.float64]] = []
    observed: list[NDArray[np.float64]] = []
    sems: list[NDArray[np.float64]] = []
    for key in keys:
        mean, sim_se = _aggregate_seed_predictions(predictions_by_frequency[key])
        y = np.asarray(observed_by_frequency[key], dtype=float)
        sem = np.asarray(sem_by_frequency[key], dtype=float)
        if y.shape != mean.shape or sem.shape != mean.shape:
            raise ValueError(f"experimental and simulated point counts differ at {key}")
        means.append(mean)
        sim_ses.append(sim_se)
        observed.append(y)
        sems.append(sem)
    return fit_shared_observation_model(
        np.concatenate(observed),
        np.concatenate(means),
        np.concatenate(sems),
        np.concatenate(sim_ses),
    )


def _simulation_worker(
    item: tuple[ModelParameters, int, int, int, tuple[str, ...]]
) -> MenzSimulationResult:
    parameters, seed, n_neurons, k_trials, frequency_keys = item
    canonical = canonicalize_parameters(parameters)
    threshold_parameters = {
        frequency: (
            canonical.threshold_mu_log,
            canonical.threshold_sigma_log,
        )
        for frequency in FREQUENCY_BY_KEY.values()
    }
    return simulate_hh_at_menz_with_diagnostics(
        seed=int(seed),
        n_neurons=int(n_neurons),
        k_trials=int(k_trials),
        s_half_params=threshold_parameters,
        threshold_profile="locked",
        enable_k_mech=canonical.k_enabled,
        mech_type="k_inhib",
        k_mech_g_max_ms_cm2=canonical.k_g_max,
        k_mech_ratio=canonical.k_threshold_ratio,
        k_mech_slope_ratio=canonical.k_slope_ratio,
        direct_mech_g_max_ms_cm2=0.0,
        frequencies=tuple(FREQUENCY_BY_KEY[key] for key in frequency_keys),
        synaptic_a_e=canonical.synaptic_a_e,
        synaptic_a_i=canonical.synaptic_a_i,
        shared_noise_std=canonical.shared_ou_std,
    )


def execute_simulations(
    items: Sequence[tuple[ModelParameters, int, int, int, tuple[str, ...]]],
    *,
    workers: int,
    executor: str = "process",
) -> list[MenzSimulationResult]:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if executor not in {"process", "thread"}:
        raise ValueError("executor must be 'process' or 'thread'")
    if workers == 1 or len(items) <= 1:
        return [_simulation_worker(item) for item in items]
    worker_count = min(workers, len(items))
    if executor == "thread":
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            return list(pool.map(_simulation_worker, items))
    with multiprocessing.Pool(processes=worker_count) as pool:
        return list(pool.map(_simulation_worker, items))


class SimulationExecutor:
    """Persistent process pool reused across candidate batches."""

    def __init__(self, workers: int) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        self.workers = int(workers)
        self._pool: Any | None = None

    def __enter__(self) -> "SimulationExecutor":
        if self.workers > 1:
            self._pool = multiprocessing.Pool(processes=self.workers)
        return self

    def map(
        self,
        items: Sequence[tuple[ModelParameters, int, int, int, tuple[str, ...]]],
    ) -> list[Any]:
        if self._pool is None:
            return [_simulation_worker(item) for item in items]
        return list(self._pool.map(_simulation_worker, items))

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc, traceback
        if self._pool is None:
            return
        if exc_type is None:
            self._pool.close()
        else:
            self._pool.terminate()
        self._pool.join()
        self._pool = None


class RawPredictionCache:
    """One immutable NPZ shard per complete prediction-cache key."""

    def __init__(
        self,
        directory: Path,
        *,
        cache_context: Mapping[str, Any],
    ) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cache_context = dict(cache_context)
        identity = self.cache_context.get("identity_sha256")
        if not isinstance(identity, str) or not identity:
            raise ValueError("cache context requires a non-empty identity_sha256")
        self.cache_context_sha256 = identity
        self.index_rows: dict[str, dict[str, Any]] = {}

    def _path(self, key: PredictionCacheKey) -> Path:
        return self.directory / f"{key.digest()}.npz"

    def load(self, key: PredictionCacheKey) -> dict[str, NDArray[np.float64]] | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as payload:
                metadata = json.loads(str(payload["metadata_json"].item()))
                if metadata != key.as_dict():
                    return None
                cached_context = json.loads(str(payload["cache_context_json"].item()))
                if cached_context != self.cache_context:
                    return None
                frequency_keys = tuple(payload["frequency_keys"].astype(str))
                point_counts = payload["point_counts"].astype(int)
                tensor = np.asarray(payload["predictions"], dtype=float)
                exception_counts = np.asarray(payload["exception_counts"], dtype=int)
                if frequency_keys != key.frequencies:
                    return None
                if (
                    tensor.ndim != 3
                    or tensor.shape[0] != len(key.seeds)
                    or tensor.shape[1] != len(frequency_keys)
                    or point_counts.shape != (len(frequency_keys),)
                    or np.any(point_counts < 1)
                    or np.any(point_counts > tensor.shape[2])
                ):
                    return None
                if exception_counts.shape != (len(key.seeds), len(frequency_keys)):
                    return None
                if np.any(exception_counts != 0):
                    return None
                for frequency_index, count in enumerate(point_counts):
                    if not np.all(
                        np.isfinite(tensor[:, frequency_index, : int(count)])
                    ):
                        return None
                predictions = {
                    frequency_key: tensor[:, index, : int(point_counts[index])]
                    for index, frequency_key in enumerate(frequency_keys)
                }
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            return None
        self._record_index(key, path, reused=True)
        return predictions

    def save(
        self,
        key: PredictionCacheKey,
        records: Sequence[MenzSimulationResult],
    ) -> dict[str, NDArray[np.float64]]:
        if len(records) != len(key.seeds) or not records:
            raise ValueError("raw prediction cache requires one record per seed")
        if any(record.total_exception_count != 0 for record in records):
            raise RuntimeError(
                "simulation exception counts are non-zero; candidate cache is rejected"
            )
        point_counts = np.asarray(
            [
                len(np.asarray(records[0].predictions[frequency_key]))
                for frequency_key in key.frequencies
            ],
            dtype=int,
        )
        maximum_points = int(np.max(point_counts))
        tensor = np.full(
            (len(records), len(key.frequencies), maximum_points), np.nan, dtype=float
        )
        exception_counts = np.zeros(
            (len(records), len(key.frequencies)), dtype=int
        )
        for seed_index, record in enumerate(records):
            for frequency_index, frequency_key in enumerate(key.frequencies):
                values = np.asarray(record.predictions[frequency_key], dtype=float)
                exception_counts[seed_index, frequency_index] = int(
                    record.exception_count_by_frequency[frequency_key]
                )
                count = int(point_counts[frequency_index])
                if values.shape != (count,) or not np.all(np.isfinite(values)):
                    raise ValueError("raw prediction cache received invalid simulator output")
                tensor[seed_index, frequency_index, :count] = values
        path = self._path(key)
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temporary,
            predictions=tensor,
            metadata_json=np.asarray(
                json.dumps(key.as_dict(), sort_keys=True, separators=(",", ":"))
            ),
            cache_context_json=np.asarray(
                json.dumps(
                    self.cache_context,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            frequency_keys=np.asarray(key.frequencies, dtype=str),
            point_counts=point_counts,
            exception_counts=exception_counts,
        )
        temporary.replace(path)
        self._record_index(key, path, reused=False)
        return {
            frequency_key: tensor[:, index, : int(point_counts[index])]
            for index, frequency_key in enumerate(key.frequencies)
        }

    def get_or_run(
        self,
        parameters: ModelParameters,
        *,
        seeds: Sequence[int],
        frequencies: Sequence[str],
        n_neurons: int,
        k_trials: int,
        workers: int,
        recompute: bool,
        simulation_executor: SimulationExecutor | None = None,
    ) -> tuple[dict[str, NDArray[np.float64]], PredictionCacheKey, bool]:
        key = PredictionCacheKey.from_parameters(
            parameters,
            seeds=seeds,
            frequencies=frequencies,
            n_neurons=n_neurons,
            k_trials=k_trials,
            cache_context_sha256=self.cache_context_sha256,
        )
        if not recompute:
            cached = self.load(key)
            if cached is not None:
                return cached, key, True
        items = [
            (
                canonicalize_parameters(parameters),
                int(seed),
                int(n_neurons),
                int(k_trials),
                tuple(str(frequency) for frequency in frequencies),
            )
            for seed in seeds
        ]
        records = (
            simulation_executor.map(items)
            if simulation_executor is not None
            else execute_simulations(items, workers=workers)
        )
        return self.save(key, records), key, False

    def _record_index(
        self, key: PredictionCacheKey, path: Path, *, reused: bool
    ) -> None:
        row = key.as_dict()
        row.update(
            {
                "cache_digest": key.digest(),
                "cache_file": path.name,
                "cache_reused": reused,
                "seeds": ";".join(str(seed) for seed in key.seeds),
                "frequencies": ";".join(key.frequencies),
            }
        )
        self.index_rows[key.digest()] = row

    def write_index(self, path: Path) -> None:
        write_csv(path, [self.index_rows[key] for key in sorted(self.index_rows)])


@dataclass(frozen=True)
class SearchResult:
    parameters: ModelParameters
    fit: ObservationFit
    training_nll: float
    training_frequency_keys: tuple[str, ...]
    predictions_by_frequency: dict[str, NDArray[np.float64]]
    trace_rows: tuple[dict[str, Any], ...]
    converged: bool
    rounds_completed: int


def _score_candidate(
    parameters: ModelParameters,
    *,
    cache: RawPredictionCache,
    training_frequency_keys: Sequence[str],
    seeds: Sequence[int],
    n_neurons: int,
    k_trials: int,
    workers: int,
    recompute: bool,
    simulation_executor: SimulationExecutor | None,
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
) -> tuple[dict[str, Any], ObservationFit, dict[str, NDArray[np.float64]]]:
    predictions, cache_key, reused = cache.get_or_run(
        parameters,
        seeds=seeds,
        frequencies=training_frequency_keys,
        n_neurons=n_neurons,
        k_trials=k_trials,
        workers=workers,
        recompute=recompute,
        simulation_executor=simulation_executor,
    )
    fit = fit_training_frequencies(
        predictions,
        observed_by_frequency,
        sem_by_frequency,
        training_frequency_keys=training_frequency_keys,
    )
    canonical = canonicalize_parameters(parameters)
    row = {
        **asdict(canonical),
        "candidate_id": canonical.candidate_id,
        "fit_success": fit.success,
        "training_nll": fit.nll,
        "training_nlpd": fit.nll / fit.n_points,
        "observation_slope_a": fit.slope,
        "observation_intercept_b": fit.intercept,
        "observation_tau": fit.tau,
        "cache_digest": cache_key.digest(),
        "cache_reused": reused,
    }
    return row, fit, predictions


def coordinate_search(
    *,
    fold_id: str,
    training_frequency_keys: Sequence[str],
    configuration: NestedRunConfiguration,
    cache: RawPredictionCache,
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
    workers: int,
    recompute: bool,
    simulation_executor: SimulationExecutor | None = None,
) -> SearchResult:
    training = tuple(str(key) for key in training_frequency_keys)
    if not training or any(key not in FREQUENCY_KEYS for key in training):
        raise ValueError("training frequencies must be drawn from the three study frequencies")
    current = canonicalize_parameters(configuration.initial_parameters)
    trace: list[dict[str, Any]] = []
    final_fit: ObservationFit | None = None
    final_predictions: dict[str, NDArray[np.float64]] | None = None
    converged = False
    rounds_completed = 0

    for round_index in range(1, configuration.maximum_rounds + 1):
        start_of_round = current
        for block_index, block in enumerate(BLOCK_ORDER, start=1):
            scored: list[dict[str, Any]] = []
            fits: dict[str, ObservationFit] = {}
            predictions: dict[str, dict[str, NDArray[np.float64]]] = {}
            for parameters in block_candidates(block, current, configuration):
                row, fit, prediction = _score_candidate(
                    parameters,
                    cache=cache,
                    training_frequency_keys=training,
                    seeds=configuration.selection_seeds,
                    n_neurons=configuration.selection_n_neurons,
                    k_trials=configuration.selection_k_trials,
                    workers=workers,
                    recompute=recompute,
                    simulation_executor=simulation_executor,
                    observed_by_frequency=observed_by_frequency,
                    sem_by_frequency=sem_by_frequency,
                )
                scored.append(row)
                fits[str(row["candidate_id"])] = fit
                predictions[str(row["candidate_id"])] = prediction
            best = deterministic_best(scored)
            selected_id = str(best["candidate_id"])
            current = canonicalize_parameters(
                ModelParameters(
                    **{
                        field: best[field]
                        for field in ModelParameters.__dataclass_fields__
                    }
                )
            )
            final_fit = fits[selected_id]
            final_predictions = predictions[selected_id]
            for rank, row in enumerate(
                sorted(
                    scored,
                    key=lambda candidate: (
                        not bool(candidate["fit_success"]),
                        float(candidate["training_nll"]),
                        bool(candidate["k_enabled"]),
                        str(candidate["candidate_id"]),
                    ),
                ),
                start=1,
            ):
                trace.append(
                    {
                        "fold_id": fold_id,
                        "training_frequency_mhz": ";".join(training),
                        "round": round_index,
                        "block_index": block_index,
                        "block": block,
                        "rank": rank,
                        "selected": str(row["candidate_id"]) == selected_id,
                        **row,
                    }
                )
        rounds_completed = round_index
        if current == start_of_round:
            converged = True
            break

    if final_fit is None or final_predictions is None:
        raise RuntimeError("coordinate search produced no fitted candidate")
    return SearchResult(
        parameters=current,
        fit=final_fit,
        training_nll=final_fit.nll,
        training_frequency_keys=training,
        predictions_by_frequency=final_predictions,
        trace_rows=tuple(trace),
        converged=converged,
        rounds_completed=rounds_completed,
    )


def _training_null_fit(
    training_frequency_keys: Sequence[str],
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
) -> ObservationFit:
    return fit_intercept_null(
        np.concatenate([observed_by_frequency[key] for key in training_frequency_keys]),
        np.concatenate([sem_by_frequency[key] for key in training_frequency_keys]),
    )


def _evaluate_fold(
    *,
    held_out_key: str,
    search: SearchResult,
    configuration: NestedRunConfiguration,
    cache: RawPredictionCache,
    workers: int,
    recompute: bool,
    simulation_executor: SimulationExecutor | None,
    intensities: Mapping[str, NDArray[np.float64]],
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    validation_seeds = configuration.validation_seeds_by_frequency[held_out_key]
    predictions, cache_key, reused = cache.get_or_run(
        search.parameters,
        seeds=validation_seeds,
        frequencies=(held_out_key,),
        n_neurons=configuration.selection_n_neurons,
        k_trials=configuration.selection_k_trials,
        workers=workers,
        recompute=recompute,
        simulation_executor=simulation_executor,
    )
    model_mean, sim_se = _aggregate_seed_predictions(predictions[held_out_key])
    observed = observed_by_frequency[held_out_key]
    sem = sem_by_frequency[held_out_key]
    prediction = predict_observation(model_mean, sem, sim_se, search.fit)
    diagnostics = prediction_diagnostics(observed, prediction.mean, prediction.variance)
    model_nll = gaussian_nll(
        observed,
        model_mean,
        sem,
        sim_se,
        search.fit.slope,
        search.fit.intercept,
        search.fit.tau,
    )
    null_fit = _training_null_fit(
        search.training_frequency_keys, observed_by_frequency, sem_by_frequency
    )
    null_mean = np.full_like(observed, null_fit.intercept)
    null_variance = np.maximum(sem**2 + null_fit.tau**2, 1e-12)
    null_nll = gaussian_nll(
        observed,
        np.zeros_like(observed),
        sem,
        np.zeros_like(observed),
        0.0,
        null_fit.intercept,
        null_fit.tau,
    )
    q2 = predictive_q2(observed, prediction.mean, null_mean)
    summary = {
        "held_out_frequency_mhz": held_out_key,
        "training_frequency_mhz": list(search.training_frequency_keys),
        "selected_candidate_id": search.parameters.candidate_id,
        "selected_parameters": asdict(search.parameters),
        "search_converged": search.converged,
        "search_rounds_completed": search.rounds_completed,
        "validation_seeds": list(validation_seeds),
        "observation_slope_a": search.fit.slope,
        "observation_intercept_b": search.fit.intercept,
        "observation_tau": search.fit.tau,
        "training_nll": search.training_nll,
        "training_nlpd": search.training_nll / search.fit.n_points,
        "held_out_nll": model_nll,
        "held_out_nlpd": model_nll / observed.size,
        "null_held_out_nll": null_nll,
        "null_held_out_nlpd": null_nll / observed.size,
        "delta_nlpd_model_minus_null": (model_nll - null_nll) / observed.size,
        "q2_lofo": q2,
        "rmse": diagnostics.rmse,
        "prediction_interval_coverage_95": diagnostics.coverage,
        "n_held_out_points": int(observed.size),
        "cache_digest": cache_key.digest(),
        "cache_reused": reused,
    }
    rows: list[dict[str, Any]] = []
    for index in range(observed.size):
        rows.append(
            {
                "held_out_frequency_mhz": held_out_key,
                "training_frequency_mhz": ";".join(search.training_frequency_keys),
                "selected_candidate_id": search.parameters.candidate_id,
                **asdict(search.parameters),
                "point_index": index,
                "isppa_W_cm2": float(intensities[held_out_key][index]),
                "menz_response": float(observed[index]),
                "menz_sem": float(sem[index]),
                "model_spike_count_mean": float(model_mean[index]),
                "model_spike_count_se": float(sim_se[index]),
                "predicted_response": float(prediction.mean[index]),
                "predictive_variance": float(prediction.variance[index]),
                "prediction_interval_lower_95": float(diagnostics.interval_lower[index]),
                "prediction_interval_upper_95": float(diagnostics.interval_upper[index]),
                "standardized_residual": float(diagnostics.standardized_residuals[index]),
                "null_prediction": float(null_mean[index]),
                "null_predictive_variance": float(null_variance[index]),
                "held_out_nlpd": summary["held_out_nlpd"],
                "null_held_out_nlpd": summary["null_held_out_nlpd"],
                "q2_lofo": q2,
                "fold_rmse": diagnostics.rmse,
                "fold_coverage_95": diagnostics.coverage,
            }
        )
    return summary, rows


def _full_calibration(
    *,
    search: SearchResult,
    configuration: NestedRunConfiguration,
    cache: RawPredictionCache,
    workers: int,
    recompute: bool,
    simulation_executor: SimulationExecutor | None,
    intensities: Mapping[str, NDArray[np.float64]],
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    predictions, cache_key, reused = cache.get_or_run(
        search.parameters,
        seeds=configuration.final_seeds,
        frequencies=FREQUENCY_KEYS,
        n_neurons=configuration.final_n_neurons,
        k_trials=configuration.final_k_trials,
        workers=workers,
        recompute=recompute,
        simulation_executor=simulation_executor,
    )
    fit = fit_training_frequencies(
        predictions,
        observed_by_frequency,
        sem_by_frequency,
        training_frequency_keys=FREQUENCY_KEYS,
    )
    rows: list[dict[str, Any]] = []
    frequency_diagnostics: dict[str, dict[str, float]] = {}
    for key in FREQUENCY_KEYS:
        model_mean, sim_se = _aggregate_seed_predictions(predictions[key])
        observed = observed_by_frequency[key]
        sem = sem_by_frequency[key]
        prediction = predict_observation(model_mean, sem, sim_se, fit)
        diagnostics = prediction_diagnostics(observed, prediction.mean, prediction.variance)
        nll = gaussian_nll(
            observed,
            model_mean,
            sem,
            sim_se,
            fit.slope,
            fit.intercept,
            fit.tau,
        )
        frequency_diagnostics[key] = {
            "nll": nll,
            "nlpd": nll / observed.size,
            "rmse": diagnostics.rmse,
            "coverage_95": diagnostics.coverage,
        }
        for index in range(observed.size):
            rows.append(
                {
                    "frequency_mhz": key,
                    "selected_candidate_id": search.parameters.candidate_id,
                    **asdict(search.parameters),
                    "point_index": index,
                    "isppa_W_cm2": float(intensities[key][index]),
                    "menz_response": float(observed[index]),
                    "menz_sem": float(sem[index]),
                    "model_spike_count_mean": float(model_mean[index]),
                    "model_spike_count_se": float(sim_se[index]),
                    "calibrated_response": float(prediction.mean[index]),
                    "predictive_variance": float(prediction.variance[index]),
                    "prediction_interval_lower_95": float(diagnostics.interval_lower[index]),
                    "prediction_interval_upper_95": float(diagnostics.interval_upper[index]),
                    "standardized_residual": float(diagnostics.standardized_residuals[index]),
                    "frequency_rmse": diagnostics.rmse,
                    "frequency_coverage_95": diagnostics.coverage,
                }
            )
    summary = {
        "selected_candidate_id": search.parameters.candidate_id,
        "selected_parameters": asdict(search.parameters),
        "search_converged": search.converged,
        "search_rounds_completed": search.rounds_completed,
        "selection_screen_nll": search.training_nll,
        "final_seeds": list(configuration.final_seeds),
        "n_neurons": configuration.final_n_neurons,
        "k_trials": configuration.final_k_trials,
        "observation_slope_a": fit.slope,
        "observation_intercept_b": fit.intercept,
        "observation_tau": fit.tau,
        "full_data_nll": fit.nll,
        "full_data_nlpd": fit.nll / sum(
            len(observed_by_frequency[key]) for key in FREQUENCY_KEYS
        ),
        "frequency_diagnostics": frequency_diagnostics,
        "cache_digest": cache_key.digest(),
        "cache_reused": reused,
        "interpretation": (
            "Full-data calibration fixes the downstream model after nested assessment; "
            "it is descriptive rather than out-of-sample evidence."
        ),
    }
    return summary, rows


def _fold_parameter_rows(
    searches: Mapping[str, SearchResult], final_search: SearchResult
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for held_out_key in FREQUENCY_KEYS:
        search = searches[held_out_key]
        rows.append(
            {
                "analysis": "lofo",
                "held_out_frequency_mhz": held_out_key,
                "training_frequency_mhz": ";".join(search.training_frequency_keys),
                "selected_candidate_id": search.parameters.candidate_id,
                **asdict(search.parameters),
                "training_nll": search.training_nll,
                "observation_slope_a": search.fit.slope,
                "observation_intercept_b": search.fit.intercept,
                "observation_tau": search.fit.tau,
                "search_converged": search.converged,
                "search_rounds_completed": search.rounds_completed,
            }
        )
    rows.append(
        {
            "analysis": "full_data_selection",
            "held_out_frequency_mhz": "",
            "training_frequency_mhz": ";".join(FREQUENCY_KEYS),
            "selected_candidate_id": final_search.parameters.candidate_id,
            **asdict(final_search.parameters),
            "training_nll": final_search.training_nll,
            "observation_slope_a": final_search.fit.slope,
            "observation_intercept_b": final_search.fit.intercept,
            "observation_tau": final_search.fit.tau,
            "search_converged": final_search.converged,
            "search_rounds_completed": final_search.rounds_completed,
        }
    )
    return rows


def run_nested_validation(
    *,
    mode: str = "smoke",
    outdir: Path | None = None,
    workers: int = 1,
    recompute: bool = False,
) -> dict[str, Any]:
    """Run nested model selection, held-out evaluation, and final calibration."""

    configuration = configuration_for_mode(mode)
    validate_seed_partition(configuration)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    destination = require_writable(
        Path(
            outdir
            or (DEFAULT_FULL_OUTDIR if mode == "full" else DEFAULT_SMOKE_OUTDIR)
        )
    )
    destination.mkdir(parents=True, exist_ok=True)
    intensities, observed, sems = _experimental_data()
    cache_context = build_prediction_cache_context(intensities, observed, sems)
    cache = RawPredictionCache(
        destination / "raw_prediction_cache",
        cache_context=cache_context,
    )

    fold_searches: dict[str, SearchResult] = {}
    trace_rows: list[dict[str, Any]] = []
    with SimulationExecutor(workers) as simulation_executor:
        for held_out_key in FREQUENCY_KEYS:
            training = tuple(key for key in FREQUENCY_KEYS if key != held_out_key)
            search = coordinate_search(
                fold_id=f"held_out_{held_out_key}",
                training_frequency_keys=training,
                configuration=configuration,
                cache=cache,
                observed_by_frequency=observed,
                sem_by_frequency=sems,
                workers=workers,
                recompute=recompute,
                simulation_executor=simulation_executor,
            )
            fold_searches[held_out_key] = search
            trace_rows.extend(search.trace_rows)

        final_search = coordinate_search(
            fold_id="full_data_selection",
            training_frequency_keys=FREQUENCY_KEYS,
            configuration=configuration,
            cache=cache,
            observed_by_frequency=observed,
            sem_by_frequency=sems,
            workers=workers,
            recompute=recompute,
            simulation_executor=simulation_executor,
        )
        trace_rows.extend(final_search.trace_rows)

        fold_summaries: list[dict[str, Any]] = []
        lofo_rows: list[dict[str, Any]] = []
        for held_out_key in FREQUENCY_KEYS:
            fold_summary, rows = _evaluate_fold(
                held_out_key=held_out_key,
                search=fold_searches[held_out_key],
                configuration=configuration,
                cache=cache,
                workers=workers,
                recompute=recompute,
                simulation_executor=simulation_executor,
                intensities=intensities,
                observed_by_frequency=observed,
                sem_by_frequency=sems,
            )
            fold_summaries.append(fold_summary)
            lofo_rows.extend(rows)

        full_summary, full_rows = _full_calibration(
            search=final_search,
            configuration=configuration,
            cache=cache,
            workers=workers,
            recompute=recompute,
            simulation_executor=simulation_executor,
            intensities=intensities,
            observed_by_frequency=observed,
            sem_by_frequency=sems,
        )

    y_all = np.asarray([float(row["menz_response"]) for row in lofo_rows])
    prediction_all = np.asarray([float(row["predicted_response"]) for row in lofo_rows])
    null_all = np.asarray([float(row["null_prediction"]) for row in lofo_rows])
    total_nll = float(sum(float(row["held_out_nll"]) for row in fold_summaries))
    total_null_nll = float(
        sum(float(row["null_held_out_nll"]) for row in fold_summaries)
    )
    overall = {
        "n_held_out_points": int(y_all.size),
        "total_nll": total_nll,
        "nlpd": total_nll / y_all.size,
        "null_total_nll": total_null_nll,
        "null_nlpd": total_null_nll / y_all.size,
        "delta_nlpd_model_minus_null": (total_nll - total_null_nll) / y_all.size,
        "q2_lofo": predictive_q2(y_all, prediction_all, null_all),
        "rmse": float(np.sqrt(np.mean((y_all - prediction_all) ** 2))),
    }
    overall["mean_prediction_better_than_null"] = bool(overall["q2_lofo"] > 0.0)
    overall["predictive_density_better_than_null"] = bool(
        overall["nlpd"] < overall["null_nlpd"]
    )

    write_csv(destination / "nested_search_trace.csv", trace_rows)
    write_csv(
        destination / "fold_parameters.csv",
        _fold_parameter_rows(fold_searches, final_search),
    )
    write_csv(destination / "lofo_predictions.csv", lofo_rows)
    write_csv(destination / "full_calibration_predictions.csv", full_rows)
    cache.write_index(destination / "raw_prediction_cache_index.csv")

    parameters = {
        "mode": mode,
        "workers": workers,
        "block_order": list(BLOCK_ORDER),
        "maximum_rounds": configuration.maximum_rounds,
        "selection_seeds": list(configuration.selection_seeds),
        "validation_seeds_by_frequency": {
            key: list(value)
            for key, value in configuration.validation_seeds_by_frequency.items()
        },
        "final_seeds": list(configuration.final_seeds),
        "selection_n_neurons": configuration.selection_n_neurons,
        "selection_k_trials": configuration.selection_k_trials,
        "final_n_neurons": configuration.final_n_neurons,
        "final_k_trials": configuration.final_k_trials,
        "threshold_candidate_count": len(configuration.threshold_candidates),
        "a_e_grid": list(configuration.a_e_grid),
        "a_i_grid": list(configuration.a_i_grid),
        "shared_ou_grid": list(configuration.shared_ou_grid),
        "k_g_grid": list(configuration.k_g_grid),
        "k_threshold_ratio_grid": list(configuration.k_threshold_ratio_grid),
        "k_slope_ratio_grid": list(configuration.k_slope_ratio_grid),
    }
    source_paths = list(NESTED_NUMERICAL_SOURCE_PATHS)
    study_contract = build_study_contract(
        study=STUDY_ID,
        threshold_profile="nested_shared_grid_candidate",
        parameters=parameters,
        backend=BACKEND_ID,
        seed=-1,
        input_paths=[DATA_DIR / "Menz_2019_Figure7c.csv"],
        source_paths=source_paths,
    )
    summary: dict[str, Any] = {
        "study": "Nested leave-one-frequency-out model-selection assessment",
        "study_id": STUDY_ID,
        "mode": mode,
        "authoritative_for_manuscript": mode == "full",
        "response_metric": RESPONSE_METRIC,
        "selection_rule": {
            "search": (
                "Fixed-order block coordinate search: threshold profile, synaptic "
                "amplitudes, shared OU amplitude, then K branch."
            ),
            "maximum_rounds": configuration.maximum_rounds,
            "early_stop": "stop after a complete round leaves the selection unchanged",
            "score": "training-frequency Gaussian NLL after refitting shared a, b, and tau",
            "tie_break": "prefer K-OFF, then lexicographically smaller candidate id",
            "held_out_frequency_used_for_selection": False,
        },
        "candidate_library_status": (
            "Fixed before this reanalysis but not prospectively preregistered."
        ),
        "parameters": parameters,
        "seed_partition": {
            "selection": list(configuration.selection_seeds),
            "validation_by_frequency": {
                key: list(value)
                for key, value in configuration.validation_seeds_by_frequency.items()
            },
            "final": list(configuration.final_seeds),
            "overlap": [],
        },
        "lofo": {"folds": fold_summaries, "overall": overall},
        "full_data_calibration": full_summary,
        "downstream_model_parameters": full_summary["selected_parameters"],
        "result_interpretation": {
            "manuscript_position": (
                "cross-frequency mean-response benchmark"
                if overall["q2_lofo"] > 0.0
                else "calibrated descriptive framework"
            ),
            "probability_transfer_supported": overall[
                "predictive_density_better_than_null"
            ],
            "k_branch_selected": bool(
                full_summary["selected_parameters"]["k_enabled"]
            ),
            "frequency_specific_rescaling_allowed": False,
        },
        "project_gate": {
            "mean_prediction_passed": bool(overall["q2_lofo"] > 0.0),
            "predictive_density_passed": bool(
                overall["nlpd"] < overall["null_nlpd"]
            ),
            "manuscript_position": (
                "cross-frequency mean-response benchmark"
                if overall["q2_lofo"] > 0.0
                else "calibrated descriptive framework"
            ),
            "probability_transfer_claim_allowed": bool(
                overall["nlpd"] < overall["null_nlpd"]
            ),
            "frequency_specific_rescaling_allowed": False,
        },
        "limitations": [
            "The affine observation map does not establish biological equivalence between simulated active-window spike counts and the published response endpoint.",
            "The candidate library was fixed before this reanalysis but was informed historically by the three-frequency dataset and is not an independent external validation library.",
            "Every fold selects threshold, synaptic, shared-OU, and K-branch parameters using training frequencies only.",
            "Full-data calibration is descriptive and fixes the downstream analysis model after nested assessment.",
        ],
        "study_contract": study_contract,
        "provenance": build_provenance(
            parameters=parameters,
            input_paths=[DATA_DIR / "Menz_2019_Figure7c.csv"],
            source_paths=source_paths,
            seeds=(
                list(configuration.selection_seeds)
                + [
                    seed
                    for key in FREQUENCY_KEYS
                    for seed in configuration.validation_seeds_by_frequency[key]
                ]
                + list(configuration.final_seeds)
            ),
            output_files=[
                "nested_search_trace.csv",
                "fold_parameters.csv",
                "lofo_predictions.csv",
                "full_calibration_predictions.csv",
                "nested_validation_summary.json",
                "raw_prediction_cache_index.csv",
                "raw_prediction_cache/*.npz",
            ],
        ),
    }
    write_json(destination / "nested_validation_summary.json", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--outdir", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="ignore compatible immutable raw-prediction cache shards",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_nested_validation(
        mode=args.mode,
        outdir=Path(args.outdir) if args.outdir else None,
        workers=args.workers,
        recompute=args.recompute,
    )
    overall = summary["lofo"]["overall"]
    print(
        f"Nested {args.mode}: Q2_LOFO={overall['q2_lofo']:.4f}, "
        f"RMSE={overall['rmse']:.4f}, NLPD={overall['nlpd']:.4f}, "
        f"null NLPD={overall['null_nlpd']:.4f}"
    )


if __name__ == "__main__":
    main()
