"""Regenerate S2/S3/S4 from the final nested-selection model.

The selected threshold, synaptic, shared-OU, K-branch, and observation-map
parameters are read from ``nested_validation_summary.json``.  No legacy S10
identity or hard-coded K conductance is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from menz_core.config import DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2
from menz_core.data_io import load_fig7c_sem
from menz_core.observation_model import ObservationFit
from menz_core.paths import DATA_DIR, OUTPUT_DIR, PROJECT_ROOT, require_writable
from menz_core.provenance import (
    CORE_COMPUTATION_SOURCE_PATHS,
    build_provenance,
    build_study_contract,
    file_sha256,
    stable_fingerprint,
    write_json,
)
from menz_core.studies.common import (
    FREQS,
    MenzSimulationResult,
    load_menz_data,
    simulate_hh_at_menz_with_diagnostics,
    write_csv,
)
from menz_core.studies.nested_predictive_validation import (
    BACKEND_ID,
    FREQUENCY_KEYS,
    ModelParameters,
    canonicalize_parameters,
)
from menz_core.studies.s4_observation_model_comparison import (
    _s2_stability,
    score_mechanism,
)


DEFAULT_VALIDATION_DIR = OUTPUT_DIR / "nested_predictive_validation_v1"
DEFAULT_S2_OUTDIR = OUTPUT_DIR / "s2_monte_carlo_nested_v1"
DEFAULT_S3_OUTDIR = OUTPUT_DIR / "s3_k_ablation_nested_v1"
DEFAULT_S4_OUTDIR = OUTPUT_DIR / "s4_model_comparison_nested_v1"
DOWNSTREAM_SOURCE_PATHS: tuple[Path, ...] = tuple(
    dict.fromkeys(
        (
            *CORE_COMPUTATION_SOURCE_PATHS,
            PROJECT_ROOT / "src" / "menz_core" / "observation_model.py",
            PROJECT_ROOT / "src" / "menz_core" / "studies" / "common.py",
            PROJECT_ROOT
            / "src"
            / "menz_core"
            / "studies"
            / "nested_predictive_validation.py",
            PROJECT_ROOT
            / "src"
            / "menz_core"
            / "studies"
            / "s4_observation_model_comparison.py",
            Path(__file__).resolve(),
        )
    )
)
S2_OUTPUT_FILES = [
    "s2_seed_stability.csv",
    "s2_pointwise_stability.csv",
    "s2_summary.json",
]
S3_OUTPUT_FILES = [
    "s3_predictions.csv",
    "s3_nested_k_search_trace.csv",
    "s3_summary.json",
]
S4_OUTPUT_FILES = [
    "mechanism_predictions.npz",
    "mechanism_predictions_long.csv",
    "mechanism_predictions.csv",
    "s4_summary.json",
]


@dataclass(frozen=True)
class NestedSelectedModel:
    source_dir: Path
    payload: dict[str, Any]
    response_metric: str
    summary_sha256: str
    summary_fingerprint: str
    parameters: ModelParameters
    observation_fit: ObservationFit
    final_seeds: tuple[int, ...]
    n_neurons: int
    k_trials: int


@dataclass(frozen=True)
class MechanismSpec:
    mechanism_id: str
    label: str
    k_enabled: bool
    k_g_max: float
    direct_mech_g_max: float


def load_nested_model(validation_dir: Path) -> NestedSelectedModel:
    summary_path = Path(validation_dir) / "nested_validation_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not payload.get("authoritative_for_manuscript"):
        raise ValueError("downstream regeneration requires an authoritative full result")
    full = payload["full_data_calibration"]
    parameters = canonicalize_parameters(ModelParameters(**full["selected_parameters"]))
    fit = ObservationFit(
        slope=float(full["observation_slope_a"]),
        intercept=float(full["observation_intercept_b"]),
        tau=float(full["observation_tau"]),
        nll=float(full["full_data_nll"]),
        success=True,
        message="fixed from final nested full-data calibration",
        n_points=25,
    )
    return NestedSelectedModel(
        source_dir=Path(validation_dir),
        payload=payload,
        response_metric=str(payload["response_metric"]),
        summary_sha256=str(file_sha256(summary_path)),
        summary_fingerprint=stable_fingerprint(payload),
        parameters=parameters,
        observation_fit=fit,
        final_seeds=tuple(int(seed) for seed in full["final_seeds"]),
        n_neurons=int(full["n_neurons"]),
        k_trials=int(full["k_trials"]),
    )


def mechanism_specs_for_selected_model(
    model: NestedSelectedModel,
) -> tuple[MechanismSpec, ...]:
    primary = MechanismSpec(
        "hh_nested_selected_primary",
        "Nested-selected configuration",
        model.parameters.k_enabled,
        model.parameters.k_g_max,
        0.0,
    )
    direct = MechanismSpec(
        "hh_nested_k_off_plus_direct",
        "K-OFF plus fixed direct-current comparator",
        False,
        0.0,
        DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2,
    )
    if model.parameters.k_enabled:
        return (
            primary,
            MechanismSpec(
                "hh_nested_k_off_ablation",
                "Nested-selected model with K branch removed",
                False,
                0.0,
                0.0,
            ),
            direct,
        )
    return (primary, direct)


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
    for frequency in FREQS:
        key = str(frequency).removesuffix(".0")
        x, y = menz[frequency]
        intensities[key] = np.asarray(x, dtype=float)
        observed[key] = np.asarray(y, dtype=float)
        sems[key] = np.asarray(sem_raw[key], dtype=float)
    return intensities, observed, sems


def _worker(
    item: tuple[MechanismSpec, ModelParameters, int, int, int]
) -> tuple[str, int, MenzSimulationResult]:
    spec, selected, seed, n_neurons, k_trials = item
    parameters = replace(
        selected,
        k_enabled=spec.k_enabled,
        k_g_max=spec.k_g_max,
    )
    threshold_parameters = {
        frequency: (
            parameters.threshold_mu_log,
            parameters.threshold_sigma_log,
        )
        for frequency in FREQS
    }
    result = simulate_hh_at_menz_with_diagnostics(
        seed=seed,
        n_neurons=n_neurons,
        k_trials=k_trials,
        s_half_params=threshold_parameters,
        threshold_profile="locked",
        enable_k_mech=parameters.k_enabled,
        mech_type="k_inhib",
        k_mech_g_max_ms_cm2=parameters.k_g_max,
        k_mech_ratio=parameters.k_threshold_ratio,
        k_mech_slope_ratio=parameters.k_slope_ratio,
        direct_mech_g_max_ms_cm2=spec.direct_mech_g_max,
        synaptic_a_e=parameters.synaptic_a_e,
        synaptic_a_i=parameters.synaptic_a_i,
        shared_noise_std=parameters.shared_ou_std,
    )
    return spec.mechanism_id, int(seed), result


def _tensor_from_records(
    records: Sequence[tuple[str, int, MenzSimulationResult]],
    mechanisms: Sequence[MechanismSpec],
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    tensor = np.full(
        (len(mechanisms), len(seeds), len(FREQUENCY_KEYS), int(np.max(point_counts))),
        np.nan,
        dtype=float,
    )
    mechanism_index = {spec.mechanism_id: index for index, spec in enumerate(mechanisms)}
    seed_index = {int(seed): index for index, seed in enumerate(seeds)}
    exception_counts = np.zeros(
        (len(mechanisms), len(seeds), len(FREQUENCY_KEYS)),
        dtype=int,
    )
    for mechanism_id, seed, result in records:
        for frequency_index, key in enumerate(FREQUENCY_KEYS):
            count = int(point_counts[frequency_index])
            tensor[
                mechanism_index[mechanism_id],
                seed_index[int(seed)],
                frequency_index,
                :count,
            ] = result.predictions[key]
            exception_counts[
                mechanism_index[mechanism_id],
                seed_index[int(seed)],
                frequency_index,
            ] = int(result.exception_count_by_frequency[key])
    for frequency_index, count in enumerate(point_counts):
        if np.any(~np.isfinite(tensor[:, :, frequency_index, : int(count)])):
            raise ValueError("downstream prediction tensor is incomplete")
    if np.any(exception_counts != 0):
        raise RuntimeError(
            "population simulation exceptions occurred; downstream cache is rejected"
        )
    return tensor, exception_counts


def downstream_cache_payload_valid(
    *,
    identity_sha256: str,
    expected_identity_sha256: str,
    predictions: NDArray[np.float64],
    expected_shape: tuple[int, ...],
    mechanism_ids: NDArray[np.str_],
    expected_mechanism_ids: Sequence[str],
    seeds: NDArray[np.int_],
    expected_seeds: Sequence[int],
    point_counts: NDArray[np.int_],
    expected_point_counts: NDArray[np.int_],
    exception_counts: NDArray[np.int_],
) -> bool:
    """Fail closed unless every downstream cache dimension is identical."""

    prediction_array = np.asarray(predictions, dtype=float)
    expected_points = np.asarray(expected_point_counts, dtype=int)
    expected_exception_shape = (
        len(expected_mechanism_ids),
        len(expected_seeds),
        len(FREQUENCY_KEYS),
    )
    identity_dimensions_match = bool(
        identity_sha256 == expected_identity_sha256
        and prediction_array.shape == expected_shape
        and tuple(np.asarray(mechanism_ids).astype(str))
        == tuple(str(value) for value in expected_mechanism_ids)
        and tuple(np.asarray(seeds).astype(int))
        == tuple(int(value) for value in expected_seeds)
        and np.array_equal(
            np.asarray(point_counts, dtype=int),
            expected_points,
        )
        and np.asarray(exception_counts).shape == expected_exception_shape
        and np.all(np.asarray(exception_counts, dtype=int) == 0)
    )
    if not identity_dimensions_match:
        return False
    for frequency_index, count in enumerate(expected_points):
        if count < 1 or count > prediction_array.shape[-1]:
            return False
        if not np.all(
            np.isfinite(prediction_array[:, :, frequency_index, : int(count)])
        ):
            return False
    return True


def _downstream_cache_context(
    *,
    model: NestedSelectedModel,
    mechanisms: Sequence[MechanismSpec],
    intensities: Mapping[str, NDArray[np.float64]],
    point_counts: NDArray[np.int_],
) -> dict[str, Any]:
    intensity_payload = {
        key: np.asarray(intensities[key], dtype=float).tolist()
        for key in FREQUENCY_KEYS
    }
    return build_study_contract(
        study="nested_downstream_prediction_cache",
        threshold_profile=model.parameters.threshold_profile_id,
        parameters={
            "selected_parameters": asdict(model.parameters),
            "mechanisms": [asdict(spec) for spec in mechanisms],
            "seeds": list(model.final_seeds),
            "n_neurons": model.n_neurons,
            "k_trials": model.k_trials,
            "response_metric": model.response_metric,
            "validation_summary_sha256": model.summary_sha256,
            "validation_summary_fingerprint": model.summary_fingerprint,
            "intensities": intensity_payload,
            "point_counts": np.asarray(point_counts, dtype=int).tolist(),
        },
        backend=BACKEND_ID,
        seed=-1,
        input_paths=[
            DATA_DIR / "Menz_2019_Figure7c.csv",
            model.source_dir / "nested_validation_summary.json",
        ],
        source_paths=list(DOWNSTREAM_SOURCE_PATHS),
    )


def _load_or_simulate(
    *,
    outdir: Path,
    model: NestedSelectedModel,
    mechanisms: Sequence[MechanismSpec],
    intensities: Mapping[str, NDArray[np.float64]],
    point_counts: NDArray[np.int_],
    workers: int,
    recompute: bool,
) -> tuple[NDArray[np.float64], bool]:
    cache_path = outdir / "mechanism_predictions.npz"
    identity = _downstream_cache_context(
        model=model,
        mechanisms=mechanisms,
        intensities=intensities,
        point_counts=point_counts,
    )
    identity_hash = str(identity["identity_sha256"])
    expected_shape = (
        len(mechanisms),
        len(model.final_seeds),
        len(FREQUENCY_KEYS),
        int(np.max(point_counts)),
    )
    expected_mechanism_ids = tuple(spec.mechanism_id for spec in mechanisms)
    if not recompute and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as payload:
                predictions = np.asarray(payload["predictions"], dtype=float)
                if downstream_cache_payload_valid(
                    identity_sha256=str(payload["identity_sha256"].item()),
                    expected_identity_sha256=identity_hash,
                    predictions=predictions,
                    expected_shape=expected_shape,
                    mechanism_ids=np.asarray(payload["mechanism_ids"]),
                    expected_mechanism_ids=expected_mechanism_ids,
                    seeds=np.asarray(payload["seeds"]),
                    expected_seeds=model.final_seeds,
                    point_counts=np.asarray(payload["point_counts"]),
                    expected_point_counts=point_counts,
                    exception_counts=np.asarray(payload["exception_counts"]),
                ):
                    return predictions, True
        except (OSError, KeyError, ValueError):
            pass
    items = [
        (spec, model.parameters, seed, model.n_neurons, model.k_trials)
        for spec in mechanisms
        for seed in model.final_seeds
    ]
    if workers > 1:
        with multiprocessing.Pool(processes=min(workers, len(items))) as pool:
            records = list(pool.map(_worker, items))
    else:
        records = [_worker(item) for item in items]
    tensor, exception_counts = _tensor_from_records(
        records, mechanisms, model.final_seeds, point_counts
    )
    np.savez_compressed(
        cache_path,
        predictions=tensor,
        identity_sha256=np.asarray(identity_hash),
        identity_json=np.asarray(json.dumps(identity, sort_keys=True)),
        mechanism_ids=np.asarray(expected_mechanism_ids, dtype=str),
        seeds=np.asarray(model.final_seeds, dtype=int),
        point_counts=point_counts,
        exception_counts=exception_counts,
    )
    return tensor, False


def _load_full_selection_k_scan(validation_dir: Path) -> list[dict[str, Any]]:
    trace_path = Path(validation_dir) / "nested_search_trace.csv"
    if not trace_path.is_file():
        raise ValueError("nested search trace is required for downstream K-scan reporting")
    with trace_path.open(newline="", encoding="utf-8") as handle:
        rows = [
            dict(row)
            for row in csv.DictReader(handle)
            if row.get("fold_id") == "full_data_selection"
            and row.get("block") == "k"
        ]
    if not rows:
        raise ValueError("nested search trace contains no full-data K block")
    return rows


def _write_prediction_rows(
    path: Path,
    *,
    tensor: NDArray[np.float64],
    mechanisms: Sequence[MechanismSpec],
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
    intensities: Mapping[str, NDArray[np.float64]],
) -> None:
    rows: list[dict[str, Any]] = []
    for mechanism_index, spec in enumerate(mechanisms):
        for seed_index, seed in enumerate(seeds):
            for frequency_index, key in enumerate(FREQUENCY_KEYS):
                for point_index in range(int(point_counts[frequency_index])):
                    rows.append(
                        {
                            "mechanism_id": spec.mechanism_id,
                            "seed": int(seed),
                            "frequency_mhz": key,
                            "point_index": point_index,
                            "isppa_W_cm2": float(intensities[key][point_index]),
                            "mean_spike_count": float(
                                tensor[
                                    mechanism_index,
                                    seed_index,
                                    frequency_index,
                                    point_index,
                                ]
                            ),
                        }
                    )
    write_csv(path, rows)


def run_nested_downstream(
    *,
    validation_dir: Path = DEFAULT_VALIDATION_DIR,
    workers: int = 1,
    recompute: bool = False,
    s2_outdir: Path | None = None,
    s3_outdir: Path | None = None,
    s4_outdir: Path | None = None,
) -> dict[str, Any]:
    if workers < 1:
        raise ValueError("workers must be positive")
    model = load_nested_model(validation_dir)
    mechanisms = mechanism_specs_for_selected_model(model)
    s2_dir = require_writable(s2_outdir or DEFAULT_S2_OUTDIR)
    s3_dir = require_writable(s3_outdir or DEFAULT_S3_OUTDIR)
    s4_dir = require_writable(s4_outdir or DEFAULT_S4_OUTDIR)
    for directory in (s2_dir, s3_dir, s4_dir):
        directory.mkdir(parents=True, exist_ok=True)

    intensities, observed, sems = _experimental_data()
    point_counts = np.asarray([len(observed[key]) for key in FREQUENCY_KEYS], dtype=int)
    tensor, cache_reused = _load_or_simulate(
        outdir=s4_dir,
        model=model,
        mechanisms=mechanisms,
        intensities=intensities,
        point_counts=point_counts,
        workers=workers,
        recompute=recompute,
    )
    _write_prediction_rows(
        s4_dir / "mechanism_predictions_long.csv",
        tensor=tensor,
        mechanisms=mechanisms,
        seeds=model.final_seeds,
        point_counts=point_counts,
        intensities=intensities,
    )

    summaries: list[dict[str, Any]] = []
    scored_rows: list[dict[str, Any]] = []
    for index, spec in enumerate(mechanisms):
        summary, rows = score_mechanism(
            spec.mechanism_id,
            tensor[index],
            FREQUENCY_KEYS,
            point_counts,
            observed,
            sems,
            model.observation_fit,
        )
        summary["label"] = spec.label
        summaries.append(summary)
        for row in rows:
            key = str(row["frequency_mhz"])
            row["isppa_W_cm2"] = float(intensities[key][int(row["point_index"])])
        scored_rows.extend(rows)
    primary = summaries[0]
    for summary in summaries:
        summary["delta_nlpd_vs_primary"] = float(summary["nlpd"] - primary["nlpd"])
        summary["per_frequency_delta_nlpd_vs_primary"] = {
            key: float(
                summary["per_frequency"][key]["nlpd"]
                - primary["per_frequency"][key]["nlpd"]
            )
            for key in FREQUENCY_KEYS
        }

    common = {
        "validation_source": str(Path(validation_dir)),
        "validation_summary_sha256": model.summary_sha256,
        "validation_summary_fingerprint": model.summary_fingerprint,
        "response_metric": model.response_metric,
        "selected_candidate_id": model.parameters.candidate_id,
        "selected_parameters": asdict(model.parameters),
        "seeds": list(model.final_seeds),
        "n_neurons": model.n_neurons,
        "k_trials": model.k_trials,
        "cache_reused": cache_reused,
        "observation_model": {
            "slope_a": model.observation_fit.slope,
            "intercept_b": model.observation_fit.intercept,
            "tau": model.observation_fit.tau,
            "shared_across_mechanisms": True,
            "refit_for_alternatives": False,
        },
    }

    def provenance(study_id: str, output_files: list[str]) -> dict[str, Any]:
        return build_provenance(
            parameters={
                "study_id": study_id,
                "selected_parameters": asdict(model.parameters),
                "observation_model": common["observation_model"],
            },
            input_paths=[
                Path(validation_dir) / "nested_validation_summary.json",
                s4_dir / "mechanism_predictions.npz",
            ],
            source_paths=list(DOWNSTREAM_SOURCE_PATHS),
            output_files=output_files,
            seeds=list(model.final_seeds),
        )

    s4_summary = {
        "study": "Mechanism alternatives under the fixed nested observation model",
        **common,
        "primary_metric": "NLPD under the fixed full-data shared observation model",
        "mechanisms": summaries,
        "phenomenological_branch_included": False,
        "provenance": provenance(
            "nested_s4_mechanism_comparison",
            S4_OUTPUT_FILES,
        ),
    }
    write_csv(s4_dir / "mechanism_predictions.csv", scored_rows)
    write_json(s4_dir / "s4_summary.json", s4_summary)

    k_scan_rows = _load_full_selection_k_scan(validation_dir)
    write_csv(s3_dir / "s3_nested_k_search_trace.csv", k_scan_rows)
    if model.parameters.k_enabled:
        k_off = next(
            row for row in summaries if row["mechanism_id"] == "hh_nested_k_off_ablation"
        )
        s3_summary = {
            "study": "Fixed-mapping K-branch ablation after nested selection",
            **common,
            "status": "selected_k_on_fixed_mapping_ablation",
            "primary_metric": "delta NLPD (K-OFF minus selected K-ON)",
            "k_on": primary,
            "k_off": k_off,
            "delta_nlpd_k_off_minus_k_on": float(k_off["nlpd"] - primary["nlpd"]),
            "per_frequency_delta_nlpd_k_off_minus_k_on": {
                key: float(
                    k_off["per_frequency"][key]["nlpd"]
                    - primary["per_frequency"][key]["nlpd"]
                )
                for key in FREQUENCY_KEYS
            },
            "seed_significance_test_performed": False,
            "exploratory_k_scan_file": "s3_nested_k_search_trace.csv",
        }
        s3_rows = [
            row
            for row in scored_rows
            if row["mechanism_id"]
            in {"hh_nested_selected_primary", "hh_nested_k_off_ablation"}
        ]
    else:
        s3_summary = {
            "study": "Exploratory K-branch scan after nested K-OFF selection",
            **common,
            "status": "primary_model_selected_k_off",
            "primary_metric": None,
            "k_on": None,
            "k_off": primary,
            "delta_nlpd_k_off_minus_k_on": None,
            "per_frequency_delta_nlpd_k_off_minus_k_on": None,
            "seed_significance_test_performed": False,
            "exploratory_k_scan_file": "s3_nested_k_search_trace.csv",
            "interpretation": (
                "Nested selection retained K-OFF. No unselected K-ON setting is "
                "promoted as a primary mechanism; the coordinate-search K block "
                "remains an exploratory supplementary scan."
            ),
        }
        s3_rows = [
            row
            for row in scored_rows
            if row["mechanism_id"] == "hh_nested_selected_primary"
        ]
    s3_summary["provenance"] = provenance(
        "nested_s3_k_ablation",
        S3_OUTPUT_FILES,
    )
    write_csv(s3_dir / "s3_predictions.csv", s3_rows)
    write_json(s3_dir / "s3_summary.json", s3_summary)

    s2_summary, seed_rows, point_rows = _s2_stability(
        tensor[0],
        model.final_seeds,
        point_counts,
        intensities,
        observed,
        sems,
        model.observation_fit,
    )
    s2_summary.update(common)
    s2_summary["study"] = "Monte Carlo stability of the nested-selected model"
    s2_summary["provenance"] = provenance(
        "nested_s2_monte_carlo",
        S2_OUTPUT_FILES,
    )
    write_csv(s2_dir / "s2_seed_stability.csv", seed_rows)
    write_csv(s2_dir / "s2_pointwise_stability.csv", point_rows)
    write_json(s2_dir / "s2_summary.json", s2_summary)
    return {"s2": s2_summary, "s3": s3_summary, "s4": s4_summary}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", default=str(DEFAULT_VALIDATION_DIR))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--s2-outdir", default=None)
    parser.add_argument("--s3-outdir", default=None)
    parser.add_argument("--s4-outdir", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_nested_downstream(
        validation_dir=Path(args.validation_dir),
        workers=args.workers,
        recompute=args.recompute,
        s2_outdir=Path(args.s2_outdir) if args.s2_outdir else None,
        s3_outdir=Path(args.s3_outdir) if args.s3_outdir else None,
        s4_outdir=Path(args.s4_outdir) if args.s4_outdir else None,
    )
    print(
        "Nested downstream complete: "
        f"S3 status={payload['s3']['status']}, "
        f"S4 primary NLPD={payload['s4']['mechanisms'][0]['nlpd']:.4f}"
    )


if __name__ == "__main__":
    main()
