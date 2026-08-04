"""Observation-scale S2 stability, S3 K ablation, and S4 mechanism comparison.

All HH alternatives use the threshold candidate and affine observation map
locked by S10.  Alternatives are never allowed to refit their own scale.  The
primary comparison is therefore delta NLPD on the author-supplied Menz scale;
random seeds quantify Monte Carlo uncertainty and are not experimental
replicates for significance testing.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from menz_core.config import DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2
from menz_core.data_io import load_fig7c_sem
from menz_core.observation_model import (
    ObservationFit,
    gaussian_nll,
    predict_observation,
    prediction_diagnostics,
)
from menz_core.paths import OUTPUT_DIR, require_writable
from menz_core.provenance import build_provenance, write_json
from menz_core.studies.common import FREQ_KEYS, FREQS, load_menz_data, simulate_hh_at_menz, write_csv
from menz_core.studies.s8_threshold_calibration import ThresholdProfileCandidate


FREQUENCY_KEYS: tuple[str, ...] = ("43", "15", "1.9")
PRIMARY_ID = "hh_shared_k_on_primary"
K_OFF_ID = "hh_shared_k_off"
DIRECT_ID = "hh_shared_k_off_plus_direct"
DEFAULT_S10_DIR = OUTPUT_DIR / "s10_predictive_validation_observation_model_v1"


@dataclass(frozen=True)
class MechanismSpec:
    mechanism_id: str
    label: str
    enable_k_mech: bool
    mech_type: str
    direct_mech_g_max_ms_cm2: float


MECHANISMS: tuple[MechanismSpec, ...] = (
    MechanismSpec(PRIMARY_ID, "Shared-threshold K-ON primary", True, "k_inhib", 0.0),
    MechanismSpec(K_OFF_ID, "Shared-threshold K-OFF", False, "none", 0.0),
    MechanismSpec(
        DIRECT_ID,
        "Shared-threshold K-OFF plus direct-current comparator",
        False,
        "none",
        DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2,
    ),
)


def _aggregate(values: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError("predictions must have shape seed x intensity")
    mean = np.mean(values, axis=0)
    if values.shape[0] == 1:
        se = np.zeros(values.shape[1], dtype=float)
    else:
        se = np.std(values, axis=0, ddof=1) / np.sqrt(values.shape[0])
    return mean, se


def score_mechanism(
    mechanism_id: str,
    predictions: NDArray[np.float64],
    frequency_keys: Sequence[str],
    point_counts: NDArray[np.int_],
    observed_by_frequency: Mapping[str, NDArray[np.float64]],
    sem_by_frequency: Mapping[str, NDArray[np.float64]],
    observation_fit: ObservationFit,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score one mechanism under a fixed shared observation mapping."""

    keys = tuple(str(key) for key in frequency_keys)
    if predictions.ndim != 3 or predictions.shape[1] != len(keys):
        raise ValueError("predictions must have shape seed x frequency x intensity")
    if point_counts.shape != (len(keys),):
        raise ValueError("point_counts must contain one value per frequency")

    total_nll = 0.0
    total_points = 0
    residuals: list[NDArray[np.float64]] = []
    per_frequency: dict[str, dict[str, float | int]] = {}
    rows: list[dict[str, Any]] = []
    for frequency_index, key in enumerate(keys):
        count = int(point_counts[frequency_index])
        values = np.asarray(predictions[:, frequency_index, :count], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"non-finite predictions for {key} MHz")
        model_mean, sim_se = _aggregate(values)
        observed = np.asarray(observed_by_frequency[key], dtype=float)
        sem = np.asarray(sem_by_frequency[key], dtype=float)
        if observed.shape != (count,) or sem.shape != (count,):
            raise ValueError(f"experimental point count mismatch at {key} MHz")
        prediction = predict_observation(model_mean, sem, sim_se, observation_fit)
        diagnostics = prediction_diagnostics(observed, prediction.mean, prediction.variance)
        nll = gaussian_nll(
            observed,
            model_mean,
            sem,
            sim_se,
            observation_fit.slope,
            observation_fit.intercept,
            observation_fit.tau,
        )
        total_nll += nll
        total_points += count
        residuals.append(observed - prediction.mean)
        per_frequency[key] = {
            "n_points": count,
            "nll": nll,
            "nlpd": nll / count,
            "rmse": diagnostics.rmse,
            "prediction_interval_coverage_95": diagnostics.coverage,
        }
        for point_index in range(count):
            rows.append(
                {
                    "mechanism_id": mechanism_id,
                    "frequency_mhz": key,
                    "point_index": point_index,
                    "menz_response": float(observed[point_index]),
                    "menz_sem": float(sem[point_index]),
                    "model_spike_count_mean": float(model_mean[point_index]),
                    "model_spike_count_se": float(sim_se[point_index]),
                    "predicted_response": float(prediction.mean[point_index]),
                    "predictive_variance": float(prediction.variance[point_index]),
                    "prediction_interval_lower_95": float(
                        diagnostics.interval_lower[point_index]
                    ),
                    "prediction_interval_upper_95": float(
                        diagnostics.interval_upper[point_index]
                    ),
                    "standardized_residual": float(
                        diagnostics.standardized_residuals[point_index]
                    ),
                }
            )
    residual = np.concatenate(residuals)
    summary = {
        "mechanism_id": mechanism_id,
        "n_seeds": int(predictions.shape[0]),
        "n_points": total_points,
        "nll": total_nll,
        "nlpd": total_nll / total_points,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "observation_slope_a": observation_fit.slope,
        "observation_intercept_b": observation_fit.intercept,
        "observation_tau": observation_fit.tau,
        "observation_mapping_refit": False,
        "per_frequency": per_frequency,
    }
    return summary, rows


def _load_s10(
    s10_dir: Path,
) -> tuple[
    dict[str, Any],
    ObservationFit,
    ThresholdProfileCandidate,
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
    dict[str, NDArray[np.float64]],
]:
    summary_path = s10_dir / "s10_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not payload.get("authoritative_for_manuscript"):
        raise ValueError("mechanism comparison requires an authoritative full S10 result")
    full = payload["full_data_calibration"]
    fit = ObservationFit(
        slope=float(full["observation_slope_a"]),
        intercept=float(full["observation_intercept_b"]),
        tau=float(full["observation_tau"]),
        nll=float(full["full_data_nll"]),
        success=True,
        message="locked from S10 full-data calibration",
        n_points=25,
    )
    mu = float(full["selected_mu_log"])
    sigma = float(full["selected_sigma_log"])
    candidate = ThresholdProfileCandidate(
        profile_id=str(full["selected_candidate_id"]),
        label="S10-selected shared threshold",
        complexity_rank=int(full["selected_candidate_index"]) + 1,
        params={frequency: (mu, sigma) for frequency in FREQS},
        penalty=0.0,
        source="S10 full-data candidate selection",
        kind="primary_shared_grid",
        selection_eligible=True,
    )
    menz = load_menz_data()
    sem_raw = load_fig7c_sem()
    intensities: dict[str, NDArray[np.float64]] = {}
    observed: dict[str, NDArray[np.float64]] = {}
    sems: dict[str, NDArray[np.float64]] = {}
    for frequency in FREQS:
        key = FREQ_KEYS[frequency]
        x, y = menz[frequency]
        intensities[key] = np.asarray(x, dtype=float)
        observed[key] = np.asarray(y, dtype=float)
        sems[key] = np.asarray(sem_raw[key], dtype=float)
    return payload, fit, candidate, intensities, observed, sems


def _worker(
    item: tuple[MechanismSpec, ThresholdProfileCandidate, int, int, int]
) -> tuple[str, int, dict[str, NDArray[np.float64]]]:
    spec, candidate, seed, n_neurons, k_trials = item
    prediction = simulate_hh_at_menz(
        seed=seed,
        n_neurons=n_neurons,
        k_trials=k_trials,
        s_half_params=candidate.params,
        threshold_profile="locked",
        enable_k_mech=spec.enable_k_mech,
        mech_type=spec.mech_type,
        direct_mech_g_max_ms_cm2=spec.direct_mech_g_max_ms_cm2,
    )
    return spec.mechanism_id, seed, prediction


def _tensor_from_records(
    records: Sequence[tuple[str, int, dict[str, NDArray[np.float64]]]],
    mechanisms: Sequence[MechanismSpec],
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
) -> NDArray[np.float64]:
    tensor = np.full(
        (len(mechanisms), len(seeds), len(FREQUENCY_KEYS), int(np.max(point_counts))),
        np.nan,
        dtype=float,
    )
    mechanism_index = {spec.mechanism_id: i for i, spec in enumerate(mechanisms)}
    seed_index = {int(seed): i for i, seed in enumerate(seeds)}
    for mechanism_id, seed, prediction in records:
        mi = mechanism_index[mechanism_id]
        si = seed_index[int(seed)]
        for fi, key in enumerate(FREQUENCY_KEYS):
            count = int(point_counts[fi])
            tensor[mi, si, fi, :count] = prediction[key]
    for fi, count in enumerate(point_counts):
        if np.any(~np.isfinite(tensor[:, :, fi, : int(count)])):
            raise ValueError("mechanism simulation cache is incomplete")
    return tensor


def _cache_matches(
    path: Path,
    mechanisms: Sequence[MechanismSpec],
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
    n_neurons: int,
    k_trials: int,
) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as payload:
            return bool(
                tuple(payload["mechanism_ids"].astype(str))
                == tuple(spec.mechanism_id for spec in mechanisms)
                and tuple(int(seed) for seed in payload["seeds"]) == tuple(seeds)
                and np.array_equal(payload["point_counts"], point_counts)
                and int(payload["n_neurons"]) == n_neurons
                and int(payload["k_trials"]) == k_trials
            )
    except (OSError, KeyError, ValueError):
        return False


def _load_or_simulate(
    *,
    outdir: Path,
    mechanisms: Sequence[MechanismSpec],
    candidate: ThresholdProfileCandidate,
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
    n_neurons: int,
    k_trials: int,
    workers: int,
    recompute: bool,
) -> tuple[NDArray[np.float64], bool]:
    cache_path = outdir / "mechanism_predictions.npz"
    reused = not recompute and _cache_matches(
        cache_path, mechanisms, seeds, point_counts, n_neurons, k_trials
    )
    if reused:
        with np.load(cache_path, allow_pickle=False) as payload:
            return np.asarray(payload["predictions"], dtype=float), True
    items = [
        (spec, candidate, int(seed), n_neurons, k_trials)
        for spec in mechanisms
        for seed in seeds
    ]
    if workers > 1:
        with multiprocessing.Pool(processes=min(workers, len(items))) as pool:
            records = list(pool.map(_worker, items))
    else:
        records = [_worker(item) for item in items]
    tensor = _tensor_from_records(records, mechanisms, seeds, point_counts)
    np.savez_compressed(
        cache_path,
        predictions=tensor,
        mechanism_ids=np.asarray([spec.mechanism_id for spec in mechanisms], dtype=str),
        seeds=np.asarray(seeds, dtype=int),
        frequency_keys=np.asarray(FREQUENCY_KEYS, dtype=str),
        point_counts=point_counts,
        n_neurons=np.asarray(n_neurons, dtype=int),
        k_trials=np.asarray(k_trials, dtype=int),
    )
    return tensor, False


def _write_raw_long(
    path: Path,
    tensor: NDArray[np.float64],
    mechanisms: Sequence[MechanismSpec],
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
    intensities: Mapping[str, NDArray[np.float64]],
) -> None:
    rows: list[dict[str, Any]] = []
    for mi, spec in enumerate(mechanisms):
        for si, seed in enumerate(seeds):
            for fi, key in enumerate(FREQUENCY_KEYS):
                for point_index in range(int(point_counts[fi])):
                    rows.append(
                        {
                            "mechanism_id": spec.mechanism_id,
                            "seed": int(seed),
                            "frequency_mhz": key,
                            "point_index": point_index,
                            "isppa_W_cm2": float(intensities[key][point_index]),
                            "mean_spike_count": float(tensor[mi, si, fi, point_index]),
                        }
                    )
    write_csv(path, rows)


def _s2_stability(
    primary_predictions: NDArray[np.float64],
    seeds: Sequence[int],
    point_counts: NDArray[np.int_],
    intensities: Mapping[str, NDArray[np.float64]],
    observed: Mapping[str, NDArray[np.float64]],
    sems: Mapping[str, NDArray[np.float64]],
    fit: ObservationFit,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    seed_rows: list[dict[str, Any]] = []
    point_rows: list[dict[str, Any]] = []
    nll_values: list[float] = []
    rmse_values: list[float] = []
    for seed_index, seed in enumerate(seeds):
        total_nll = 0.0
        residuals: list[NDArray[np.float64]] = []
        for fi, key in enumerate(FREQUENCY_KEYS):
            count = int(point_counts[fi])
            values = primary_predictions[seed_index, fi, :count]
            prediction = fit.intercept + fit.slope * values
            total_nll += gaussian_nll(
                observed[key], values, sems[key], np.zeros(count),
                fit.slope, fit.intercept, fit.tau,
            )
            residuals.append(observed[key] - prediction)
        rmse = float(np.sqrt(np.mean(np.concatenate(residuals) ** 2)))
        nll_values.append(total_nll / int(np.sum(point_counts)))
        rmse_values.append(rmse)
        seed_rows.append({"seed": int(seed), "nlpd": nll_values[-1], "rmse": rmse})
    calibrated = fit.intercept + fit.slope * primary_predictions
    for fi, key in enumerate(FREQUENCY_KEYS):
        for point_index in range(int(point_counts[fi])):
            values = calibrated[:, fi, point_index]
            point_rows.append(
                {
                    "frequency_mhz": key,
                    "point_index": point_index,
                    "isppa_W_cm2": float(intensities[key][point_index]),
                    "mean_calibrated_response": float(np.mean(values)),
                    "sd_across_seeds": float(np.std(values, ddof=1)),
                    "min_calibrated_response": float(np.min(values)),
                    "max_calibrated_response": float(np.max(values)),
                }
            )
    summary = {
        "study": "S2 observation-scale Monte Carlo stability",
        "interpretation": "Seeds quantify numerical Monte Carlo stability, not experimental replication.",
        "n_seeds": len(seeds),
        "seeds": [int(seed) for seed in seeds],
        "nlpd_mean": float(np.mean(nll_values)),
        "nlpd_sd": float(np.std(nll_values, ddof=1)),
        "rmse_mean": float(np.mean(rmse_values)),
        "rmse_sd": float(np.std(rmse_values, ddof=1)),
        "maximum_pointwise_sd_on_response_scale": max(
            float(row["sd_across_seeds"]) for row in point_rows
        ),
        "observation_mapping_refit_per_seed": False,
    }
    return summary, seed_rows, point_rows


def run_observation_model_comparison(
    *,
    mode: str = "smoke",
    workers: int = 1,
    recompute: bool = False,
    s10_dir: Path = DEFAULT_S10_DIR,
    s2_outdir: Path | None = None,
    s3_outdir: Path | None = None,
    s4_outdir: Path | None = None,
) -> dict[str, Any]:
    if mode not in {"smoke", "full"}:
        raise ValueError("mode must be 'smoke' or 'full'")
    if workers < 1:
        raise ValueError("workers must be positive")
    seeds = tuple(range(242, 272)) if mode == "full" else (242, 243)
    n_neurons, k_trials = ((60, 3) if mode == "full" else (2, 1))
    suffix = "observation_model_v1" if mode == "full" else "observation_model_smoke"
    s2_dir = require_writable(s2_outdir or (OUTPUT_DIR / f"s2_monte_carlo_{suffix}"))
    s3_dir = require_writable(s3_outdir or (OUTPUT_DIR / f"s3_k_ablation_{suffix}"))
    s4_dir = require_writable(s4_outdir or (OUTPUT_DIR / f"s4_model_comparison_{suffix}"))
    for directory in (s2_dir, s3_dir, s4_dir):
        directory.mkdir(parents=True, exist_ok=True)

    s10, fit, candidate, intensities, observed, sems = _load_s10(Path(s10_dir))
    point_counts = np.asarray([len(observed[key]) for key in FREQUENCY_KEYS], dtype=int)
    tensor, cache_reused = _load_or_simulate(
        outdir=s4_dir,
        mechanisms=MECHANISMS,
        candidate=candidate,
        seeds=seeds,
        point_counts=point_counts,
        n_neurons=n_neurons,
        k_trials=k_trials,
        workers=workers,
        recompute=recompute,
    )
    _write_raw_long(
        s4_dir / "mechanism_predictions_long.csv",
        tensor,
        MECHANISMS,
        seeds,
        point_counts,
        intensities,
    )

    mechanism_summaries: list[dict[str, Any]] = []
    scored_rows: list[dict[str, Any]] = []
    for mechanism_index, spec in enumerate(MECHANISMS):
        summary, rows = score_mechanism(
            spec.mechanism_id,
            tensor[mechanism_index],
            FREQUENCY_KEYS,
            point_counts,
            observed,
            sems,
            fit,
        )
        summary["label"] = spec.label
        mechanism_summaries.append(summary)
        for row in rows:
            key = str(row["frequency_mhz"])
            row["isppa_W_cm2"] = float(intensities[key][int(row["point_index"])])
        scored_rows.extend(rows)
    primary = next(row for row in mechanism_summaries if row["mechanism_id"] == PRIMARY_ID)
    for summary in mechanism_summaries:
        summary["delta_nlpd_vs_primary"] = float(summary["nlpd"] - primary["nlpd"])
        summary["per_frequency_delta_nlpd_vs_primary"] = {
            key: float(
                summary["per_frequency"][key]["nlpd"]
                - primary["per_frequency"][key]["nlpd"]
            )
            for key in FREQUENCY_KEYS
        }

    common = {
        "mode": mode,
        "s10_source": str(Path(s10_dir)),
        "selected_candidate_id": candidate.profile_id,
        "selected_mu_log": candidate.mu_log,
        "selected_sigma_log": candidate.sigma_log,
        "seeds": list(seeds),
        "n_neurons": n_neurons,
        "k_trials": k_trials,
        "cache_reused": cache_reused,
        "observation_model": {
            "slope_a": fit.slope,
            "intercept_b": fit.intercept,
            "tau": fit.tau,
            "shared_across_mechanisms": True,
            "refit_for_alternatives": False,
        },
    }
    provenance_inputs = [
        Path(s10_dir) / "s10_summary.json",
        s4_dir / "mechanism_predictions.npz",
    ]
    provenance_sources = [
        Path(__file__),
        Path(__file__).with_name("s10_predictive_validation.py"),
        Path(__file__).parents[1] / "observation_model.py",
        Path(__file__).parents[1] / "hh_model.py",
    ]

    def summary_provenance(study_id: str, output_files: list[str]) -> dict[str, Any]:
        return build_provenance(
            parameters={
                "study_id": study_id,
                "mode": mode,
                "selected_candidate_id": candidate.profile_id,
                "observation_model": common["observation_model"],
                "n_neurons": n_neurons,
                "k_trials": k_trials,
            },
            input_paths=provenance_inputs,
            source_paths=provenance_sources,
            output_files=output_files,
            seeds=list(seeds),
        )
    s4_summary = {
        "study": "S4 observation-scale mechanism alternatives",
        **common,
        "primary_metric": "NLPD under the fixed S10 observation model",
        "mechanisms": mechanism_summaries,
        "legacy_phenomenological_branch_included": False,
        "legacy_exclusion_reason": (
            "The phenomenological branch does not emit the same raw spike-count endpoint and cannot use the fixed S10 map without an additional scale parameter."
        ),
        "provenance": summary_provenance(
            "s4_observation_model_comparison",
            ["mechanism_predictions.csv", "s4_summary.json"],
        ),
    }
    write_csv(s4_dir / "mechanism_predictions.csv", scored_rows)
    write_json(s4_dir / "s4_summary.json", s4_summary)

    k_off = next(row for row in mechanism_summaries if row["mechanism_id"] == K_OFF_ID)
    s3_summary = {
        "study": "S3 K-like inhibition ablation on the shared observation scale",
        **common,
        "primary_metric": "delta NLPD (K-OFF minus K-ON)",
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
        "interpretation": (
            "Positive delta NLPD favours K-ON descriptively; seeds are Monte Carlo draws, not biological replicates."
        ),
        "provenance": summary_provenance(
            "s3_k_ablation_observation_model",
            ["s3_predictions.csv", "s3_summary.json"],
        ),
    }
    write_csv(
        s3_dir / "s3_predictions.csv",
        [row for row in scored_rows if row["mechanism_id"] in {PRIMARY_ID, K_OFF_ID}],
    )
    write_json(s3_dir / "s3_summary.json", s3_summary)

    s2_summary, s2_seed_rows, s2_point_rows = _s2_stability(
        tensor[0], seeds, point_counts, intensities, observed, sems, fit
    )
    s2_summary.update(common)
    s2_summary["provenance"] = summary_provenance(
        "s2_monte_carlo_observation_model",
        ["s2_seed_stability.csv", "s2_pointwise_stability.csv", "s2_summary.json"],
    )
    write_csv(s2_dir / "s2_seed_stability.csv", s2_seed_rows)
    write_csv(s2_dir / "s2_pointwise_stability.csv", s2_point_rows)
    write_json(s2_dir / "s2_summary.json", s2_summary)
    return {"s2": s2_summary, "s3": s3_summary, "s4": s4_summary}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--s10-dir", default=str(DEFAULT_S10_DIR))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_observation_model_comparison(
        mode=args.mode,
        workers=args.workers,
        recompute=args.recompute,
        s10_dir=Path(args.s10_dir),
    )
    s3 = payload["s3"]
    print(
        f"S3/S4 {args.mode}: delta NLPD K-OFF minus K-ON="
        f"{s3['delta_nlpd_k_off_minus_k_on']:.4f}"
    )


if __name__ == "__main__":
    main()
