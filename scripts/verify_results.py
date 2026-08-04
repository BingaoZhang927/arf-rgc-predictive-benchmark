#!/usr/bin/env python3
"""Independently verify the numerical claims in Supplementary Dataset S1.

This script is read-only and uses only the Python standard library.
Run from the dataset root with:
    python scripts/verify_results.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RTOL = 1e-8
ATOL = 1e-10


def read_csv(relative_path: str) -> list[dict[str, str]]:
    with (ROOT / relative_path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(relative_path: str):
    with (ROOT / relative_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def close(actual: float, expected: float, label: str, *, rtol: float = RTOL, atol: float = ATOL) -> None:
    if not math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol):
        raise AssertionError(f"{label}: calculated {actual:.12g}, expected {expected:.12g}")
    print(f"PASS  {label}: {actual:.10g}")


def rmse(rows: list[dict[str, str]]) -> float:
    return math.sqrt(sum((float(r["menz_response"]) - float(r["predicted_response"])) ** 2 for r in rows) / len(rows))


def nlpd(rows: list[dict[str, str]], prediction: str = "predicted_response", variance: str = "predictive_variance") -> float:
    terms = []
    for row in rows:
        y = float(row["menz_response"])
        mu = float(row[prediction])
        var = float(row[variance])
        if var <= 0:
            raise AssertionError(f"Non-positive predictive variance: {var}")
        terms.append(0.5 * (math.log(2.0 * math.pi * var) + (y - mu) ** 2 / var))
    return sum(terms) / len(terms)


def coverage(rows: list[dict[str, str]]) -> float:
    covered = 0
    for row in rows:
        y = float(row["menz_response"])
        lower = float(row["prediction_interval_lower_95"])
        upper = float(row["prediction_interval_upper_95"])
        covered += lower <= y <= upper
    return covered / len(rows)


def q2(rows: list[dict[str, str]]) -> float:
    residual = sum((float(r["menz_response"]) - float(r["predicted_response"])) ** 2 for r in rows)
    null = sum((float(r["menz_response"]) - float(r["null_prediction"])) ** 2 for r in rows)
    if null <= 0:
        raise AssertionError("Null-model sum of squares is not positive")
    return 1.0 - residual / null


def verify_lofo() -> None:
    print("\n[1/5] Nested leave-one-frequency-out predictions")
    rows = read_csv("results/nested_lofo/lofo_predictions.csv")
    summary = read_json("results/nested_lofo/nested_validation_summary.json")["lofo"]
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["held_out_frequency_mhz"]].append(row)

    fold_summaries = {str(f["held_out_frequency_mhz"]): f for f in summary["folds"]}
    for frequency in ("43", "15", "1.9"):
        subset = grouped[frequency]
        expected = fold_summaries[frequency]
        close(q2(subset), float(expected["q2_lofo"]), f"{frequency} MHz Q2")
        close(rmse(subset), float(expected["rmse"]), f"{frequency} MHz RMSE")
        close(nlpd(subset), float(expected["held_out_nlpd"]), f"{frequency} MHz NLPD")
        close(nlpd(subset, "null_prediction", "null_predictive_variance"), float(expected["null_held_out_nlpd"]), f"{frequency} MHz null NLPD")
        close(coverage(subset), float(expected["prediction_interval_coverage_95"]), f"{frequency} MHz 95% coverage")

    overall = summary["overall"]
    overall_nlpd = nlpd(rows)
    overall_null_nlpd = nlpd(rows, "null_prediction", "null_predictive_variance")
    close(q2(rows), float(overall["q2_lofo"]), "Overall Q2")
    close(rmse(rows), float(overall["rmse"]), "Overall RMSE")
    close(overall_nlpd, float(overall["nlpd"]), "Overall NLPD")
    close(overall_null_nlpd, float(overall["null_nlpd"]), "Overall null NLPD")
    close(overall_nlpd - overall_null_nlpd, float(overall["delta_nlpd_model_minus_null"]), "Overall delta NLPD")
    expected_coverage = sum(float(f["prediction_interval_coverage_95"]) * int(f["n_held_out_points"]) for f in summary["folds"]) / sum(int(f["n_held_out_points"]) for f in summary["folds"])
    close(coverage(rows), expected_coverage, "Overall 95% coverage")


def verify_monte_carlo() -> None:
    print("\n[2/5] Monte Carlo stability")
    rows = read_csv("results/monte_carlo_stability/s2_seed_stability.csv")
    summary = read_json("results/monte_carlo_stability/s2_summary.json")
    nlpd_values = [float(r["nlpd"]) for r in rows]
    rmse_values = [float(r["rmse"]) for r in rows]
    close(statistics.mean(nlpd_values), float(summary["nlpd_mean"]), "Monte Carlo NLPD mean")
    close(statistics.stdev(nlpd_values), float(summary["nlpd_sd"]), "Monte Carlo NLPD sample SD")
    close(statistics.mean(rmse_values), float(summary["rmse_mean"]), "Monte Carlo RMSE mean")
    close(statistics.stdev(rmse_values), float(summary["rmse_sd"]), "Monte Carlo RMSE sample SD")


def grouped_mechanisms(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row["mechanism_id"]].append(row)
    return groups


def verify_k_ablation() -> None:
    print("\n[3/5] K-like inhibitory surrogate ablation")
    rows = read_csv("results/k_like_ablation/s3_predictions.csv")
    groups = grouped_mechanisms(rows)
    summary = read_json("results/k_like_ablation/s3_summary.json")
    primary_id = summary["k_on"]["mechanism_id"]
    off_id = summary["k_off"]["mechanism_id"]
    primary_nlpd = nlpd(groups[primary_id])
    off_nlpd = nlpd(groups[off_id])
    close(primary_nlpd, float(summary["k_on"]["nlpd"]), "K-ON NLPD")
    close(off_nlpd, float(summary["k_off"]["nlpd"]), "K-OFF NLPD")
    close(off_nlpd - primary_nlpd, float(summary["delta_nlpd_k_off_minus_k_on"]), "K-OFF minus K-ON delta NLPD")
    for frequency, expected in summary["per_frequency_delta_nlpd_k_off_minus_k_on"].items():
        on_rows = [r for r in groups[primary_id] if r["frequency_mhz"] == frequency]
        off_rows = [r for r in groups[off_id] if r["frequency_mhz"] == frequency]
        close(nlpd(off_rows) - nlpd(on_rows), float(expected), f"{frequency} MHz K-ablation delta NLPD")


def verify_mechanisms() -> None:
    print("\n[4/5] Mechanism comparator")
    rows = read_csv("results/mechanism_comparison/mechanism_predictions.csv")
    groups = grouped_mechanisms(rows)
    summary = read_json("results/mechanism_comparison/s4_summary.json")
    expected_by_id = {item["mechanism_id"]: item for item in summary["mechanisms"]}
    primary_id = "hh_nested_selected_primary"
    primary_nlpd = nlpd(groups[primary_id])
    for mechanism_id, subset in sorted(groups.items()):
        expected = expected_by_id[mechanism_id]
        calculated_nlpd = nlpd(subset)
        close(calculated_nlpd, float(expected["nlpd"]), f"{mechanism_id} NLPD")
        close(rmse(subset), float(expected["rmse"]), f"{mechanism_id} RMSE")
        close(calculated_nlpd - primary_nlpd, float(expected["delta_nlpd_vs_primary"]), f"{mechanism_id} delta NLPD vs primary")


def verify_fig2() -> None:
    print("\n[5/5] Figure 2 displacement-response association")
    rows = read_csv("results/fig2_association/model_curve.csv")
    expected = read_json("results/fig2_association/metrics.json")
    x = [float(r["displacement_um"]) for r in rows]
    y = [float(r["norm_rate_menz"]) for r in rows]
    x0 = float(expected["x0_um"])
    k = float(expected["k"])
    x_inh = float(expected["x_inh_um"])
    # metrics.json reports R2 for the fitted model before the separate
    # display-only normalisation used in model_curve.csv.
    fitted = [1.0 / (1.0 + math.exp(-k * (value - x0))) * math.exp(-value / x_inh) for value in x]
    mean_y = statistics.mean(y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, fitted))
    ss_tot = sum((a - mean_y) ** 2 for a in y)
    r2 = 1.0 - ss_res / ss_tot
    close(r2, float(expected["r2_fit"]), "Figure 2 R2", rtol=1e-6, atol=1e-6)


def main() -> int:
    try:
        verify_lofo()
        verify_monte_carlo()
        verify_k_ablation()
        verify_mechanisms()
        verify_fig2()
    except (AssertionError, KeyError, ValueError, OSError) as exc:
        print(f"\nCHECK FAILED: {exc}", file=sys.stderr)
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


