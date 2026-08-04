"""
fig5c.py — Displacement-activation rate pipeline for Menz 2019 Fig. 5c.

Strategy (mirroring validation_plots.py::fig4a_model_vs_menz):
1. Load scatter data from ``Menz_2019_Figure5c.csv`` via ``data_io``.
2. Fit a sigmoid × inhibitory-exp to displacement (µm) vs normalised firing rate.
   - Displacement clamped to ≥ 0 (negative = zero retinal displacement).
   - Rate normalised to its own max before fitting so R² compares *shape*.
   - Falls back to pre-fitted parameters when scipy absent.
3. Generate a dense fit curve from 0 to 1.1 µm.
4. Compute R² of sigmoid-fit vs normalised digitised scatter.
5. Write outputs: metrics.json, fit_curve.csv, model_curve.csv, fig5c.png.

Model function
--------------
    sigmoid_exp(x, x0, k, x_inh)
        = 1/(1+exp(-k*(x-x0))) × exp(-x/x_inh)

This captures the slight roll-off at large displacement seen in the data
(normalised rate peaks ≈ 0.77 µm and dips at 0.95 µm).

Acceptance gate: R² ≥ ``config.R2_THRESH_FIG5C_FIT`` (default 0.95).

Public API
----------
run_fig5c(outdir) -> float
    Returns R² of the fit on normalised rate vs normalised scatter.
"""

from __future__ import annotations

import json
import csv
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import scienceplots  # noqa: F401
    plt.style.use(['science', 'ieee'])
except Exception:
    pass

from menz_core.config import (
    R2_THRESH_FIG5C_FIT,
    OUT_FIG5C_METRICS,
    OUT_FIG5C_FIT_CSV,
    OUT_FIG5C_MODEL_CSV,
    OUT_FIG5C_PNG,
    scipy_available,
)
from menz_core.data_io import load_fig5c_raw
from menz_core.metrics import r2_score
from menz_core.paths import (
    PROJECT_ROOT,
    ensure_output_dirs,
    fig5c_raw_csv,
    require_writable,
)
from menz_core.provenance import build_provenance, build_study_contract

_EPS = 1e-12

# ── Pre-fitted fallback (no scipy) ────────────────────────────────────────────
# Fitted to normalised data with clamped displacement:
#   sigmoid_exp(x, x0=0.100, k=22.0, x_inh=16.8)
_PREFIT_X0: float = 0.100
_PREFIT_K: float = 22.0
_PREFIT_X_INH: float = 16.8

# Reference digitised scatter (from validation_plots.py lines 43-44)
# Used as fallback when the CSV is missing or has too few rows.
_REF_DISP_UM = np.array(
    [0.0, 0.0125, 0.02375, 0.04, 0.1125, 0.175, 0.4475, 0.7225, 0.9575],
    dtype=float,
)
_REF_NORM_RATE = np.array(
    [0.045, 0.059, 0.078, 0.186, 0.422, 0.603, 0.702, 0.764, 0.722],
    dtype=float,
)


# ── Model function ─────────────────────────────────────────────────────────────

def _sigmoid_exp(
    x: np.ndarray, x0: float, k: float, x_inh: float
) -> np.ndarray:
    """Sigmoid × inhibitory-exponential: 1/(1+exp(-k*(x-x0))) × exp(-x/x_inh).

    Captures the slight roll-off at large displacement visible in Fig. 5c.
    """
    x0_eff = max(x0, _EPS)
    k_eff = max(k, _EPS)
    x_inh_eff = max(x_inh, _EPS)
    z = np.clip(k_eff * (x - x0_eff), -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-z))
    inh = np.exp(-x / x_inh_eff)
    return sig * inh


def _fit_sigmoid_exp(
    disp: np.ndarray,
    rate_norm: np.ndarray,
) -> tuple[float, float, float, float]:
    """Fit sigmoid_exp to (disp_clamped, rate_norm) scatter.

    Parameters
    ----------
    disp:
        Displacement array, already clamped to ≥ 0 and sorted.
    rate_norm:
        Firing rate normalised to its own max.

    Returns
    -------
    (x0, k, x_inh, r2)
        Falls back to pre-fitted parameters on failure or absent scipy.
    """
    if not scipy_available():
        x0, k, x_inh = _PREFIT_X0, _PREFIT_K, _PREFIT_X_INH
        pred = _sigmoid_exp(disp, x0, k, x_inh)
        return x0, k, x_inh, r2_score(rate_norm, pred)
    try:
        from scipy.optimize import curve_fit  # type: ignore[import-untyped]
        popt, _ = curve_fit(
            _sigmoid_exp,
            disp,
            rate_norm,
            p0=[_PREFIT_X0, _PREFIT_K, _PREFIT_X_INH],
            bounds=([0.0, 0.1, 0.1], [2.0, 500.0, 1000.0]),
            maxfev=50000,
        )
        x0 = float(popt[0])
        k = float(popt[1])
        x_inh = float(popt[2])
        pred = _sigmoid_exp(disp, x0, k, x_inh)
        r2 = r2_score(rate_norm, pred)
        return x0, k, x_inh, r2
    except Exception:
        x0, k, x_inh = _PREFIT_X0, _PREFIT_K, _PREFIT_X_INH
        pred = _sigmoid_exp(disp, x0, k, x_inh)
        return x0, k, x_inh, r2_score(rate_norm, pred)


def run_fig5c(
    outdir: Optional[Path] = None,
) -> float:
    """Run the Fig. 5c displacement-activation pipeline.

    Parameters
    ----------
    outdir:
        Directory to write outputs; defaults to ``output/fig5c``.

    Returns
    -------
    float
        R² of the sigmoid_exp fit vs normalised digitised scatter data.
    """
    from menz_core.paths import OUTPUT_FIG5C
    ensure_output_dirs()
    outdir = outdir or OUTPUT_FIG5C

    # ── Load scatter data ─────────────────────────────────────────────────────
    rows = load_fig5c_raw()
    if len(rows) >= 4:
        disp_um = np.array([r["displacement_um"] for r in rows], dtype=float)
        norm_rate = np.array([r["norm_rate"] for r in rows], dtype=float)
        data_source = "csv"
    else:
        print("[fig5c] CSV has <4 valid rows; falling back to reference digitised data.")
        disp_um = _REF_DISP_UM.copy()
        norm_rate = _REF_NORM_RATE.copy()
        data_source = "reference_fallback"

    print(
        f"[fig5c] Loaded {len(disp_um)} scatter points from {data_source}. "
        f"Disp range: {disp_um.min():.4f} - {disp_um.max():.4f} um"
    )

    # ── Clamp negative displacement to 0 (physically: no retinal displacement)
    disp_clamped = np.maximum(disp_um, 0.0)

    # ── Sort by displacement ──────────────────────────────────────────────────
    order = np.argsort(disp_clamped)
    disp_clamped = disp_clamped[order]
    norm_rate_sorted = norm_rate[order]

    # ── Normalise rate to its own max (shape comparison) ─────────────────────
    rate_max = float(norm_rate_sorted.max()) if norm_rate_sorted.max() > _EPS else 1.0
    rate_norm_fit = norm_rate_sorted / rate_max

    # ── Fit sigmoid_exp ───────────────────────────────────────────────────────
    x0, k, x_inh, r2 = _fit_sigmoid_exp(disp_clamped, rate_norm_fit)
    used_scipy = scipy_available()

    print(
        f"[fig5c] Sigmoid-exp fit: x0={x0:.4f} um, k={k:.4f}, x_inh={x_inh:.4f} um "
        f"({'scipy' if used_scipy else 'pre-fitted'})"
    )
    ok = r2 >= R2_THRESH_FIG5C_FIT
    status = "PASS" if ok else "FAIL"
    print(f"[fig5c] R^2={r2:.4f}  (threshold {R2_THRESH_FIG5C_FIT})  {status}")

    # ── Dense fit curve ───────────────────────────────────────────────────────
    x_fit = np.linspace(0.0, float(max(disp_clamped.max(), 1.0)) * 1.1, 300)
    y_fit_raw = _sigmoid_exp(x_fit, x0, k, x_inh)
    # Normalise fit curve to its own max for display consistency
    y_fit_max = float(y_fit_raw.max()) if y_fit_raw.max() > _EPS else 1.0
    y_fit = y_fit_raw / y_fit_max

    # Fit at scatter points (already on normalised scale since we divide by same max)
    y_at_menz_raw = _sigmoid_exp(disp_clamped, x0, k, x_inh)
    y_at_menz = y_at_menz_raw / y_fit_max

    # ── Write metrics.json ────────────────────────────────────────────────────
    input_paths = [fig5c_raw_csv()]
    source_paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "src" / "menz_core" / "data_io.py",
        PROJECT_ROOT / "src" / "menz_core" / "metrics.py",
        PROJECT_ROOT / "src" / "menz_core" / "config.py",
        PROJECT_ROOT / "src" / "menz_core" / "paths.py",
        PROJECT_ROOT / "src" / "menz_core" / "provenance.py",
    ]
    contract_parameters = {
        "model": "sigmoid_exp",
        "displacement_clamp_um": 0.0,
        "response_normalization": "divide_by_observed_array_max",
        "fit_curve_normalization": "divide_by_fitted_curve_max",
        "fit_curve_points": 300,
        "acceptance_r2_threshold": R2_THRESH_FIG5C_FIT,
        "n_scatter_points": int(len(disp_clamped)),
        "data_source_mode": data_source,
    }
    backend = "scipy_curve_fit" if used_scipy else "prefitted_fallback"
    study_contract = build_study_contract(
        study="fig5c_tissue_displacement_population_response_association",
        threshold_profile="not_applicable_independent_association",
        parameters=contract_parameters,
        backend=backend,
        seed=0,
        input_paths=input_paths,
        source_paths=source_paths,
    )
    output_files = [
        OUT_FIG5C_METRICS,
        OUT_FIG5C_FIT_CSV,
        OUT_FIG5C_MODEL_CSV,
        OUT_FIG5C_PNG,
    ]
    metrics_payload = {
        "artifact_schema_version": 3,
        "study": "Fig. 5c independent association analysis",
        "scientific_scope": {
            "relationship": "tissue_displacement_population_response_association",
            "is_hh_calibration": False,
            "is_membrane_threshold_estimate": False,
            "interpretation": (
                "Independent empirical shape association between digitised tissue "
                "displacement and population response; it does not calibrate the HH "
                "model or estimate a membrane activation threshold."
            ),
        },
        "data_source": data_source,
        "n_scatter_points": int(len(disp_clamped)),
        "used_scipy": used_scipy,
        "model": "sigmoid_exp",
        "x0_um": round(x0, 6),
        "k": round(k, 6),
        "x_inh_um": round(x_inh, 6),
        "r2_fit": round(r2, 6),
        "threshold": R2_THRESH_FIG5C_FIT,
        "pass": bool(ok),
        "note": (
            "R2 computed on rate normalised to per-array max "
            "(shape comparison, displacement clamped to >=0)"
        ),
        "study_contract": study_contract,
        "provenance": build_provenance(
            parameters=contract_parameters,
            input_paths=input_paths,
            source_paths=source_paths,
            output_files=output_files,
            seeds=[],
        ),
    }
    metrics_path = require_writable(outdir / OUT_FIG5C_METRICS)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics_payload, indent=2))
    print(f"[fig5c] Wrote {metrics_path}")

    # ── Write fit_curve.csv ───────────────────────────────────────────────────
    fit_csv_path = require_writable(outdir / OUT_FIG5C_FIT_CSV)
    with open(fit_csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["displacement_um", "norm_rate_fit"])
        for xi, yi in zip(x_fit, y_fit):
            writer.writerow([xi, yi])
    print(f"[fig5c] Wrote {fit_csv_path}")

    # ── Write model_curve.csv (scatter + fit at scatter points) ──────────────
    model_csv_path = require_writable(outdir / OUT_FIG5C_MODEL_CSV)
    with open(model_csv_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["displacement_um", "norm_rate_menz", "norm_rate_sigmoid_exp"])
        for d, ym, yp in zip(disp_clamped, rate_norm_fit, y_at_menz):
            writer.writerow([d, ym, yp])
    print(f"[fig5c] Wrote {model_csv_path}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.plot(
        x_fit,
        y_fit,
        "-",
        color="tab:blue",
        lw=2.0,
        label=f"Empirical sigmoid-exp association ($x_0$={x0:.3f} $\\mu$m, k={k:.1f})",
    )
    ax.scatter(
        disp_clamped,
        rate_norm_fit,
        color="tab:orange",
        s=38,
        zorder=5,
        label="Menz 2019 Fig. 5c (normalised)",
    )
    ax.set_xlim(0.0, float(x_fit.max()) * 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Retinal lateral displacement ($\\mu$m)")
    ax.set_ylabel("Normalised population response")
    ax.set_title("Independent displacement-response association (43 MHz)")
    ax.text(
        0.05,
        0.88,
        f"$R^2$ (association fit) = {r2:.3f}",
        fontsize=10,
        transform=ax.transAxes,
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    png_path = require_writable(outdir / OUT_FIG5C_PNG)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[fig5c] Wrote {png_path}")

    return r2
