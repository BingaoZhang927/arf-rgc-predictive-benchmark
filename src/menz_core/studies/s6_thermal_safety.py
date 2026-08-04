"""S6 deterministic thermal/mechanical screening for the Menz protocol.

The calculation is an engineering screen built from pressure, MI, duty-cycle
averaging, and a single-pulse adiabatic temperature-rise upper bound.  It is
not a regulatory clearance, a clinical safety claim, or a replacement for a
validated bioheat model and ocular safety assessment.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import scienceplots  # noqa: F401
except ImportError:  # pragma: no cover - optional plotting style
    scienceplots = None  # type: ignore[assignment]

from menz_core.acoustics import (
    alpha_Np_m,
    alpha_db_cm,
    intensity_to_pressure,
    ispta_from_isppa,
    mechanical_index,
)
from menz_core.config import TISSUE_C_M_S, TISSUE_RHO_KG_M3
from menz_core.paths import OUTPUT_DIR, PROJECT_ROOT, require_writable
from menz_core.provenance import build_provenance, build_study_contract

DEFAULT_OUTDIR = OUTPUT_DIR / "s6_thermal_safety"
REPORT_NAME = "s6_safety_report.json"
FIGURE_NAME = "fig_s6_thermal_safety.png"

PULSE_DURATION_S = 0.100
ASSUMED_DUTY_CYCLE_1PCT = 0.01
ASSUMED_DUTY_CYCLE_10PCT = 0.10
CP_J_KG_K = 3600.0

# Reference values used only as screening comparators.
FDA_MI_LIMIT = 1.9
FDA_ISPTA_LIMIT_W_CM2 = 0.72
THERMAL_DELTA_T_LIMIT = 1.0
OPHTHALMIC_MI_LIMIT = 0.23
OPHTHALMIC_ISPTA_LIMIT_W_CM2 = 0.05
OPHTHALMIC_TI_LIMIT = 1.0

FREQS_MHZ = [1.9, 15.0, 43.0]
FREQ_LABELS = {1.9: "1.9 MHz", 15.0: "15 MHz", 43.0: "43 MHz"}
COLORS = {1.9: "#4575b4", 15.0: "#fc8d59", 43.0: "#d73027"}
MENZ_ISPPA_RANGE = {
    43.0: (0.060, 66.62),
    15.0: (0.164, 41.73),
    1.9: (11.12, 120.05),
}
ISPPA_KEY_POINTS = {
    43.0: {"min": 0.060, "ec50": 5.0, "max": 66.62},
    15.0: {"min": 0.164, "ec50": 4.0, "max": 41.73},
    1.9: {"min": 11.12, "ec50": 50.0, "max": 120.05},
}


def delta_T_adiabatic(
    isppa_W_cm2: float,
    freq_mhz: float,
    pulse_s: float = PULSE_DURATION_S,
) -> float:
    """Return the no-diffusion single-pulse adiabatic rise in degrees C."""
    alpha = alpha_Np_m(freq_mhz)
    intensity_W_m2 = isppa_W_cm2 * 1e4
    return (
        2.0 * alpha * intensity_W_m2 * pulse_s
        / (TISSUE_RHO_KG_M3 * CP_J_KG_K)
    )


def safety_metrics(isppa_W_cm2: float, freq_mhz: float) -> dict[str, float | bool]:
    """Calculate screening metrics for one intensity-frequency pair."""
    pnp_mpa = intensity_to_pressure(isppa_W_cm2)
    mi = mechanical_index(pnp_mpa, freq_mhz)
    ispta_1pct = ispta_from_isppa(isppa_W_cm2, ASSUMED_DUTY_CYCLE_1PCT)
    ispta_10pct = ispta_from_isppa(isppa_W_cm2, ASSUMED_DUTY_CYCLE_10PCT)
    delta_t = delta_T_adiabatic(isppa_W_cm2, freq_mhz)
    return {
        "isppa_W_cm2": isppa_W_cm2,
        "pnp_MPa": pnp_mpa,
        "MI": mi,
        "MI_pass": mi < FDA_MI_LIMIT,
        "MI_ophthalmic_pass": mi < OPHTHALMIC_MI_LIMIT,
        "ISPTA_assumed_1pct_W_cm2": ispta_1pct,
        "ISPTA_assumed_10pct_W_cm2": ispta_10pct,
        "ISPTA_assumed_1pct_general_reference_pass": ispta_1pct < FDA_ISPTA_LIMIT_W_CM2,
        "ISPTA_assumed_10pct_general_reference_pass": ispta_10pct < FDA_ISPTA_LIMIT_W_CM2,
        "ISPTA_assumed_1pct_ophthalmic_reference_pass": (
            ispta_1pct < OPHTHALMIC_ISPTA_LIMIT_W_CM2
        ),
        "ISPTA_assumed_10pct_ophthalmic_reference_pass": (
            ispta_10pct < OPHTHALMIC_ISPTA_LIMIT_W_CM2
        ),
        "delta_T_C": delta_t,
        "delta_T_pass": delta_t < THERMAL_DELTA_T_LIMIT,
    }


def _first_exceedance(
    freq_mhz: float,
    metric_key: str,
    pass_key: str,
) -> float | None:
    lo, hi = MENZ_ISPPA_RANGE[freq_mhz]
    for value in np.logspace(math.log10(lo), math.log10(hi * 2.0), 500):
        metrics = safety_metrics(float(value), freq_mhz)
        if not bool(metrics[pass_key]):
            return float(value)
    return None


def build_report() -> dict[str, Any]:
    """Build the numerical report without writing files or printing."""
    report: dict[str, Any] = {
        "study": "S6 thermal and mechanical screening estimate",
        "scientific_scope": {
            "analysis_type": "thermal_mechanical_screening_estimate",
            "is_regulatory_clearance": False,
            "is_clinical_safety_claim": False,
            "duty_cycle_status": (
                "hypothetical_scenarios_unless_protocol_timing_is_verified"
            ),
            "limitations": [
                "Adiabatic temperature rise omits heat diffusion and perfusion.",
                "Thermal Index is not calculated.",
                "The 1% and 10% duty cycles are hypothetical scenarios unless the "
                "experimental repeat timing is independently verified.",
                "Reference comparisons do not establish ocular or regulatory clearance.",
            ],
        },
        "protocol": {
            "pulse_duration_s": PULSE_DURATION_S,
            "assumed_duty_cycle_1pct": ASSUMED_DUTY_CYCLE_1PCT,
            "assumed_duty_cycle_10pct": ASSUMED_DUTY_CYCLE_10PCT,
            "duty_cycle_note": (
                "Hypothetical scenarios; not inferred from verified experimental "
                "repeat timing."
            ),
            "tissue_rho_kg_m3": TISSUE_RHO_KG_M3,
            "tissue_c_m_s": TISSUE_C_M_S,
            "tissue_cp_J_kg_K": CP_J_KG_K,
            "note": "Ex vivo retina/ACSF screening assumptions; no perfusion model.",
        },
        "limits": {
            "FDA_MI": FDA_MI_LIMIT,
            "FDA_ISPTA_W_cm2": FDA_ISPTA_LIMIT_W_CM2,
            "NCRP_delta_T_C": THERMAL_DELTA_T_LIMIT,
            "ophthalmic_MI_reference": OPHTHALMIC_MI_LIMIT,
            "ophthalmic_ISPTA_W_cm2_reference": OPHTHALMIC_ISPTA_LIMIT_W_CM2,
            "ophthalmic_TI_reference": OPHTHALMIC_TI_LIMIT,
            "reference_note": (
                "Values are screening comparators only and are not evidence of "
                "regulatory or ocular safety clearance."
            ),
        },
        "frequencies": {},
    }

    for freq in FREQS_MHZ:
        entry: dict[str, Any] = {
            "freq_mhz": freq,
            "alpha_dB_cm": alpha_db_cm(freq),
            "alpha_Np_m": alpha_Np_m(freq),
            "isppa_range_W_cm2": list(MENZ_ISPPA_RANGE[freq]),
            "key_points": {
                label: safety_metrics(isppa, freq)
                for label, isppa in ISPPA_KEY_POINTS[freq].items()
            },
            "mi_exceeds_1p9_at_isppa": _first_exceedance(freq, "MI", "MI_pass"),
            "ispta_assumed_1pct_exceeds_general_reference_at_isppa": _first_exceedance(
                freq,
                "ISPTA_assumed_1pct_W_cm2",
                "ISPTA_assumed_1pct_general_reference_pass",
            ),
            "ispta_assumed_10pct_exceeds_general_reference_at_isppa": _first_exceedance(
                freq,
                "ISPTA_assumed_10pct_W_cm2",
                "ISPTA_assumed_10pct_general_reference_pass",
            ),
            "delta_T_exceeds_1C_at_isppa": _first_exceedance(
                freq, "delta_T_C", "delta_T_pass"
            ),
        }
        report["frequencies"][str(freq)] = entry

    freq_reports = list(report["frequencies"].values())
    all_mi = all(x["key_points"]["max"]["MI_pass"] for x in freq_reports)
    all_1pct = all(
        x["key_points"]["max"]["ISPTA_assumed_1pct_general_reference_pass"]
        for x in freq_reports
    )
    all_10pct = all(
        x["key_points"]["max"]["ISPTA_assumed_10pct_general_reference_pass"]
        for x in freq_reports
    )
    all_oph_mi = all(
        x["key_points"]["ec50"]["MI_ophthalmic_pass"] for x in freq_reports
    )
    all_oph_ispta = all(
        x["key_points"]["ec50"]["ISPTA_assumed_1pct_ophthalmic_reference_pass"]
        for x in freq_reports
    )

    report["summary"] = {
        "MI_all_pass_at_max_ISPPA": all_mi,
        "ISPTA_assumed_1pct_all_below_general_reference_at_max_ISPPA": all_1pct,
        "ISPTA_assumed_10pct_all_below_general_reference_at_max_ISPPA": all_10pct,
        "ophthalmic_MI_all_pass_at_EC50": all_oph_mi,
        "ophthalmic_ISPTA_assumed_1pct_all_pass_at_EC50": all_oph_ispta,
        "notes": [
            "All pass/fail fields are screening comparisons, not clearance decisions.",
            "ISPTA uses hypothetical 1% and 10% duty-cycle scenarios.",
            "Delta T is a no-diffusion, no-perfusion single-pulse estimate.",
        ],
    }
    report["general_diagnostic_screen"] = {
        "MI_all_pass_at_max_ISPPA": all_mi,
        "ISPTA_assumed_1pct_all_below_reference_at_max_ISPPA": all_1pct,
        "ISPTA_assumed_10pct_all_below_reference_at_max_ISPPA": all_10pct,
        "delta_T_adiabatic_screen": "single-pulse upper bound; no diffusion or perfusion",
        "context": "ex vivo protocol screen; not a clinical translation claim",
    }
    report["ophthalmic_reference_screen"] = {
        "MI_reference": OPHTHALMIC_MI_LIMIT,
        "ISPTA_W_cm2_reference": OPHTHALMIC_ISPTA_LIMIT_W_CM2,
        "TI_reference": OPHTHALMIC_TI_LIMIT,
        "MI_all_pass_at_EC50": all_oph_mi,
        "ISPTA_assumed_1pct_all_below_reference_at_EC50": all_oph_ispta,
        "context": "translation-screening references only; TI was not computed",
    }
    report["not_regulatory_clearance"] = True
    return report


_RC = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
}


def make_figure(report: dict[str, Any], outdir: Path) -> Path:
    """Write the three-panel screening figure and return its path."""
    style = ["science", "no-latex"] if scienceplots is not None else "default"
    with plt.style.context(style), plt.rc_context(_RC):
        fig, (ax_mi, ax_ispta, ax_dt) = plt.subplots(1, 3, figsize=(8.5, 3.2))
        for freq in FREQS_MHZ:
            lo, hi = MENZ_ISPPA_RANGE[freq]
            isppa = np.logspace(math.log10(lo), math.log10(hi * 1.5), 400)
            color = COLORS[freq]
            label = FREQ_LABELS[freq]
            mi_values = [mechanical_index(intensity_to_pressure(float(x)), freq) for x in isppa]
            ax_mi.plot(isppa, mi_values, color=color, lw=1.4, label=label)
            ax_mi.scatter([hi], [safety_metrics(hi, freq)["MI"]], color=color, marker="x")
            ax_ispta.scatter(
                [hi],
                [hi * ASSUMED_DUTY_CYCLE_1PCT],
                color=color,
                marker="x",
            )
            delta_values = [delta_T_adiabatic(float(x), freq) for x in isppa]
            ax_dt.plot(isppa, delta_values, color=color, lw=1.4)
            ax_dt.scatter([hi], [delta_T_adiabatic(hi, freq)], color=color, marker="x")

        ax_mi.axhline(FDA_MI_LIMIT, color="#333333", ls="--", lw=1.0)
        scenario_isppa = np.logspace(-2, math.log10(200.0), 400)
        ax_ispta.plot(
            scenario_isppa,
            scenario_isppa * ASSUMED_DUTY_CYCLE_1PCT,
            color="#333333",
            lw=1.4,
            label="assumed 1% duty",
        )
        ax_ispta.plot(
            scenario_isppa,
            scenario_isppa * ASSUMED_DUTY_CYCLE_10PCT,
            color="#777777",
            lw=1.2,
            ls=":",
            label="assumed 10% duty",
        )
        ax_ispta.axhline(FDA_ISPTA_LIMIT_W_CM2, color="#333333", ls="--", lw=1.0)
        ax_dt.axhline(THERMAL_DELTA_T_LIMIT, color="#333333", ls="--", lw=1.0)
        for ax in (ax_mi, ax_ispta, ax_dt):
            ax.set_xscale("log")
            ax.set_xlabel(r"$I_{\mathrm{SPPA}}$ (W/cm$^2$)", fontsize=8)
        ax_ispta.set_yscale("log")
        ax_mi.set_ylabel("Mechanical Index", fontsize=8)
        ax_ispta.set_ylabel(r"$I_{\mathrm{SPTA}}$ (W/cm$^2$)", fontsize=8)
        ax_dt.set_ylabel(r"$\Delta T$ ($^\circ$C, adiabatic)", fontsize=8)
        ax_mi.set_title("MI screening", fontsize=9)
        ax_ispta.set_title("Hypothetical duty-cycle scenarios", fontsize=9)
        ax_dt.set_title("100 ms adiabatic rise", fontsize=9)
        ax_mi.legend(fontsize=6.5)
        ax_ispta.legend(fontsize=6.0)
        fig.suptitle("Menz protocol engineering screen (not regulatory clearance)", fontsize=9)
        fig.tight_layout(w_pad=1.2)
        path = require_writable(outdir / FIGURE_NAME)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return path


def _contract_parameters() -> dict[str, Any]:
    return {
        "protocol": {
            "pulse_duration_s": PULSE_DURATION_S,
            "assumed_duty_cycle_1pct": ASSUMED_DUTY_CYCLE_1PCT,
            "assumed_duty_cycle_10pct": ASSUMED_DUTY_CYCLE_10PCT,
            "scenario_status": (
                "hypothetical_unless_experimental_repeat_timing_is_verified"
            ),
            "cp_J_kg_K": CP_J_KG_K,
        },
        "frequency_mhz": FREQS_MHZ,
        "isppa_ranges_W_cm2": {
            str(key): list(value) for key, value in MENZ_ISPPA_RANGE.items()
        },
        "isppa_key_points_W_cm2": {
            str(key): value for key, value in ISPPA_KEY_POINTS.items()
        },
        "screening_references": {
            "MI": FDA_MI_LIMIT,
            "ISPTA_W_cm2": FDA_ISPTA_LIMIT_W_CM2,
            "delta_T_C": THERMAL_DELTA_T_LIMIT,
            "ophthalmic_MI": OPHTHALMIC_MI_LIMIT,
            "ophthalmic_ISPTA_W_cm2": OPHTHALMIC_ISPTA_LIMIT_W_CM2,
            "ophthalmic_TI_not_computed": OPHTHALMIC_TI_LIMIT,
        },
        "thermal_model": "single_pulse_adiabatic_no_diffusion_no_perfusion",
    }


def run_s6(outdir: Path = DEFAULT_OUTDIR, *, print_to_console: bool = True) -> dict[str, Any]:
    """Run S6, write JSON/PNG artifacts, and return the saved report."""
    outdir = Path(outdir)
    require_writable(outdir / REPORT_NAME).parent.mkdir(parents=True, exist_ok=True)
    report = build_report()
    parameters = _contract_parameters()
    source_paths = [
        Path(__file__).resolve(),
        PROJECT_ROOT / "src" / "menz_core" / "acoustics.py",
        PROJECT_ROOT / "src" / "menz_core" / "config.py",
        PROJECT_ROOT / "src" / "menz_core" / "paths.py",
        PROJECT_ROOT / "src" / "menz_core" / "provenance.py",
    ]
    report["artifact_schema_version"] = 4
    report["study_contract"] = build_study_contract(
        study="s6_thermal_mechanical_screening",
        threshold_profile="not_applicable_safety_screen",
        parameters=parameters,
        backend="deterministic_numpy",
        seed=0,
        input_paths=[],
        source_paths=source_paths,
    )
    report["provenance"] = build_provenance(
        parameters=parameters,
        input_paths=[],
        source_paths=source_paths,
        output_files=[REPORT_NAME, FIGURE_NAME],
        seeds=[],
    )
    report_path = require_writable(outdir / REPORT_NAME)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    figure_path = make_figure(report, outdir)
    if print_to_console:
        print_report(report)
        print(f"Wrote {report_path}")
        print(f"Wrote {figure_path}")
    return report


def print_report(report: dict[str, Any]) -> None:
    """Print a concise numerical screening summary."""
    print("S6 THERMAL/MECHANICAL SCREEN (NOT REGULATORY CLEARANCE)")
    for freq in FREQS_MHZ:
        maximum = report["frequencies"][str(freq)]["key_points"]["max"]
        print(
            f"{freq:4.1f} MHz max: MI={maximum['MI']:.4f}, "
            f"ISPTA(assumed 1%)={maximum['ISPTA_assumed_1pct_W_cm2']:.4f} W/cm2, "
            f"adiabatic dT={maximum['delta_T_C']:.4f} C"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Output directory under results/ (default: {DEFAULT_OUTDIR})",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress report printing")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_s6(args.outdir, print_to_console=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
