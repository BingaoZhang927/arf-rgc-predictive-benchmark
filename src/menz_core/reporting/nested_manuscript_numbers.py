"""Fail-closed aggregation of nested-validation manuscript numbers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from menz_core.paths import OUTPUT_DIR, PROJECT_ROOT, require_writable
from menz_core.provenance import (
    build_provenance,
    file_sha256,
    source_digest_matches,
    stable_fingerprint,
    write_json,
)
from menz_core.studies.nested_downstream import (
    DOWNSTREAM_SOURCE_PATHS,
    S2_OUTPUT_FILES,
    S3_OUTPUT_FILES,
    S4_OUTPUT_FILES,
)


DEFAULT_NESTED = OUTPUT_DIR / "nested_predictive_validation_v1" / "nested_validation_summary.json"
DEFAULT_S2 = OUTPUT_DIR / "s2_monte_carlo_nested_v1" / "s2_summary.json"
DEFAULT_S3 = OUTPUT_DIR / "s3_k_ablation_nested_v1" / "s3_summary.json"
DEFAULT_S4 = OUTPUT_DIR / "s4_model_comparison_nested_v1" / "s4_summary.json"
DEFAULT_OUTPUT = OUTPUT_DIR / "manuscript_numbers_nested_v1.json"


class NestedArtifactValidationError(RuntimeError):
    """Raised when nested and downstream result identities disagree."""


def _source_key(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def _recorded_sources_match(
    source_paths: tuple[Path, ...],
    recorded_sources: dict[str, Any],
) -> bool:
    expected_paths = {_source_key(path): path for path in source_paths}
    if set(recorded_sources) != set(expected_paths):
        return False
    return all(
        source_digest_matches(expected_paths[key], recorded_sources[key])
        for key in expected_paths
    )


def _expected_observation_model(nested: dict[str, Any]) -> dict[str, Any]:
    full = nested["full_data_calibration"]
    return {
        "slope_a": full["observation_slope_a"],
        "intercept_b": full["observation_intercept_b"],
        "tau": full["observation_tau"],
        "shared_across_mechanisms": True,
        "refit_for_alternatives": False,
    }


def validate_nested_artifact_set(
    nested: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
    s4: dict[str, Any],
) -> None:
    if not nested.get("authoritative_for_manuscript"):
        raise NestedArtifactValidationError("nested result is not authoritative")
    full = nested["full_data_calibration"]
    expected_parameters = stable_fingerprint(full["selected_parameters"])
    expected_seeds = list(full["final_seeds"])
    expected_observation = stable_fingerprint(_expected_observation_model(nested))
    expected_n_neurons = int(full["n_neurons"])
    expected_k_trials = int(full["k_trials"])
    expected_response_metric = str(nested["response_metric"])
    expected_summary_fingerprint = stable_fingerprint(nested)
    expected_outputs = {
        "s2": S2_OUTPUT_FILES,
        "s3": S3_OUTPUT_FILES,
        "s4": S4_OUTPUT_FILES,
    }
    expected_validation_source: str | None = None
    expected_summary_sha256: str | None = None
    for name, payload in (("s2", s2), ("s3", s3), ("s4", s4)):
        if stable_fingerprint(payload["selected_parameters"]) != expected_parameters:
            raise NestedArtifactValidationError(f"{name}: selected parameters drift")
        if payload["seeds"] != expected_seeds:
            raise NestedArtifactValidationError(f"{name}: final seeds drift")
        if stable_fingerprint(payload["observation_model"]) != expected_observation:
            raise NestedArtifactValidationError(f"{name}: observation model drift")
        if (
            int(payload.get("n_neurons", -1)) != expected_n_neurons
            or int(payload.get("k_trials", -1)) != expected_k_trials
        ):
            raise NestedArtifactValidationError(
                f"{name}: simulation population or trial scale drift"
            )
        if payload.get("response_metric") != expected_response_metric:
            raise NestedArtifactValidationError(f"{name}: response metric drift")
        validation_source = payload.get("validation_source")
        if not isinstance(validation_source, str) or not validation_source:
            raise NestedArtifactValidationError(f"{name}: validation source is missing")
        if expected_validation_source is None:
            expected_validation_source = validation_source
        elif validation_source != expected_validation_source:
            raise NestedArtifactValidationError(f"{name}: validation source drift")
        if (
            payload.get("validation_summary_fingerprint")
            != expected_summary_fingerprint
        ):
            raise NestedArtifactValidationError(
                f"{name}: nested validation summary fingerprint drift"
            )
        summary_sha256 = payload.get("validation_summary_sha256")
        if not isinstance(summary_sha256, str) or not summary_sha256:
            raise NestedArtifactValidationError(
                f"{name}: nested validation summary digest is missing"
            )
        if expected_summary_sha256 is None:
            expected_summary_sha256 = summary_sha256
        elif summary_sha256 != expected_summary_sha256:
            raise NestedArtifactValidationError(
                f"{name}: nested validation summary digest drift"
            )
        provenance = payload.get("provenance")
        if not isinstance(provenance, dict):
            raise NestedArtifactValidationError(f"{name}: provenance is missing")
        inputs = provenance.get("inputs")
        if not isinstance(inputs, dict):
            raise NestedArtifactValidationError(
                f"{name}: provenance input map is missing"
            )
        summary_inputs = [
            entry
            for path, entry in inputs.items()
            if str(path).replace("\\", "/").endswith(
                "/nested_validation_summary.json"
            )
        ]
        if (
            len(summary_inputs) != 1
            or not isinstance(summary_inputs[0], dict)
            or summary_inputs[0].get("sha256") != summary_sha256
        ):
            raise NestedArtifactValidationError(
                f"{name}: provenance does not bind the nested summary digest"
            )
        sources = provenance.get("sources")
        if (
            not isinstance(sources, dict)
            or not _recorded_sources_match(DOWNSTREAM_SOURCE_PATHS, sources)
        ):
            raise NestedArtifactValidationError(
                f"{name}: provenance source hashes are missing or stale"
            )
        source_fingerprint = provenance.get("source_fingerprint")
        if (
            source_fingerprint != stable_fingerprint(sources)
        ):
            raise NestedArtifactValidationError(
                f"{name}: provenance source fingerprint is stale"
            )
        output_files = provenance.get("output_files")
        if output_files != expected_outputs[name]:
            raise NestedArtifactValidationError(
                f"{name}: provenance output manifest is incomplete or stale"
            )
    if s2["n_seeds"] != len(s2["seeds"]):
        raise NestedArtifactValidationError("s2: n_seeds does not match seeds")
    if s2["observation_mapping_refit_per_seed"]:
        raise NestedArtifactValidationError("s2: observation map was refit per seed")
    if s3["seed_significance_test_performed"]:
        raise NestedArtifactValidationError("s3: seeds were treated as experimental repeats")
    if s4.get("phenomenological_branch_included"):
        raise NestedArtifactValidationError("s4: incompatible endpoint was included")
    mechanism_ids = {
        row["mechanism_id"]
        for row in s4["mechanisms"]
        if isinstance(row, dict) and "mechanism_id" in row
    }
    if "hh_nested_selected_primary" not in mechanism_ids:
        raise NestedArtifactValidationError("s4: selected primary mechanism is missing")
    selected_k = bool(full["selected_parameters"]["k_enabled"])
    expected_status = (
        "selected_k_on_fixed_mapping_ablation"
        if selected_k
        else "primary_model_selected_k_off"
    )
    if s3["status"] != expected_status:
        raise NestedArtifactValidationError("s3: K-branch status disagrees with selection")


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_nested_manuscript_numbers(
    *,
    nested_path: Path = DEFAULT_NESTED,
    s2_path: Path = DEFAULT_S2,
    s3_path: Path = DEFAULT_S3,
    s4_path: Path = DEFAULT_S4,
) -> dict[str, Any]:
    nested = _load(nested_path)
    s2 = _load(s2_path)
    s3 = _load(s3_path)
    s4 = _load(s4_path)
    validate_nested_artifact_set(nested, s2, s3, s4)
    input_paths = [nested_path, s2_path, s3_path, s4_path]
    return {
        "schema_version": 1,
        "artifact_set": "nested_leave_one_frequency_out_v1",
        "nested_predictive_validation": {
            "response_metric": nested["response_metric"],
            "candidate_library_status": nested["candidate_library_status"],
            "lofo": nested["lofo"],
            "full_data_calibration": nested["full_data_calibration"],
            "result_interpretation": nested["result_interpretation"],
        },
        "s2_monte_carlo_nested": s2,
        "s3_k_ablation_nested": s3,
        "s4_model_comparison_nested": s4,
        "provenance": build_provenance(
            parameters={
                "artifact_set": "nested_leave_one_frequency_out_v1",
                "selected_parameters": nested["full_data_calibration"][
                    "selected_parameters"
                ],
            },
            input_paths=input_paths,
            source_paths=[Path(__file__)],
            output_files=["manuscript_numbers_nested_v1.json"],
        ),
    }


def write_nested_manuscript_numbers(
    path: Path = DEFAULT_OUTPUT,
    *,
    nested_path: Path = DEFAULT_NESTED,
    s2_path: Path = DEFAULT_S2,
    s3_path: Path = DEFAULT_S3,
    s4_path: Path = DEFAULT_S4,
) -> dict[str, Any]:
    payload = build_nested_manuscript_numbers(
        nested_path=nested_path,
        s2_path=s2_path,
        s3_path=s3_path,
        s4_path=s4_path,
    )
    destination = require_writable(path)
    write_json(destination, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested", default=str(DEFAULT_NESTED))
    parser.add_argument("--s2", default=str(DEFAULT_S2))
    parser.add_argument("--s3", default=str(DEFAULT_S3))
    parser.add_argument("--s4", default=str(DEFAULT_S4))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    write_nested_manuscript_numbers(
        Path(args.out),
        nested_path=Path(args.nested),
        s2_path=Path(args.s2),
        s3_path=Path(args.s3),
        s4_path=Path(args.s4),
    )
    print(f"Wrote {Path(args.out)}")


if __name__ == "__main__":
    main()
