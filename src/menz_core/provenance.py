"""Lightweight provenance helpers for generated study artifacts."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from menz_core import __version__
from menz_core.config import (
    DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2,
    HH_BIAS_UA_CM2,
    HH_PULSE_ON_MS,
    HH_SIM_DUR_MS,
    LEGACY_S_HALF_LOGNORMAL,
    LOCKED_THRESHOLD_PROFILE,
    MECH_K_G_MAX_MS_CM2,
    MECH_K_RATIO,
    MECH_K_SLOPE_RATIO,
    MECH_G_MAX,
    NOISE_BY_FREQ,
    NOISE_MODEL,
    NOISE_OU_TAU_MS,
)
from menz_core.paths import PROJECT_ROOT


CORE_COMPUTATION_SOURCE_PATHS: tuple[Path, ...] = tuple(
    PROJECT_ROOT / "src" / "menz_core" / name
    for name in (
        "acoustics.py",
        "mechanics.py",
        "metrics.py",
        "data_io.py",
        "fig7c.py",
        "config.py",
        "hh_model.py",
        "paths.py",
    )
)


def file_sha256(path: Path) -> str | None:
    """Return a file SHA-256 digest, or None when the file is unavailable."""
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest_matches(path: Path, recorded_digest: str | None) -> bool:
    """Validate a source digest while treating line endings as non-semantic.

    Historical Windows worktrees recorded byte-level hashes after Git converted
    some Python files to CRLF.  The committed source was otherwise identical.
    This validator accepts the current bytes or their LF/CRLF text equivalents,
    but still rejects any content change.
    """

    if not isinstance(recorded_digest, str) or not recorded_digest:
        return False
    source = Path(path)
    if not source.is_file():
        return False
    raw = source.read_bytes()
    variants = {raw}
    lf = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    variants.add(lf)
    variants.add(lf.replace(b"\n", b"\r\n"))
    return any(
        hashlib.sha256(candidate).hexdigest() == recorded_digest
        for candidate in variants
    )


def portable_path_text(value: str) -> str:
    """Return a project-relative representation for paths from any worktree."""

    normalised = str(value).replace("\\", "/")
    try:
        path = Path(value)
        if path.is_absolute():
            return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace(
                "\\", "/"
            )
    except (OSError, ValueError):
        pass
    for marker in ("/src/", "/results/", "/data/", "/paper/", "/paperzh/", "/docs/"):
        if marker in normalised:
            return normalised.rsplit(marker, maxsplit=1)[-1].join(
                (marker.strip("/") + "/", "")
            )
    return value


def portable_command(command: list[str] | None) -> list[str]:
    """Sanitise project paths embedded in a recorded command line."""

    return [portable_path_text(str(part)) for part in (command or [])]


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _git_status() -> dict[str, Any]:
    def run_git(args: list[str]) -> str:
        return subprocess.check_output(
            ["git", *args],
            cwd=PROJECT_ROOT,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=5,
        ).strip()

    try:
        commit = run_git(["rev-parse", "HEAD"])
        status = run_git(["status", "--short"])
        return {
            "available": True,
            "commit": commit,
            "dirty": bool(status),
            "status_short": status,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def config_snapshot() -> dict[str, Any]:
    """Return the core model defaults needed to audit generated results."""
    return {
        "LEGACY_S_HALF_LOGNORMAL": {
            str(k): list(v) for k, v in LEGACY_S_HALF_LOGNORMAL.items()
        },
        "LOCKED_THRESHOLD_PROFILE": {
            str(k): list(v) for k, v in LOCKED_THRESHOLD_PROFILE.items()
        },
        "NOISE_BY_FREQ": {str(k): v for k, v in NOISE_BY_FREQ.items()},
        "NOISE_MODEL": NOISE_MODEL,
        "NOISE_OU_TAU_MS": NOISE_OU_TAU_MS,
        "HH_BIAS_UA_CM2": HH_BIAS_UA_CM2,
        "HH_PULSE_ON_MS": HH_PULSE_ON_MS,
        "HH_SIM_DUR_MS": HH_SIM_DUR_MS,
        "MECH_K_G_MAX_MS_CM2": MECH_K_G_MAX_MS_CM2,
        "MECH_K_RATIO": MECH_K_RATIO,
        "MECH_K_SLOPE_RATIO": MECH_K_SLOPE_RATIO,
        "MECH_G_MAX": MECH_G_MAX,
        "DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2": DIRECT_MECH_COMPARATOR_G_MAX_MS_CM2,
    }


def stable_fingerprint(value: Any) -> str:
    """Return a deterministic SHA-256 digest for JSON-compatible ``value``.

    The compact canonical JSON representation prevents mapping insertion order
    from changing a cache identity.  ``default=str`` deliberately supports
    Paths and version objects while keeping the serialised value auditable.
    """
    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def environment_snapshot() -> dict[str, Any]:
    """Return the runtime dimensions that can change numerical output."""
    return {
        "python": {
            "version": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(),
        },
        "packages": {
            "menz_core": __version__,
            "numpy": _package_version("numpy"),
            "numba": _package_version("numba"),
            "scipy": _package_version("scipy"),
            "matplotlib": _package_version("matplotlib"),
        },
    }


def _path_digest_map(paths: list[Path] | None) -> dict[str, str | None]:
    digests: dict[str, str | None] = {}
    for path_like in paths or []:
        path = Path(path_like)
        try:
            key = str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
        except ValueError:
            key = str(path.resolve())
        digests[key.replace("\\", "/")] = file_sha256(path)
    return dict(sorted(digests.items()))


def build_study_contract(
    *,
    study: str,
    threshold_profile: str,
    parameters: dict[str, Any],
    backend: str,
    seed: int,
    input_paths: list[Path] | None = None,
    source_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Build the complete identity used to decide whether a cache is reusable.

    Cache identity covers the scientific profile, run parameters, central
    configuration, source files, input data, numerical backend, seed, and
    runtime environment.  A missing dimension therefore fails closed.
    """
    config = config_snapshot()
    environment = environment_snapshot()
    source_hashes = _path_digest_map(source_paths)
    input_hashes = _path_digest_map(input_paths)
    identity = {
        "schema_version": 1,
        "study": study,
        "threshold_profile": threshold_profile,
        "parameters": parameters,
        "backend": backend,
        "seed": int(seed),
        "config_fingerprint": stable_fingerprint(config),
        "source_fingerprint": stable_fingerprint(source_hashes),
        "input_fingerprint": stable_fingerprint(input_hashes),
        "environment_fingerprint": stable_fingerprint(environment),
    }
    return {
        **identity,
        "identity_sha256": stable_fingerprint(identity),
        "source_files": source_hashes,
        "input_files": input_hashes,
        "environment": environment,
    }


def cached_contract_matches(
    metrics: dict[str, Any], expected_contract: dict[str, Any]
) -> bool:
    """Return True only for a complete cache identity match."""
    cached = metrics.get("study_contract")
    if not isinstance(cached, dict):
        return False
    required = (
        "schema_version",
        "study",
        "threshold_profile",
        "parameters",
        "backend",
        "seed",
        "config_fingerprint",
        "source_fingerprint",
        "input_fingerprint",
        "environment_fingerprint",
        "identity_sha256",
    )
    return all(cached.get(key) == expected_contract.get(key) for key in required)


def build_provenance(
    *,
    command: list[str] | None = None,
    parameters: dict[str, Any] | None = None,
    input_paths: list[Path] | None = None,
    source_paths: list[Path] | tuple[Path, ...] | None = None,
    output_files: list[str] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serialisable provenance block."""
    runtime = environment_snapshot()
    inputs = {}
    for path in input_paths or []:
        try:
            rel = str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
        except ValueError:
            rel = str(path)
        inputs[rel] = {"sha256": file_sha256(path)}
    sources = _path_digest_map(list(source_paths or []))

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": portable_command(command if command is not None else sys.argv),
        "python": runtime["python"],
        "packages": runtime["packages"],
        "git": _git_status(),
        "parameters": parameters or {},
        "seeds": seeds or [],
        "inputs": inputs,
        "sources": sources,
        "source_fingerprint": stable_fingerprint(sources),
        "config_snapshot": config_snapshot(),
        "output_files": output_files or [],
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
