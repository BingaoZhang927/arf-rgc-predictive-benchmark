"""
paths.py 鈥?Project-root-anchored path helpers.

All path resolution is derived from this file's location so the package
works regardless of the caller's CWD.  No absolute paths are hard-coded;
no ``sys.path`` manipulation is performed.

Project layout assumed:
    <root>/
        src/menz_core/   鈫?this file lives here
        data/
        docs/
        results/
        tests/
"""

from __future__ import annotations

from pathlib import Path

# Anchor: two levels up from this file 鈫?project root
_PKG_DIR: Path = Path(__file__).resolve().parent        # src/menz_core
_SRC_DIR: Path = _PKG_DIR.parent                        # src/
PROJECT_ROOT: Path = _SRC_DIR.parent


def _root(*parts: str) -> Path:
    """Return a path relative to the project root."""
    return PROJECT_ROOT.joinpath(*parts)


# 鈹€鈹€ Read-only input directories 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
DATA_DIR: Path = _root("data")
DOC_DIR: Path = _root("docs")

# 鈹€鈹€ Writable results tree 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
OUTPUT_DIR: Path = _root("results")
OUTPUT_QC: Path = OUTPUT_DIR / "qc"
OUTPUT_DATA: Path = OUTPUT_DIR / "data"
OUTPUT_FIG5C: Path = OUTPUT_DIR / "fig5c"
OUTPUT_FIG7C_HH: Path = OUTPUT_DIR / "fig7c_hh"
OUTPUT_FIG7C_PHENOM: Path = OUTPUT_DIR / "fig7c_phenom"
OUTPUT_LOGS: Path = OUTPUT_DIR / "logs"

_WRITABLE_ROOTS: tuple[Path, ...] = (OUTPUT_DIR,)


def ensure_output_dirs() -> None:
    """Create all results sub-directories if they do not exist."""
    for d in (
        OUTPUT_QC,
        OUTPUT_DATA,
        OUTPUT_FIG5C,
        OUTPUT_FIG7C_HH,
        OUTPUT_FIG7C_PHENOM,
        OUTPUT_LOGS,
    ):
        d.mkdir(parents=True, exist_ok=True)


def require_writable(path: Path) -> Path:
    """Raise ``ValueError`` if *path* is not under ``results/``."""
    resolved = path.resolve()
    for root in _WRITABLE_ROOTS:
        try:
            resolved.relative_to(root.resolve())
            return path
        except ValueError:
            pass
    raise ValueError(
        f"Write target {path!r} is outside the allowed output directory "
        f"({OUTPUT_DIR}).  All writes must go under results/."
    )


# 鈹€鈹€ Canonical data file helpers 鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€
def fig7c_raw_csv() -> Path:
    return DATA_DIR / "Menz_2019_Figure7c.csv"


def fig5c_raw_csv() -> Path:
    return DATA_DIR / "Menz_2019_Figure5c.csv"

