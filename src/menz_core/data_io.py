"""
data_io.py - Raw-data loaders and canonical schema adapters.

Three public loaders:
    load_fig5c_raw()        -> list[dict]   9 rows, keys: displacement_um, norm_rate
    load_fig7c_raw()        -> dict         keys: "43", "15", "1.9" -> list[(x, y)]
    load_fig7c_canonical()  -> dict         same key structure, from long-table CSV

No pandas dependency; uses csv/csv.DictReader only.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

from menz_core.paths import fig5c_raw_csv, fig7c_raw_csv


def _parse_float_or_none(s: str) -> Optional[float]:
    """Return float if *s* is non-empty and parseable, else None."""
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _normalise_header(name: str) -> str:
    """Lowercase + collapse whitespace for robust header matching."""
    return " ".join(name.strip().lower().split())


def load_fig5c_raw(path: Optional[Path] = None) -> list[dict[str, float]]:
    """Load ``Menz_2019_Figure5c.csv``.

    Returns a list of dicts with keys ``displacement_um`` and ``norm_rate``.
    The CSV has two header rows (names row + X/Y row); data starts on row 3.
    Rows with missing or non-numeric values are silently skipped.

    Expected row count: 9.
    """
    src = path or fig5c_raw_csv()
    rows: list[dict[str, float]] = []
    with open(src, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        try:
            next(reader)
            next(reader)
        except StopIteration:
            return rows
        for line in reader:
            if len(line) < 2:
                continue
            x = _parse_float_or_none(line[0])
            y = _parse_float_or_none(line[1])
            if x is None or y is None:
                continue
            rows.append({"displacement_um": x, "norm_rate": y})
    return rows


# Column indices in the 9-column CSV:
#   col 0: 43MHz_x,  col 1: 43MHz_y,  col 2: 43MHz_sem
#   col 3: 15MHz_x,  col 4: 15MHz_y,  col 5: 15MHz_sem
#   col 6: 1.9MHz_x, col 7: 1.9MHz_y, col 8: 1.9MHz_sem
_FIG7C_XY_COLS: dict[str, tuple[int, int]] = {"43": (0, 1), "15": (3, 4), "1.9": (6, 7)}
_FIG7C_SEM_COLS: dict[str, int] = {"43": 2, "15": 5, "1.9": 8}


def load_fig7c_raw(
    path: Optional[Path] = None,
) -> dict[str, list[tuple[Optional[float], Optional[float]]]]:
    """Load ``Menz_2019_Figure7c.csv`` (9-column format with SEM).

    Returns::

        {
          "43":  [(x0, y0), (x1, y1), ...],
          "15":  [...],
          "1.9": [...],
        }

    Rows with blank x/y cells are skipped (series end padding).
    """
    src = path or fig7c_raw_csv()
    result: dict[str, list[tuple[Optional[float], Optional[float]]]] = {
        "43": [],
        "15": [],
        "1.9": [],
    }

    with open(src, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        rows_all = list(reader)

    for row in rows_all[2:]:
        for fkey, (xi, yi) in _FIG7C_XY_COLS.items():
            x = _parse_float_or_none(row[xi]) if xi < len(row) else None
            y = _parse_float_or_none(row[yi]) if yi < len(row) else None
            if x is not None and y is not None:
                result[fkey].append((x, y))

    return result


def load_fig7c_sem(
    path: Optional[Path] = None,
) -> dict[str, list[float]]:
    """Load SEM values from ``Menz_2019_Figure7c.csv``.

    Returns::

        {
          "43":  [sem0, sem1, ...],
          "15":  [...],
          "1.9": [...],
        }

    Only rows where the corresponding x/y values are non-None are included,
    preserving 1-to-1 correspondence with ``load_fig7c_raw()`` output.
    """
    src = path or fig7c_raw_csv()
    result: dict[str, list[float]] = {"43": [], "15": [], "1.9": []}

    with open(src, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        rows_all = list(reader)

    for row in rows_all[2:]:
        for fkey, (xi, yi) in _FIG7C_XY_COLS.items():
            si = _FIG7C_SEM_COLS[fkey]
            x = _parse_float_or_none(row[xi]) if xi < len(row) else None
            y = _parse_float_or_none(row[yi]) if yi < len(row) else None
            sem = _parse_float_or_none(row[si]) if si < len(row) else None
            if x is not None and y is not None and sem is not None:
                result[fkey].append(sem)

    return result


def load_fig7c_canonical(
    path: Path,
) -> dict[str, list[tuple[float, float]]]:
    """Load a long-table canonical CSV (e.g. ``menz_2019_fig7c_points.csv``).

    Expected columns (in any order):
        frequency_mhz, x_value, y_value, point_order

    Returns::

        {
          "43":  [(x, y), ...],
          "15":  [...],
          "1.9": [...],
        }

    Rows where x_value or y_value cannot be parsed are skipped.
    """
    result: dict[str, list[tuple[float, float]]] = {"43": [], "15": [], "1.9": []}

    freq_key_map: dict[str, str] = {
        "43.0": "43",
        "43": "43",
        "15.0": "15",
        "15": "15",
        "1.9": "1.9",
    }

    raw: list[tuple[str, float, float, int]] = []

    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        for record in reader:
            freq_str = record.get("frequency_mhz", "").strip()
            fkey = freq_key_map.get(freq_str)
            if fkey is None:
                continue
            x = _parse_float_or_none(record.get("x_value", ""))
            y = _parse_float_or_none(record.get("y_value", ""))
            if x is None or y is None:
                continue
            try:
                order = int(record.get("point_order", "0"))
            except ValueError:
                order = 0
            raw.append((fkey, x, y, order))

    raw.sort(key=lambda r: (r[0], r[3]))
    for fkey, x, y, _ in raw:
        if fkey in result:
            result[fkey].append((x, y))

    return result
