"""Small value, text and SQL helpers shared by the db, agents and services layers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def json_safe(
    value: Any,
    *,
    coerce_unknown: bool = True,
    null_non_finite: bool = True,
    native_strings: bool = False,
) -> Any:
    """A JSON-serialisable version of a DuckDB/pandas value.

    None/NaN/NaT become None, Timestamps become ISO text, numpy scalars become
    Python primitives, and any other object is stringified unless
    ``coerce_unknown`` is false.

    Two call-site switches preserve older encodings: ``null_non_finite=False``
    keeps ±inf as floats (upload previews and bike attributes did that), and
    ``native_strings=True`` stringifies Python scalars while leaving numpy
    values typed (TIGER properties always did that).
    """
    if value is None:
        return None
    if native_strings and value is pd.NaT:
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if native_strings:
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, pd.Timestamp):
            return value.isoformat()
        return str(value)
    if isinstance(value, bool) or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if not null_non_finite or math.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "item"):
        try:
            return value.item()
        except (AttributeError, TypeError, ValueError):
            pass
    return str(value) if coerce_unknown else value


def humanize(value: object) -> str:
    """A display name for an identifier: underscores become spaces, whitespace is collapsed."""
    text = " ".join(str(value or "").replace("_", " ").split())
    return text or str(value)


def quote_ident(name: object) -> str:
    """Quote a DuckDB identifier."""
    return '"' + str(name).replace('"', '""') + '"'


def quote_literal(value: object) -> str:
    """Quote a DuckDB string literal."""
    return "'" + str(value).replace("'", "''") + "'"
