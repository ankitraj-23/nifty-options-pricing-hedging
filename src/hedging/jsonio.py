"""Strict JSON output for every hedging report (no NaN / Infinity tokens).

``json.dumps`` writes ``NaN`` / ``Infinity`` by default, which strict JSON parsers reject.  Every
report writer uses :func:`write_json`, which serialises with ``allow_nan=False`` (a non-finite
float raises instead of being written).  Genuinely unbounded quantities are represented
explicitly: an unbounded interval end is ``null`` together with a boolean flag (for example
``"to_bp": null, "to_unbounded": true``), documented in :data:`CONVENTIONS`; a non-finite value is
never silently written as 0.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

CONVENTIONS = ("strict JSON (RFC 8259): no non-finite numbers. An unbounded interval end is null with an explicit "
               "flag: break-even intervals {'to_bp': null, 'to_unbounded': true}; bootstrap break-even "
               "{'ci95': [lo, null], 'ci95_upper_unbounded': true} and {'median': null, 'median_unbounded': true} "
               "mean 'finer strategy better at every cost' (+infinity). Other missing or undefined numbers are null.")


def dumps(obj, indent: int = 1) -> str:
    return json.dumps(obj, indent=indent, default=str, allow_nan=False)


def write_json(path: Path, obj) -> None:
    text = dumps(obj) + "\n"
    json.loads(text, parse_constant=_reject)           # round-trip check
    Path(path).write_text(text)


def _reject(token):
    raise ValueError(f"non-strict JSON token {token}")


def loads_strict(text: str):
    return json.loads(text, parse_constant=_reject)


def finite_or_none(x):
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None
