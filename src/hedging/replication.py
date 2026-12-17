"""Deterministic replication scoring of the holdout primary families (protocol section 7.4).

For one primary family (e.g. ``sd_gross:15min-30min``) the 8 planned cells (H = 1, 2, 3, 5 x CE/PE,
ATM, baseline exit, ranks pooled) are compared with the **matching Rahul development cell** (same
horizon and option type; the development reference is per cell, so mixed development signs are
handled cell by cell).  All comparisons use unrounded estimates.

Per cell:

* ``dev_sign`` = sign of the development difference D_dev (finer - coarser); 0 if D_dev == 0 or
  missing -> the cell has **no reference direction** and can neither agree nor contradict;
* ``hold_sign`` = sign of the holdout difference; 0 if D_hold == 0, missing or not finite;
* ``agrees`` = testable cell with dev_sign != 0 and hold_sign == dev_sign;
* ``significant_same`` = agrees and p_holm < alpha (strict; p_holm == 0.05 is not significant);
* ``significant_opposite`` = testable, dev_sign != 0, hold_sign == -dev_sign and p_holm < alpha.

Missing or non-testable holdout cells (status != ``testable``) count in none of the three tallies
but stay in the denominator of 8.  Classification: **replicated** if agrees >= 6 and
significant_same >= 4; **contradicted** if significant_opposite >= 4; otherwise **inconclusive**.
Both cannot hold at once (agrees and opposite are disjoint, 6 + 4 > 8; asserted).  Replication of a
point-estimate direction is not evidence of equivalence between strategies, and "inconclusive"
is not evidence of no difference.
"""

from __future__ import annotations

import math

from .inference import ALPHA, HOLDOUT_CELLS, HOLDOUT_SOURCE, TESTABLE

PLANNED_CELLS = len(HOLDOUT_CELLS)          # 8
MIN_AGREE = 6
MIN_SIGNIFICANT = 4


def _sign(x) -> int:
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(x) or x == 0:
        return 0
    return 1 if x > 0 else -1


def development_reference(dev_json: dict, family: str) -> dict[tuple[int, str], float | None]:
    """Unrounded Rahul ATM development differences of one family (development design, block 10)."""
    m = dev_json["multiplicity"]
    cells = m["families"][family]["by_block"][str(m["primary_block"])]["cells"]
    ref = {(h, ot): None for h, ot in HOLDOUT_CELLS}
    for c in cells:
        if c["source"] == HOLDOUT_SOURCE and c["moneyness"] == "ATM" and (c["horizon"], c["option_type"]) in ref:
            ref[(c["horizon"], c["option_type"])] = c["diff"]
    return ref


def score(family: str, holdout_cells: list[dict], reference: dict[tuple[int, str], float | None],
          alpha: float = ALPHA) -> dict:
    """Classify one primary family; returns the classification and the full per-cell evidence."""
    by_key = {(c["horizon"], c["option_type"]): c for c in holdout_cells}
    rows, agree, same, opp = [], 0, 0, 0
    for h, ot in HOLDOUT_CELLS:
        c = by_key.get((h, ot))
        d_dev = reference.get((h, ot))
        dev_sign = _sign(d_dev)
        status = c["status"] if c is not None else "missing"
        d_hold = c.get("diff") if c is not None else None
        p_holm = c.get("p_holm") if c is not None else None
        hold_sign = _sign(d_hold)
        testable = status == TESTABLE
        a = testable and dev_sign != 0 and hold_sign == dev_sign
        sig = testable and p_holm is not None and p_holm < alpha
        s_same = a and sig
        s_opp = testable and dev_sign != 0 and hold_sign == -dev_sign and sig
        agree += a
        same += s_same
        opp += s_opp
        rows.append({"horizon": h, "option_type": ot, "development_diff": d_dev, "development_sign": dev_sign,
                     "holdout_diff": d_hold, "holdout_sign": hold_sign, "holdout_status": status,
                     "p_holm": p_holm, "p_rw": c.get("p_rw") if c is not None else None,
                     "agrees": a, "significant_same": s_same, "significant_opposite": s_opp,
                     "note": ("no development reference direction" if dev_sign == 0 else
                              "not testable in the holdout" if not testable else
                              "zero holdout difference" if hold_sign == 0 else "")})
    replicated = agree >= MIN_AGREE and same >= MIN_SIGNIFICANT
    contradicted = opp >= MIN_SIGNIFICANT
    assert not (replicated and contradicted), "impossible by construction (disjoint tallies, 6 + 4 > 8)"
    cls = "replicated" if replicated else "contradicted" if contradicted else "inconclusive"
    return {"family": family, "classification": cls, "planned_cells": PLANNED_CELLS, "alpha": alpha,
            "agrees": agree, "significant_same_direction": same, "significant_opposite_direction": opp,
            "testable": sum(1 for r in rows if r["holdout_status"] == TESTABLE),
            "no_reference_direction": sum(1 for r in rows if r["development_sign"] == 0),
            "rule": f"replicated: agrees >= {MIN_AGREE} of {PLANNED_CELLS} and Holm-significant same direction >= "
                    f"{MIN_SIGNIFICANT}; contradicted: Holm-significant opposite >= {MIN_SIGNIFICANT}; otherwise "
                    "inconclusive (p_holm < alpha strictly; missing / non-testable cells stay in the denominator)",
            "cells": rows,
            "caveat": "direction replication is not evidence of equivalence; inconclusive is not evidence of no "
                      "difference"}
