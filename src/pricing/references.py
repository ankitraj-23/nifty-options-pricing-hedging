"""Traceable external reference values for the European pricing tests and report.

Source (pinned): QuantLib test suite ``test-suite/europeanoption.cpp`` at commit
``0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630``
(https://github.com/lballabio/QuantLib/blob/0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630/test-suite/europeanoption.cpp),
file SHA-256 ``2ba32c18b9508e88e0c7eb4b751e18eb4894eab49c579f07711735fbdd21824f``.  QuantLib cites the values to E.G. Haug, *Option Pricing Formulas*,
McGraw-Hill 1998 (values: pp. 2-8, 24, 27; Greeks: pp. 11-16); they were not checked against the
book itself.  The rows below were extracted mechanically from the file (line numbers kept).

Conventions of the source: rows are ``(type, strike, spot, q, r, t, vol, value)`` with
continuous ``q`` and ``r``; QuantLib turns ``t`` into ``round(360 t)`` days on Actual/360, which
reproduces every tabulated ``t`` exactly, so ``T = t``.  Values are published to 4 decimals
(QuantLib checks them with an absolute tolerance of 1e-4).  ``theta`` is per year,
``theta_per_day`` is theta / 365, ``elasticity`` is delta S / V and ``dividend_rho`` is dV/dq.
"""

from __future__ import annotations

QUANTLIB_SOURCE = {
    "url": "https://github.com/lballabio/QuantLib/blob/0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630/test-suite/europeanoption.cpp",
    "commit": "0bfbd2d3e33b8ea4f7ad7eec5d1543c88fe80630",
    "sha256": "2ba32c18b9508e88e0c7eb4b751e18eb4894eab49c579f07711735fbdd21824f",
    "cited_original": "E.G. Haug, Option Pricing Formulas, McGraw-Hill 1998",
    "value_lines": "299-344 (testValues)",
    "greek_lines": "412-429 (testGreekValues)",
}

#: Published decimals of every QuantLib/Haug value below.
PUBLISHED_DECIMALS = 4

# (source line, type, K, S, q, r, T, sigma, published value)
HAUG_VALUES = [
    (299, "call", 65.0, 60.0, 0.0, 0.08, 0.25, 0.3, 2.1334),
    (300, "put", 95.0, 100.0, 0.05, 0.1, 0.5, 0.2, 2.4648),
    (301, "put", 19.0, 19.0, 0.1, 0.1, 0.75, 0.28, 1.7011),
    (302, "call", 19.0, 19.0, 0.1, 0.1, 0.75, 0.28, 1.7011),
    (303, "call", 1.6, 1.56, 0.08, 0.06, 0.5, 0.12, 0.0291),
    (304, "put", 70.0, 75.0, 0.05, 0.1, 0.5, 0.35, 4.087),
    (306, "call", 100.0, 90.0, 0.1, 0.1, 0.1, 0.15, 0.0205),
    (307, "call", 100.0, 100.0, 0.1, 0.1, 0.1, 0.15, 1.8734),
    (308, "call", 100.0, 110.0, 0.1, 0.1, 0.1, 0.15, 9.9413),
    (309, "call", 100.0, 90.0, 0.1, 0.1, 0.1, 0.25, 0.315),
    (310, "call", 100.0, 100.0, 0.1, 0.1, 0.1, 0.25, 3.1217),
    (311, "call", 100.0, 110.0, 0.1, 0.1, 0.1, 0.25, 10.3556),
    (312, "call", 100.0, 90.0, 0.1, 0.1, 0.1, 0.35, 0.9474),
    (313, "call", 100.0, 100.0, 0.1, 0.1, 0.1, 0.35, 4.3693),
    (314, "call", 100.0, 110.0, 0.1, 0.1, 0.1, 0.35, 11.1381),
    (315, "call", 100.0, 90.0, 0.1, 0.1, 0.5, 0.15, 0.8069),
    (316, "call", 100.0, 100.0, 0.1, 0.1, 0.5, 0.15, 4.0232),
    (317, "call", 100.0, 110.0, 0.1, 0.1, 0.5, 0.15, 10.5769),
    (318, "call", 100.0, 90.0, 0.1, 0.1, 0.5, 0.25, 2.7026),
    (319, "call", 100.0, 100.0, 0.1, 0.1, 0.5, 0.25, 6.6997),
    (320, "call", 100.0, 110.0, 0.1, 0.1, 0.5, 0.25, 12.7857),
    (321, "call", 100.0, 90.0, 0.1, 0.1, 0.5, 0.35, 4.9329),
    (322, "call", 100.0, 100.0, 0.1, 0.1, 0.5, 0.35, 9.3679),
    (323, "call", 100.0, 110.0, 0.1, 0.1, 0.5, 0.35, 15.3086),
    (324, "put", 100.0, 90.0, 0.1, 0.1, 0.1, 0.15, 9.921),
    (325, "put", 100.0, 100.0, 0.1, 0.1, 0.1, 0.15, 1.8734),
    (326, "put", 100.0, 110.0, 0.1, 0.1, 0.1, 0.15, 0.0408),
    (327, "put", 100.0, 90.0, 0.1, 0.1, 0.1, 0.25, 10.2155),
    (328, "put", 100.0, 100.0, 0.1, 0.1, 0.1, 0.25, 3.1217),
    (329, "put", 100.0, 110.0, 0.1, 0.1, 0.1, 0.25, 0.4551),
    (330, "put", 100.0, 90.0, 0.1, 0.1, 0.1, 0.35, 10.8479),
    (331, "put", 100.0, 100.0, 0.1, 0.1, 0.1, 0.35, 4.3693),
    (332, "put", 100.0, 110.0, 0.1, 0.1, 0.1, 0.35, 1.2376),
    (333, "put", 100.0, 90.0, 0.1, 0.1, 0.5, 0.15, 10.3192),
    (334, "put", 100.0, 100.0, 0.1, 0.1, 0.5, 0.15, 4.0232),
    (335, "put", 100.0, 110.0, 0.1, 0.1, 0.5, 0.15, 1.0646),
    (336, "put", 100.0, 90.0, 0.1, 0.1, 0.5, 0.25, 12.2149),
    (337, "put", 100.0, 100.0, 0.1, 0.1, 0.5, 0.25, 6.6997),
    (338, "put", 100.0, 110.0, 0.1, 0.1, 0.5, 0.25, 3.2734),
    (339, "put", 100.0, 90.0, 0.1, 0.1, 0.5, 0.35, 14.4452),
    (340, "put", 100.0, 100.0, 0.1, 0.1, 0.5, 0.35, 9.3679),
    (341, "put", 100.0, 110.0, 0.1, 0.1, 0.5, 0.35, 5.7963),
    (343, "call", 40.0, 42.0, 0.08, 0.04, 0.75, 0.35, 5.0975),
]

# (source line, quantity, type, K, S, q, r, T, sigma, published value)
HAUG_GREEKS = [
    (412, "delta", "call", 100.0, 105.0, 0.1, 0.1, 0.5, 0.36, 0.5946),
    (413, "delta", "put", 100.0, 105.0, 0.1, 0.1, 0.5, 0.36, -0.3566),
    (415, "elasticity", "put", 100.0, 105.0, 0.1, 0.1, 0.5, 0.36, -4.8775),
    (417, "gamma", "call", 60.0, 55.0, 0.0, 0.1, 0.75, 0.3, 0.0278),
    (418, "gamma", "put", 60.0, 55.0, 0.0, 0.1, 0.75, 0.3, 0.0278),
    (420, "vega", "call", 60.0, 55.0, 0.0, 0.1, 0.75, 0.3, 18.9358),
    (421, "vega", "put", 60.0, 55.0, 0.0, 0.1, 0.75, 0.3, 18.9358),
    (423, "theta", "put", 405.0, 430.0, 0.05, 0.07, 1.0 / 12.0, 0.2, -31.1924),
    (425, "theta_per_day", "put", 405.0, 430.0, 0.05, 0.07, 1.0 / 12.0, 0.2, -0.0855),
    (427, "rho", "call", 75.0, 72.0, 0.0, 0.09, 1.0, 0.19, 38.7325),
    (429, "dividend_rho", "put", 490.0, 500.0, 0.05, 0.08, 0.25, 0.15, 42.2254),
]

#: Task-specified benchmark (not a published source; reproduced independently by quadrature).
TASK_BENCHMARK = [
    # (type, K, S, q, r, T, sigma, value)
    ("call", 100.0, 100.0, 0.0, 0.05, 1.0, 0.20, 10.4505835722),
    ("put", 100.0, 100.0, 0.0, 0.05, 1.0, 0.20, 5.5735260223),
]

#: Full-precision vega supplied with the review request for QuantLib line 420's inputs.
VEGA_FULL_PRECISION = {"type": "call", "K": 60.0, "S": 55.0, "q": 0.0, "r": 0.10, "T": 0.75,
                       "sigma": 0.30, "vega": 18.93577734961786}
