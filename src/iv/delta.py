"""Forward delta (as stored by :mod:`iv.build`) and its conversion to spot delta.

Conventions (verified in ``tests/test_iv_delta.py`` and ``iv.review``)
--------------------------------------------------------------------
The stored column ``delta_fwd`` is the **undiscounted** Black forward delta::

    delta_fwd = N(d1)        (call)        N(d1) - 1   (put),
    d1 = ln(F/K)/(sigma sqrt T) + sigma sqrt(T)/2

The option value is ``V = D [w F N(w d1) - w K N(w d2)]``, so
``dV/dF`` (with ``D``, ``sigma``, ``T`` fixed) ``= D * delta_fwd``: the discount
factor is **not** inside ``delta_fwd``.

Spot delta needs an assumption about how ``F`` moves with ``S``.  Under a fixed
proportional carry over the instant (``F = S exp(b T)``, ``b`` = the implied
carry ``ln(F/S)/T`` held constant, so ``dF/dS = F/S``)::

    dV/dS = D * (F/S) * delta_fwd  =  exp(-q T) N(d1)  (call),

which equals the Phase-3 BSM delta with ``q = r - ln(F/S)/T`` and ``r = -ln(D)/T``.
``D`` is applied exactly once.  An additive-basis assumption (``F - S`` fixed,
``dF/dS = 1``) would instead give ``D * delta_fwd``; the two differ by the factor
``F/S`` (a few basis points to ~1% for NIFTY maturities, measured in the review).
"""

from __future__ import annotations

import numpy as np


def spot_delta(delta_fwd, F, S, D):
    """dV/dS under fixed proportional carry: ``D * (F/S) * delta_fwd`` (undiscounted delta_fwd)."""
    return np.asarray(D) * np.asarray(F) / np.asarray(S) * np.asarray(delta_fwd)


def spot_delta_additive_basis(delta_fwd, D):
    """dV/dS if the basis ``F - S`` is held fixed instead: ``D * delta_fwd``."""
    return np.asarray(D) * np.asarray(delta_fwd)


def implied_dividend_yield(F, S, T, r):
    """``q = r - ln(F/S)/T``: the BSM-equivalent yield of a forward (not an observed dividend)."""
    return np.asarray(r) - np.log(np.asarray(F) / np.asarray(S)) / np.asarray(T)
