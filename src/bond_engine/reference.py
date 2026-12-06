"""Scalar reference oracle - deliberately naive, used only to check the kernel.

Written independently of ``kernel.py``: per-flow Python loops, discount
factors built as a running *product* of per-period factors (the way
QuantLib does it) instead of one ``exp`` of the summed exponent, and plain
bisection instead of safeguarded Newton. If the vectorised kernel and this
module agree to 1e-10 on randomised books, neither the CSR bookkeeping nor
the solver is silently wrong. It is also the "before" in the benchmark.
"""
from __future__ import annotations

import math

from .prepare import Row


def price_from_yield(row: Row, y: float) -> float:
    m = row.freq
    if m == 0:      # money-market simple yield (single-payment instruments)
        return sum(a / (1.0 + y * t) for a, t in zip(row.amount.tolist(), row.T.tolist(),
                                                      strict=True))
    total, disc, prev_T = 0.0, 1.0, 0.0
    for amt, T in zip(row.amount.tolist(), row.T.tolist(), strict=True):
        try:
            disc *= (1.0 + y / m) ** (-m * (T - prev_T))
        except OverflowError:          # y -> -m: price is effectively infinite
            return math.inf
        prev_T = T
        total += amt * disc
    return total


def yield_from_price(row: Row, dirty: float, tol: float = 1e-15) -> float:
    lo = (-1.0 / float(row.T[-1]) if row.freq == 0 else -row.freq) * (1.0 - 1e-9)
    hi = 10.0
    if not (price_from_yield(row, hi) <= dirty <= price_from_yield(row, lo)):
        return math.nan
    while hi - lo > tol * (1.0 + abs(lo)):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        if price_from_yield(row, mid) > dirty:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def curve_price(row: Row, z: float = 0.0) -> float:
    curve = row.curve
    df_s = curve.df_scalar(row.t_settle)
    total = 0.0
    for amt, t in zip(row.amount, row.tc):
        total += amt * curve.df_scalar(t) / df_s * math.exp(-z * (t - row.t_settle))
    return total


def modified_duration(row: Row, y: float, h: float = 1e-6) -> float:
    """Central finite difference - independent of the analytic formula."""
    p = price_from_yield(row, y)
    return -(price_from_yield(row, y + h) - price_from_yield(row, y - h)) / (2 * h * p)
