"""Fail-closed invariant gate.

Every priced bond passes these checks before a number leaves the engine.
A bond that fails any check is moved to ``rejections`` with the names of
the violated invariants; no "best effort" price is ever emitted.

The checks are vectorised over the book, so the gate costs a few
microseconds per bond and runs on every request in production, not only
in tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REL_TOL = 1e-9


@dataclass(frozen=True)
class GateInput:
    dirty: np.ndarray              # per bond, absolute
    accrued: np.ndarray
    current_coupon: np.ndarray
    ytm: np.ndarray
    ytw: np.ndarray
    z: np.ndarray
    repriced_from_yield: np.ndarray    # P(ytw) on the workout row
    repriced_from_spread: np.ndarray   # curve price at z on the workout row
    price_up: np.ndarray               # P(ytw + 1bp)
    price_dn: np.ndarray               # P(ytw - 1bp)
    macaulay: np.ndarray
    modified: np.ndarray
    convexity: np.ndarray
    t_last: np.ndarray                 # yield time of the last flow (workout row)
    nonneg_flows: np.ndarray           # every remaining cash flow >= 0
    # Shape checks (convexity >= 0, duration bounds, convex in yield) are
    # theorems only for non-negative cash flows; a negative-rate FRN coupon
    # can legitimately break them, so they are skipped for such bonds and
    # the remaining checks still apply.


def check(g: GateInput) -> dict[str, np.ndarray]:
    """Return ``{invariant_name: bool array}``; ``True`` means the bond passes."""
    fin = lambda *xs: np.logical_and.reduce([np.isfinite(x) for x in xs])  # noqa: E731
    with np.errstate(invalid="ignore"):
        scale = np.maximum(np.abs(g.dirty), 1e-12)
        regular = g.nonneg_flows
        return {
            "finite_outputs": fin(g.dirty, g.accrued, g.ytm, g.ytw, g.macaulay, g.modified,
                                  g.convexity),
            "positive_dirty_price": g.dirty > 0,
            "yield_round_trip": np.abs(g.repriced_from_yield - g.dirty) <= REL_TOL * scale,
            "spread_round_trip": np.isfinite(g.z) & (
                np.abs(g.repriced_from_spread - g.dirty) <= REL_TOL * scale),
            "price_strictly_decreasing_in_yield": (g.price_up < g.dirty) & (g.dirty < g.price_dn),
            "price_convex_in_yield": ~regular | (g.price_up + g.price_dn - 2 * g.dirty
                                                 >= -REL_TOL * scale),
            "yield_to_worst_le_yield_to_maturity": g.ytw <= g.ytm + 1e-12,
            "accrued_within_current_coupon": np.abs(g.accrued) <= g.current_coupon + 1e-9 * scale,
            "duration_bounds": ~regular | ((g.macaulay >= -1e-12)
                                           & (g.macaulay <= g.t_last + 1e-9)
                                           & (g.modified >= -1e-12)),
            "convexity_non_negative": ~regular | (g.convexity >= -1e-12),
        }


def failures(results: dict[str, np.ndarray]) -> list[list[str]]:
    names = list(results)
    stacked = np.vstack([results[k] for k in names])
    return [[names[i] for i in np.flatnonzero(~stacked[:, j])] for j in range(stacked.shape[1])]
