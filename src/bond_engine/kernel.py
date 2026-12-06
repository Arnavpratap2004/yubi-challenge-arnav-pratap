"""Columnar pricing kernel.

A ``Book`` stores every cash flow of every workout row in flat float64
arrays (CSR layout: ``starts[i]`` is the first flow of row ``i``). Every
analytic is then a handful of NumPy passes over all flows plus one
``np.add.reduceat`` per row - no Python loop over bonds.

Root finding (yield, z-spread) is a vectorised *safeguarded Newton*: each
row keeps a bracket ``[lo, hi]`` that tightens with every evaluation; a
Newton step that leaves the bracket (or is not finite) is replaced by
bisection. Price is strictly decreasing and convex in yield, so this
converges for every row with a root, and rows without one come back as
NaN instead of a wrong number. Converged rows are frozen, so a bond's
result does not depend on which other bonds share the batch.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from .curve import YieldCurve
from .prepare import Row

YIELD_MAX = 10.0          # 1000% - beyond this a quote is treated as unsolvable
SPREAD_MIN, SPREAD_MAX = -0.5, 5.0
XTOL = 1e-15


def solve_decreasing(fn: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
                     target: np.ndarray, lo: np.ndarray, hi: np.ndarray, x0: np.ndarray,
                     max_iter: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``fn(x)[0] == target`` row-wise for strictly decreasing ``fn``.

    Returns ``(x, iterations)``; rows with no root in ``[lo, hi]`` are NaN.
    """
    lo, hi = lo.astype(np.float64).copy(), hi.astype(np.float64).copy()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        f_lo, _ = fn(lo)
        f_hi, _ = fn(hi)
    valid = np.isfinite(target) & (target > 0) & ~(f_lo < target) & ~(f_hi > target)
    x = np.clip(np.where(np.isfinite(x0), x0, 0.5 * (lo + hi)), lo, hi)
    active = valid.copy()
    iters = np.zeros(x.shape, dtype=np.int64)
    for _ in range(max_iter):
        if not active.any():
            break
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f, df = fn(x)
            g = f - target
            lo = np.where(active & (g > 0), x, lo)
            hi = np.where(active & (g < 0), x, hi)
            x_new = x - g / df
            tiny = XTOL * (1.0 + np.abs(x))
            # a sub-resolution Newton step means converged; test it before
            # the bracket test, since at the root x itself is a bracket end
            conv = np.isfinite(x_new) & (np.abs(x_new - x) <= tiny)
        bad = ~conv & (~np.isfinite(x_new) | (x_new <= lo) | (x_new >= hi))
        x_new = np.where(bad, 0.5 * (lo + hi), x_new)
        done = (g == 0) | conv | (hi - lo <= tiny)
        x = np.where(active, x_new, x)
        iters += active
        active &= ~done
    x = np.where(valid & ~active, x, np.nan)
    return x, iters


class Book:
    """Immutable-by-convention columnar view of ``rows`` (one per workout)."""

    def __init__(self, rows: Sequence[Row], _static: dict | None = None,
                 curves: Mapping[str, YieldCurve] | None = None) -> None:
        if not rows:
            raise ValueError("empty book")
        self.rows = list(rows)
        if _static is None:
            _static = self._flatten(self.rows)
        self.__dict__.update(_static)
        self._static = _static
        self._simple_row = self.freq == 0
        self._any_simple = bool(self._simple_row.any())
        self._m_safe = np.where(self._simple_row, 1.0, self.freq)
        self._simple_flow = self._simple_row[self.seg]
        self._k_flow = np.where(self._simple_flow, self.T, 1.0 / self._m_safe[self.seg])
        self._bind_curves(curves)

    # ------------------------------------------------------------ building
    @staticmethod
    def _flatten(rows: Sequence[Row]) -> dict:
        counts = np.fromiter((len(r.amount) for r in rows), dtype=np.int64, count=len(rows))
        if np.any(counts == 0):
            raise ValueError("every row needs at least one cash flow")
        offsets = np.concatenate([[0], np.cumsum(counts)])

        def cat(attr: str) -> np.ndarray:
            return np.concatenate([getattr(r, attr) for r in rows]).astype(np.float64, copy=False)

        def per_row(attr: str) -> np.ndarray:
            return np.fromiter((getattr(r, attr) for r in rows), dtype=np.float64,
                               count=len(rows))

        proj_tas = cat("proj_tas")
        return {
            "n": len(rows),
            "starts": offsets[:-1],
            "offsets": offsets,
            "seg": np.repeat(np.arange(len(rows)), counts),
            "amount_base": cat("amount"),
            "T": cat("T"),
            "tc": cat("tc"),
            "proj_mask": np.isfinite(proj_tas),
            "proj_tas": np.nan_to_num(proj_tas),
            "proj_tae": np.nan_to_num(cat("proj_tae")),
            "proj_nominal": cat("proj_nominal"),
            "proj_margin": cat("proj_margin_leg"),
            "freq": per_row("freq"),
            "t_settle": per_row("t_settle"),
            "notional": per_row("notional"),
            "accrued": per_row("accrued"),
            "T_last": np.maximum.reduceat(cat("T"), offsets[:-1]),
        }

    def _bind_curves(self, overrides: Mapping[str, YieldCurve] | None) -> None:
        curve_of_row = [overrides.get(r.curve.curve_id, r.curve) if overrides else r.curve
                        for r in self.rows]
        ids = {}
        idx = np.fromiter((ids.setdefault(id(c), len(ids)) for c in curve_of_row),
                          dtype=np.int64, count=self.n)
        uniq = {i: c for c, i in zip(curve_of_row, idx)}
        flow_curve = idx[self.seg]
        df_flow = np.empty_like(self.tc)
        df_tas = np.ones_like(self.tc)
        df_tae = np.ones_like(self.tc)
        df_settle = np.empty(self.n)
        for i, curve in uniq.items():
            fm, rm = flow_curve == i, idx == i
            df_flow[fm] = curve.df(self.tc[fm])
            df_settle[rm] = curve.df(self.t_settle[rm])
            pm = fm & self.proj_mask
            if pm.any():
                df_tas[pm] = curve.df(self.proj_tas[pm])
                df_tae[pm] = curve.df(self.proj_tae[pm])
        self.df_ratio = df_flow / df_settle[self.seg]
        self.df_tas, self.df_tae = df_tas, df_tae
        self.dt_curve = self.tc - self.t_settle[self.seg]
        amount = self.amount_base.copy()
        if overrides and self.proj_mask.any():
            pm = self.proj_mask
            amount[pm] = self.proj_nominal[pm] * (df_tas[pm] / df_tae[pm] - 1.0) + self.proj_margin[pm]
        self.amount = amount

    def with_curves(self, curves: Mapping[str, YieldCurve]) -> "Book":
        """Market-data tick: same flows, new curves (FRN coupons re-projected)."""
        return Book(self.rows, self._static, curves)

    def _sum(self, x: np.ndarray) -> np.ndarray:
        return np.add.reduceat(x, self.starts)

    # -------------------------------------------------------------- yield
    def _discount(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-flow ``(1 + y/m)^(-m T)`` and per-flow ``1 + y/m``.

        The log is taken once per row, then broadcast: one ``exp`` per
        cash flow is the only transcendental in the hot loop.
        """
        m = self._m_safe
        base_row = 1.0 + y / m
        rate = (m * np.log(base_row))[self.seg]
        v = np.exp(-rate * self.T)
        base = base_row[self.seg]
        if self._any_simple:
            # money-market rows (freq 0): v = 1/(1 + yT); dv/dy = -T v / base
            # holds with base = 1 + yT, so the risk formulas stay shared.
            sf = self._simple_flow
            b = 1.0 + y[self.seg][sf] * self.T[sf]
            v[sf] = 1.0 / b
            base[sf] = b
        return v, base

    def price_from_yield(self, y: np.ndarray) -> np.ndarray:
        v, _ = self._discount(np.asarray(y, dtype=np.float64))
        return self._sum(self.amount * v)

    def _yield_fn(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v, base = self._discount(y)
        av = self.amount * v
        return self._sum(av), -self._sum(av * self.T / base)

    def yield_from_price(self, dirty: np.ndarray, guess: np.ndarray | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
        # domain: 1 + y/m > 0 (compounded) or 1 + y*T > 0 (simple)
        lo = np.where(self._simple_row, -1.0 / np.maximum(self.T_last, 1e-12),
                      -self._m_safe) * (1.0 - 1e-9)
        hi = np.full(self.n, YIELD_MAX)
        x0 = np.full(self.n, 0.05) if guess is None else guess
        return solve_decreasing(self._yield_fn, np.asarray(dirty, dtype=np.float64), lo, hi, x0)

    def yield_risk(self, y: np.ndarray) -> dict[str, np.ndarray]:
        v, base = self._discount(y)
        av = self.amount * v
        p = self._sum(av)
        dp = -self._sum(av * self.T / base)
        # d2v/dy2 = T (T + k) v / base^2, k = 1/m compounded, k = T simple
        d2p = self._sum(av * self.T * (self.T + self._k_flow) / base**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                "price": p,
                "macaulay_duration": self._sum(av * self.T) / p,
                "modified_duration": -dp / p,
                "convexity": d2p / p,
                "dv01": -dp * 1e-4,
            }

    # -------------------------------------------------------------- curve
    def curve_price(self, z: np.ndarray, shift: float = 0.0) -> np.ndarray:
        """Dirty value at settlement: sum(CF * DF(t)/DF(t_s) * exp(-(z+shift)(t-t_s)))."""
        amount = self.amount
        if shift != 0.0 and self.proj_mask.any():
            pm = self.proj_mask
            amount = amount.copy()
            growth = self.df_tas[pm] / self.df_tae[pm] * np.exp(shift * (self.proj_tae[pm]
                                                                          - self.proj_tas[pm]))
            amount[pm] = self.proj_nominal[pm] * (growth - 1.0) + self.proj_margin[pm]
        disc = self.df_ratio * np.exp(-(np.asarray(z, dtype=np.float64)[self.seg] + shift)
                                      * self.dt_curve)
        return self._sum(amount * disc)

    def _spread_fn(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pv = self.amount * self.df_ratio * np.exp(-z[self.seg] * self.dt_curve)
        return self._sum(pv), -self._sum(pv * self.dt_curve)

    def zspread_from_price(self, dirty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = np.full(self.n, SPREAD_MIN)
        hi = np.full(self.n, SPREAD_MAX)
        return solve_decreasing(self._spread_fn, np.asarray(dirty, dtype=np.float64), lo, hi,
                                np.zeros(self.n))

    def effective_risk(self, z: np.ndarray, bump: float = 1e-4) -> dict[str, np.ndarray]:
        p0 = self.curve_price(z)
        up = self.curve_price(z, +bump)
        dn = self.curve_price(z, -bump)
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                "effective_duration": (dn - up) / (2.0 * bump * p0),
                "effective_convexity": (dn + up - 2.0 * p0) / (p0 * bump * bump),
            }
