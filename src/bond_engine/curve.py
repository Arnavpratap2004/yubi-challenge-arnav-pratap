"""Discount curves.

Representation: node dates with discount factors, time axis ACT/365F from
the curve reference (valuation) date. Interpolation is linear in
``log DF`` (piecewise-constant instantaneous forwards), anchored at
``DF(0) = 1``, with flat-forward extrapolation past the last node. This is
the same scheme as QuantLib ``DiscountCurve`` (LogLinear), so the two agree
to machine precision.

Why log-linear: positive forwards in, positive DFs out (no interpolation
arbitrage), O(log n) lookup, and a parallel shift of node zero rates is an
exactly parallel shift of the whole curve, so key-rate durations sum to the
parallel duration.

Constructors:
  * ``from_zero_rates`` - continuously or annually compounded zero rates.
  * ``bootstrap_par``  - sequential bootstrap of par bonds. Each node is
    solved by pricing the actual par bond with this engine's own schedule
    and day-count code, so the curve reprices its inputs to 100 (verified).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .dates import act365, add_months, add_tenor, parse_date
from .daycount import DayCount


class CurveError(ValueError):
    """Market data that would produce an unusable or arbitrageable curve."""


MIN_FORWARD = -0.05      # policy floor on instantaneous forwards (-5%)
MAX_FORWARD = 1.00       # policy ceiling (+100%)


def tenor_to_date(reference: date, tenor: str | float) -> date:
    """``'6M'``/``'10Y'`` or a year count (0.5 -> +6M; 0.25 -> +3M)."""
    try:
        if isinstance(tenor, str) and tenor.strip() and tenor.strip()[-1].upper() in "DWMY":
            out = add_tenor(reference, tenor.strip())
            if out <= reference:
                raise ValueError("non-positive")
            return out
        years = float(tenor)
    except (ValueError, OverflowError) as exc:
        raise CurveError(f"tenor must be positive like '6M', '10Y' or 2.5, got {tenor!r}") from exc
    if not math.isfinite(years) or years <= 0 or years > 150:
        raise CurveError(f"tenor must be positive (<= 150y), got {tenor!r}")
    months = years * 12.0
    if abs(months - round(months)) < 1e-9:
        return add_months(reference, int(round(months)))
    return date.fromordinal(reference.toordinal() + int(round(years * 365.0)))


@dataclass(frozen=True)
class CurveNode:
    date: date
    time: float
    df: float

    @property
    def zero_rate(self) -> float:
        return -math.log(self.df) / self.time


class YieldCurve:
    """Immutable log-linear discount curve."""

    __slots__ = ("curve_id", "reference_date", "nodes", "_t", "_logdf", "_f_last")

    def __init__(self, curve_id: str, reference_date: date,
                 node_dates: Sequence[date], dfs: Sequence[float]) -> None:
        if len(node_dates) == 0 or len(node_dates) != len(dfs):
            raise CurveError(f"{curve_id}: need >=1 node and matching dates/DFs")
        dfs_arr = np.asarray(dfs, dtype=np.float64)
        if not np.all(np.isfinite(dfs_arr)) or np.any(dfs_arr <= 0):
            raise CurveError(f"{curve_id}: discount factors must be finite and > 0")
        times = np.array([act365(reference_date, d) for d in node_dates], dtype=np.float64)
        if np.any(times <= 0):
            raise CurveError(f"{curve_id}: node dates must be after the reference date")
        if np.any(np.diff(times) <= 0):
            raise CurveError(f"{curve_id}: node dates must be strictly increasing")
        object.__setattr__(self, "curve_id", curve_id)
        object.__setattr__(self, "reference_date", reference_date)
        object.__setattr__(self, "nodes", tuple(CurveNode(d, float(t), float(f))
                                                for d, t, f in zip(node_dates, times, dfs_arr)))
        t = np.concatenate([[0.0], times])
        logdf = np.concatenate([[0.0], np.log(dfs_arr)])
        object.__setattr__(self, "_t", t)
        object.__setattr__(self, "_logdf", logdf)
        object.__setattr__(self, "_f_last", float(-(logdf[-1] - logdf[-2]) / (t[-1] - t[-2])))
        fwd = self.node_forwards()
        if np.any(fwd < MIN_FORWARD) or np.any(fwd > MAX_FORWARD):
            bad = int(np.argmax((fwd < MIN_FORWARD) | (fwd > MAX_FORWARD)))
            raise CurveError(f"{curve_id}: forward rate {fwd[bad]:.4%} on segment ending "
                             f"{self.nodes[bad].date} breaches policy band "
                             f"[{MIN_FORWARD:.0%}, {MAX_FORWARD:.0%}]")

    def __setattr__(self, *_):  # immutability: curves are shared across threads
        raise AttributeError("YieldCurve is immutable")

    def __reduce__(self):      # pickle via the validating constructor (process pools)
        return (YieldCurve, (self.curve_id, self.reference_date,
                             [n.date for n in self.nodes], [n.df for n in self.nodes]))

    # ---------------------------------------------------------- constructors
    @classmethod
    def from_zero_rates(cls, curve_id: str, reference_date: date,
                        tenors: Sequence[str | float], rates: Sequence[float],
                        compounding: str = "continuous") -> "YieldCurve":
        dates = [tenor_to_date(reference_date, t) for t in tenors]
        order = np.argsort([d.toordinal() for d in dates], kind="stable")
        dates = [dates[i] for i in order]
        rates = [float(rates[i]) for i in order]
        if any(not math.isfinite(r) for r in rates):
            raise CurveError(f"{curve_id}: zero rates must be finite")
        times = [act365(reference_date, d) for d in dates]
        comp = compounding.strip().lower()
        if comp == "continuous":
            dfs = [math.exp(-r * t) for r, t in zip(rates, times)]
        elif comp in ("annual", "compounded", "1"):
            if any(r <= -1 for r in rates):
                raise CurveError(f"{curve_id}: annual zero rate must exceed -100%")
            dfs = [(1.0 + r) ** (-t) for r, t in zip(rates, times)]
        else:
            raise CurveError(f"{curve_id}: unsupported compounding {compounding!r}")
        return cls(curve_id, reference_date, dates, dfs)

    @classmethod
    def bootstrap_par(cls, curve_id: str, reference_date: date,
                      tenors: Sequence[str | float], par_yields: Sequence[float],
                      frequency: int = 2,
                      day_count: DayCount = DayCount.THIRTY_360_BB) -> "YieldCurve":
        """Sequential bootstrap: node k's DF makes par bond k price at 100."""
        from .calendar import BusinessDayConvention
        from .cashflows import Coupon, build_legs  # local: avoid cycle
        from .termsheet import TermSheet

        quotes = sorted(((tenor_to_date(reference_date, t), float(y))
                         for t, y in zip(tenors, par_yields)), key=lambda q: q[0])
        if any(not math.isfinite(y) or not -0.05 < y < 1.0 for _, y in quotes):
            raise CurveError(f"{curve_id}: par yields must be finite and within (-5%, 100%)")
        node_dates: list[date] = []
        dfs: list[float] = []
        for mat, y in quotes:
            # Unadjusted payments keep every flow on or before its node, so
            # adding later nodes never changes how earlier par bonds price.
            ts = TermSheet(bond_id=f"{curve_id}:{mat}", issue_date=reference_date, maturity=mat,
                           coupon_rate=max(y, 0.0), frequency=frequency, day_count=day_count,
                           payment_convention=BusinessDayConvention.UNADJUSTED)
            leg = build_legs(ts)[0]
            pays: list[tuple[float, float]] = []
            for f in leg.flows:
                amt = f.nominal * y * f.accrual_yf if isinstance(f, Coupon) else f.amount
                pays.append((act365(reference_date, f.pay_date), amt))
            t_prev = act365(reference_date, node_dates[-1]) if node_dates else 0.0
            l_prev = math.log(dfs[-1]) if dfs else 0.0
            t_k = act365(reference_date, mat)
            if node_dates and mat <= node_dates[-1]:
                raise CurveError(f"{curve_id}: duplicate par tenor {mat}")

            known = YieldCurve(curve_id, reference_date, node_dates, dfs) if node_dates else None

            def pv(log_df_k: float) -> float:
                total = 0.0
                for t, amt in pays:
                    if t <= t_prev:
                        total += amt * (known.df_scalar(t) if known else 1.0)
                    elif t <= t_k:
                        w = (t - t_prev) / (t_k - t_prev)
                        total += amt * math.exp(l_prev + w * (log_df_k - l_prev))
                    else:   # pay date rolled past the node: flat forward
                        slope = (log_df_k - l_prev) / (t_k - t_prev)
                        total += amt * math.exp(log_df_k + slope * (t - t_k))
                return total - ts.face

            lo, hi = l_prev - 2.0 * (t_k - t_prev), l_prev + 0.1 * (t_k - t_prev)
            if pv(lo) > 0 or pv(hi) < 0:
                raise CurveError(f"{curve_id}: cannot bootstrap node {mat} (par yield {y:.4%})")
            for _ in range(200):           # bisection: monotone, exact to ~1e-16
                mid = 0.5 * (lo + hi)
                if pv(mid) > 0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo < 1e-16:
                    break
            node_dates.append(mat)
            dfs.append(math.exp(0.5 * (lo + hi)))
        return cls(curve_id, reference_date, node_dates, dfs)

    # ------------------------------------------------------------- queries
    def df(self, t: np.ndarray) -> np.ndarray:
        """Vectorised discount factors at ACT/365F times ``t >= 0``."""
        t = np.asarray(t, dtype=np.float64)
        out = np.interp(t, self._t, self._logdf)
        beyond = t > self._t[-1]
        if np.any(beyond):
            out = np.where(beyond, self._logdf[-1] - self._f_last * (t - self._t[-1]), out)
        return np.exp(out)

    def df_scalar(self, t: float) -> float:
        return float(self.df(np.array([t]))[0])

    def df_date(self, d: date) -> float:
        return self.df_scalar(act365(self.reference_date, d))

    def time(self, d: date) -> float:
        return act365(self.reference_date, d)

    def zero_rate(self, t: float) -> float:
        """Continuously compounded zero rate at time ``t``."""
        if t <= 0:
            return self.nodes[0].zero_rate
        return -math.log(self.df_scalar(t)) / t

    def forward_rate(self, t1: float, t2: float) -> float:
        if t2 <= t1:
            raise ValueError("t2 must exceed t1")
        return math.log(self.df_scalar(t1) / self.df_scalar(t2)) / (t2 - t1)

    def node_forwards(self) -> np.ndarray:
        """Piecewise-constant forward on each segment (0, t1], (t1, t2], ..."""
        return -np.diff(self._logdf) / np.diff(self._t)

    # ------------------------------------------------------------ scenarios
    def shifted(self, dz: float) -> "YieldCurve":
        """Parallel shift of continuous zero rates by ``dz``."""
        return YieldCurve(self.curve_id, self.reference_date, [n.date for n in self.nodes],
                          [n.df * math.exp(-dz * n.time) for n in self.nodes])

    def bumped_node(self, index: int, dz: float) -> "YieldCurve":
        """Key-rate bump: shift one node's zero rate (triangular in log DF)."""
        dfs = [n.df * (math.exp(-dz * n.time) if i == index else 1.0)
               for i, n in enumerate(self.nodes)]
        return YieldCurve(self.curve_id, self.reference_date, [n.date for n in self.nodes], dfs)

    def to_dict(self) -> dict:
        return {
            "curve_id": self.curve_id,
            "reference_date": self.reference_date.isoformat(),
            "nodes": [{"date": n.date.isoformat(), "time": round(n.time, 10),
                       "df": n.df, "zero_rate": n.zero_rate} for n in self.nodes],
        }


def curves_from_records(records: Sequence[dict], reference_date: date) -> dict[str, YieldCurve]:
    """Group CSV rows ``curve_id, tenor, rate, type[, compounding, frequency, day_count]``."""
    groups: dict[str, list[dict]] = {}
    for rec in records:
        cid = str(rec.get("curve_id") or "DEFAULT").strip().upper()
        groups.setdefault(cid, []).append(rec)
    curves: dict[str, YieldCurve] = {}
    for cid, rows in groups.items():
        kinds = {str(r.get("type") or "zero").strip().lower() for r in rows}
        if len(kinds) != 1:
            raise CurveError(f"{cid}: mixed node types {sorted(kinds)}")
        kind = kinds.pop()

        def setting(name: str, default: str) -> str:
            vals = {str(r.get(name) or "").strip().lower() for r in rows} - {""}
            if len(vals) > 1:
                raise CurveError(f"{cid}: rows disagree on {name}: {sorted(vals)}")
            return vals.pop() if vals else default

        try:
            tenors = [str(r["tenor"]).strip() for r in rows]
            rates = [float(r["rate"]) for r in rows]
            dates = [tenor_to_date(reference_date, t) for t in tenors]
        except CurveError:
            raise
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CurveError(f"{cid}: malformed curve row ({exc})") from exc
        if len(set(tenors)) != len(tenors) or len(set(dates)) != len(dates):
            raise CurveError(f"{cid}: duplicate tenors")
        if max(dates) > add_months(reference_date, 12 * 120):
            raise CurveError(f"{cid}: tenor beyond 120 years")
        if kind == "zero":
            comp = setting("compounding", "continuous")
            curves[cid] = YieldCurve.from_zero_rates(cid, reference_date, tenors, rates, comp)
        elif kind == "par":
            try:
                freq = int(setting("frequency", "2"))
                dc = DayCount.parse(setting("day_count", "30/360-BB"))
                if freq not in (1, 2, 4, 12):
                    raise ValueError(f"frequency {freq} not in (1, 2, 4, 12)")
            except (ValueError, TypeError) as exc:
                raise CurveError(f"{cid}: bad par-curve setting ({exc})") from exc
            curves[cid] = YieldCurve.bootstrap_par(cid, reference_date, tenors, rates, freq, dc)
        else:
            raise CurveError(f"{cid}: unknown node type {kind!r} (zero|par)")
    return curves


__all__ = ["CurveError", "YieldCurve", "CurveNode", "curves_from_records", "tenor_to_date",
           "parse_date"]
