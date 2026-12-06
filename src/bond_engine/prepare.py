"""Settlement-specific view of a leg: the bridge from dates to arrays.

``prepare`` turns one workout leg plus a settlement date into the numbers
the vectorised kernel needs:

* effective amounts (ex-coupon flows zeroed, FRN coupons projected),
* yield exponents ``T_i`` - cumulative *stepwise* day-count times from
  settlement, exactly as QuantLib ``CashFlows::npv`` builds them, so a full
  ACT/ACT-ICMA period contributes exactly ``1/frequency``,
* curve times (ACT/365F from the curve reference date),
* accrued interest, outstanding notional and the current coupon.

Only the first live flow needs settlement-specific date logic; the rest
comes from the leg's cached ``LegArrays`` with a few NumPy slices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from .cashflows import Coupon, Leg, outstanding_notional, stepwise_dt
from .curve import YieldCurve
from .daycount import year_fraction
from .termsheet import BondType


class MaturedError(ValueError):
    """The instrument has no cash flows after settlement."""


@dataclass(slots=True)
class Row:
    bond_id: str
    workout: str
    is_maturity: bool
    settlement: date
    redemption_date: date
    notional: float
    accrued: float
    current_coupon: float
    freq: int                     # yield compounding frequency
    curve: YieldCurve
    t_settle: float
    pay_ord: np.ndarray           # int64 ordinals of live flows
    amount: np.ndarray            # effective amounts
    T: np.ndarray                 # cumulative stepwise yield exponents
    tc: np.ndarray                # curve times
    # FRN re-projection: amount = nominal * (DF(tas)/DF(tae) - 1) + margin_leg
    proj_tas: np.ndarray          # NaN -> not projected
    proj_tae: np.ndarray
    proj_nominal: np.ndarray
    proj_margin_leg: np.ndarray
    warnings: list[str] = field(default_factory=list)

    @property
    def pay(self) -> list[date]:
        return [date.fromordinal(int(o)) for o in self.pay_ord]


def settlement_date(leg: Leg, valuation: date, default_days: int) -> date:
    ts = leg.termsheet
    days = ts.settlement_days if ts.settlement_days is not None else default_days
    settle = ts.calendar.advance_business_days(valuation, days)
    if settle < ts.issue_date:          # when-issued trade: settles on the issue date,
        settle = ts.calendar.adjust(ts.issue_date)   # rolled to a business day
    return settle


def _fixed_or_proxy_rate(c: Coupon, leg: Leg, curve: YieldCurve, valuation: date,
                         warnings: list[str]) -> float | None:
    """Rate of a coupon that is already fixed, else ``None`` (project it)."""
    if c.rate is not None:
        return c.rate
    ts = leg.termsheet
    if c.accrual_start < valuation or (c.accrual_start == valuation and ts.index_fixing is not None):
        if ts.index_fixing is not None:
            return ts.index_fixing + ts.coupon_rate
        te = curve.time(c.accrual_end)
        proxy = (1.0 / curve.df_scalar(te) - 1.0) / max(te, 1.0 / 365.0)
        msg = (f"index_fixing missing for period starting {c.accrual_start}; "
               f"proxied at {proxy:.4%}")
        if msg not in warnings:
            warnings.append(msg)
        return proxy + ts.coupon_rate
    return None


def prepare(leg: Leg, settlement: date, curve: YieldCurve, valuation: date) -> Row:
    ts = leg.termsheet
    A = leg.arrays
    s_ord = settlement.toordinal()
    i0 = int(np.searchsorted(A.pay_ord, s_ord, side="right"))
    if i0 >= len(A.pay_ord):
        raise MaturedError(f"{ts.bond_id}: no cash flows after settlement {settlement}")
    if settlement < curve.reference_date:
        raise ValueError(f"{ts.bond_id}: settlement precedes curve reference date")
    flows = leg.flows
    ref_ord = curve.reference_date.toordinal()
    warnings: list[str] = []

    pay_ord = A.pay_ord[i0:]
    is_cp = A.is_coupon[i0:]
    amount = A.amount[i0:].copy()
    ex = is_cp & (A.ex_ord[i0:] <= s_ord)
    tc = (pay_ord - ref_ord) / 365.0
    n = len(pay_ord)
    proj_tas = np.full(n, np.nan)
    proj_tae = np.full(n, np.nan)
    proj_nominal = np.zeros(n)
    proj_margin = np.zeros(n)
    rate_of: dict[int, float] = {}

    floating = np.flatnonzero(np.isnan(amount))
    if floating.size:
        nominal, yf = A.nominal[i0:], A.accrual_yf[i0:]
        project = []
        for k in floating:
            rate = _fixed_or_proxy_rate(flows[i0 + k], leg, curve, valuation, warnings)
            if rate is None:
                project.append(k)
            else:
                rate_of[int(k)] = rate
                amount[k] = nominal[k] * rate * yf[k]
        if project:
            p = np.array(project)
            tas = (A.acc_start_ord[i0:][p] - ref_ord) / 365.0
            tae = (A.acc_end_ord[i0:][p] - ref_ord) / 365.0
            dfs, dfe = curve.df(tas), curve.df(tae)
            margin_leg = nominal[p] * ts.coupon_rate * yf[p]
            amount[p] = nominal[p] * (dfs / dfe - 1.0) + margin_leg
            for k, fwd_amt in zip(p, amount[p]):
                rate_of[int(k)] = fwd_amt / (nominal[k] * yf[k]) if nominal[k] * yf[k] else 0.0
            keep = ~ex[p]
            proj_tas[p[keep]], proj_tae[p[keep]] = tas[keep], tae[keep]
            proj_nominal[p[keep]], proj_margin[p[keep]] = nominal[p][keep], margin_leg[keep]
    amount[ex] = 0.0

    dt = A.dt_static[i0:].copy()
    dt[0] = stepwise_dt(flows[i0], settlement, True, ts)
    T = np.cumsum(dt)

    # accrued interest on the coupons paying at the next payment date
    accrued = current = 0.0
    dc, term = ts.day_count, ts.maturity
    for k in range(n):
        if pay_ord[k] != pay_ord[0]:
            break
        f = flows[i0 + k]
        if not isinstance(f, Coupon):
            continue
        rate = f.rate if f.rate is not None else rate_of[k]
        current += abs(f.nominal * rate * f.accrual_yf)
        if settlement <= f.accrual_start or settlement > f.pay_date:
            continue
        if f.trading_ex(settlement):
            accrued -= f.nominal * rate * year_fraction(
                dc, settlement, max(settlement, f.accrual_end), f.ref_start, f.ref_end, term)
        else:
            accrued += f.nominal * rate * year_fraction(
                dc, f.accrual_start, min(settlement, f.accrual_end), f.ref_start, f.ref_end, term)
    if ts.bond_type is BondType.ZERO:
        accrued = 0.0
    notional = outstanding_notional(leg, settlement)
    if notional <= 0:
        raise MaturedError(f"{ts.bond_id}: no notional outstanding at {settlement}")
    if not math.isfinite(accrued):
        raise ValueError(f"{ts.bond_id}: non-finite accrued interest")
    return Row(bond_id=ts.bond_id, workout=leg.workout, is_maturity=leg.workout == "maturity",
               settlement=settlement, redemption_date=leg.redemption_date, notional=notional,
               accrued=accrued, current_coupon=current, freq=ts.compounding_frequency,
               curve=curve, t_settle=(s_ord - ref_ord) / 365.0, pay_ord=pay_ord, amount=amount,
               T=T, tc=tc, proj_tas=proj_tas, proj_tae=proj_tae, proj_nominal=proj_nominal,
               proj_margin_leg=proj_margin, warnings=warnings)
