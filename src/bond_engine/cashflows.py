"""Coupon schedules and cash-flow legs.

Schedule generation mirrors the ICMA/QuantLib *backward* rule: dates are
generated from maturity as ``maturity - k * tenor`` (anchored, never
iterated), so a front stub appears when the issue date is off-cycle. An
explicit ``first_coupon`` creates a short or long first period.

Each coupon carries its ICMA *reference period*. Regular periods use the
period itself; a stub uses the notional period adjacent to it, so an
ACT/ACT-ICMA regular coupon is exactly ``rate / frequency`` and a stub is
prorated against the nominal period length.

Accrual dates follow ``accrual_convention`` (bond market default:
unadjusted). Payment dates follow ``payment_convention``. The leg is
settlement-independent and therefore cached per term sheet.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from functools import cached_property
from typing import NamedTuple

import numpy as np

from .calendar import BusinessDayConvention, Calendar
from .dates import add_months, end_of_month, is_end_of_month
from .daycount import year_fraction
from .termsheet import BondType, TermSheet, TermSheetError

_U = BusinessDayConvention.UNADJUSTED


class Coupon(NamedTuple):
    """One accrual period. Immutable; a NamedTuple because legs hold millions."""

    accrual_start: date
    accrual_end: date
    ref_start: date
    ref_end: date
    pay_date: date
    ex_date: date | None
    nominal: float
    accrual_yf: float
    rate: float | None          # None -> floating, projected from the curve

    @property
    def amount(self) -> float:
        if self.rate is None:
            raise ValueError("floating coupon amount requires a curve projection")
        return self.nominal * self.rate * self.accrual_yf

    def trading_ex(self, settlement: date) -> bool:
        return self.ex_date is not None and self.ex_date <= settlement


class Principal(NamedTuple):
    pay_date: date
    amount: float
    is_final: bool


Flow = Coupon | Principal


_NO_EX = np.iinfo(np.int64).max


@dataclass(frozen=True)
class LegArrays:
    """Settlement-independent columns of a leg, computed once and cached.

    ``dt_static[k]`` (k >= 1) is the QuantLib stepwise yield exponent of
    flow ``k`` measured from flow ``k-1``'s payment date. Only the first
    flow alive at settlement needs a settlement-specific exponent, so a
    re-price at a new settlement date costs one day-count call, not one
    per cash flow.
    """

    pay_ord: np.ndarray        # int64 ordinals
    amount: np.ndarray         # NaN for floating coupons (projected later)
    is_coupon: np.ndarray
    ex_ord: np.ndarray         # int64; _NO_EX when no ex-coupon date
    acc_start_ord: np.ndarray
    acc_end_ord: np.ndarray
    nominal: np.ndarray
    accrual_yf: np.ndarray
    dt_static: np.ndarray
    principal_ord: np.ndarray  # pay ordinals of principal flows
    notional_after: np.ndarray  # notional outstanding after each principal flow


def stepwise_dt(f: "Flow", last: date, settlement_like: bool, ts: TermSheet) -> float:
    """QuantLib ``getStepwiseDiscountTime`` for one flow from ``last``."""
    dc, term = ts.day_count, ts.maturity
    if isinstance(f, Coupon):
        if last != f.accrual_start:
            return (year_fraction(dc, f.accrual_start, f.pay_date, f.ref_start, f.ref_end, term)
                    - year_fraction(dc, f.accrual_start, last, f.ref_start, f.ref_end, term))
        if f.pay_date == f.accrual_end:
            return f.accrual_yf           # identical arguments -> identical value
        return year_fraction(dc, last, f.pay_date, f.ref_start, f.ref_end, term)
    ref_start = add_months(f.pay_date, -12) if settlement_like else last
    return year_fraction(dc, last, f.pay_date, ref_start, f.pay_date, term)


@dataclass(frozen=True)
class Leg:
    """All contractual flows of one workout scenario, ordered by pay date."""

    termsheet: TermSheet
    flows: tuple[Flow, ...]
    redemption_date: date        # final principal pay date of this scenario
    workout: str                 # "maturity" or "call:YYYY-MM-DD"

    @property
    def coupons(self) -> tuple[Coupon, ...]:
        return tuple(f for f in self.flows if isinstance(f, Coupon))

    @cached_property
    def arrays(self) -> LegArrays:
        fl = self.flows
        n = len(fl)
        is_cp = np.fromiter((isinstance(f, Coupon) for f in fl), dtype=bool, count=n)
        amount = np.array([(f.amount if f.rate is not None else np.nan) if isinstance(f, Coupon)
                           else f.amount for f in fl], dtype=np.float64)
        dt = np.zeros(n)
        for k in range(1, n):
            dt[k] = stepwise_dt(fl[k], fl[k - 1].pay_date, False, self.termsheet)
        cp = [f if isinstance(f, Coupon) else None for f in fl]
        prs = [f for f in fl if isinstance(f, Principal)]
        after, notional = [], self.termsheet.face
        for p in prs:
            notional = 0.0 if p.is_final else notional - p.amount
            after.append(max(notional, 0.0))
        return LegArrays(
            principal_ord=np.array([p.pay_date.toordinal() for p in prs], dtype=np.int64),
            notional_after=np.array(after, dtype=np.float64),
            pay_ord=np.array([f.pay_date.toordinal() for f in fl], dtype=np.int64),
            amount=amount, is_coupon=is_cp,
            ex_ord=np.array([c.ex_date.toordinal() if c is not None and c.ex_date else _NO_EX
                             for c in cp], dtype=np.int64),
            acc_start_ord=np.array([c.accrual_start.toordinal() if c else 0 for c in cp],
                                   dtype=np.int64),
            acc_end_ord=np.array([c.accrual_end.toordinal() if c else 0 for c in cp],
                                 dtype=np.int64),
            nominal=np.array([c.nominal if c else 0.0 for c in cp], dtype=np.float64),
            accrual_yf=np.array([c.accrual_yf if c else 0.0 for c in cp], dtype=np.float64),
            dt_static=dt,
        )


# --------------------------------------------------------------------- schedule
def _advance_months(cal: Calendar, d: date, months: int,
                    bdc: BusinessDayConvention, eom: bool) -> date:
    """QuantLib ``Calendar::advance`` for month units."""
    d1 = add_months(d, months)
    if eom:
        if bdc is _U:
            if is_end_of_month(d):
                return end_of_month(d1)
        elif cal.is_end_of_month(d):
            return cal.end_of_month(d1)
    return cal.adjust(d1, bdc)


def build_schedule(ts: TermSheet) -> tuple[list[date], list[bool]]:
    """Accrual boundary dates and per-period regularity flags (backward rule)."""
    cal, conv, step = ts.calendar, ts.accrual_convention, ts.months_per_period
    seed = ts.maturity
    dates = [seed]
    regular: list[bool] = []
    exit_date = ts.first_coupon or ts.issue_date
    adj = (lambda d: d) if conv is _U else (lambda d: cal.adjust(d, conv))
    periods = 1
    while True:
        temp = add_months(seed, -periods * step, eom=ts.end_of_month)
        if temp < exit_date:
            if ts.first_coupon is not None and adj(dates[-1]) != adj(ts.first_coupon):
                dates.append(ts.first_coupon)
                regular.append(add_months(dates[-2], -step, eom=ts.end_of_month)
                               == ts.first_coupon)
            break
        if adj(dates[-1]) != adj(temp):        # skip duplicates after adjustment
            dates.append(temp)
            regular.append(True)
        periods += 1
    if adj(dates[-1]) != adj(ts.issue_date):
        dates.append(ts.issue_date)
        regular.append(False)
    dates.reverse()
    regular.reverse()

    # adjustments (first date adjusted; termination date left unadjusted)
    if conv is not _U:
        dates[0] = cal.adjust(dates[0], conv)
    if ts.end_of_month and cal.is_end_of_month(seed):
        for i in range(1, len(dates) - 1):
            if dates[i] == ts.first_coupon:
                dates[i] = cal.adjust(dates[i], conv)
            else:
                dates[i] = cal.adjust(end_of_month(dates[i]), conv)
    else:
        for i in range(1, len(dates) - 1):
            dates[i] = cal.adjust(dates[i], conv)
    if len(dates) >= 2 and dates[-2] >= dates[-1]:
        if len(regular) >= 2:
            regular[-2] = dates[-2] == dates[-1]
        dates[-2] = dates[-1]
        dates.pop()
        regular.pop()
    if len(dates) >= 2 and dates[1] <= dates[0]:
        regular[1] = dates[1] == dates[0]
        dates[1] = dates[0]
        dates.pop(0)
        regular.pop(0)
    if len(dates) < 2 or any(b <= a for a, b in zip(dates, dates[1:])):
        raise TermSheetError(f"{ts.bond_id}: degenerate coupon schedule {dates}")
    return dates, regular


# -------------------------------------------------------------------------- leg
def _ref_period(ts: TermSheet, dates: list[date], regular: list[bool], i: int) -> tuple[date, date]:
    """Reference (quasi-coupon) period of accrual period ``i`` (FixedRateLeg rule)."""
    start, end = dates[i], dates[i + 1]
    cal, conv, step, eom = ts.calendar, ts.accrual_convention, ts.months_per_period, ts.end_of_month
    n = len(dates) - 1
    if i == 0:
        if not regular[0]:
            return _advance_months(cal, end, -step, conv, eom), end
        return start, end
    if i == n - 1 and not regular[i]:
        return start, _advance_months(cal, start, step, conv, eom)
    return start, end


def _pay_date(ts: TermSheet, accrual_end: date, final: bool) -> date:
    conv = ts.payment_convention
    if final and ts.maturity_convention is not None:
        conv = ts.maturity_convention
    return ts.calendar.adjust(accrual_end, conv)


def _ex_date(ts: TermSheet, pay: date) -> date | None:
    if ts.ex_coupon_days <= 0:
        return None
    return pay - timedelta(days=ts.ex_coupon_days)


def _zero_leg(ts: TermSheet) -> Leg:
    pay = _pay_date(ts, ts.maturity, final=True)
    flows = (Principal(pay, ts.face * ts.redemption / 100.0, True),)
    return Leg(ts, flows, pay, "maturity")


_LEG_CACHE: dict[TermSheet, tuple[Leg, ...]] = {}
LEG_CACHE_MAX = 1_000_000


def build_legs(ts: TermSheet) -> tuple[Leg, ...]:
    """Legs for a term sheet, memoised (term sheets are immutable values).

    The cache is a plain dict: get/set are atomic under the GIL, and a race
    can only compute the same immutable value twice. It is bounded by a
    wholesale clear, which is cheap and keeps memory predictable.
    """
    legs = _LEG_CACHE.get(ts)
    if legs is None:
        legs = _build_legs(ts)
        if len(_LEG_CACHE) >= LEG_CACHE_MAX:
            _LEG_CACHE.clear()
        _LEG_CACHE[ts] = legs
    return legs


def is_cached(ts: TermSheet) -> bool:
    return ts in _LEG_CACHE


def clear_cache() -> None:
    _LEG_CACHE.clear()


def _build_legs(ts: TermSheet) -> tuple[Leg, ...]:
    """Maturity leg first, then one truncated leg per call date."""
    if ts.bond_type is BondType.ZERO:
        return (_zero_leg(ts),)
    dates, regular = build_schedule(ts)
    n = len(dates) - 1
    amort = dict(ts.amortization)
    unknown = set(amort) - set(dates[1:-1])
    if unknown:
        raise TermSheetError(f"{ts.bond_id}: amortization dates {sorted(map(str, unknown))} "
                             "are not coupon dates")
    calls = dict(ts.call_schedule)
    unknown = set(calls) - set(dates[1:-1])
    if unknown:
        raise TermSheetError(f"{ts.bond_id}: call dates {sorted(map(str, unknown))} "
                             "are not coupon dates")
    rate = None if ts.bond_type is BondType.FRN else ts.coupon_rate

    coupons: list[Coupon] = []
    principals: list[Principal] = []
    outstanding = ts.face
    for i in range(n):
        start, end = dates[i], dates[i + 1]
        rs, re_ = _ref_period(ts, dates, regular, i)
        final = i == n - 1
        pay = _pay_date(ts, end, final)
        if final and ts.maturity_convention is not None and pay < end:
            # SEBI rule: redemption moved to the previous working day pays
            # interest only up to that day, so the last accrual period ends
            # on the actual payment date.
            end = pay
        yf = year_fraction(ts.day_count, start, end, rs, re_, termination=ts.maturity)
        coupons.append(Coupon(start, end, rs, re_, pay, _ex_date(ts, pay), outstanding, yf, rate))
        if final:
            principals.append(Principal(pay, outstanding * ts.redemption / 100.0, True))
        elif end in amort:
            repaid = ts.face * amort[end]
            principals.append(Principal(pay, repaid, False))
            outstanding -= repaid
    if outstanding <= 0:
        raise TermSheetError(f"{ts.bond_id}: amortization exhausts principal before maturity")

    def merge(cps: list[Coupon], prs: list[Principal]) -> tuple[Flow, ...]:
        # coupon before principal on the same date (QuantLib stable sort)
        keyed = [(c.pay_date, 0, k, c) for k, c in enumerate(cps)]
        keyed += [(p.pay_date, 1, k, p) for k, p in enumerate(prs)]
        return tuple(x[3] for x in sorted(keyed, key=lambda x: x[:3]))

    legs = [Leg(ts, merge(coupons, principals), principals[-1].pay_date, "maturity")]
    for call_date, call_price in sorted(calls.items()):
        k = dates.index(call_date)              # call at the end of period k-1
        cps = coupons[:k]
        pay = cps[-1].pay_date
        prs = [p for p in principals if p.pay_date < pay and not p.is_final]
        prs.append(Principal(pay, cps[-1].nominal * call_price / 100.0, True))
        legs.append(Leg(ts, merge(cps, prs), pay, f"call:{call_date.isoformat()}"))
    return tuple(legs)


def outstanding_notional(leg: Leg, settlement: date) -> float:
    """Notional outstanding for a trade settling on ``settlement``.

    Changes on principal payment dates; on the payment date itself the
    payment has already happened (QuantLib ``Bond::notional``).
    """
    A = leg.arrays
    k = int(np.searchsorted(A.principal_ord, settlement.toordinal(), side="right"))
    return leg.termsheet.face if k == 0 else float(A.notional_after[k - 1])
