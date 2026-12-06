"""Adapter that builds the equivalent QuantLib objects for a ``TermSheet``.

Used only by the parity tests and the benchmark baseline; QuantLib is a
test/bench dependency, never a runtime one. Mapping notes:

* ACT/ACT-ICMA -> ``ActualActual(ISMA)`` with coupon reference periods.
* 30E/360-ISDA -> ``Thirty360(ISDA, maturity)`` (termination-date rule).
* Calendars -> ``BespokeCalendar`` with Sat/Sun weekends + our holidays.
* Ex-coupon -> calendar-day period on ``NullCalendar``, as in the engine.
"""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from .calendar import BusinessDayConvention, Calendar
from .cashflows import build_legs
from .curve import YieldCurve
from .daycount import DayCount
from .termsheet import BondType, TermSheet

BDC = {
    BusinessDayConvention.UNADJUSTED: ql.Unadjusted,
    BusinessDayConvention.FOLLOWING: ql.Following,
    BusinessDayConvention.MODIFIED_FOLLOWING: ql.ModifiedFollowing,
    BusinessDayConvention.PRECEDING: ql.Preceding,
    BusinessDayConvention.MODIFIED_PRECEDING: ql.ModifiedPreceding,
}
FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
_CAL_CACHE: dict[Calendar, ql.Calendar] = {}


def qd(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def to_date(d: ql.Date) -> date:
    return date(d.year(), d.month(), d.dayOfMonth())


def daycounter(dc: DayCount, termination: date | None = None) -> ql.DayCounter:
    return {
        DayCount.ACT_ACT_ICMA: lambda: ql.ActualActual(ql.ActualActual.ISMA),
        DayCount.ACT_ACT_ISDA: lambda: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_AFB: lambda: ql.ActualActual(ql.ActualActual.AFB),
        DayCount.ACT_365F: ql.Actual365Fixed,
        DayCount.ACT_360: ql.Actual360,
        DayCount.THIRTY_360_US: lambda: ql.Thirty360(ql.Thirty360.USA),
        DayCount.THIRTY_360_BB: lambda: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: lambda: ql.Thirty360(ql.Thirty360.European),
        DayCount.THIRTY_E_360_ISDA: lambda: ql.Thirty360(ql.Thirty360.ISDA, qd(termination)),
    }[dc]()


def calendar(cal: Calendar) -> ql.Calendar:
    if cal not in _CAL_CACHE:
        c = ql.BespokeCalendar(f"{cal.name}-{len(_CAL_CACHE)}")
        c.addWeekend(ql.Saturday)
        c.addWeekend(ql.Sunday)
        for h in sorted(cal.holidays):
            c.addHoliday(qd(h))
        _CAL_CACHE[cal] = c
    return _CAL_CACHE[cal]


def schedule(ts: TermSheet) -> ql.Schedule:
    return ql.Schedule(qd(ts.issue_date), qd(ts.maturity), ql.Period(FREQ[ts.frequency]),
                       calendar(ts.calendar), BDC[ts.accrual_convention], ql.Unadjusted,
                       ql.DateGeneration.Backward, ts.end_of_month,
                       qd(ts.first_coupon) if ts.first_coupon else ql.Date())


def bond(ts: TermSheet, settlement_days: int) -> ql.Bond:
    """Equivalent QuantLib bond (fixed, zero, amortising; maturity workout)."""
    cal = calendar(ts.calendar)
    if ts.bond_type is BondType.ZERO:
        return ql.ZeroCouponBond(settlement_days, cal, 100.0, qd(ts.maturity),
                                 BDC[ts.payment_convention], ts.redemption, qd(ts.issue_date))
    if ts.bond_type is BondType.FRN:
        raise ValueError("FRN parity is checked against closed-form invariants instead")
    sched = schedule(ts)
    dc = daycounter(ts.day_count, ts.maturity)
    ex = ql.Period(ts.ex_coupon_days, ql.Days) if ts.ex_coupon_days else ql.Period()
    if ts.bond_type is BondType.AMORTIZING:
        notionals = [c.nominal for c in build_legs(ts)[0].coupons]
        return ql.AmortizingFixedRateBond(settlement_days, notionals, sched, [ts.coupon_rate], dc,
                                          BDC[ts.payment_convention], qd(ts.issue_date), ex,
                                          ql.NullCalendar(), ql.Unadjusted, False)
    return ql.FixedRateBond(settlement_days, 100.0, sched, [ts.coupon_rate], dc,
                            BDC[ts.payment_convention], ts.redemption, qd(ts.issue_date), cal, ex,
                            ql.NullCalendar(), ql.Unadjusted, False)


def discount_curve(curve: YieldCurve) -> ql.YieldTermStructure:
    dates = [qd(curve.reference_date)] + [qd(n.date) for n in curve.nodes]
    dfs = [1.0] + [n.df for n in curve.nodes]
    c = ql.DiscountCurve(dates, dfs, ql.Actual365Fixed())
    c.enableExtrapolation()
    return c
