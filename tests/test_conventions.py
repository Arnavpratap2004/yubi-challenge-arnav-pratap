"""Unit tests: day counts, calendars, schedules (textbook and regression cases)."""
from __future__ import annotations

from datetime import date

import pytest
from conftest import bond

from bond_engine import BusinessDayConvention as BDC
from bond_engine import Calendar, DayCount, TermSheetError, year_fraction
from bond_engine.cashflows import build_legs, build_schedule
from bond_engine.dates import add_months

D = date


# ------------------------------------------------------------------ day counts
@pytest.mark.parametrize("dc,d1,d2,expected", [
    # ISDA 2006 Section 4.16 worked examples (Feb-2007 / Mar-2007 etc.)
    (DayCount.ACT_365F, D(2007, 12, 28), D(2008, 2, 28), 62 / 365),
    (DayCount.ACT_360, D(2007, 12, 28), D(2008, 2, 28), 62 / 360),
    (DayCount.ACT_ACT_ISDA, D(2007, 12, 28), D(2008, 2, 28), 4 / 365 + 58 / 366),
    (DayCount.ACT_ACT_ISDA, D(2007, 12, 28), D(2008, 12, 28), 4 / 365 + 362 / 366),
    (DayCount.THIRTY_360_BB, D(2007, 1, 31), D(2007, 2, 28), 28 / 360),
    (DayCount.THIRTY_360_BB, D(2007, 1, 31), D(2007, 3, 31), 60 / 360),
    (DayCount.THIRTY_E_360, D(2007, 1, 31), D(2007, 3, 31), 60 / 360),
    (DayCount.THIRTY_E_360, D(2007, 2, 28), D(2007, 3, 31), 32 / 360),
    (DayCount.THIRTY_E_360_ISDA, D(2007, 2, 28), D(2007, 3, 31), 30 / 360),   # Feb EOM -> 30
    (DayCount.THIRTY_360_US, D(2007, 2, 28), D(2008, 2, 29), 360 / 360),       # both Feb EOM
    (DayCount.THIRTY_360_US, D(2007, 2, 28), D(2007, 3, 31), 30 / 360),
    (DayCount.ACT_ACT_AFB, D(2023, 6, 1), D(2024, 5, 31), 365 / 366),         # spans 29-Feb
    (DayCount.ACT_ACT_AFB, D(2022, 6, 1), D(2023, 5, 31), 364 / 365),
])
def test_textbook_values(dc, d1, d2, expected):
    assert year_fraction(dc, d1, d2) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_icma_full_period_is_exactly_one_over_frequency(freq):
    for start in (D(2023, 1, 31), D(2024, 2, 29), D(2025, 8, 31), D(2026, 3, 15)):
        end = add_months(start, 12 // freq)
        assert year_fraction(DayCount.ACT_ACT_ICMA, start, end, start, end) == 1.0 / freq


def test_icma_short_stub_prorates_against_nominal_period():
    # 3 months of a 6-month nominal period (181 days) -> 0.5 * 90/181
    got = year_fraction(DayCount.ACT_ACT_ICMA, D(2025, 4, 1), D(2025, 6, 30),
                        D(2024, 12, 31), D(2025, 6, 30))
    assert got == pytest.approx(0.5 * 90 / 181, abs=1e-15)


def test_icma_long_stub_splits_at_notional_coupon():
    # long first period 2025-02-10 -> 2025-12-31, reference 2025-06-30..2025-12-31
    got = year_fraction(DayCount.ACT_ACT_ICMA, D(2025, 2, 10), D(2025, 12, 31),
                        D(2025, 6, 30), D(2025, 12, 31))
    # notional period before 30-Jun is 30-Dec -> 30-Jun (month clamp, no EOM rule)
    first = 0.5 * (D(2025, 6, 30) - D(2025, 2, 10)).days / (D(2025, 6, 30) - D(2024, 12, 30)).days
    assert got == pytest.approx(first + 0.5, abs=1e-15)


@pytest.mark.parametrize("dc", [d for d in DayCount if not d.value.startswith("30")])
def test_actual_conventions_are_antisymmetric_and_additive(dc):
    a, b, c = D(2023, 3, 17), D(2024, 2, 29), D(2026, 11, 2)
    assert year_fraction(dc, b, a) == -year_fraction(dc, a, b)
    if dc in (DayCount.ACT_365F, DayCount.ACT_360, DayCount.ACT_ACT_ISDA):
        assert year_fraction(dc, a, c) == pytest.approx(
            year_fraction(dc, a, b) + year_fraction(dc, b, c), abs=1e-14)


def test_unknown_day_count_rejected():
    with pytest.raises(ValueError):
        DayCount.parse("ACT/999")
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("SEBI") is DayCount.ACT_ACT_AFB


# ------------------------------------------------------------------- calendars
def test_business_day_conventions():
    cal = Calendar("X", frozenset({D(2026, 1, 26)}))       # Monday holiday
    sat = D(2026, 1, 31)                                    # Saturday, month end
    assert cal.adjust(sat, BDC.FOLLOWING) == D(2026, 2, 2)
    assert cal.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2026, 1, 30)
    assert cal.adjust(sat, BDC.PRECEDING) == D(2026, 1, 30)
    assert cal.adjust(D(2026, 2, 1), BDC.MODIFIED_PRECEDING) == D(2026, 2, 2)
    assert cal.adjust(D(2026, 1, 25), BDC.FOLLOWING) == D(2026, 1, 27)  # Sun + Mon holiday
    assert cal.adjust(sat, BDC.UNADJUSTED) == sat
    assert cal.advance_business_days(D(2026, 1, 23), 1) == D(2026, 1, 27)  # Fri T+1 over holiday


# -------------------------------------------------------------------- schedules
def test_eom_schedule_does_not_drift():
    """Regression: iterating 'date - 6M' turns 31-Aug -> 28-Feb -> 28-Aug."""
    ts = bond(issue_date=D(2020, 8, 31), maturity=D(2030, 8, 31), end_of_month=True)
    dates, _ = build_schedule(ts)
    assert all(d.day == (31 if d.month == 8 else 28 + (d.year % 4 == 0)) for d in dates)
    ts2 = bond(issue_date=D(2020, 8, 31), maturity=D(2030, 8, 31), end_of_month=False)
    dates2, _ = build_schedule(ts2)
    assert D(2029, 8, 31) in dates2, "anchored generation keeps the 31st without EOM too"


def test_front_stub_from_off_cycle_issue():
    ts = bond(issue_date=D(2025, 3, 1), maturity=D(2030, 1, 15))
    dates, regular = build_schedule(ts)
    assert dates[0] == D(2025, 3, 1) and dates[1] == D(2025, 7, 15)
    assert regular[0] is False and all(regular[1:])
    cp = build_legs(ts)[0].coupons
    assert cp[1].amount == pytest.approx(100 * 0.07 / 2, abs=1e-12)
    assert cp[0].amount < cp[1].amount


def test_regular_icma_coupons_are_exact_even_when_payment_rolls():
    """Regression: computing ICMA on *adjusted* dates gave 2.5275 instead of 2.5."""
    ts = bond(issue_date=D(2025, 6, 15), maturity=D(2030, 6, 15), coupon_rate=0.05,
              payment_convention=BDC.FOLLOWING)
    for c in build_legs(ts)[0].coupons:
        assert c.amount == pytest.approx(2.5, abs=1e-12)
        assert c.pay_date >= c.accrual_end
        assert c.pay_date.weekday() < 5


def test_explicit_long_first_coupon():
    ts = bond(issue_date=D(2026, 2, 10), maturity=D(2031, 6, 30), first_coupon=D(2027, 6, 30))
    cp = build_legs(ts)[0].coupons
    assert cp[0].accrual_start == D(2026, 2, 10) and cp[0].accrual_end == D(2027, 6, 30)
    assert cp[0].accrual_yf > 1.0                     # long period: more than two half-years
    assert all(c.amount == pytest.approx(3.5, abs=1e-12) for c in cp[1:])


def test_accrual_periods_are_contiguous_and_cover_life():
    ts = bond(issue_date=D(2024, 11, 3), maturity=D(2041, 2, 28), frequency=4,
              end_of_month=True, day_count=DayCount.THIRTY_360_US)
    cp = build_legs(ts)[0].coupons
    assert cp[0].accrual_start == ts.issue_date and cp[-1].accrual_end == ts.maturity
    assert all(a.accrual_end == b.accrual_start for a, b in zip(cp, cp[1:]))


def test_amortization_and_call_must_sit_on_coupon_dates():
    with pytest.raises(TermSheetError):
        build_legs(bond(bond_type="amortizing", amortization=((D(2029, 3, 3), 0.5),)))
    with pytest.raises(TermSheetError):
        build_legs(bond(call_schedule=((D(2029, 3, 3), 100.0),)))


@pytest.mark.parametrize("kw", [
    dict(maturity=D(2020, 1, 1)), dict(frequency=3), dict(face=0.0), dict(coupon_rate=-0.01),
    dict(coupon_rate=float("nan")), dict(ex_coupon_days=-1), dict(redemption=0.0),
    dict(first_coupon=D(2050, 1, 1)), dict(bond_type="zero", coupon_rate=0.05),
])
def test_invalid_term_sheets_rejected(kw):
    from bond_engine.termsheet import BondType
    if "bond_type" in kw:
        kw["bond_type"] = BondType.parse(kw["bond_type"])
    with pytest.raises(TermSheetError):
        bond(**kw)
