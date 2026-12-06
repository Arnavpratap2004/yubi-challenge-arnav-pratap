"""Edge conditions and adversarial inputs: the engine must price or refuse, never lie."""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest
from conftest import VAL, bond

from bond_engine import (
    BondType,
    BusinessDayConvention,
    Calendar,
    CurveError,
    DayCount,
    PricingEngine,
    Quote,
    QuoteType,
    TermSheet,
    TermSheetError,
    YieldCurve,
    trade_ticket,
)
from bond_engine.curve import curves_from_records

UNADJ = BusinessDayConvention.UNADJUSTED


def price(engine, ts, quote=None):
    r = engine.price_book([ts], [quote] if quote else [])
    return r.results[0] if r.results else r.rejections[0]


# ---------------------------------------------------------------- settlement
def test_settlement_on_issue_date_has_zero_accrued(curve):
    ts = bond(issue_date=VAL, maturity=date(2031, 12, 4), payment_convention=UNADJ)
    r = price(PricingEngine({"TEST": curve}, VAL, settlement_days=0), ts)
    assert r["accrued_interest"] == 0.0


def test_settlement_before_issue_is_clamped_to_issue(curve):
    ts = bond(issue_date=VAL + timedelta(days=10), maturity=date(2031, 12, 14))
    r = price(PricingEngine({"TEST": curve}, VAL, settlement_days=1), ts)
    assert r["settlement_date"] == ts.issue_date.isoformat()


def test_one_day_to_maturity_and_matured(curve):
    eng = PricingEngine({"TEST": curve}, VAL, settlement_days=0)
    ts = bond(issue_date=date(2021, 12, 7), maturity=date(2026, 12, 7), payment_convention=UNADJ)
    r = price(eng, ts, Quote("T1", QuoteType.YIELD, 0.07))
    assert r["remaining_cashflows"] == 2 and r["modified_duration"] < 0.01
    dead = bond(issue_date=date(2021, 12, 4), maturity=date(2026, 12, 4), payment_convention=UNADJ)
    rej = price(eng, dead)
    assert rej.stage == "schedule" and "no cash flows" in rej.reason


def test_t_plus_one_skips_holidays(curve):
    cal = Calendar("IN", frozenset({date(2026, 12, 7)}))
    ts = bond(calendar=cal)
    r = price(PricingEngine({"TEST": curve}, VAL, settlement_days=1), ts)
    assert r["settlement_date"] == "2026-12-08"            # Fri -> (Mon holiday) -> Tue


# ------------------------------------------------------------ extreme yields
@pytest.mark.parametrize("y", [-0.009, -0.0001, 0.0, 1e-9, 0.35, 2.5])
def test_extreme_but_valid_yields_round_trip(engine, y):
    ts = bond(maturity=date(2045, 1, 15))
    r = price(engine, ts, Quote("T1", QuoteType.YIELD, y))
    back = price(engine, ts, Quote("T1", QuoteType.CLEAN, r["clean_price"]))
    assert back["yield_to_maturity"] == pytest.approx(y, abs=1e-9)


def test_unsolvable_quote_is_quarantined_not_guessed(engine):
    ts = bond(maturity=date(2027, 1, 15))
    rej = price(engine, ts, Quote("T1", QuoteType.CLEAN, 5.0))   # implies yield >> 1000%
    assert rej.stage == "solve" and "fail-closed" in rej.reason


@pytest.mark.parametrize("kind,value", [(QuoteType.CLEAN, 0.0), (QuoteType.CLEAN, -5.0),
                                        (QuoteType.YIELD, 7.25), (QuoteType.YIELD, math.nan),
                                        (QuoteType.SPREAD, 1e6), (QuoteType.DIRTY, math.inf)])
def test_insane_quotes_rejected_at_the_boundary(kind, value):
    with pytest.raises(ValueError):
        Quote("X", kind, value)


def test_stale_and_future_quotes(curve):
    eng = PricingEngine({"TEST": curve}, VAL, max_quote_age_days=3)
    stale = price(eng, bond(), Quote("T1", QuoteType.CLEAN, 101.0, VAL - timedelta(days=10)))
    assert stale["price_source"] == "model_fallback" and stale["warnings"]
    future = price(eng, bond(), Quote("T1", QuoteType.CLEAN, 101.0, VAL + timedelta(days=1)))
    assert future.stage == "quote"


# ------------------------------------------------------------ calendar edges
def test_leap_day_maturity_30e360_isda_termination_rule(curve):
    ts = bond(issue_date=date(2023, 2, 28), maturity=date(2028, 2, 29), frequency=1,
              day_count=DayCount.THIRTY_E_360_ISDA, end_of_month=True, coupon_rate=0.0275)
    from bond_engine.cashflows import build_legs
    cps = build_legs(ts)[0].coupons
    assert [c.accrual_end.day for c in cps] == [29, 28, 28, 28, 29]
    # last period ends on the termination date: Feb-29 is NOT rolled to 30
    assert cps[-1].accrual_yf == pytest.approx((360 - 1) / 360, abs=1e-15)


def test_modified_following_does_not_cross_month_end(curve):
    ts = bond(issue_date=date(2025, 5, 31), maturity=date(2030, 5, 31), end_of_month=True,
              payment_convention=BusinessDayConvention.MODIFIED_FOLLOWING)
    from bond_engine.cashflows import build_legs
    for c in build_legs(ts)[0].coupons:
        assert c.pay_date.month == c.accrual_end.month and c.pay_date.weekday() < 5


def test_monthly_fifty_year_bond(curve):
    ts = bond(issue_date=date(2026, 1, 15), maturity=date(2076, 1, 15), frequency=12)
    r = price(PricingEngine({"TEST": curve}, VAL), ts, Quote("T1", QuoteType.YIELD, 0.072))
    assert r["remaining_cashflows"] == 590 + 1
    assert 10 < r["modified_duration"] < 15


def test_zero_coupon_fixed_bond_is_allowed(engine):
    r = price(engine, bond(coupon_rate=0.0), Quote("T1", QuoteType.YIELD, 0.05))
    assert r["accrued_interest"] == 0.0 and r["clean_price"] < 100


# ------------------------------------------------------------- market data
@pytest.mark.parametrize("rows,msg", [
    ([{"curve_id": "X", "tenor": "1Y", "rate": "0.05"}, {"curve_id": "X", "tenor": "1Y", "rate": "0.06"}],
     "duplicate"),
    ([{"curve_id": "X", "tenor": "1Y", "rate": "nan"}], "finite"),
    ([{"curve_id": "X", "tenor": "-1", "rate": "0.05"}], "positive"),
    ([{"curve_id": "X", "tenor": "1Y", "rate": "0.05"}, {"curve_id": "X", "tenor": "2Y", "rate": "-0.20"}],
     "policy band"),
    ([{"curve_id": "X", "tenor": "1Y", "rate": "abc"}], "malformed"),
    ([{"curve_id": "X", "tenor": "1Y", "rate": "0.05", "type": "zero"},
      {"curve_id": "X", "tenor": "2Y", "rate": "0.05", "type": "par"}], "mixed"),
])
def test_bad_curves_fail_the_run(rows, msg):
    with pytest.raises(CurveError, match=msg):
        curves_from_records(rows, VAL)


def test_curve_must_match_valuation_date(curve):
    with pytest.raises(CurveError):
        PricingEngine({"TEST": curve}, VAL + timedelta(days=1))


def test_negative_rates_are_supported():
    c = YieldCurve.from_zero_rates("EUR", VAL, ["1Y", "5Y", "10Y"], [-0.006, -0.004, -0.001])
    eng = PricingEngine({"EUR": c}, VAL)
    r = price(eng, bond(curve_id="EUR", coupon_rate=0.0))
    assert r["clean_price"] > 100 and r["yield_to_maturity"] < 0


def test_unknown_curve_id_is_a_market_data_rejection(engine):
    rej = price(engine, bond(curve_id="NOPE"))
    assert rej.stage == "market_data"


def test_duplicate_bond_ids_are_never_priced(engine):
    r = engine.price_book([bond(), bond(coupon_rate=0.08)])
    assert not r.results and len(r.rejections) == 2


# -------------------------------------------------------- term-sheet parsing
@pytest.mark.parametrize("patch", [
    {"coupon_rate": "seven"}, {"maturity": "2030-13-01"}, {"frequency": "2.5"},
    {"day_count": "ACT/999"}, {"payment_convention": "sideways"}, {"end_of_month": "maybe"},
    {"bond_id": ""}, {"calendar": "MARS"}, {"amortization": "2028-01-15:1.5"},
])
def test_malformed_records_raise_termsheet_error(patch):
    rec = {"bond_id": "R1", "issue_date": "2024-01-15", "maturity": "2034-01-15",
           "coupon_rate": "0.07", "frequency": "2", "day_count": "ACT/ACT-ICMA"}
    rec.update(patch)
    with pytest.raises(TermSheetError):
        TermSheet.from_record(rec)


def test_frn_without_fixing_is_priced_with_explicit_warning(curve):
    ts = TermSheet("F1", date(2026, 10, 1), date(2031, 10, 1), 0.01, 4, DayCount.ACT_360,
                   bond_type=BondType.FRN, curve_id="TEST")
    r = price(PricingEngine({"TEST": curve}, VAL), ts)
    assert any("index_fixing missing" in w for w in r["warnings"])


# ------------------------------------------------------------------ money
def test_trade_ticket_uses_exact_decimal_rounding():
    t = trade_ticket(101.234567, 1.0049999999, 2_500_000)
    assert t["principal"] == "2530864.18" and t["accrued"] == "25125.00"
    assert t["consideration"] == "2555989.18"


def test_price_one_drilldown_contains_cashflows_and_profile(engine):
    out = engine.price_one(bond(), Quote("T1", QuoteType.YIELD, 0.071))
    assert out["ok"] and len(out["cashflows"]) == out["remaining_cashflows"]
    pv = sum(c["present_value"] for c in out["cashflows"])
    assert pv == pytest.approx(out["dirty_price"], rel=1e-9)
    prices = [p["dirty_price"] for p in out["price_yield_profile"]]
    assert all(np.diff(prices) < 0)
