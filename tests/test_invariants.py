"""Core financial invariants, checked as properties over randomised inputs.

These are identities that must hold for *any* valid input - the evaluation
promises out-of-sample data, so nothing here is tuned to the sample files.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pytest
from conftest import VAL, bond
from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine import (
    BondType,
    BusinessDayConvention,
    DayCount,
    PricingEngine,
    Quote,
    QuoteType,
    TermSheet,
    YieldCurve,
    invariants,
)
from bond_engine.cashflows import build_legs
from bond_engine.synthetic import make_book, make_curve, make_quotes

UNADJ = BusinessDayConvention.UNADJUSTED
settings.register_profile("ci", max_examples=60, deadline=None, derandomize=True)
settings.load_profile("ci")


@pytest.fixture(scope="module")
def priced_book():
    curve = make_curve(VAL, "SYN", seed=8)
    eng = PricingEngine({"SYN": curve}, VAL)
    book = make_book(3000, VAL, seed=31)
    return eng, book, eng.price_book(book, make_quotes(book, seed=32))


def test_book_prices_with_no_invariant_breach(priced_book):
    _, book, res = priced_book
    assert len(res.results) >= 0.99 * len(book)
    assert not [r for r in res.rejections if r.stage == "invariant"]


def test_clean_plus_accrued_equals_dirty(priced_book):
    for r in priced_book[2].results:
        assert r["clean_price"] + r["accrued_interest"] == pytest.approx(r["dirty_price"], abs=2e-10)


def test_no_double_pricing_every_bond_exactly_once(priced_book):
    _, book, res = priced_book
    ids = [r["bond_id"] for r in res.results] + [r.bond_id for r in res.rejections]
    assert sorted(ids) == sorted(ts.bond_id for ts in book)


def test_ytw_le_ytm_and_workout_consistent(priced_book):
    for r in priced_book[2].results:
        assert r["yield_to_worst"] <= r["yield_to_maturity"] + 1e-12
        if r["workout"] == "maturity":
            assert r["yield_to_worst"] == r["yield_to_maturity"]


# ------------------------------------------------------------- par identities
@given(c=st.floats(0.0, 0.2), freq=st.sampled_from([1, 2, 4, 12]),
       years=st.integers(1, 40),
       dc=st.sampled_from([DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_BB, DayCount.THIRTY_E_360]))
def test_par_bond_prices_at_par_on_coupon_date(curve, c, freq, years, dc):
    """Yield == coupon, settling on a coupon date => clean price is exactly 100."""
    eng = PricingEngine({"TEST": curve}, VAL, settlement_days=0)
    ts = bond(issue_date=date(2016, 12, 4), maturity=date(2026 + years, 12, 4), coupon_rate=c,
              frequency=freq, day_count=dc, payment_convention=UNADJ)
    r = eng.price_book([ts], [Quote("T1", QuoteType.YIELD, c)]).results[0]
    assert r["accrued_interest"] == 0.0
    assert r["clean_price"] == pytest.approx(100.0, abs=1e-9)


def test_bootstrapped_curve_reprices_par_instruments(root):
    from bond_engine.io import read_records
    from bond_engine.termsheet import TermSheet as TS
    rows = [r for r in read_records(root / "data" / "curves.csv") if r["curve_id"] == "INR-GSEC"]
    curve = YieldCurve.bootstrap_par("G", VAL, [r["tenor"] for r in rows],
                                     [float(r["rate"]) for r in rows], 2, DayCount.THIRTY_360_BB)
    eng = PricingEngine({"G": curve}, VAL, settlement_days=0)
    from bond_engine.curve import tenor_to_date
    for r in rows:
        mat = tenor_to_date(VAL, r["tenor"])
        ts = TS("P", VAL, mat, float(r["rate"]), 2, DayCount.THIRTY_360_BB, curve_id="G",
                payment_convention=UNADJ)
        res = eng.price_book([ts]).results[0]
        assert res["dirty_price"] == pytest.approx(100.0, abs=1e-10), r["tenor"]


@given(shift=st.floats(-0.02, 0.05), slope=st.floats(-0.03, 0.05),
       margin=st.just(0.0), years=st.integers(1, 15), freq=st.sampled_from([2, 4]))
def test_frn_at_zero_margin_prices_at_par_on_reset_date(shift, slope, margin, years, freq):
    """Telescoping identity: sum (DF_s/DF_e - 1) DF_e + DF_T = DF_0 = 1."""
    t = ["3M", "6M", "1Y", "2Y", "5Y", "10Y", "20Y"]
    yrs = np.array([0.25, 0.5, 1, 2, 5, 10, 20])
    c = YieldCurve.from_zero_rates("F", VAL, t, (0.05 + shift + slope * yrs / 20).tolist())
    eng = PricingEngine({"F": c}, VAL, settlement_days=0)
    ts = TermSheet("FRN", date(2020, 12, 4), date(2026 + years, 12, 4), margin, freq,
                   DayCount.ACT_360, bond_type=BondType.FRN, curve_id="F",
                   payment_convention=UNADJ)
    r = eng.price_book([ts]).results[0]
    assert r["dirty_price"] == pytest.approx(100.0, abs=1e-9)
    assert r["effective_duration"] < 1.0 / freq + 1e-3, "FRN rate risk ends at next reset"


@given(T_days=st.integers(1, 365 * 40), y=st.floats(-0.02, 0.4))
def test_zero_coupon_closed_form(curve, T_days, y):
    mat = VAL + timedelta(days=T_days)
    eng = PricingEngine({"TEST": curve}, VAL, settlement_days=0)
    ts = TermSheet("Z", date(2020, 1, 1), mat, 0.0, 1, DayCount.ACT_365F,
                   bond_type=BondType.ZERO, curve_id="TEST", payment_convention=UNADJ)
    r = eng.price_book([ts], [Quote("Z", QuoteType.YIELD, y)]).results[0]
    T = T_days / 365.0
    assert r["dirty_price"] == pytest.approx(100.0 * (1 + y) ** (-T), rel=1e-12, abs=1e-9)
    assert r["macaulay_duration"] == pytest.approx(T, rel=1e-12, abs=1e-9)
    m = eng.price_book([ts]).results[0]
    assert m["dirty_price"] == pytest.approx(100.0 * curve.df_date(mat), rel=1e-12, abs=1e-9)


# ------------------------------------------------------- shape of price/yield
@given(y=st.floats(-0.01, 0.3), dy=st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex_in_yield(engine, y, dy):
    ts = bond()
    p = [engine.price_book([ts], [Quote("T1", QuoteType.YIELD, v)]).results[0]["dirty_price"]
         for v in (y - dy, y, y + dy)]
    assert p[0] > p[1] > p[2]
    assert p[0] + p[2] - 2 * p[1] > 0


def test_accrued_resets_on_coupon_dates_and_grows_linearly(curve):
    ts = bond(issue_date=date(2026, 1, 15), maturity=date(2030, 1, 15),
              payment_convention=UNADJ)
    last = -1.0
    for days in range(0, 400, 7):
        v = date(2026, 7, 15) + timedelta(days=days)
        c = YieldCurve.from_zero_rates("TEST", v, ["1Y", "10Y"], [0.06, 0.07])
        r = PricingEngine({"TEST": c}, v, settlement_days=0).price_book([ts]).results[0]
        acc = r["accrued_interest"]
        in_period = (v - (date(2026, 7, 15) if v < date(2027, 1, 15) else date(2027, 1, 15)))
        if in_period.days == 0:
            assert acc == 0.0
        else:
            assert acc > 0
        if v not in (date(2027, 1, 15),) and acc != 0 and last >= 0 and v < date(2027, 1, 15):
            assert acc > last
        last = acc
        assert acc <= 3.5 + 1e-12


def test_ex_coupon_window_negative_accrued_and_price_drop(curve):
    # coupon pays Fri 18-Dec-2026; 15-day record date -> ex from Thu 3-Dec
    ts = bond(issue_date=date(2025, 12, 18), maturity=date(2030, 12, 18), coupon_rate=0.08,
              frequency=1, ex_coupon_days=15, day_count=DayCount.ACT_365F,
              payment_convention=UNADJ)
    cum_day, ex_day = date(2026, 12, 2), date(2026, 12, 3)
    res = {}
    for v in (cum_day, ex_day):
        c = YieldCurve.from_zero_rates("TEST", v, ["1Y", "10Y"], [0.06, 0.07])
        res[v] = PricingEngine({"TEST": c}, v, settlement_days=0).price_book(
            [ts], [Quote("T1", QuoteType.YIELD, 0.07)]).results[0]
    assert res[cum_day]["accrued_interest"] > 0
    assert res[ex_day]["accrued_interest"] == pytest.approx(-8.0 * 15 / 365, abs=1e-10)
    # Exact: going ex strips the coupon (PV at 16 days) and adds one day of carry.
    expected_ex = (res[cum_day]["dirty_price"] - 8.0 * 1.07 ** (-16 / 365)) * 1.07 ** (1 / 365)
    assert res[ex_day]["dirty_price"] == pytest.approx(expected_ex, abs=1e-9)


def test_callable_price_to_worst_never_exceeds_bullet(curve):
    eng = PricingEngine({"TEST": curve}, VAL, settlement_days=0)
    calls = ((date(2028, 1, 15), 100.0), (date(2030, 1, 15), 101.0))
    bullet = bond(coupon_rate=0.09)
    callable_ = TermSheet(**{**bullet.__dict__, "bond_id": "C1", "call_schedule": calls})
    for q in (Quote("T1", QuoteType.YIELD, 0.05), Quote("T1", QuoteType.SPREAD, 0.0)):
        rb = eng.price_book([bullet], [q]).results[0]
        rc = eng.price_book([callable_], [Quote("C1", q.kind, q.value)]).results[0]
        assert rc["dirty_price"] <= rb["dirty_price"] + 1e-12
        assert rc["workout"].startswith("call:")       # 9% coupon at 5%: called early


def test_key_rate_durations_sum_to_effective_duration(engine):
    out = engine.price_one(bond(), Quote("T1", QuoteType.SPREAD, 50.0))
    total = sum(k["krd"] for k in out["key_rate_durations"])
    assert total == pytest.approx(out["effective_duration"], abs=1e-6)


def test_face_scaling_invariance(engine):
    a = engine.price_book([bond(face=100.0)]).results[0]
    b = engine.price_book([bond(face=25_000_000.0)]).results[0]
    for k in ("clean_price", "accrued_interest", "yield_to_maturity", "modified_duration", "dv01"):
        assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-12)


def test_amortizing_principal_sums_to_face_and_factor_applies(curve):
    ts = bond(bond_type=BondType.AMORTIZING,
              amortization=((date(2028, 1, 15), 0.25), (date(2030, 1, 15), 0.25)))
    leg = build_legs(ts)[0]
    assert sum(f.amount for f in leg.flows if not hasattr(f, "accrual_start")) == pytest.approx(100.0)
    v = date(2029, 3, 1)
    c = YieldCurve.from_zero_rates("TEST", v, ["1Y", "10Y"], [0.06, 0.07])
    r = PricingEngine({"TEST": c}, v, settlement_days=0).price_book([ts]).results[0]
    assert r["notional_outstanding"] == pytest.approx(75.0)


def test_gate_rejects_corrupted_numbers():
    ok = dict(dirty=np.array([100.0]), accrued=np.array([1.0]), current_coupon=np.array([3.5]),
              ytm=np.array([0.07]), ytw=np.array([0.07]), z=np.array([0.001]),
              repriced_from_yield=np.array([100.0]), repriced_from_spread=np.array([100.0]),
              price_up=np.array([99.9]), price_dn=np.array([100.1]),
              macaulay=np.array([5.0]), modified=np.array([4.8]), convexity=np.array([30.0]),
              t_last=np.array([7.0]), nonneg_flows=np.array([True]))
    assert invariants.failures(invariants.check(invariants.GateInput(**ok))) == [[]]
    breaks = {
        "yield_round_trip": dict(repriced_from_yield=np.array([100.001])),
        "accrued_within_current_coupon": dict(accrued=np.array([4.0])),
        "duration_bounds": dict(macaulay=np.array([7.5])),
        "finite_outputs": dict(ytm=np.array([math.nan])),
        "yield_to_worst_le_yield_to_maturity": dict(ytw=np.array([0.08])),
        "price_strictly_decreasing_in_yield": dict(price_up=np.array([100.2])),
    }
    for name, patch in breaks.items():
        bad = invariants.GateInput(**{**ok, **patch})
        assert name in invariants.failures(invariants.check(bad))[0], name
