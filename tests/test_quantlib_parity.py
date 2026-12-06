"""Exact numerical parity with QuantLib 1.44 on randomised term sheets.

QuantLib is the industry reference implementation. For several hundred
seeded random bonds spanning every day count, frequency, roll convention,
end-of-month rule, front stubs, ex-coupon windows, zero-coupon and
amortising structures, and random valuation dates, the engine must agree
with QuantLib on accrued interest, price-from-yield, yield-from-price,
modified duration, convexity, BPV, curve price and z-spread.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from bond_engine import (
    BondType,
    Calendar,
    DayCount,
    PricingEngine,
    Quote,
    QuoteType,
    TermSheet,
    year_fraction,
)
from bond_engine.synthetic import make_curve, make_termsheet

ql = pytest.importorskip("QuantLib")

from bond_engine.quantlib_bridge import BDC, FREQ, qd  # noqa: E402
from bond_engine.quantlib_bridge import bond as ql_bond  # noqa: E402
from bond_engine.quantlib_bridge import calendar as ql_calendar  # noqa: E402
from bond_engine.quantlib_bridge import daycounter as ql_daycounter  # noqa: E402
from bond_engine.quantlib_bridge import discount_curve as ql_curve  # noqa: E402

HOLIDAYS = Calendar("IN", frozenset(date(y, m, d) for y in range(2015, 2075)
                                    for m, d in ((1, 26), (5, 1), (8, 15), (10, 2), (12, 25))))


def random_cases(n: int, seed: int):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        val = date(2024, 1, 1) + timedelta(days=int(rng.integers(0, 1500)))
        ts = make_termsheet(rng, i, val, "SYN",
                            kinds=(BondType.FIXED,) * 5 + (BondType.ZERO, BondType.AMORTIZING),
                            callable_prob=0.0)
        if rng.random() < 0.3:
            ts = TermSheet(**{**ts.__dict__, "calendar": HOLIDAYS})
        cases.append((val, ts, float(rng.uniform(0.0, 0.15)), int(rng.integers(0, 3))))
    return cases


CASES = random_cases(400, seed=20261206)


@pytest.fixture(scope="module")
def parity_rows():
    """Price every case with both engines; return comparable tuples."""
    out = []
    skipped = 0
    for val, ts, y, sd in CASES:
        ql.Settings.instance().evaluationDate = qd(val)
        try:
            qb = ql_bond(ts, sd)
            s = qb.settlementDate()
            if qb.isExpired() or s >= qb.maturityDate():
                continue
        except RuntimeError:
            skipped += 1
            continue
        curve = make_curve(val, "SYN", seed=len(out))
        eng = PricingEngine({"SYN": curve}, val, settlement_days=sd)
        freq = ts.compounding_frequency
        dc = ql_daycounter(ts.day_count, ts.maturity)
        try:
            q_clean = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, FREQ[freq], s)
            q_acc = qb.accruedAmount(s)
            q_dur = ql.BondFunctions.duration(qb, y, dc, ql.Compounded, FREQ[freq],
                                              ql.Duration.Modified, s)
            q_cvx = ql.BondFunctions.convexity(qb, y, dc, ql.Compounded, FREQ[freq], s)
            try:
                q_bps = ql.BondFunctions.basisPointValue(qb, y, dc, ql.Compounded, FREQ[freq], s)
            except RuntimeError:     # QL rejects bumped negative 30/360 steps
                q_bps = None
            qcurve = ql_curve(curve)
            qb.setPricingEngine(ql.DiscountingBondEngine(ql.YieldTermStructureHandle(qcurve)))
            q_model_dirty = qb.dirtyPrice()
            z = 0.0125
            q_z_dirty = ql.BondFunctions.dirtyPrice(qb, qcurve, z, ql.Actual365Fixed(),
                                                    ql.Continuous, ql.Annual, s)
        except RuntimeError:
            skipped += 1
            continue
        r_y = eng.price_book([ts], [Quote(ts.bond_id, QuoteType.YIELD, y)])
        r_m = eng.price_book([ts], [])
        r_z = eng.price_book([ts], [Quote(ts.bond_id, QuoteType.SPREAD, z * 1e4)])
        out.append(dict(ts=ts, val=val, s=s, y=y, mine_y=r_y, mine_m=r_m, mine_z=r_z,
                        q_clean=q_clean, q_acc=q_acc, q_dur=q_dur, q_cvx=q_cvx, q_bps=q_bps,
                        q_model_dirty=q_model_dirty, q_z_dirty=q_z_dirty, qb=qb, dc=dc,
                        freq=freq, curve=curve))
    assert skipped <= 0.05 * len(CASES), f"QuantLib rejected {skipped} cases"
    assert len(out) >= 300
    return out


def _res(r):
    assert r.results, r.rejections
    return r.results[0]


def test_settlement_and_accrued(parity_rows):
    for row in parity_rows:
        res = _res(row["mine_y"])
        s = row["s"]
        assert res["settlement_date"] == date(s.year(), s.month(), s.dayOfMonth()).isoformat()
        assert res["accrued_interest"] == pytest.approx(row["q_acc"], abs=1e-9), row["ts"]


def test_price_from_yield(parity_rows):
    worst = 0.0
    for row in parity_rows:
        res = _res(row["mine_y"])
        diff = abs(res["clean_price"] - row["q_clean"])
        worst = max(worst, diff)
        assert diff < 1e-8, (row["ts"], res["clean_price"], row["q_clean"])
    print(f"max |clean - QL| = {worst:.2e}")


def test_duration_convexity_bpv(parity_rows):
    for row in parity_rows:
        res = _res(row["mine_y"])
        assert res["modified_duration"] == pytest.approx(row["q_dur"], rel=1e-9, abs=1e-9)
        assert res["convexity"] == pytest.approx(row["q_cvx"], rel=1e-9, abs=1e-8)
        # Analytic DV01 = D_mod * P * 1bp. QuantLib's basisPointValue is the
        # finite difference P(y) - P(y + 1bp) = DV01 - 0.5 * C * P * 1bp^2 + O(1bp^3).
        dirty = row["q_clean"] + row["q_acc"]
        assert res["dv01"] == pytest.approx(row["q_dur"] * dirty * 1e-4, rel=1e-9, abs=1e-10)
        if row["q_bps"] is not None:
            taylor = res["dv01"] - 0.5 * res["convexity"] * dirty * 1e-8
            # QuantLib BPV is per actual cash flows; ours is per 100 outstanding
            scale = res["notional_outstanding"] / 100.0
            assert abs(row["q_bps"]) == pytest.approx(taylor * scale, abs=2e-10)


def test_yield_from_price(parity_rows):
    for row in parity_rows:
        qb, s = row["qb"], row["s"]
        clean = row["q_clean"]
        q_y = ql.BondFunctions.bondYield(qb, ql.BondPrice(clean, ql.BondPrice.Clean), row["dc"],
                                         ql.Compounded, FREQ[row["freq"]], s, 1e-14, 1000)
        assert q_y == pytest.approx(row["y"], abs=1e-9)
        assert _res(row["mine_y"])["yield_to_maturity"] == pytest.approx(q_y, abs=1e-9)


def test_curve_price(parity_rows):
    for row in parity_rows:
        res = _res(row["mine_m"])
        assert res["dirty_price"] == pytest.approx(row["q_model_dirty"], rel=1e-10, abs=1e-9)


def test_z_spread_price(parity_rows):
    for row in parity_rows:
        res = _res(row["mine_z"])
        assert res["dirty_price"] == pytest.approx(row["q_z_dirty"], rel=1e-10, abs=1e-9)


@pytest.mark.parametrize("dc", list(DayCount))
def test_day_count_fractions_random_pairs(dc):
    rng = np.random.default_rng(hash(dc.value) % 2**32)
    for _ in range(1500):
        d1 = date(1999, 1, 1) + timedelta(days=int(rng.integers(0, 20000)))
        d2 = d1 + timedelta(days=int(rng.integers(0, 4000)))
        if rng.random() < 0.2:      # force month-end / February edge dates
            d1 = date(d1.year, 2, 28 + (1 if d1.year % 4 == 0 else 0))
        if d2 <= d1:
            continue
        term = d2 if rng.random() < 0.3 else date(2080, 1, 1)
        q = ql_daycounter(dc, term)
        if dc is DayCount.ACT_ACT_ICMA:
            ref_end = d1 + timedelta(days=int(rng.choice([91, 182, 365])))
            if ref_end < d2:
                continue
            expect = q.yearFraction(qd(d1), qd(d2), qd(d1), qd(ref_end))
            got = year_fraction(dc, d1, d2, d1, ref_end)
        else:
            expect = q.yearFraction(qd(d1), qd(d2))
            got = year_fraction(dc, d1, d2, termination=term)
        assert got == pytest.approx(expect, abs=1e-14), (dc, d1, d2)


def test_schedule_dates_match_quantlib():
    rng = np.random.default_rng(99)
    for i in range(300):
        val = date(2026, 1, 1)
        ts = make_termsheet(rng, i, val, kinds=(BondType.FIXED,), callable_prob=0.0)
        cal = ql_calendar(ts.calendar)
        sched = ql.Schedule(qd(ts.issue_date), qd(ts.maturity), ql.Period(FREQ[ts.frequency]), cal,
                            BDC[ts.accrual_convention], ql.Unadjusted, ql.DateGeneration.Backward,
                            ts.end_of_month)
        from bond_engine.cashflows import build_schedule
        mine, regular = build_schedule(ts)
        theirs = [date(d.year(), d.month(), d.dayOfMonth()) for d in sched.dates()]
        assert mine == theirs, ts
        assert regular == [sched.isRegular(k) for k in range(1, len(theirs))]


# --------------------------------------------------------------- extended surface
def _variant_cases(n: int, seed: int):
    """Explicit first coupons, adjusted accrual dates, yield frequency != coupon frequency."""
    from bond_engine import BusinessDayConvention as B
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        val = date(2024, 1, 1) + timedelta(days=int(rng.integers(0, 1500)))
        ts = make_termsheet(rng, 10_000 + i, val, "SYN", kinds=(BondType.FIXED,), callable_prob=0.0)
        patch = {}
        if rng.random() < 0.5:
            patch["first_coupon"] = ts.issue_date + timedelta(days=int(rng.integers(20, 500)))
            if patch["first_coupon"] >= ts.maturity:
                patch.pop("first_coupon")
        if rng.random() < 0.5:
            patch["accrual_convention"] = [B.FOLLOWING, B.MODIFIED_FOLLOWING][int(rng.integers(2))]
        patch["yield_frequency"] = int(rng.choice([1, 2, 4, 12]))
        out.append((val, TermSheet(**{**ts.__dict__, **patch}), float(rng.uniform(0.0, 0.15)),
                    int(rng.integers(0, 3))))
    return out


def test_parity_first_coupon_adjusted_accrual_yield_frequency():
    checked = 0
    for val, ts, y, sd in _variant_cases(200, seed=4242):
        ql.Settings.instance().evaluationDate = qd(val)
        try:
            qb = ql_bond(ts, sd)
            s = qb.settlementDate()
            if qb.isExpired() or s >= qb.maturityDate():
                continue
            dc = ql_daycounter(ts.day_count, ts.maturity)
            f = FREQ[ts.compounding_frequency]
            q_clean = ql.BondFunctions.cleanPrice(qb, y, dc, ql.Compounded, f, s)
            q_acc = qb.accruedAmount(s)
            q_dur = ql.BondFunctions.duration(qb, y, dc, ql.Compounded, f, ql.Duration.Modified, s)
        except RuntimeError:
            continue
        eng = PricingEngine({"SYN": make_curve(val, "SYN")}, val, settlement_days=sd)
        r = eng.price_book([ts], [Quote(ts.bond_id, QuoteType.YIELD, y)])
        assert r.results, (ts, r.rejections)
        res = r.results[0]
        assert res["accrued_interest"] == pytest.approx(q_acc, abs=1e-9), ts
        assert res["clean_price"] == pytest.approx(q_clean, abs=1e-8), ts
        assert res["modified_duration"] == pytest.approx(q_dur, rel=1e-9, abs=1e-9), ts
        checked += 1
    assert checked >= 150


def test_parity_callable_yield_to_worst():
    """YTW = min over QuantLib bonds truncated at each call (redeeming at the call price)."""
    rng = np.random.default_rng(777)
    checked = 0
    while checked < 60:
        val = date(2026, 12, 4)
        years = int(rng.integers(4, 15))
        day = int(rng.integers(1, 29))
        mat = date(2026 + years, int(rng.integers(1, 13)), day)
        freq = int(rng.choice([1, 2, 4]))
        dc = DayCount.ACT_ACT_ICMA if rng.random() < 0.5 else DayCount.THIRTY_360_BB
        base = TermSheet(f"C{checked}", date(2024, mat.month, day), mat,
                         round(float(rng.uniform(0.04, 0.11)), 4), freq, dc, curve_id="SYN")
        from bond_engine.cashflows import build_schedule
        dates, _ = build_schedule(base)
        future = [d for d in dates[1:-1] if d > val + timedelta(days=60)]
        if len(future) < 3:
            continue
        calls = tuple((d, float(rng.choice([100.0, 101.0, 102.0]))) for d in future[::max(1, len(future) // 3)][:3])
        ts = TermSheet(**{**base.__dict__, "call_schedule": calls})
        clean = float(rng.uniform(92, 110))
        eng = PricingEngine({"SYN": make_curve(val, "SYN")}, val, settlement_days=1)
        res = eng.price_book([ts], [Quote(ts.bond_id, QuoteType.CLEAN, clean)]).results[0]
        ql.Settings.instance().evaluationDate = qd(val)
        qdc = ql_daycounter(dc, ts.maturity)
        yields = {}
        for label, end, redemption in [("maturity", ts.maturity, 100.0)] + [
                (f"call:{d.isoformat()}", d, p) for d, p in calls]:
            sched = ql.Schedule(qd(ts.issue_date), qd(end), ql.Period(FREQ[freq]), ql.WeekendsOnly(),
                                ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
            b = ql.FixedRateBond(1, 100.0, sched, [ts.coupon_rate], qdc, ql.Following, redemption,
                                 qd(ts.issue_date))
            yields[label] = ql.BondFunctions.bondYield(
                b, ql.BondPrice(clean, ql.BondPrice.Clean), qdc, ql.Compounded, FREQ[freq],
                b.settlementDate(), 1e-14, 1000)
        worst = min(yields, key=yields.get)
        assert res["yield_to_worst"] == pytest.approx(yields[worst], abs=1e-9), (ts, yields)
        assert res["workout"] == worst
        assert res["yield_to_maturity"] == pytest.approx(yields["maturity"], abs=1e-9)
        checked += 1
