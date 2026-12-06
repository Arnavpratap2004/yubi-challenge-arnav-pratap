"""Seeded random books for stress tests, fuzzing and benchmarks.

Nothing here is used to price real data. The generator draws across every
supported convention so tests and benchmarks exercise the whole surface:
all day counts, frequencies, roll conventions, EOM bonds, stubs, ex-coupon
windows, zero/FRN/amortising/callable structures and all quote types.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .calendar import BusinessDayConvention
from .curve import YieldCurve
from .dates import add_months, end_of_month
from .daycount import DayCount
from .engine import Quote, QuoteType
from .termsheet import BondType, TermSheet

BDCS = list(BusinessDayConvention)
DAYCOUNTS = list(DayCount)


def make_curve(valuation: date, curve_id: str = "SYN", level: float = 0.065,
               slope: float = 0.01, seed: int | None = None) -> YieldCurve:
    rng = np.random.default_rng(seed)
    tenors = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "15Y", "20Y", "30Y", "50Y"]
    years = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50])
    rates = level + slope * (1 - np.exp(-years / 4.0))
    if seed is not None:
        rates = rates + rng.normal(0, 0.0015, len(rates))
    return YieldCurve.from_zero_rates(curve_id, valuation, tenors, rates.tolist())


def make_termsheet(rng: np.random.Generator, i: int, valuation: date, curve_id: str = "SYN",
                   kinds: tuple[BondType, ...] | None = None, callable_prob: float = 0.1,
                   exotic: bool = True, freqs: tuple[int, ...] = (1, 2, 2, 2, 4, 12)) -> TermSheet:
    kinds = kinds or (BondType.FIXED,) * 6 + (BondType.ZERO, BondType.FRN, BondType.AMORTIZING)
    bt = kinds[int(rng.integers(len(kinds)))]
    freq = int(rng.choice(freqs)) if bt is not BondType.ZERO else 1
    years_left = float(rng.uniform(0.1, 30.0))
    eom = exotic and rng.random() < 0.15
    maturity = valuation + timedelta(days=int(years_left * 365.25))
    if eom:
        maturity = end_of_month(maturity)
    age_months = int(rng.integers(1, 120))
    issue = add_months(maturity, -int(years_left * 12) - age_months)
    if exotic and rng.random() < 0.3:     # off-cycle issue date -> front stub
        issue = issue + timedelta(days=int(rng.integers(1, 25)))
    if issue >= valuation:
        issue = valuation - timedelta(days=int(rng.integers(1, 200)))
    dc = DAYCOUNTS[int(rng.integers(len(DAYCOUNTS)))]
    coupon = 0.0 if bt is BondType.ZERO else round(float(rng.uniform(0.0, 0.12)), 5)
    if bt is BondType.FRN:
        coupon = round(float(rng.uniform(0.0, 0.03)), 5)
    kwargs: dict = {}
    if exotic:
        kwargs["payment_convention"] = BDCS[int(rng.integers(len(BDCS)))]
        if rng.random() < 0.2:
            kwargs["ex_coupon_days"] = int(rng.integers(1, 16))
    ts = TermSheet(bond_id=f"SYN{i:07d}", issue_date=issue, maturity=maturity,
                   coupon_rate=coupon, frequency=freq, day_count=dc, bond_type=bt,
                   end_of_month=eom, curve_id=curve_id,
                   index_fixing=0.06 if bt is BondType.FRN else None, **kwargs)
    if bt is BondType.FIXED and rng.random() < callable_prob:
        from .cashflows import build_schedule
        dates, _ = build_schedule(ts)
        future = [d for d in dates[1:-1] if d > valuation + timedelta(days=30)]
        if len(future) >= 2:
            k = int(rng.integers(0, len(future) - 1))
            calls = tuple((d, 100.0) for d in future[k:k + 3])
            ts = TermSheet(**{**ts.__dict__, "call_schedule": calls})
    if bt is BondType.AMORTIZING:
        from .cashflows import build_schedule
        dates, _ = build_schedule(ts)
        inner = dates[1:-1]
        if len(inner) >= 2:
            picks = inner[-min(4, len(inner)):]
            share = 0.6 / len(picks)
            ts = TermSheet(**{**ts.__dict__, "amortization": tuple((d, share) for d in picks)})
        else:
            ts = TermSheet(**{**ts.__dict__, "bond_type": BondType.FIXED})
    return ts


REALISTIC_FREQS = (1, 2, 2, 2, 4)      # Indian/US/EU bond mix: no monthly payers


def make_book(n: int, valuation: date, seed: int = 42, curve_id: str = "SYN",
              exotic: bool = True, realistic: bool = False) -> list[TermSheet]:
    """``realistic=True`` drops monthly coupons (avg ~20 flows/bond instead of ~50)."""
    rng = np.random.default_rng(seed)
    freqs = REALISTIC_FREQS if realistic else (1, 2, 2, 2, 4, 12)
    return [make_termsheet(rng, i, valuation, curve_id, exotic=exotic, freqs=freqs)
            for i in range(n)]


def make_quotes(book: list[TermSheet], seed: int = 43) -> dict[str, Quote]:
    rng = np.random.default_rng(seed)
    out: dict[str, Quote] = {}
    for ts in book:
        u = rng.random()
        if u < 0.4:
            out[ts.bond_id] = Quote(ts.bond_id, QuoteType.SPREAD, round(float(rng.uniform(-20, 300)), 2))
        elif u < 0.7:
            out[ts.bond_id] = Quote(ts.bond_id, QuoteType.YIELD, round(float(rng.uniform(0.02, 0.14)), 6))
        elif u < 0.9 and ts.bond_type is not BondType.FRN:
            out[ts.bond_id] = Quote(ts.bond_id, QuoteType.CLEAN, round(float(rng.uniform(80, 115)), 4))
    return out
