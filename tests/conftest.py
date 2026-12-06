from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bond_engine import DayCount, PricingEngine, TermSheet, YieldCurve  # noqa: E402

VAL = date(2026, 12, 4)


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def valuation() -> date:
    return VAL


@pytest.fixture(scope="session")
def curve() -> YieldCurve:
    return YieldCurve.from_zero_rates(
        "TEST", VAL, ["3M", "6M", "1Y", "2Y", "5Y", "10Y", "30Y"],
        [0.060, 0.061, 0.062, 0.064, 0.067, 0.070, 0.072])


@pytest.fixture(scope="session")
def engine(curve) -> PricingEngine:
    return PricingEngine({"TEST": curve}, VAL, settlement_days=0)


def bond(**kw) -> TermSheet:
    base = dict(bond_id="T1", issue_date=date(2024, 1, 15), maturity=date(2034, 1, 15),
                coupon_rate=0.07, frequency=2, day_count=DayCount.ACT_ACT_ICMA, curve_id="TEST")
    base.update(kw)
    return TermSheet(**base)
