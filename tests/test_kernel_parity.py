"""Vectorised kernel == independent scalar oracle, and batch independence."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from bond_engine import PricingEngine, reference
from bond_engine.cashflows import build_legs
from bond_engine.kernel import Book
from bond_engine.prepare import MaturedError, prepare, settlement_date
from bond_engine.synthetic import make_book, make_curve, make_quotes

VAL = date(2026, 12, 4)


@pytest.fixture(scope="module")
def rows():
    curve = make_curve(VAL, "SYN", seed=1)
    out = []
    for ts in make_book(600, VAL, seed=5):
        for leg in build_legs(ts):
            try:
                out.append(prepare(leg, settlement_date(leg, VAL, 1), curve, VAL))
            except MaturedError:
                pass
    assert len(out) > 550
    return out


def test_price_from_yield_matches_oracle(rows):
    book = Book(rows)
    rng = np.random.default_rng(0)
    y = rng.uniform(-0.01, 0.25, book.n)
    fast = book.price_from_yield(y)
    slow = np.array([reference.price_from_yield(r, yi) for r, yi in zip(rows, y)])
    np.testing.assert_allclose(fast, slow, rtol=1e-12, atol=1e-11)


def test_yield_solver_matches_bisection_oracle(rows):
    book = Book(rows)
    target = book.price_from_yield(np.full(book.n, 0.08)) * np.linspace(0.8, 1.2, book.n)
    y_fast, iters = book.yield_from_price(target)
    y_slow = np.array([reference.yield_from_price(r, t) for r, t in zip(rows, target)])
    ok = np.isfinite(y_slow)
    assert ok.mean() > 0.97
    np.testing.assert_array_equal(np.isfinite(y_fast), ok)
    np.testing.assert_allclose(y_fast[ok], y_slow[ok], atol=1e-12)
    assert iters.max() <= 60, "safeguarded Newton should converge in a few dozen steps"


def test_curve_price_matches_oracle(rows):
    book = Book(rows)
    z = np.linspace(-0.002, 0.03, book.n)
    fast = book.curve_price(z)
    slow = np.array([reference.curve_price(r, zi) for r, zi in zip(rows, z)])
    np.testing.assert_allclose(fast, slow, rtol=1e-12, atol=1e-11)


def test_analytic_duration_matches_finite_difference(rows):
    book = Book(rows)
    y = np.full(book.n, 0.07)
    risk = book.yield_risk(y)
    fd = np.array([reference.modified_duration(r, 0.07) for r in rows])
    np.testing.assert_allclose(risk["modified_duration"], fd, rtol=1e-6, atol=1e-7)


def test_zspread_round_trip(rows):
    book = Book(rows)
    z_true = np.linspace(-0.001, 0.04, book.n)
    z, _ = book.zspread_from_price(book.curve_price(z_true))
    np.testing.assert_allclose(z, z_true, atol=1e-12)


def test_batch_independence_bit_identical():
    """A bond's numbers do not depend on what else is in the batch."""
    curve = make_curve(VAL, "SYN", seed=3)
    eng = PricingEngine({"SYN": curve}, VAL)
    book = make_book(800, VAL, seed=11)
    quotes = make_quotes(book, seed=12)
    full = {r["bond_id"]: r for r in eng.price_book(book, quotes).results}
    for ts in book[::40]:
        alone = eng.price_book([ts], {ts.bond_id: quotes[ts.bond_id]} if ts.bond_id in quotes else {})
        if alone.results:
            assert alone.results[0] == full[ts.bond_id]


def test_order_independence_and_determinism():
    curve = make_curve(VAL, "SYN", seed=3)
    eng = PricingEngine({"SYN": curve}, VAL)
    book = make_book(500, VAL, seed=21)
    quotes = make_quotes(book, seed=22)
    a = eng.price_book(book, quotes)
    b = eng.price_book(list(reversed(book)), quotes)
    c = eng.price_book(book, quotes)
    assert a.digest == c.digest
    assert sorted(a.results, key=lambda r: r["bond_id"]) == sorted(b.results, key=lambda r: r["bond_id"])
