"""Benchmark: throughput, latency percentiles, solver statistics, baselines.

Scenarios (all seeded and reproducible):

1. ``cold``  - term sheets never seen before: schedule generation + day
   counts + settlement prep + kernel + invariant gate + report.
2. ``warm``  - same book again (legs cached): the intraday re-pricing path.
3. ``tick``  - market-data tick only: new curve into an existing ``Book``
   (re-discount, FRN re-projection) then yield + z-spread solves and risk.
4. ``latency`` - one-bond requests through the full engine path (API
   path), reporting p50 / p95 / p99.
5. Baselines on the same rows: the scalar reference (per-bond loops +
   bisection) and QuantLib's per-bond ``BondFunctions.bondYield``.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import __version__, reference
from .cashflows import build_legs, clear_cache
from .engine import PricingEngine
from .kernel import Book
from .prepare import MaturedError, prepare, settlement_date
from .synthetic import make_book, make_curve, make_quotes

VAL = date(2026, 12, 4)


def _env() -> dict:
    return {"python": sys.version.split()[0], "numpy": np.__version__, "engine": __version__,
            "platform": platform.platform(), "processor": platform.processor() or "unknown",
            "cpu_count": os.cpu_count(), "valuation_date": VAL.isoformat(),
            "book": "seeded synthetic, realistic frequency mix (1/2/4 per year), 0.1-30y, "
                    "all 9 day counts, 5 roll conventions, stubs, EOM, ex-coupon, "
                    "zero/FRN/amortising/callable; quotes: 40% spread, 30% yield, 20% clean"}


def _run_book(n: int, curve) -> dict:
    book = make_book(n, VAL, seed=n, realistic=True)
    quotes = make_quotes(book, seed=n + 1)
    clear_cache()
    eng = PricingEngine({"SYN": curve}, VAL)
    t0 = time.perf_counter()
    cold = eng.price_book(book, quotes)
    t1 = time.perf_counter()
    warm = eng.price_book(book, quotes)
    t2 = time.perf_counter()
    assert cold.digest == warm.digest, "cold and warm runs must be bit-identical"
    flows = cold.timings["cashflows"]
    return {
        "bonds": n, "rows": cold.timings["rows"], "cashflows": flows,
        "priced": len(cold.results), "rejected": len(cold.rejections),
        "invariant_rejections": sum(r.stage == "invariant" for r in cold.rejections),
        "cold_seconds": round(t1 - t0, 4), "cold_bonds_per_s": round(n / (t1 - t0)),
        "warm_seconds": round(t2 - t1, 4), "warm_bonds_per_s": round(n / (t2 - t1)),
        "kernel_seconds": warm.timings["kernel_seconds"],
        "digest": cold.digest[:16],
    }


def _rows(n: int, curve) -> list:
    out = []
    for ts in make_book(n, VAL, seed=7 * n, realistic=True):
        for leg in build_legs(ts):
            try:
                out.append(prepare(leg, settlement_date(leg, VAL, 1), curve, VAL))
            except MaturedError:
                pass
    return out


def _tick(rows: list, curve) -> dict:
    book = Book(rows)
    bumped = {"SYN": curve.shifted(0.0005)}
    target = book.price_from_yield(np.full(book.n, 0.075))
    times = []
    iters = None
    for _ in range(5):
        t0 = time.perf_counter()
        b2 = book.with_curves(bumped)
        y, iters = b2.yield_from_price(target)
        z, _ = b2.zspread_from_price(target)
        b2.yield_risk(np.nan_to_num(y))
        b2.effective_risk(np.nan_to_num(z))
        times.append(time.perf_counter() - t0)
    best = min(times)
    return {"rows": book.n, "cashflows": int(book.offsets[-1]), "seconds": round(best, 4),
            "rows_per_s": round(book.n / best), "cashflows_per_s": round(book.offsets[-1] / best),
            "yield_iterations_mean": round(float(iters.mean()), 2),
            "yield_iterations_max": int(iters.max())}


def _latency(curve, n: int = 1500) -> dict:
    book = make_book(n, VAL, seed=99, realistic=True)
    quotes = make_quotes(book, seed=100)
    clear_cache()
    eng = PricingEngine({"SYN": curve}, VAL)
    eng.price_book(make_book(20, VAL, seed=1, realistic=True))       # import / JIT-free warm-up
    out = {"requests": n, "note": "one bond per call through the full engine path: legs, "
                                  "prep, kernel, invariant gate, report"}
    for phase in ("cold", "warm"):          # cold: new term sheet; warm: legs cached
        lat = []
        for ts in book:
            q = {ts.bond_id: quotes[ts.bond_id]} if ts.bond_id in quotes else {}
            t0 = time.perf_counter()
            eng.price_book([ts], q)
            lat.append((time.perf_counter() - t0) * 1e6)
        lat = np.array(lat)
        for p in (50, 95, 99):
            out[f"{phase}_p{p}_us"] = round(float(np.percentile(lat, p)), 1)
    return out


def _baselines(rows: list, curve, n: int = 2000) -> dict:
    rows = rows[:n]
    book = Book(rows)
    target = book.price_from_yield(np.full(book.n, 0.075))
    t0 = time.perf_counter()
    y_fast, _ = book.yield_from_price(target)
    t_fast = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_ref = np.array([reference.yield_from_price(r, t) for r, t in zip(rows, target)])
    t_ref = time.perf_counter() - t0
    ok = np.isfinite(y_ref)
    out = {"rows": len(rows), "kernel_yield_seconds": round(t_fast, 5),
           "scalar_reference_seconds": round(t_ref, 4),
           "speedup_vs_scalar": round(t_ref / t_fast, 1),
           "max_abs_yield_diff_vs_scalar": float(np.max(np.abs(y_fast[ok] - y_ref[ok])))}
    try:
        import QuantLib as ql

        from . import quantlib_bridge as qb
        from .termsheet import BondType
        ql.Settings.instance().evaluationDate = qb.qd(VAL)
        sheets = [ts for ts in make_book(n, VAL, seed=5, realistic=True)
                  if ts.bond_type in (BondType.FIXED, BondType.ZERO) and not ts.call_schedule]
        cases = []
        for ts in sheets:
            try:
                b = qb.bond(ts, 1)
                s = b.settlementDate()
                dc = qb.daycounter(ts.day_count, ts.maturity)
                f = qb.FREQ[ts.compounding_frequency]
                clean = ql.BondFunctions.cleanPrice(b, 0.075, dc, ql.Compounded, f, s)
                cases.append((ts, b, s, dc, f, clean))
            except RuntimeError:
                continue
        t0 = time.perf_counter()
        q_y = [ql.BondFunctions.bondYield(b, ql.BondPrice(clean, ql.BondPrice.Clean), dc,
                                          ql.Compounded, f, s, 1e-12, 200)
               for _, b, s, dc, f, clean in cases]
        t_ql = time.perf_counter() - t0
        # like-for-like: the kernel solves the SAME bonds from the same prices
        same = []
        for ts, *_, clean in cases:
            leg = build_legs(ts)[0]
            same.append((prepare(leg, settlement_date(leg, VAL, 1), curve, VAL), clean))
        sb = Book([r for r, _ in same])
        target = np.array([clean / 100 * r.notional + r.accrued for r, clean in same])
        t0 = time.perf_counter()
        y_same, _ = sb.yield_from_price(target)
        t_k = time.perf_counter() - t0
        per_ql, per_k = t_ql / len(cases), t_k / len(cases)
        out.update({"quantlib_bonds": len(cases), "quantlib_yield_seconds": round(t_ql, 4),
                    "quantlib_us_per_bond": round(per_ql * 1e6, 1),
                    "kernel_us_per_bond_same_set": round(per_k * 1e6, 2),
                    "speedup_vs_quantlib": round(per_ql / per_k, 1),
                    "max_abs_yield_diff_vs_quantlib": float(np.max(np.abs(y_same - np.array(q_y)))),
                    "comparison": "same fixed/zero bonds and prices; QuantLib one call per "
                                  "bond via Python bindings, kernel one batched call"})
    except ImportError:
        out["quantlib"] = "not installed"
    return out


def main(args) -> int:
    sizes = [int(s) for s in (args.sizes.split(",") if not args.quick else ["1000", "5000"])]
    curve = make_curve(VAL, "SYN", seed=1)
    print(f"Benchmark | {_env()['python']} numpy {np.__version__} | {platform.processor()} "
          f"| {os.cpu_count()} logical CPUs (single-process)")
    books = []
    print(f"\n{'bonds':>8} {'flows':>9} {'cold s':>8} {'cold b/s':>9} {'warm s':>8} "
          f"{'warm b/s':>9} {'kernel s':>9} {'priced':>7} {'inv.rej':>7}")
    for n in sizes:
        r = _run_book(n, curve)
        books.append(r)
        print(f"{n:>8} {r['cashflows']:>9} {r['cold_seconds']:>8.3f} {r['cold_bonds_per_s']:>9,} "
              f"{r['warm_seconds']:>8.3f} {r['warm_bonds_per_s']:>9,} {r['kernel_seconds']:>9.3f} "
              f"{r['priced']:>7} {r['invariant_rejections']:>7}")
    rows = _rows(min(max(sizes), 50_000) if not args.quick else 5000, curve)
    tick = _tick(rows, curve)
    print(f"\nMarket-data tick ({tick['rows']:,} rows, {tick['cashflows']:,} flows): "
          f"{tick['seconds'] * 1e3:.1f} ms -> {tick['rows_per_s']:,} rows/s, "
          f"{tick['cashflows_per_s']:,} flows/s; Newton iterations mean "
          f"{tick['yield_iterations_mean']}, max {tick['yield_iterations_max']}")
    lat = _latency(curve, 300 if args.quick else 1500)
    for phase in ("cold", "warm"):
        print(f"Single-bond latency ({phase}): p50 {lat[f'{phase}_p50_us']} us, "
              f"p95 {lat[f'{phase}_p95_us']} us, p99 {lat[f'{phase}_p99_us']} us")
    base = _baselines(rows, curve, 500 if args.quick else 2000)
    print(f"Yield solve on {base['rows']} rows: kernel {base['kernel_yield_seconds'] * 1e3:.2f} ms vs "
          f"scalar {base['scalar_reference_seconds']:.2f} s ({base['speedup_vs_scalar']}x), "
          f"max |diff| {base['max_abs_yield_diff_vs_scalar']:.1e}")
    if "speedup_vs_quantlib" in base:
        print(f"QuantLib bondYield on the same {base['quantlib_bonds']} bonds: "
              f"{base['quantlib_us_per_bond']} us/bond vs kernel "
              f"{base['kernel_us_per_bond_same_set']} us/bond ({base['speedup_vs_quantlib']}x), "
              f"max |diff| {base['max_abs_yield_diff_vs_quantlib']:.1e}")
    report = {"environment": _env(), "books": books, "tick": tick, "latency": lat,
              "baselines": base}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {out}")
    return 0
