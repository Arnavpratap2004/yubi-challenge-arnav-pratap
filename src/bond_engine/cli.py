"""Command line interface: ``python -m bond_engine <command>``.

Commands:
  run       price a book end-to-end (default; sample data in ./data)
  price     drill-down for one bond given as JSON (term sheet + optional quote)
  bench     throughput / latency benchmark (writes reports/benchmark.json)
  serve     dashboard + JSON API (stdlib HTTP server)
  generate  write a seeded synthetic book (bonds + quotes CSV) for stress runs
  verify    run the automated test suite (pytest)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

from .curve import CurveError
from .dates import parse_date
from .demand import DemandModelError, fit_demand
from .engine import PricingEngine, Quote
from .io import (
    MarketDataError,
    load_calendars,
    load_curves,
    load_quotes,
    load_rfqs,
    load_termsheets,
    write_outputs,
)
from .termsheet import TermSheet, TermSheetError

DEFAULT_VALUATION = "2026-12-04"


def build_engine(data_dir: Path, valuation: date, settlement_days: int = 1,
                 max_quote_age: int = 5, curves_file: str = "curves.csv", workers: int = 1):
    """Load shared market data. Any problem here raises ``MarketDataError``."""
    curves_path = data_dir / curves_file
    if not curves_path.exists():
        raise MarketDataError(f"missing {curves_path}")
    try:
        calendars = load_calendars(data_dir / "holidays.csv")
        curves = load_curves(curves_path, valuation)
    except MarketDataError:
        raise
    except (CurveError, TermSheetError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise MarketDataError(f"{curves_path}: {exc}") from exc
    demand = None
    demand_error = None
    try:
        rfqs = load_rfqs(data_dir / "rfq.csv")
        if rfqs is not None:
            demand = fit_demand(*rfqs)
    except (DemandModelError, ValueError) as exc:     # demand is optional: degrade, say so
        demand_error = str(exc)
    engine = PricingEngine(curves, valuation, settlement_days=settlement_days,
                           max_quote_age_days=max_quote_age, demand=demand, workers=workers)
    return engine, calendars, demand_error


def _fmt(x, spec: str, width: int) -> str:
    return f"{x:{spec}}".rjust(width) if x is not None else "-".rjust(width)


def cmd_run(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    try:
        valuation = parse_date(args.valuation_date)
        engine, calendars, demand_error = build_engine(data_dir, valuation, args.settlement_days,
                                                       args.max_quote_age, workers=args.workers)
        bonds_path = data_dir / args.bonds
        if not bonds_path.exists():
            raise MarketDataError(f"missing {bonds_path}")
        sheets, ingest_rej = load_termsheets(bonds_path, calendars)
        quotes, quote_rej = load_quotes(data_dir / args.quotes)
    except (MarketDataError, CurveError, ValueError, OSError) as exc:
        print(f"FATAL input error (no prices emitted): {exc}", file=sys.stderr)
        return 2
    try:
        result = engine.price_book(sheets, quotes, rejected_ids=[r.bond_id for r in ingest_rej])
    finally:
        engine.close()
    result.rejections[:0] = ingest_rej + quote_rej
    paths = write_outputs(result, args.out)
    elapsed = time.perf_counter() - t0

    print(f"Yubi Bond Pricing Engine | valuation {valuation} | curves: "
          f"{', '.join(engine.curves)}")
    if engine.demand:
        d = engine.demand
        lo, hi = d.ci95
        print(f"Demand model: beta = {d.beta:.4f}/bp (95% CI {lo:.4f}..{hi:.4f}, n={d.n_obs}, "
              f"{d.n_bonds} bonds) -> optimal concession {d.optimal_concession_bps:+.2f} bp")
    elif demand_error:
        print(f"Demand model unavailable: {demand_error}")
    hdr = (f"{'bond_id':<20}{'type':<11}{'src':<15}{'clean':>11}{'accrued':>9}{'YTM %':>9}"
           f"{'YTW %':>9}{'Z bp':>9}{'ModDur':>8}{'EffDur':>8}{'Conv':>8}{'DV01':>8}{'PED':>8}")
    print(hdr)
    print("-" * len(hdr))
    for r in result.results:
        dem = r.get("demand") or {}
        ytm = r["yield_to_maturity"] * 100 if r["yield_to_maturity"] is not None else None
        ytw = r["yield_to_worst"] * 100 if r["yield_to_worst"] is not None else None
        print(f"{r['bond_id']:<20}{r['bond_type']:<11}{r['price_source']:<15}"
              f"{_fmt(r['clean_price'], '.4f', 11)}{_fmt(r['accrued_interest'], '.4f', 9)}"
              f"{_fmt(ytm, '.4f', 9)}{_fmt(ytw, '.4f', 9)}{_fmt(r['z_spread_bps'], '.1f', 9)}"
              f"{_fmt(r['modified_duration'], '.3f', 8)}{_fmt(r['effective_duration'], '.3f', 8)}"
              f"{_fmt(r['convexity'], '.2f', 8)}"
              f"{_fmt(r['dv01'], '.4f', 8)}{_fmt(dem.get('price_elasticity_of_demand'), '.1f', 8)}")
        for w in r["warnings"]:
            print(f"{'':<20}! {w}")
    if result.rejections:
        print(f"\nQuarantined ({len(result.rejections)}) - fail-closed, no price emitted:")
        for rej in result.rejections:
            print(f"  {rej.bond_id:<20}[{rej.stage}] {rej.reason}")
    t = result.timings
    print(f"\nPriced {len(result.results)} / rejected {len(result.rejections)} | "
          f"build {t.get('build_seconds', 0) * 1e3:.1f} ms, kernel "
          f"{t.get('kernel_seconds', 0) * 1e3:.1f} ms, end-to-end {elapsed:.2f} s")
    print(f"Result digest (SHA-256): {result.digest}")
    print(f"Wrote {paths['json']}, {paths['csv']}, {paths['rejections']}")
    return 0


def cmd_price(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    try:
        engine, calendars, _ = build_engine(data_dir, parse_date(args.valuation_date))
    except (MarketDataError, CurveError, ValueError, OSError) as exc:
        print(f"FATAL input error: {exc}", file=sys.stderr)
        return 2
    try:
        payload = json.loads(Path(args.file).read_text() if args.file else sys.stdin.read())
        if not isinstance(payload, dict) or not isinstance(payload.get("termsheet"), dict):
            raise ValueError("expected {\"termsheet\": {...}, \"quote\": {...}}")
        ts = TermSheet.from_record(payload["termsheet"], calendars)
        q = payload.get("quote")
        if q is not None and not isinstance(q, dict):
            raise ValueError("quote must be an object like {\"quote_type\": \"yield\", \"value\": 0.07}")
        quote = Quote.from_record({**q, "bond_id": ts.bond_id}) if q else None
    except (OSError, ValueError, TermSheetError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1
    out = engine.price_one(ts, quote)
    print(json.dumps(out, indent=2, default=str))
    return 0 if out.get("ok") else 1


def cmd_generate(args: argparse.Namespace) -> int:
    import shutil

    from .synthetic import make_book, make_quotes
    if not 1 <= args.n <= 5_000_000:
        print("--n must be within [1, 5,000,000]", file=sys.stderr)
        return 2
    valuation = parse_date(args.valuation_date)
    book = make_book(args.n, valuation, seed=args.seed, curve_id=args.curve_id)
    quotes = make_quotes(book, seed=args.seed + 1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["bond_id", "bond_type", "curve_id", "issue_date", "maturity", "coupon_rate",
            "frequency", "day_count", "calendar", "accrual_convention", "payment_convention",
            "maturity_convention", "end_of_month", "first_coupon", "ex_coupon_days",
            "redemption", "amortization", "call_schedule", "index_fixing", "yield_frequency"]
    with (out / "bonds.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for ts in book:
            w.writerow([ts.bond_id, ts.bond_type.value, ts.curve_id, ts.issue_date, ts.maturity,
                        repr(ts.coupon_rate), ts.frequency, ts.day_count.value, ts.calendar.name,
                        ts.accrual_convention.value, ts.payment_convention.value,
                        ts.maturity_convention.value if ts.maturity_convention else "",
                        ts.end_of_month, ts.first_coupon or "", ts.ex_coupon_days,
                        repr(ts.redemption),
                        ";".join(f"{d}:{x!r}" for d, x in ts.amortization),
                        ";".join(f"{d}:{x!r}" for d, x in ts.call_schedule),
                        "" if ts.index_fixing is None else repr(ts.index_fixing),
                        ts.yield_frequency or ""])
    src = Path(args.data_dir)
    for name in ("curves.csv", "holidays.csv", "rfq.csv"):   # make the folder runnable
        if (src / name).exists():
            shutil.copyfile(src / name, out / name)
    with (out / "quotes.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "quote_type", "value", "as_of"])
        for q in quotes.values():
            w.writerow([q.bond_id, q.kind.value, q.value, valuation])
    print(f"Wrote {args.n} bonds and {len(quotes)} quotes to {out}; price them with: "
          f"python -m bond_engine run --data-dir {out} --valuation-date {valuation}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    import pytest
    return pytest.main(["-q", "tests"] + list(args.pytest_args))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bond_engine", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data-dir", default="data")
        p.add_argument("--valuation-date", default=DEFAULT_VALUATION)

    p = sub.add_parser("run", help="price a book end-to-end")
    common(p)
    p.add_argument("--bonds", default="bonds.csv")
    p.add_argument("--quotes", default="quotes.csv")
    p.add_argument("--out", default="out")
    p.add_argument("--settlement-days", type=int, default=1)
    p.add_argument("--max-quote-age", type=int, default=5, help="days before a quote is stale")
    p.add_argument("--workers", type=int, default=1,
                   help="processes for cold term-sheet builds (identical output to 1)")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("price", help="single-bond drill-down from JSON")
    common(p)
    p.add_argument("--file", help="JSON file with {termsheet: {...}, quote: {...}}; default stdin")
    p.set_defaults(fn=cmd_price)

    p = sub.add_parser("bench", help="throughput and latency benchmark")
    p.add_argument("--sizes", default="1000,10000,100000")
    p.add_argument("--quick", action="store_true", help="small sizes, for CI")
    p.add_argument("--out", default="reports/benchmark.json")
    p.set_defaults(fn=lambda a: __import__("bond_engine.bench", fromlist=["main"]).main(a))

    p = sub.add_parser("serve", help="dashboard + JSON API")
    common(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=lambda a: __import__("bond_engine.server", fromlist=["main"]).main(a))

    p = sub.add_parser("generate", help="seeded synthetic book")
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--curve-id", default="INR-AAA")
    p.add_argument("--valuation-date", default=DEFAULT_VALUATION)
    p.add_argument("--data-dir", default="data", help="curves/holidays/rfq copied from here")
    p.add_argument("--out", default="out/synthetic")
    p.set_defaults(fn=cmd_generate)

    p = sub.add_parser("verify", help="run the test suite")
    p.add_argument("pytest_args", nargs="*")
    p.set_defaults(fn=cmd_verify)

    args = ap.parse_args(argv)
    if args.cmd is None:
        args = ap.parse_args(["run"] + (argv or []))
    return int(args.fn(args) or 0)
