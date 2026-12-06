"""End-to-end: CLI on the sample data, HTTP API, stress and garbage-input fuzzing."""
from __future__ import annotations

import csv
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from conftest import VAL

from bond_engine import PricingEngine, TermSheet, TermSheetError
from bond_engine.cli import main as cli_main
from bond_engine.synthetic import make_book, make_curve, make_quotes

EXPECTED_QUARANTINE = {"BAD-MATURED-2026", "BAD-DATES", "BAD-DAYCOUNT", "BAD-CALL-OFFGRID",
                       "DUP-ISSUE-2030", "GHOST-QUOTE-2030"}


@pytest.fixture(scope="module")
def sample_run(root, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    t0 = time.perf_counter()
    code = cli_main(["run", "--data-dir", str(root / "data"), "--out", str(out)])
    elapsed = time.perf_counter() - t0
    return code, json.loads((out / "results.json").read_text()), out, elapsed


def test_one_command_run_succeeds_fast(sample_run):
    code, report, _, elapsed = sample_run
    assert code == 0
    assert elapsed < 30, "mandate: end-to-end well inside 3 minutes"
    assert report["summary"]["priced"] == 21


def test_sample_quarantine_is_exactly_the_bad_rows(sample_run):
    _, report, _, _ = sample_run
    assert {r["bond_id"] for r in report["rejections"]} == EXPECTED_QUARANTINE
    assert not any(r["bond_id"].startswith(("BAD", "DUP")) for r in report["results"])


def test_sample_results_are_sane(sample_run):
    _, report, _, _ = sample_run
    res = {r["bond_id"]: r for r in report["results"]}
    assert res["IGB-679-2034"]["yield_to_maturity"] == pytest.approx(0.0646, abs=1e-12)
    assert res["SDL-MH-712-2036"]["z_spread_bps"] == pytest.approx(38.0, abs=1e-6)
    assert res["HDFCB-780-2032-C"]["workout"].startswith("call:")
    assert res["LICHF-765-2029-X"]["accrued_interest"] < 0          # trading ex-interest
    assert res["IGB-726-2032"]["price_source"] == "model_fallback"  # stale quote
    assert res["IGB-FRB-2034"]["effective_duration"] < 0.6          # FRN resets semi-annually
    assert res["PFC-744-2031"]["demand"]["status"] == "ok"
    for r in res.values():
        assert r["clean_price"] + r["accrued_interest"] == pytest.approx(r["dirty_price"], abs=2e-10)


def test_outputs_written_and_digest_reproducible(sample_run, root, tmp_path):
    _, report, out, _ = sample_run
    rows = list(csv.DictReader((out / "results.csv").open()))
    assert len(rows) == report["summary"]["priced"]
    assert len(list(csv.DictReader((out / "rejections.csv").open()))) == report["summary"]["rejected"]
    cli_main(["run", "--data-dir", str(root / "data"), "--out", str(tmp_path)])
    again = json.loads((tmp_path / "results.json").read_text())
    assert again["summary"]["digest_sha256"] == report["summary"]["digest_sha256"]


def test_bad_curve_file_is_fatal(root, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for name in ("bonds.csv", "quotes.csv", "holidays.csv"):
        (data / name).write_bytes((root / "data" / name).read_bytes())
    (data / "curves.csv").write_text("curve_id,tenor,rate,type\nINR-GSEC,1Y,nan,zero\n")
    assert cli_main(["run", "--data-dir", str(data), "--out", str(tmp_path / "o")]) == 2
    assert not (tmp_path / "o" / "results.json").exists(), "no prices on bad market data"


# --------------------------------------------------------------------- API
@pytest.fixture(scope="module")
def api(root):
    from bond_engine.server import build_app, dashboard_html, make_handler
    app = build_app(root / "data", VAL)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, dashboard_html()))
    httpd.RequestHandlerClass.log_message = lambda *a, **k: None
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _call(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_api_endpoints(api):
    code, html = _call(api + "/")
    assert code == 200 and b"Bond Pricing Engine" in html
    code, body = _call(api + "/api/book")
    assert code == 200 and json.loads(body)["summary"]["priced"] == 21
    code, body = _call(api + "/api/bond/HDFCB-780-2032-C")
    d = json.loads(body)
    assert code == 200 and d["ok"] and d["key_rate_durations"] and d["trade_ticket"]
    assert _call(api + "/api/bond/NOPE")[0] == 404


def test_api_price_and_validation(api):
    good = {"termsheet": {"bond_id": "X", "issue_date": "2025-03-15", "maturity": "2035-03-15",
                          "coupon_rate": "0.0725", "frequency": "2", "day_count": "30/360-BB",
                          "curve_id": "INR-GSEC", "calendar": "IN"},
            "quote": {"quote_type": "yield", "value": "0.0725"}}
    code, body = _call(api + "/api/price", json.dumps(good).encode())
    assert code == 200 and json.loads(body)["yield_to_maturity"] == pytest.approx(0.0725)
    bad = {"termsheet": {**good["termsheet"], "maturity": "2020-01-01"}}
    assert _call(api + "/api/price", json.dumps(bad).encode())[0] == 422
    assert _call(api + "/api/price", b"{not json")[0] == 400
    assert _call(api + "/api/price", b"x" * (70 * 1024))[0] == 413


# ------------------------------------------------------------------ stress
def test_stress_book_prices_cleanly():
    """20k mixed bonds: no invariant breach, no NaN, deterministic."""
    curve = make_curve(VAL, "SYN", seed=4)
    eng = PricingEngine({"SYN": curve}, VAL)
    book = make_book(20_000, VAL, seed=77)
    quotes = make_quotes(book, seed=78)
    t0 = time.perf_counter()
    res = eng.price_book(book, quotes)
    assert time.perf_counter() - t0 < 120
    assert not [r for r in res.rejections if r.stage == "invariant"]
    assert len(res.results) >= 0.995 * len(book)
    for r in res.results[::97]:
        assert all(v is not None for k, v in r.items() if k in ("clean_price", "yield_to_worst",
                                                                 "modified_duration", "dv01"))
    assert eng.price_book(book, quotes).digest == res.digest


def test_parallel_build_matches_serial():
    curve = make_curve(VAL, "SYN", seed=4)
    book = make_book(2500, VAL, seed=5)
    quotes = make_quotes(book, seed=6)
    from bond_engine.cashflows import clear_cache
    clear_cache()
    par = PricingEngine({"SYN": curve}, VAL, workers=2)
    try:
        a = par.price_book(book, quotes)
    finally:
        par.close()
    b = PricingEngine({"SYN": curve}, VAL).price_book(book, quotes)
    assert a.digest == b.digest


def test_garbage_records_never_crash_ingestion():
    rng = np.random.default_rng(0)
    junk = ["", "x", "-1", "nan", "inf", "1e308", "2030-02-30", "0", "999", "ACT/ACT", "true",
            "2026-12-04", "0.05", "<script>", "2'; DROP TABLE"]
    fields = ["bond_id", "issue_date", "maturity", "coupon_rate", "frequency", "day_count",
              "face", "bond_type", "payment_convention", "ex_coupon_days", "redemption",
              "first_coupon", "call_schedule", "amortization", "index_fixing"]
    ok = 0
    for _ in range(3000):
        rec = {f: str(rng.choice(junk)) for f in fields}
        rec["bond_id"] = "J"
        try:
            TermSheet.from_record(rec)
            ok += 1
        except TermSheetError:
            pass
    assert ok < 3000
