"""Out-of-sample and hostile inputs: every one must be priced or cleanly refused.

Regression suite for issues found in an independent review: no input may
raise through the CLI/API, a bad quote must never be silently replaced by a
model price, and shared-market-data faults must stop the run cleanly (rc=2).
"""
from __future__ import annotations

import json
import shutil
from datetime import date

import numpy as np
import pytest
from conftest import VAL, bond

from bond_engine import (
    BusinessDayConvention,
    Calendar,
    DayCount,
    PricingEngine,
    Quote,
    QuoteType,
    TermSheet,
    TermSheetError,
)
from bond_engine.cashflows import build_legs
from bond_engine.cli import main as cli_main
from bond_engine.io import load_quotes, load_termsheets
from bond_engine.synthetic import make_book

HDR = "bond_id,issue_date,maturity,coupon_rate,frequency,day_count,curve_id\n"


@pytest.fixture()
def data_dir(root, tmp_path):
    d = tmp_path / "data"
    shutil.copytree(root / "data", d)
    return d


def _run(d, tmp_path, *extra):
    out = tmp_path / "out"
    code = cli_main(["run", "--data-dir", str(d), "--out", str(out), *extra])
    report = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else None
    return code, report


# ------------------------------------------------------------- CSV hygiene
def test_row_with_extra_fields_is_quarantined_not_fatal(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text(HDR + "OK1,2024-01-15,2030-01-15,0.07,2,30/360-BB,TEST\n"
                 "BAD1,2024-01-15,2030-01-15,0.07,2,30/360-BB,TEST,EXTRA\n")
    sheets, rej = load_termsheets(p)
    assert [s.bond_id for s in sheets] == ["OK1"]
    assert rej[0].bond_id == "BAD1" and "line 3" in rej[0].reason


def test_latin1_excel_export_is_readable(tmp_path):
    p = tmp_path / "b.csv"
    p.write_bytes((HDR.strip() + ",description\n"
                   + "OK1,2024-01-15,2030-01-15,0.07,2,30/360-BB,TEST,caf\xe9 bond\n").encode("cp1252"))
    sheets, rej = load_termsheets(p)
    assert len(sheets) == 1 and not rej


# --------------------------------------------------------------- quotes
@pytest.mark.parametrize("rows", [
    "B1,clean,-5,2026-12-04\n",
    "B1,clean,,2026-12-04\n",
    "B1,clean,abc,2026-12-04\n",
    "B1,clean,101,2026-12-04\nB1,clean,102,2026-12-04\n",
    "B1,clean,101,2026-12-04,EXTRA\n",
])
def test_bad_quote_quarantines_bond_never_silent_model_price(curve, tmp_path, rows):
    p = tmp_path / "q.csv"
    p.write_text("bond_id,quote_type,value,as_of\n" + rows)
    quotes, _ = load_quotes(p)
    res = PricingEngine({"TEST": curve}, VAL).price_book([bond(bond_id="B1")], quotes)
    assert not res.results
    assert [r.bond_id for r in res.rejections] == ["B1"] and res.rejections[0].stage == "quote"


def test_every_input_lands_exactly_once_with_messy_quotes(data_dir, tmp_path):
    with (data_dir / "quotes.csv").open("a") as fh:
        fh.write("IGB-718-2033,clean,-1,2026-12-04\nBAD-DATES,clean,99,2026-12-04\n")
    code, rep = _run(data_dir, tmp_path)
    assert code == 0
    ids = [r["bond_id"] for r in rep["results"]] + [r["bond_id"] for r in rep["rejections"]]
    assert ids.count("IGB-718-2033") == 1 and "IGB-718-2033" not in [r["bond_id"] for r in rep["results"]]
    assert ids.count("BAD-DATES") == 1, "no second 'orphan quote' rejection for an ingest reject"


# -------------------------------------------------------------- bulkheads
@pytest.mark.parametrize("patch", [
    {"curve_id": ["X"]}, {"frequency": 10 ** 400}, {"maturity": "9999-12-31"},
    {"day_count": {"a": 1}}, {"coupon_rate": [0.05]}, {"bond_id": "X" * 500},
    {"maturity": "2160-01-15"},
])
def test_hostile_json_values_are_rejected_not_raised(patch):
    rec = {"bond_id": "J", "issue_date": "2024-01-15", "maturity": "2034-01-15",
           "coupon_rate": 0.07, "frequency": 2, "day_count": "ACT/ACT-ICMA", **patch}
    with pytest.raises(TermSheetError):
        TermSheet.from_record(rec)


def test_numeric_curve_id_parses_then_fails_as_unknown_curve(engine):
    rec = {"bond_id": "J", "issue_date": "2024-01-15", "maturity": "2034-01-15",
           "coupon_rate": 0.07, "frequency": 2, "day_count": "ACT/ACT-ICMA", "curve_id": 5}
    res = engine.price_book([TermSheet.from_record(rec)])
    assert res.rejections[0].stage == "market_data"


def test_garbage_term_sheets_through_the_full_engine(curve):
    """3,000 random records: parse, then price whatever parses; nothing raises."""
    rng = np.random.default_rng(1)
    junk = ["", "x", "-1", "nan", "inf", "1e308", "2030-02-30", "0", "13", "ACT/ACT", "true",
            "2026-12-04", "2027-06-30", "2099-12-31", "0.05", "4", "12", "zero", "frn",
            "amortizing", "preceding", "2028-01-15:0.3", "2029-01-15:101", "TEST"]
    fields = ["issue_date", "maturity", "coupon_rate", "frequency", "day_count", "bond_type",
              "payment_convention", "ex_coupon_days", "redemption", "first_coupon",
              "call_schedule", "amortization", "index_fixing", "yield_frequency", "end_of_month"]
    sheets = []
    for i in range(3000):
        rec = {f: str(rng.choice(junk)) for f in fields}
        rec.update(bond_id=f"G{i}", curve_id="TEST")
        try:
            sheets.append(TermSheet.from_record(rec))
        except TermSheetError:
            pass
    res = PricingEngine({"TEST": curve}, VAL).price_book(sheets)
    assert len(res.results) + len(res.rejections) == len(sheets)
    assert not [r for r in res.rejections if r.stage == "invariant"]


# ---------------------------------------------------- market-data faults
@pytest.mark.parametrize("fname,content", [
    ("curves.csv", "curve_id,tenor,rate,type\nINR-GSEC,abc,0.06,zero\n"),
    ("curves.csv", "curve_id,tenor,rate,type\nINR-GSEC,-1Y,0.06,zero\n"),
    ("curves.csv", "curve_id,tenor,rate,type\nINR-GSEC,99999Y,0.06,zero\n"),
    ("curves.csv", "curve_id,tenor,rate,type,day_count\nINR-GSEC,1Y,0.06,par,FOO\n"),
    ("curves.csv", "curve_id,tenor,rate,type,frequency\nINR-GSEC,1Y,0.06,par,3\n"),
    ("curves.csv", "curve_id,tenor,rate,type,compounding\nC,1Y,0.06,zero,continuous\nC,5Y,0.06,zero,annual\n"),
    ("holidays.csv", "calendar,date\nIN,2026-02-30\n"),
    ("holidays.csv", "date\n2026-01-26\n"),
])
def test_bad_market_data_stops_cleanly(data_dir, tmp_path, fname, content):
    (data_dir / fname).write_text(content)
    code, rep = _run(data_dir, tmp_path)
    assert code == 2 and rep is None


@pytest.mark.parametrize("missing", ["curves.csv", "bonds.csv"])
def test_missing_required_file_stops_cleanly(data_dir, tmp_path, missing):
    (data_dir / missing).unlink()
    assert _run(data_dir, tmp_path)[0] == 2


def test_bad_valuation_date_stops_cleanly(data_dir, tmp_path):
    assert _run(data_dir, tmp_path, "--valuation-date", "2026-13-01")[0] == 2


def test_malformed_rfq_degrades_demand_only(data_dir, tmp_path):
    (data_dir / "rfq.csv").write_text("bond_id,pickup_bps,quantity\nA,abc,3\n")
    code, rep = _run(data_dir, tmp_path)
    assert code == 0 and rep["summary"]["priced"] == 21 and rep["demand_model"] is None


@pytest.mark.parametrize("payload", [
    '{"termsheet": {"bond_id": "P", "issue_date": "2030-01-01", "maturity": "2028-01-01"}}',
    '{"termsheet": {"bond_id": "P", "issue_date": "2025-01-01", "maturity": "2030-01-01"}, "quote": "clean"}',
    '{"termsheet": {"bond_id": "P", "issue_date": "2025-01-01", "maturity": "2030-01-01"}, "quote": {"quote_type": "clean", "value": null}}',
    '[1, 2]', '{"nope": 1}', '{not json',
])
def test_price_cli_reports_errors_without_traceback(root, tmp_path, capsys, payload):
    f = tmp_path / "p.json"
    f.write_text(payload)
    code = cli_main(["price", "--data-dir", str(root / "data"), "--file", str(f)])
    assert code == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_generate_writes_a_runnable_folder(root, tmp_path):
    out = tmp_path / "gen"
    assert cli_main(["generate", "--n", "300", "--data-dir", str(root / "data"), "--out", str(out)]) == 0
    code, rep = _run(out, tmp_path)
    assert code == 0 and rep["summary"]["priced"] >= 295
    assert cli_main(["generate", "--n", "-5", "--out", str(tmp_path / "neg")]) == 2


# ----------------------------------------------------------- conventions
def test_money_market_simple_yield_for_tbills(curve):
    """Indian T-bill: P = 100 / (1 + y * d/365)."""
    ts = TermSheet.from_record({
            "bond_id": "TB", "issue_date": "2026-06-11", "maturity": "2027-06-10",
            "bond_type": "zero", "day_count": "ACT/365F", "curve_id": "TEST",
            "yield_compounding": "simple", "payment_convention": "unadjusted"})
    eng = PricingEngine({"TEST": curve}, VAL, settlement_days=1)
    r = eng.price_book([ts], [Quote("TB", QuoteType.YIELD, 0.0562)]).results[0]
    d = (date(2027, 6, 10) - date(2026, 12, 7)).days
    assert r["clean_price"] == pytest.approx(100 / (1 + 0.0562 * d / 365), abs=1e-9)
    back = eng.price_book([ts], [Quote("TB", QuoteType.CLEAN, r["clean_price"])]).results[0]
    assert back["yield_to_maturity"] == pytest.approx(0.0562, abs=1e-10)
    assert r["modified_duration"] == pytest.approx((d / 365) / (1 + 0.0562 * d / 365), rel=1e-9)
    with pytest.raises(TermSheetError):
        bond(yield_compounding="simple")            # coupon bonds cannot use simple yield


def test_sebi_maturity_rule_accrues_only_to_payment_date():
    hol = Calendar("IN", frozenset({date(2030, 6, 14)}))    # Friday holiday on maturity
    ts = bond(issue_date=date(2024, 6, 14), maturity=date(2030, 6, 14), frequency=1,
              coupon_rate=0.0744, day_count=DayCount.ACT_365F, calendar=hol,
              maturity_convention=BusinessDayConvention.PRECEDING)
    last = build_legs(ts)[0].coupons[-1]
    assert last.pay_date == date(2030, 6, 13) and last.accrual_end == date(2030, 6, 13)
    assert last.amount == pytest.approx(100 * 0.0744 * 364 / 365, abs=1e-12)


def test_when_issued_settlement_rolls_to_business_day(curve):
    ts = bond(issue_date=date(2027, 1, 16), maturity=date(2032, 1, 16))   # Saturday issue
    r = PricingEngine({"TEST": curve}, VAL).price_book([ts]).results[0]
    assert r["settlement_date"] == "2027-01-18"


def test_bond_ids_are_case_insensitive_for_duplicates(engine):
    res = engine.price_book([bond(bond_id="ABC"), bond(bond_id="abc")])
    assert not res.results and len(res.rejections) == 2


def test_long_dated_drilldown_is_linear_time(engine):
    import time
    ts = bond(issue_date=date(2026, 1, 15), maturity=date(2125, 1, 15), frequency=12)
    t0 = time.perf_counter()
    out = engine.price_one(ts, Quote("T1", QuoteType.YIELD, 0.07))
    assert out["ok"] and time.perf_counter() - t0 < 5.0


def test_synthetic_book_round_trips_through_csv(root, tmp_path):
    out = tmp_path / "gen"
    cli_main(["generate", "--n", "200", "--seed", "3", "--data-dir", str(root / "data"),
              "--out", str(out)])
    sheets, rej = load_termsheets(out / "bonds.csv")
    assert not rej
    original = make_book(200, VAL, seed=3, curve_id="INR-AAA")
    assert sheets == original, "CSV export must preserve every field"
