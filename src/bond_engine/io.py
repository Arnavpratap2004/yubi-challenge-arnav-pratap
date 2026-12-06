"""Market-data and term-sheet ingestion, and result writers.

Ingestion is the trust boundary. Per-row problems in term sheets and
quotes (bad values, extra fields, wrong types) become a ``Rejection`` with
the line number; they never abort the book. Problems in shared market data
(curves, holidays) raise ``MarketDataError``, because every bond priced on
bad market data would be wrong.

A quote that fails validation does not silently fall back to a model
price: it poisons the bond (``InvalidQuote``), which is then quarantined.
"""
from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path
from typing import Any

from .calendar import Calendar
from .curve import CurveError, YieldCurve, curves_from_records
from .dates import parse_date
from .engine import BookResult, InvalidQuote, Quote, Rejection
from .termsheet import TermSheet, TermSheetError

LINE = "__line__"
ROW_ERROR = "__error__"
MAX_FILE_BYTES = 512 * 1024 * 1024


class MarketDataError(CurveError):
    """Unusable shared market data (curves, holidays): the run must stop."""


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")   # Excel exports


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """CSV (header row) or JSON (list of objects).

    Each record carries ``__line__``; a CSV row with more fields than the
    header carries ``__error__`` instead of aborting the whole file.
    """
    p = Path(path)
    if p.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f"{p}: larger than {MAX_FILE_BYTES >> 20} MB")
    text = _decode(p.read_bytes())
    if p.suffix.lower() == ".json":
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            raise ValueError(f"{p}: expected a JSON list of objects")
        return [{**x, LINE: i} for i, x in enumerate(data, start=1)]
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if reader.fieldnames is None:
        return []
    reader.fieldnames = [f.strip() if f else f for f in reader.fieldnames]
    rows = []
    for rec in reader:
        line = reader.line_num
        extra = rec.pop(None, None)
        if not any(v not in (None, "") for v in rec.values()) and not extra:
            continue                                   # blank line
        row = {k: v for k, v in rec.items() if k}
        row[LINE] = line
        if extra:
            row[ROW_ERROR] = (f"{len(extra)} more field(s) than the header "
                              "(unquoted comma?)")
        rows.append(row)
    return rows


def load_calendars(path: str | Path | None) -> dict[str, Calendar]:
    if path is None or not Path(path).exists():
        return {}
    groups: dict[str, set[date]] = {}
    try:
        for rec in read_records(path):
            if ROW_ERROR in rec:
                raise ValueError(f"line {rec[LINE]}: {rec[ROW_ERROR]}")
            name = str(rec["calendar"]).strip().upper()
            groups.setdefault(name, set()).add(parse_date(rec["date"]))
    except (KeyError, ValueError, TypeError) as exc:
        raise MarketDataError(f"holidays file {path}: {exc}") from exc
    return {name: Calendar(name, frozenset(days)) for name, days in groups.items()}


def load_termsheets(path: str | Path, calendars: dict[str, Calendar] | None = None
                    ) -> tuple[list[TermSheet], list[Rejection]]:
    sheets: list[TermSheet] = []
    rejections: list[Rejection] = []
    for rec in read_records(path):
        line = rec.pop(LINE, "?")
        bid = str(rec.get("bond_id") or f"<line {line}>")[:64]
        if ROW_ERROR in rec:
            rejections.append(Rejection(bid, "ingest", f"line {line}: {rec[ROW_ERROR]}"))
            continue
        try:
            sheets.append(TermSheet.from_record(rec, calendars))
        except (TermSheetError, ValueError, TypeError, OverflowError) as exc:
            rejections.append(Rejection(bid, "ingest", f"line {line}: {exc}"))
    return sheets, rejections


def load_quotes(path: str | Path | None) -> tuple[dict[str, Quote | InvalidQuote], list[Rejection]]:
    """Quotes keyed by bond_id. Invalid or duplicated quotes poison their bond."""
    if path is None or not Path(path).exists():
        return {}, []
    quotes: dict[str, Quote | InvalidQuote] = {}
    rejections: list[Rejection] = []
    for rec in read_records(path):
        line = rec.pop(LINE, "?")
        bid = str(rec.get("bond_id") or "").strip()[:64]
        if not bid:
            rejections.append(Rejection(f"<line {line}>", "quote", f"line {line}: quote without bond_id"))
            continue
        if bid in quotes:
            quotes[bid] = InvalidQuote(bid, f"duplicate quotes (line {line}): ambiguous market data")
            continue
        if ROW_ERROR in rec:
            quotes[bid] = InvalidQuote(bid, f"quote line {line}: {rec[ROW_ERROR]}")
            continue
        try:
            quotes[bid] = Quote.from_record(rec)
        except (ValueError, TypeError, OverflowError) as exc:
            quotes[bid] = InvalidQuote(bid, f"quote line {line}: {exc}")
    return quotes, rejections


def load_curves(path: str | Path, valuation: date) -> dict[str, YieldCurve]:
    try:
        records = read_records(path)
    except (OSError, ValueError) as exc:
        raise MarketDataError(f"curves file {path}: {exc}") from exc
    bad = [r for r in records if ROW_ERROR in r]
    if bad:
        raise MarketDataError(f"curves file line {bad[0][LINE]}: {bad[0][ROW_ERROR]}")
    for r in records:
        r.pop(LINE, None)
    return curves_from_records(records, valuation)


def load_rfqs(path: str | Path | None) -> tuple[list[str], list[float], list[float]] | None:
    """RFQ tape for the demand model; raises ``ValueError`` on malformed data."""
    if path is None or not Path(path).exists():
        return None
    ids, s, q = [], [], []
    for rec in read_records(path):
        try:
            if ROW_ERROR in rec:
                raise ValueError(rec[ROW_ERROR])
            ids.append(str(rec["bond_id"]).strip())
            s.append(float(rec["pickup_bps"]))
            q.append(float(rec["quantity"]))
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"rfq line {rec.get(LINE, '?')}: {exc}") from exc
    return ids, s, q


RESULT_COLUMNS = [
    "bond_id", "bond_type", "currency", "curve_id", "settlement_date", "price_source",
    "clean_price", "dirty_price", "accrued_interest", "yield_to_maturity", "yield_to_worst",
    "workout", "z_spread_bps", "macaulay_duration", "modified_duration", "convexity", "dv01",
    "effective_duration", "effective_convexity", "yield_elasticity_of_price",
]


def write_outputs(result: BookResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "results.json", "csv": out / "results.csv",
             "rejections": out / "rejections.csv"}
    paths["json"].write_text(json.dumps(result.to_dict(), indent=2, default=str), encoding="utf-8")
    with paths["csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(RESULT_COLUMNS + ["price_elasticity_of_demand", "offer_clean_price", "warnings"])
        for r in result.results:
            dem = r.get("demand") or {}
            w.writerow([r.get(c) for c in RESULT_COLUMNS]
                       + [dem.get("price_elasticity_of_demand"), dem.get("offer_clean_price"),
                          " | ".join(r.get("warnings") or [])])
    with paths["rejections"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "stage", "reason"])
        for rej in result.rejections:
            w.writerow([rej.bond_id, rej.stage, rej.reason])
    return paths
