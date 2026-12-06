"""Dashboard + JSON API on the standard library (no web framework to pin).

Routes:
  GET  /                 single-page dashboard
  GET  /api/health       liveness + version + loaded curves
  GET  /api/book         the sample book, fully priced (results + rejections)
  GET  /api/curves       curve nodes plus sampled zero and forward curves
  GET  /api/bond/<id>    drill-down for a sample bond (cash flows, KRDs, ticket)
  POST /api/price        price any term sheet: {"termsheet": {...}, "quote": {...}}

The engine and curves are immutable, so the threaded server shares them
without locks. Request bodies are capped and validated by the same
``TermSheet`` / ``Quote`` constructors as the batch path.
"""
from __future__ import annotations

import json
import math
import traceback
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import unquote

import numpy as np

from . import __version__
from .engine import BookResult, PricingEngine, Quote
from .termsheet import TermSheet, TermSheetError

MAX_BODY = 64 * 1024


class App:
    def __init__(self, engine: PricingEngine, calendars, sheets, quotes, preload: list) -> None:
        self.engine = engine
        self.calendars = calendars
        self.sheets = {ts.bond_id: ts for ts in sheets}
        self.quotes = quotes
        result: BookResult = engine.price_book(sheets, quotes,
                                               rejected_ids=[r.bond_id for r in preload])
        result.rejections[:0] = preload
        self.book = result.to_dict()
        self.curves = self._curves_payload()

    def _curves_payload(self) -> list[dict]:
        out = []
        for c in self.engine.curves.values():
            t_max = c.nodes[-1].time
            grid = np.linspace(1 / 12, t_max, 120)
            zeros = [-math.log(c.df_scalar(t)) / t for t in grid]
            fwd = [c.forward_rate(t, t + 1 / 12) for t in grid]
            out.append({**c.to_dict(), "grid": grid.round(6).tolist(),
                        "zero": np.round(zeros, 8).tolist(), "forward": np.round(fwd, 8).tolist()})
        return out

    def health(self) -> dict:
        return {"status": "ok", "version": __version__,
                "valuation_date": self.engine.valuation_date.isoformat(),
                "curves": list(self.engine.curves)}

    def bond(self, bond_id: str) -> tuple[int, dict]:
        ts = self.sheets.get(bond_id)
        if ts is None:
            return 404, {"error": f"unknown bond {bond_id!r}"}
        return 200, self.engine.price_one(ts, self.quotes.get(bond_id))

    def price(self, payload: dict) -> tuple[int, dict]:
        if not isinstance(payload, dict) or not isinstance(payload.get("termsheet"), dict):
            return 400, {"error": "body must be {\"termsheet\": {...}, \"quote\": {...}}"}
        try:
            ts = TermSheet.from_record(payload["termsheet"], self.calendars)
            q = payload.get("quote") or None
            if q is not None and not isinstance(q, dict):
                raise ValueError("quote must be an object, e.g. {\"quote_type\": \"yield\", \"value\": 0.07}")
            quote = Quote.from_record({**q, "bond_id": ts.bond_id}) if q else None
            face = float(payload.get("face_amount", 1_000_000))
            if not (math.isfinite(face) and 0 < face <= 1e12):
                raise ValueError("face_amount must be in (0, 1e12]")
        except (TermSheetError, ValueError, TypeError) as exc:
            return 422, {"error": str(exc)}
        out = self.engine.price_one(ts, quote, face_amount=face)
        return (200 if out.get("ok") else 422), out


def make_handler(app: App, dashboard: bytes):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"YubiBondEngine/{__version__}"
        timeout = 10            # seconds; a slow or truncated body cannot pin a thread

        def log_message(self, fmt, *args):  # quiet by default; one line per request
            print(f"{self.address_string()} {fmt % args}")

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                 "style-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, default=str, allow_nan=False).encode(),
                       "application/json")

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                if path in ("/", "/index.html"):
                    return self._send(200, dashboard, "text/html; charset=utf-8")
                if path == "/api/health":
                    return self._json(200, app.health())
                if path == "/api/book":
                    return self._json(200, app.book)
                if path == "/api/curves":
                    return self._json(200, app.curves)
                if path.startswith("/api/bond/"):
                    code, obj = app.bond(unquote(path[len("/api/bond/"):]))
                    return self._json(code, obj)
                return self._json(404, {"error": "not found"})
            except Exception:  # noqa: BLE001 - never leak a stack trace to clients
                traceback.print_exc()
                return self._json(500, {"error": "internal error"})

        def do_POST(self):  # noqa: N802
            if self.path.split("?", 1)[0] != "/api/price":
                return self._json(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._json(400, {"error": "bad Content-Length"})
            if length <= 0 or length > MAX_BODY:
                return self._json(413 if length > MAX_BODY else 400,
                                  {"error": f"body must be 1..{MAX_BODY} bytes"})
            try:
                payload = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, ValueError):
                return self._json(400, {"error": "invalid JSON"})
            try:
                code, obj = app.price(payload)
                return self._json(code, obj)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                return self._json(500, {"error": "internal error"})

    return Handler


def build_app(data_dir: Path, valuation) -> App:
    from .cli import build_engine
    from .io import load_quotes, load_termsheets
    engine, calendars, _ = build_engine(data_dir, valuation)
    sheets, rej = load_termsheets(data_dir / "bonds.csv", calendars)
    quotes, qrej = load_quotes(data_dir / "quotes.csv")
    return App(engine, calendars, sheets, quotes, rej + qrej)


def dashboard_html() -> bytes:
    return resources.files("bond_engine").joinpath("static/dashboard.html").read_bytes()


def main(args: Namespace) -> int:
    from .dates import parse_date
    app = build_app(Path(args.data_dir), parse_date(args.valuation_date))
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(app, dashboard_html()))
    print(f"Dashboard: http://{'localhost' if args.host in ('0.0.0.0', '127.0.0.1') else args.host}"
          f":{args.port}/   (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0
