"""Pricing engine: term sheets + market data -> verified analytics.

Pipeline per batch::

    TermSheet --build_legs (cached)--> Legs --prepare(settlement)--> Rows
        --Book (columnar)--> quote -> dirty -> yields / z-spread / risk
        --invariant gate--> results | rejections

Quote semantics (one per bond, from ``quotes.csv``):

* ``clean`` / ``dirty`` - price per 100 of outstanding notional.
* ``yield``  - decimal yield; callable bonds are priced *to worst*
  (minimum price over the maturity and every remaining call date).
* ``spread`` - z-spread in bp over the bond's curve; callables take the
  minimum over workouts (issuer's optimal exercise under a deterministic
  curve, i.e. a zero-volatility option-adjusted price).
* no quote / ``model`` - the curve price at zero spread.

Failure policy: problems with one bond (bad term sheet, stale or missing
quote, matured, invariant breach) quarantine that bond with a reason and
never block the rest of the book. Problems with shared market data (a
curve) fail the whole run, because no price built on it can be trusted.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import invariants
from .cashflows import Coupon, build_legs, is_cached
from .curve import CurveError, YieldCurve
from .dates import parse_date
from .demand import DemandModel
from .kernel import Book
from .prepare import MaturedError, Row, prepare, settlement_date
from .termsheet import TermSheet, TermSheetError

__all__ = ["PricingEngine", "Quote", "QuoteType", "InvalidQuote", "Rejection", "BookResult",
           "trade_ticket"]


class QuoteType(str, Enum):
    CLEAN = "clean"
    DIRTY = "dirty"
    YIELD = "yield"
    SPREAD = "spread"
    MODEL = "model"

    @classmethod
    def parse(cls, text: str | "QuoteType") -> "QuoteType":
        if isinstance(text, cls):
            return text
        key = str(text).strip().lower()
        aliases = {"clean": cls.CLEAN, "price": cls.CLEAN, "clean_price": cls.CLEAN,
                   "dirty": cls.DIRTY, "dirty_price": cls.DIRTY, "full": cls.DIRTY,
                   "yield": cls.YIELD, "ytm": cls.YIELD, "ytw": cls.YIELD,
                   "spread": cls.SPREAD, "z_spread": cls.SPREAD, "zspread": cls.SPREAD,
                   "model": cls.MODEL, "curve": cls.MODEL}
        if key not in aliases:
            raise ValueError(f"unknown quote type {text!r}")
        return aliases[key]


@dataclass(frozen=True)
class Quote:
    bond_id: str
    kind: QuoteType
    value: float = 0.0           # clean/dirty per 100; yield decimal; spread bp
    as_of: date | None = None

    def __post_init__(self) -> None:
        v = self.value
        if not math.isfinite(v):
            raise ValueError(f"{self.bond_id}: quote must be finite")
        k = self.kind
        if k in (QuoteType.CLEAN, QuoteType.DIRTY) and not 0 < v <= 1000:
            raise ValueError(f"{self.bond_id}: price quote {v} outside (0, 1000]")
        if k is QuoteType.YIELD and not -0.5 < v < 5.0:
            raise ValueError(f"{self.bond_id}: yield quote {v} outside (-50%, 500%) "
                             "(yields are decimals: 0.0725 = 7.25%)")
        if k is QuoteType.SPREAD and not -1000 <= v <= 10000:
            raise ValueError(f"{self.bond_id}: spread quote {v} bp outside [-1000, 10000]")

    @classmethod
    def from_record(cls, rec: Mapping[str, Any]) -> "Quote":
        bond_id = str(rec.get("bond_id") or "").strip()
        if not bond_id:
            raise ValueError("quote without bond_id")
        kind = QuoteType.parse(str(rec.get("quote_type") or "model"))
        raw = rec.get("value")
        if raw in (None, ""):
            if kind is not QuoteType.MODEL:
                raise ValueError(f"{bond_id}: {kind.value} quote has no value")
            value = 0.0
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{bond_id}: quote value {str(raw)[:40]!r} is not a number") from exc
        as_of = rec.get("as_of")
        return cls(bond_id, kind, value, parse_date(str(as_of)) if as_of not in (None, "") else None)


@dataclass(frozen=True)
class InvalidQuote:
    """Market data that was supplied but is unusable (bad value, duplicate).

    The bond is quarantined rather than silently re-priced from the curve:
    a desk that sent a price expects that price or an explicit refusal.
    """

    bond_id: str
    reason: str


@dataclass(frozen=True)
class Rejection:
    bond_id: str
    stage: str          # ingest | quote | schedule | market_data | solve | invariant
    reason: str


@dataclass
class _BondMeta:
    ts: TermSheet
    quote: Quote
    source: str
    settlement: date
    row_start: int
    n_rows: int
    warnings: list[str] = field(default_factory=list)


@dataclass
class BookResult:
    valuation_date: date
    results: list[dict]
    rejections: list[Rejection]
    timings: dict[str, float]
    demand: dict | None = None
    curves: list[dict] = field(default_factory=list)

    @property
    def digest(self) -> str:
        """SHA-256 of the canonical result payload (timings excluded)."""
        payload = json.dumps({"results": self.results,
                              "rejections": [asdict(r) for r in self.rejections]},
                             sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def to_dict(self) -> dict:
        return {
            "valuation_date": self.valuation_date.isoformat(),
            "summary": {"priced": len(self.results), "rejected": len(self.rejections),
                        "digest_sha256": self.digest, **self.timings},
            "demand_model": self.demand,
            "results": self.results,
            "rejections": [asdict(r) for r in self.rejections],
            "curves": self.curves,
        }


def _r(x: float, nd: int = 10) -> float | None:
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def _col(x: np.ndarray, nd: int = 10) -> list[float | None]:
    """Round a column once; non-finite values become ``None`` (JSON null)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.round(x, nd).tolist()
    if not np.all(np.isfinite(x)):
        for k in np.flatnonzero(~np.isfinite(x)):
            out[k] = None
    return out


def trade_ticket(clean_per_100: float, accrued_per_100: float, face_amount: float) -> dict:
    """Cash settlement in exact decimal: principal and accrued rounded to 0.01."""
    face = Decimal(str(face_amount))
    cent = Decimal("0.01")
    principal = (Decimal(repr(clean_per_100)) * face / 100).quantize(cent, ROUND_HALF_UP)
    accrued = (Decimal(repr(accrued_per_100)) * face / 100).quantize(cent, ROUND_HALF_UP)
    return {"face_amount": str(face), "principal": str(principal), "accrued": str(accrued),
            "consideration": str(principal + accrued)}


class PricingEngine:
    def __init__(self, curves: Mapping[str, YieldCurve], valuation_date: date,
                 settlement_days: int = 1, max_quote_age_days: int = 5,
                 default_curve: str | None = None, demand: DemandModel | None = None,
                 max_markup_bps: float = 25.0, workers: int = 1) -> None:
        if not curves:
            raise CurveError("at least one curve is required")
        for cid, c in curves.items():
            if c.reference_date != valuation_date:
                raise CurveError(f"curve {cid} is as of {c.reference_date}, "
                                 f"valuation date is {valuation_date}")
        self.curves = {k.upper(): v for k, v in curves.items()}
        self.valuation_date = valuation_date
        self.settlement_days = settlement_days
        self.max_quote_age = timedelta(days=max_quote_age_days)
        self.default_curve = (default_curve or next(iter(self.curves))).upper()
        if self.default_curve not in self.curves:
            raise CurveError(f"default curve {self.default_curve} not loaded")
        self.demand = demand
        self.max_markup_bps = max_markup_bps
        self.workers = max(1, int(workers))
        self._pool = None

    # ------------------------------------------------------------ building
    def _curve_for(self, ts: TermSheet) -> YieldCurve:
        cid = (ts.curve_id or self.default_curve).upper()
        if cid not in self.curves:
            raise CurveError(f"{ts.bond_id}: curve {cid!r} not loaded")
        return self.curves[cid]

    def _effective_quote(self, ts: TermSheet, q: Quote | InvalidQuote | None,
                         warnings: list[str]) -> tuple[Quote, str]:
        if q is None:
            return Quote(ts.bond_id, QuoteType.MODEL), "model"
        if isinstance(q, InvalidQuote):
            raise ValueError(f"invalid quote: {q.reason}")
        if q.as_of is not None:
            if q.as_of > self.valuation_date:
                raise ValueError(f"quote dated {q.as_of} is after valuation date")
            if self.valuation_date - q.as_of > self.max_quote_age:
                warnings.append(f"stale {q.kind.value} quote from {q.as_of} ignored; "
                                f"priced from curve")
                return Quote(ts.bond_id, QuoteType.MODEL), "model_fallback"
        return q, q.kind.value

    def _build_one(self, ts: TermSheet, q: Quote | None):
        """Term sheet -> (rows, meta, None) or ([], None, Rejection). Pure."""
        stage = "schedule"
        try:
            legs = build_legs(ts)
            stage = "market_data"
            curve = self._curve_for(ts)
            settle = settlement_date(legs[0], self.valuation_date, self.settlement_days)
            stage = "quote"
            warnings: list[str] = []
            quote, source = self._effective_quote(ts, q, warnings)
            stage = "schedule"
            brows = [prepare(leg, settle, curve, self.valuation_date) for leg in legs
                     if leg.workout == "maturity" or leg.redemption_date > settle]
        except (TermSheetError, MaturedError, CurveError, ValueError) as exc:
            return [], None, Rejection(ts.bond_id, stage, str(exc))
        except Exception as exc:  # noqa: BLE001 - bulkhead: one bond never sinks the book
            return [], None, Rejection(ts.bond_id, stage,
                                       f"unexpected {type(exc).__name__}: {exc}")
        for r in brows:
            warnings.extend(w for w in r.warnings if w not in warnings)
        return brows, _BondMeta(ts, quote, source, settle, 0, len(brows), warnings), None

    def _build(self, termsheets: Sequence[TermSheet], quotes: Mapping[str, Quote],
               ignored: frozenset[str] = frozenset()
               ) -> tuple[list[Row], list[_BondMeta], list[Rejection]]:
        rows: list[Row] = []
        meta: list[_BondMeta] = []
        rejections: list[Rejection] = []
        # identifiers compare case-insensitively: "ABC" and "abc" are one bond
        counts = Counter(ts.bond_id.upper() for ts in termsheets)
        todo: list[TermSheet] = []
        for ts in termsheets:
            if counts[ts.bond_id.upper()] > 1:
                rejections.append(Rejection(ts.bond_id, "ingest",
                                            f"duplicate bond_id ({counts[ts.bond_id.upper()]} "
                                            "term sheets): ambiguous, none priced"))
            else:
                todo.append(ts)
        items = [(ts, quotes.get(ts.bond_id)) for ts in todo]
        # Processes pay off only for cold term sheets (schedule generation);
        # re-pricing cached legs is cheaper in-process than pickling rows.
        cold = sum(not is_cached(ts) for ts in todo)
        if self.workers > 1 and cold >= 2000 and cold >= 0.5 * len(todo):
            built = self._build_parallel(items)
        else:
            built = [self._build_one(ts, q) for ts, q in items]
        for brows, m, rej in built:
            if rej is not None:
                rejections.append(rej)
                continue
            m.row_start = len(rows)
            meta.append(m)
            rows.extend(brows)
        for bid in sorted(b for b in quotes if b.upper() not in counts
                          and b.upper() not in ignored):
            rejections.append(Rejection(bid, "quote", "quote for a bond with no term sheet"))
        return rows, meta, rejections

    def _build_parallel(self, items):
        """Shard the (pure-Python) build over processes; same output as serial.

        Workers are kept alive, so their leg caches stay warm across calls.
        Rows come back with the curve replaced by its id and are re-bound to
        this engine's curve objects, so the kernel sees one curve per id.
        """
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        if self._pool is None:
            # "spawn", not fork: forking a multi-threaded process (NumPy/BLAS,
            # the threaded HTTP server) can deadlock the child on Linux.
            self._pool = ProcessPoolExecutor(max_workers=self.workers,
                                             mp_context=mp.get_context("spawn"))
        n_chunks = self.workers * 4
        size = -(-len(items) // n_chunks)
        chunks = [items[i:i + size] for i in range(0, len(items), size)]
        built = []
        for part in self._pool.map(_build_chunk, [self] * len(chunks), chunks):
            for brows, m, rej in part:
                for r in brows:
                    r.curve = self.curves[r.curve]
                built.append((brows, m, rej))
        return built

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_pool"] = None
        state["workers"] = 1
        return state

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    # ------------------------------------------------------------- pricing
    def price_book(self, termsheets: Sequence[TermSheet],
                   quotes: Mapping[str, Quote] | Iterable[Quote] | None = None,
                   rejected_ids: Iterable[str] = ()) -> BookResult:
        """Price a book. ``rejected_ids`` are bonds already quarantined at
        ingest; their quotes are not reported a second time as orphans."""
        result, _ = self._price(termsheets, quotes, frozenset(b.upper() for b in rejected_ids))
        return result

    def _price(self, termsheets: Sequence[TermSheet],
               quotes: Mapping[str, Quote] | Iterable[Quote] | None,
               ignored: frozenset[str] = frozenset()):
        if quotes is None:
            quotes = {}
        elif not isinstance(quotes, Mapping):
            quotes = {q.bond_id: q for q in quotes}
        t0 = time.perf_counter()
        rows, meta, rejections = self._build(list(termsheets), quotes, ignored)
        t1 = time.perf_counter()
        curves = [c.to_dict() for c in self.curves.values()]
        demand_info = self.demand.to_dict() if self.demand else None
        if not rows:
            return BookResult(self.valuation_date, [], rejections,
                              {"build_seconds": t1 - t0, "kernel_seconds": 0.0},
                              demand_info, curves), None
        book = Book(rows)
        nb = len(meta)
        row_start = np.array([m.row_start for m in meta], dtype=np.int64)
        n_rows = np.array([m.n_rows for m in meta], dtype=np.int64)
        bond_of_row = np.repeat(np.arange(nb), n_rows)
        kind = [m.quote.kind for m in meta]
        value = np.array([m.quote.value for m in meta], dtype=np.float64)
        is_y = np.array([k is QuoteType.YIELD for k in kind])
        is_c = np.array([k in (QuoteType.SPREAD, QuoteType.MODEL) for k in kind])
        is_clean = np.array([k is QuoteType.CLEAN for k in kind])
        notional = book.notional[row_start]
        accrued = book.accrued[row_start]

        # 1) quote -> dirty (price-to-worst for yield/spread quotes)
        y_row = np.where(is_y, value, 0.0)[bond_of_row]
        z_row = np.where(is_c, value / 1e4, 0.0)[bond_of_row]
        with np.errstate(over="ignore", invalid="ignore"):
            p_y = book.price_from_yield(y_row)
            p_c = book.curve_price(z_row)
        quoted = np.where(is_clean, value / 100.0 * notional + accrued, value / 100.0 * notional)
        cand = np.where(is_y[bond_of_row], p_y,
                        np.where(is_c[bond_of_row], p_c, quoted[bond_of_row]))
        dirty = np.minimum.reduceat(cand, row_start)
        target = dirty[bond_of_row]

        # 2) yields per workout row; worst = min yield
        guess = np.where(is_y[bond_of_row], y_row, 0.05)
        y_rows, it_y = book.yield_from_price(target, guess)
        y_min = np.where(np.isnan(y_rows), np.inf, y_rows)
        ytw = np.minimum.reduceat(y_min, row_start)
        hit = np.flatnonzero(y_min == ytw[bond_of_row])
        _, first = np.unique(bond_of_row[hit], return_index=True)
        w_row = row_start.copy()
        w_row[np.unique(bond_of_row[hit])] = hit[first]
        ytw = np.where(np.isinf(ytw), np.nan, ytw)
        ytm = y_rows[row_start]

        # 3) spread, risk, gate inputs
        z_rows, it_z = book.zspread_from_price(target)
        y_safe = np.nan_to_num(y_rows)
        z_safe = np.nan_to_num(z_rows)
        with np.errstate(over="ignore", invalid="ignore"):
            risk = {k: v[w_row] for k, v in book.yield_risk(y_safe).items()}
            eff = {k: v[w_row] for k, v in book.effective_risk(z_safe).items()}
            p_up = book.price_from_yield(y_safe + 1e-4)[w_row]
            p_dn = book.price_from_yield(y_safe - 1e-4)[w_row]
            rep_z = book.curve_price(z_safe)[w_row]
        z = z_rows[w_row]
        nonneg = np.minimum.reduceat(book.amount, book.starts)[w_row] >= 0
        cur_cpn = np.array([rows[i].current_coupon for i in row_start])
        gate = invariants.check(invariants.GateInput(
            dirty=dirty, accrued=accrued, current_coupon=cur_cpn, ytm=ytm, ytw=ytw, z=z,
            repriced_from_yield=risk["price"], repriced_from_spread=rep_z,
            price_up=p_up, price_dn=p_dn, macaulay=risk["macaulay_duration"],
            modified=risk["modified_duration"], convexity=risk["convexity"],
            t_last=book.T_last[w_row], nonneg_flows=nonneg))
        failed = invariants.failures(gate)

        # 4) demand / distribution pricing
        dem = self._demand_block(book, meta, bond_of_row, row_start, ytw, accrued, notional,
                                 risk["modified_duration"])
        t2 = time.perf_counter()

        scale = 100.0 / notional
        mod = risk["modified_duration"]
        # numeric columns rounded in one vectorised pass each
        num = {
            "clean_price": _col((dirty - accrued) * scale),
            "dirty_price": _col(dirty * scale),
            "accrued_interest": _col(accrued * scale),
            "notional_outstanding": _col(notional, 8),
            "yield_to_maturity": _col(ytm, 12),
            "yield_to_worst": _col(ytw, 12),
            "z_spread_bps": _col(z * 1e4, 6),
            "macaulay_duration": _col(risk["macaulay_duration"]),
            "modified_duration": _col(mod),
            "convexity": _col(risk["convexity"]),
            "dv01": _col(risk["dv01"] * scale),
            "effective_duration": _col(eff["effective_duration"]),
            # second difference with a 1bp bump: absolute precision ~4e-8, so
            # more than 6 decimals would publish floating-point noise
            "effective_convexity": _col(eff["effective_convexity"], 6),
            "yield_elasticity_of_price": _col(-mod * ytw),
        }
        n_cf = (book.offsets[w_row + 1] - book.offsets[w_row]).tolist()
        it_y_w, it_z_w = it_y[w_row].tolist(), it_z[w_row].tolist()
        first_pay = np.array([r.pay_ord[0] for r in rows])[row_start].tolist()
        results: list[dict] = []
        for i, m in enumerate(meta):
            if failed[i]:
                kind_fail = "solve" if np.isnan(ytw[i]) or np.isnan(z[i]) else "invariant"
                rejections.append(Rejection(m.ts.bond_id, kind_fail,
                                            "fail-closed: " + ", ".join(failed[i])))
                continue
            wrow = rows[int(w_row[i])]
            ts = m.ts
            rec = {
                "bond_id": ts.bond_id,
                "bond_type": ts.bond_type.value,
                "currency": ts.currency,
                "curve_id": wrow.curve.curve_id,
                "day_count": ts.day_count.value,
                "settlement_date": m.settlement.isoformat(),
                "price_source": m.source,
                "quote_value": round(m.quote.value, 8) if m.quote.kind is not QuoteType.MODEL else None,
            }
            for k, v in num.items():
                rec[k] = v[i]
            rec["workout"] = wrow.workout
            rec["workout_date"] = wrow.redemption_date.isoformat()
            rec["next_payment_date"] = date.fromordinal(first_pay[i]).isoformat()
            rec["remaining_cashflows"] = n_cf[i]
            rec["solver_iterations"] = {"yield": it_y_w[i], "z_spread": it_z_w[i]}
            rec["demand"] = dem[i] if dem else None
            rec["warnings"] = m.warnings
            results.append(rec)
        t3 = time.perf_counter()
        timings = {"build_seconds": round(t1 - t0, 6), "kernel_seconds": round(t2 - t1, 6),
                   "report_seconds": round(t3 - t2, 6), "rows": int(book.n),
                   "cashflows": int(book.offsets[-1])}
        return BookResult(self.valuation_date, results, rejections, timings, demand_info,
                          curves), (book, meta, rows, w_row, z, dirty)

    def _demand_block(self, book: Book, meta, bond_of_row, row_start, ytw, accrued, notional,
                      mod_dur) -> list[dict] | None:
        model = self.demand
        if model is None:
            return None
        if not model.identified:
            reason = (f"demand model not identified (beta={model.beta:.4g}, 95% CI "
                      f"[{model.ci95[0]:.4g}, {model.ci95[1]:.4g}])")
            return [{"status": "unavailable", "reason": reason} for _ in meta]
        concession = model.optimal_concession_bps
        capped = concession < -self.max_markup_bps
        conc = max(concession, -self.max_markup_bps)
        offer_y = ytw + conc / 1e4
        with np.errstate(over="ignore", invalid="ignore"):
            p_offer = np.minimum.reduceat(
                book.price_from_yield(np.nan_to_num(offer_y)[bond_of_row]), row_start)
        out = []
        for i in range(len(meta)):
            d = float(mod_dur[i])
            if not (math.isfinite(d) and d > 1e-6):
                out.append({"status": "unavailable", "reason": "duration ~ 0"})
                continue
            lo, hi = model.price_elasticity_ci(d)
            offer_clean = (p_offer[i] - accrued[i]) * 100.0 / notional[i]
            out.append({
                "status": "ok",
                "price_elasticity_of_demand": _r(model.price_elasticity(d), 6),
                "price_elasticity_ci95": [_r(lo, 6), _r(hi, 6)],
                "optimal_concession_bps": _r(conc, 6),
                "markup_capped": bool(capped),
                "offer_yield": _r(offer_y[i], 12),
                "offer_clean_price": _r(offer_clean),
                "expected_volume_ratio": _r(math.exp(model.beta * conc), 8),
            })
        return out

    # ---------------------------------------------------------- single bond
    def price_one(self, ts: TermSheet, quote: Quote | None = None,
                  face_amount: float = 1_000_000.0, krd: bool = True) -> dict:
        """Full drill-down for one bond: analytics, cash flows, KRDs, ticket."""
        res, ctx = self._price([ts], {ts.bond_id: quote} if quote else {})
        if not res.results:
            reason = res.rejections[0].reason if res.rejections else "not priced"
            return {"ok": False, "bond_id": ts.bond_id, "rejections":
                    [asdict(r) for r in res.rejections], "reason": reason}
        out = dict(res.results[0])
        book, meta, rows, w_row, z, dirty = ctx
        wr = int(w_row[0])
        row = rows[wr]
        lo, hi = int(book.offsets[wr]), int(book.offsets[wr + 1])
        df = book.df_ratio[lo:hi] * np.exp(-z[0] * book.dt_curve[lo:hi])
        pays = row.pay                       # build the date list once (O(n))
        out["cashflows"] = [
            {"pay_date": pays[k].isoformat(), "amount": _r(book.amount[lo + k]),
             "yield_time": _r(book.T[lo + k]), "discount_factor": _r(df[k], 12),
             "present_value": _r(book.amount[lo + k] * df[k])}
            for k in range(hi - lo)]
        ytw = out["yield_to_worst"]
        grid = np.linspace(ytw - 0.03, ytw + 0.03, 61)
        sub = Book([row])
        prices = [float(sub.price_from_yield(np.array([y]))[0]) for y in grid]
        out["price_yield_profile"] = [{"yield": _r(y, 8), "dirty_price": _r(p * 100 / row.notional)}
                                      for y, p in zip(grid, prices)]
        if krd:
            curve = row.curve
            base = float(dirty[0])
            krds = []
            for k, node in enumerate(curve.nodes):
                up = sub.with_curves({curve.curve_id: curve.bumped_node(k, 1e-4)})
                dn = sub.with_curves({curve.curve_id: curve.bumped_node(k, -1e-4)})
                pu = float(up.curve_price(np.array([z[0]]))[0])
                pd = float(dn.curve_price(np.array([z[0]]))[0])
                krds.append({"node": node.date.isoformat(), "tenor_years": _r(node.time, 6),
                             "krd": _r((pd - pu) / (2e-4 * base))})
            out["key_rate_durations"] = krds
        out["trade_ticket"] = trade_ticket(out["clean_price"], out["accrued_interest"], face_amount)
        out["ok"] = True
        return out


def _build_chunk(engine: PricingEngine, items):
    """Process-pool worker: build rows for a shard; curves sent back by id."""
    out = []
    for ts, q in items:
        brows, m, rej = engine._build_one(ts, q)
        for r in brows:
            r.curve = r.curve.curve_id
        out.append((brows, m, rej))
    return out


def coupon_schedule(ts: TermSheet) -> list[dict]:
    """Contractual schedule (all periods, including past ones) for display."""
    leg = build_legs(ts)[0]
    return [{"accrual_start": f.accrual_start.isoformat(), "accrual_end": f.accrual_end.isoformat(),
             "pay_date": f.pay_date.isoformat(), "nominal": f.nominal,
             "year_fraction": f.accrual_yf} for f in leg.flows if isinstance(f, Coupon)]
