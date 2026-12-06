"""Term sheet: the immutable, self-validating contract definition.

A ``TermSheet`` is the trust boundary for instrument data. Construction
fails with ``TermSheetError`` on anything that could silently misprice:
inverted dates, unknown conventions, non-finite numbers, amortisation that
over-repays, call dates off the coupon grid (checked in ``cashflows``).
Being frozen and hashable, it is also the cache key for generated legs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from enum import Enum
from typing import Any, Mapping

from .calendar import WEEKENDS_ONLY, BusinessDayConvention, Calendar
from .dates import parse_date
from .daycount import DayCount

VALID_FREQUENCIES = (1, 2, 4, 12)
MIN_DATE = date(1900, 1, 1)
MAX_DATE = date(2200, 12, 31)
MAX_TENOR_DAYS = 100 * 366          # century bonds exist; nothing longer


class TermSheetError(ValueError):
    """Raised for invalid or internally inconsistent contract terms."""


class BondType(str, Enum):
    FIXED = "fixed"
    ZERO = "zero"
    FRN = "frn"
    AMORTIZING = "amortizing"

    @classmethod
    def parse(cls, text: str | "BondType") -> "BondType":
        if isinstance(text, cls):
            return text
        key = str(text).strip().lower()
        aliases = {"fixed": cls.FIXED, "bullet": cls.FIXED, "callable": cls.FIXED,
                   "zero": cls.ZERO, "zcb": cls.ZERO, "discount": cls.ZERO,
                   "frn": cls.FRN, "floating": cls.FRN, "float": cls.FRN,
                   "amortizing": cls.AMORTIZING, "amortising": cls.AMORTIZING,
                   "sinking": cls.AMORTIZING}
        if key not in aliases:
            raise TermSheetError(f"unknown bond_type {text!r}")
        return aliases[key]


@dataclass(frozen=True)
class TermSheet:
    bond_id: str
    issue_date: date
    maturity: date
    coupon_rate: float                      # fixed coupon, or FRN margin (decimal p.a.)
    frequency: int
    day_count: DayCount
    face: float = 100.0
    bond_type: BondType = BondType.FIXED
    calendar: Calendar = WEEKENDS_ONLY
    accrual_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    maturity_convention: BusinessDayConvention | None = None   # None -> payment convention
    end_of_month: bool = False
    first_coupon: date | None = None
    ex_coupon_days: int = 0                 # record-date lag, calendar days
    redemption: float = 100.0               # % of face
    amortization: tuple[tuple[date, float], ...] = ()   # (date, fraction of original face)
    call_schedule: tuple[tuple[date, float], ...] = ()  # (date, call price % of face)
    index_fixing: float | None = None       # FRN: known fixing of the current period
    yield_frequency: int | None = None      # yield compounding; None -> coupon frequency
    yield_compounding: str = "compounded"   # "compounded" | "simple" (money market: T-bills, CP)
    settlement_days: int | None = None      # None -> engine default
    currency: str = "INR"
    curve_id: str | None = None
    extra: tuple[tuple[str, str], ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        def fail(msg: str) -> None:
            raise TermSheetError(f"{self.bond_id}: {msg}")

        if not self.bond_id or not str(self.bond_id).strip():
            raise TermSheetError("bond_id is required")
        for name in ("face", "coupon_rate", "redemption"):
            if not math.isfinite(getattr(self, name)):
                fail(f"{name} must be finite")
        if self.face <= 0:
            fail("face must be > 0")
        if self.maturity <= self.issue_date:
            fail("maturity must be after issue_date")
        if not (MIN_DATE <= self.issue_date and self.maturity <= MAX_DATE):
            fail(f"dates must lie within [{MIN_DATE}, {MAX_DATE}]")
        if (self.maturity - self.issue_date).days > MAX_TENOR_DAYS:
            fail("tenor longer than 100 years")
        if self.yield_compounding not in ("compounded", "simple"):
            fail("yield_compounding must be 'compounded' or 'simple'")
        if self.yield_compounding == "simple" and self.bond_type is not BondType.ZERO:
            fail("simple (money-market) yield applies to single-payment instruments: "
                 "use bond_type 'zero'")
        if self.frequency not in VALID_FREQUENCIES:
            fail(f"frequency must be one of {VALID_FREQUENCIES}")
        if self.yield_frequency is not None and self.yield_frequency not in VALID_FREQUENCIES:
            fail(f"yield_frequency must be one of {VALID_FREQUENCIES}")
        if self.bond_type is BondType.FRN:
            if not -0.10 <= self.coupon_rate <= 0.50:
                fail("FRN margin outside [-10%, 50%]")
            if self.index_fixing is not None and not (math.isfinite(self.index_fixing)
                                                      and -0.10 <= self.index_fixing <= 1.0):
                fail("index_fixing must be finite and within [-10%, 100%]")
        elif not 0.0 <= self.coupon_rate <= 1.0:
            fail("coupon_rate must be within [0, 100%]")
        if self.bond_type is BondType.ZERO and self.coupon_rate != 0.0:
            fail("zero-coupon bond must have coupon_rate 0")
        if not 0 < self.redemption <= 1000:
            fail("redemption must be within (0, 1000] % of face")
        if not 0 <= self.ex_coupon_days <= 90:
            fail("ex_coupon_days must be within [0, 90]")
        if self.settlement_days is not None and not 0 <= self.settlement_days <= 30:
            fail("settlement_days must be within [0, 30]")
        if self.first_coupon is not None and not self.issue_date < self.first_coupon <= self.maturity:
            fail("first_coupon must lie in (issue_date, maturity]")
        if self.amortization:
            if self.bond_type is not BondType.AMORTIZING:
                fail("amortization schedule requires bond_type 'amortizing'")
            dates = [d for d, _ in self.amortization]
            if dates != sorted(set(dates)):
                fail("amortization dates must be strictly increasing")
            if any(not (self.issue_date < d < self.maturity) for d in dates):
                fail("amortization dates must lie strictly inside (issue, maturity)")
            fracs = [f for _, f in self.amortization]
            if any(not (math.isfinite(f) and 0 < f < 1) for f in fracs):
                fail("amortization fractions must be within (0, 1)")
            if sum(fracs) >= 1.0 - 1e-12:
                fail("amortization must leave a positive balance for maturity")
            if self.redemption != 100.0:
                fail("amortizing bonds must redeem at par")
        if self.call_schedule:
            if self.bond_type is not BondType.FIXED:
                fail("call schedules are supported on fixed-coupon bullets only")
            dates = [d for d, _ in self.call_schedule]
            if dates != sorted(set(dates)):
                fail("call dates must be strictly increasing")
            if any(not (self.issue_date < d < self.maturity) for d in dates):
                fail("call dates must lie strictly inside (issue, maturity)")
            if any(not (math.isfinite(p) and 50 <= p <= 200) for _, p in self.call_schedule):
                fail("call prices must be within [50, 200] % of face")

    # ------------------------------------------------------------------ helpers
    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency

    @property
    def is_callable(self) -> bool:
        return bool(self.call_schedule)

    @property
    def compounding_frequency(self) -> int:
        """Yield compounding periods per year; 0 means simple interest."""
        if self.yield_compounding == "simple":
            return 0
        if self.yield_frequency is not None:
            return self.yield_frequency
        return 1 if self.bond_type is BondType.ZERO else self.frequency

    # --------------------------------------------------------------- ingestion
    @classmethod
    def from_record(cls, rec: Mapping[str, Any],
                    calendars: Mapping[str, Calendar] | None = None) -> "TermSheet":
        """Build from a loosely-typed mapping (CSV row / JSON object).

        Empty strings mean "use the default". Unknown columns are kept in
        ``extra`` (not used for pricing) so callers can round-trip metadata.
        """
        def get(key: str, default: Any = None) -> Any:
            val = rec.get(key, default)
            if val is None or (isinstance(val, str) and val.strip() == ""):
                return default
            if isinstance(val, (dict, set)) or (isinstance(val, (list, tuple))
                                                 and key not in ("amortization", "call_schedule")):
                raise TermSheetError(f"{rec.get('bond_id')}: {key} must be a scalar")
            return val.strip() if isinstance(val, str) else val

        def text(key: str, default: str | None = None) -> str | None:
            val = get(key, default)
            return None if val is None else str(val).strip()

        def num(key: str, default: float | None = None) -> float | None:
            val = get(key)
            if val is None:
                return default
            try:
                out = float(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TermSheetError(f"{bond_id}: {key}={str(val)[:40]!r} is not a number") from exc
            return out

        def integer(key: str, default: int | None = None) -> int | None:
            val = num(key)
            if val is None:
                return default
            if not math.isfinite(val) or val != int(val):
                raise TermSheetError(f"{bond_id}: {key} must be an integer")
            return int(val)

        def flag(key: str) -> bool:
            val = str(get(key, "false")).lower()
            if val in ("1", "true", "yes", "y", "t"):
                return True
            if val in ("0", "false", "no", "n", "f"):
                return False
            raise TermSheetError(f"{bond_id}: {key}={val!r} is not a boolean")

        def pairs(key: str) -> tuple[tuple[date, float], ...]:
            val = get(key)
            if val is None:
                return ()
            if isinstance(val, (list, tuple)):
                items = [(parse_date(d), float(x)) for d, x in val]
            else:
                items = []
                for chunk in str(val).split(";"):
                    if not chunk.strip():
                        continue
                    d, _, x = chunk.partition(":")
                    items.append((parse_date(d), float(x)))
            return tuple(items)

        bond_id = str(rec.get("bond_id") or "").strip()
        if len(bond_id) > 64:
            raise TermSheetError(f"bond_id longer than 64 characters: {bond_id[:20]}...")
        if not bond_id:
            raise TermSheetError("bond_id is required")
        known = {
            "bond_id", "issue_date", "maturity", "coupon_rate", "frequency", "day_count",
            "face", "bond_type", "calendar", "accrual_convention", "payment_convention",
            "maturity_convention", "end_of_month", "first_coupon", "ex_coupon_days",
            "redemption", "amortization", "call_schedule", "index_fixing",
            "yield_frequency", "yield_compounding", "settlement_days", "currency", "curve_id",
        }
        try:
            bond_type = BondType.parse(text("bond_type", "fixed"))
            cal_name = text("calendar", "WEEKENDS").upper()
            cal = (calendars or {}).get(cal_name)
            if cal is None:
                if cal_name != "WEEKENDS":
                    raise TermSheetError(f"{bond_id}: unknown calendar {cal_name!r}")
                cal = WEEKENDS_ONLY
            mat_conv = text("maturity_convention")
            first = text("first_coupon")
            return cls(
                bond_id=bond_id,
                issue_date=parse_date(text("issue_date")),
                maturity=parse_date(text("maturity")),
                coupon_rate=num("coupon_rate", 0.0),
                frequency=integer("frequency", 1 if bond_type is BondType.ZERO else 2),
                day_count=DayCount.parse(text("day_count", "ACT/ACT-ICMA")),
                face=num("face", 100.0),
                bond_type=bond_type,
                calendar=cal,
                accrual_convention=BusinessDayConvention.parse(text("accrual_convention", "unadjusted")),
                payment_convention=BusinessDayConvention.parse(text("payment_convention", "following")),
                maturity_convention=BusinessDayConvention.parse(mat_conv) if mat_conv else None,
                end_of_month=flag("end_of_month"),
                first_coupon=parse_date(first) if first else None,
                ex_coupon_days=integer("ex_coupon_days", 0),
                redemption=num("redemption", 100.0),
                amortization=pairs("amortization"),
                call_schedule=pairs("call_schedule"),
                index_fixing=num("index_fixing"),
                yield_frequency=integer("yield_frequency"),
                yield_compounding=text("yield_compounding", "compounded").lower(),
                settlement_days=integer("settlement_days"),
                currency=text("currency", "INR").upper(),
                curve_id=(text("curve_id") or "").upper() or None,
                extra=tuple(sorted((str(k), str(v)) for k, v in rec.items()
                                   if k not in known and k is not None and v not in (None, ""))),
            )
        except TermSheetError:
            raise
        except (TypeError, ValueError, OverflowError, AttributeError) as exc:
            raise TermSheetError(f"{bond_id}: {exc}") from exc
