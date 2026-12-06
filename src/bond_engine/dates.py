"""Calendar-free date arithmetic.

Month arithmetic follows the ISDA/QuantLib rule: adding months clamps the
day to the length of the target month (31-Jan + 1M = 28/29-Feb). With the
end-of-month flag set, a date that is the last day of its month maps to the
last day of the target month (28-Feb-2025 + 6M = 31-Aug-2025).

Schedules are always generated *from an anchor* (``anchor - k * tenor``),
never iteratively (``d = d - tenor`` in a loop). Iterating loses the day of
month after the first February clamp (31-Aug -> 28-Feb -> 28-Aug), a bug the
anchored form cannot have.
"""
from __future__ import annotations

import re
from datetime import date, timedelta

_TENOR_RE = re.compile(r"^\s*(\d+)\s*([DWMY])\s*$", re.IGNORECASE)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


_DIM = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def days_in_month(year: int, month: int) -> int:
    if month == 2 and is_leap(year):
        return 29
    return _DIM[month]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def end_of_month(d: date) -> date:
    return date(d.year, d.month, days_in_month(d.year, d.month))


def add_months(d: date, months: int, eom: bool = False) -> date:
    """``d + months``; clamps the day, or snaps to month end when ``eom``."""
    m0 = d.month - 1 + months
    y = d.year + m0 // 12
    m = m0 % 12 + 1
    last = days_in_month(y, m)
    if eom and is_end_of_month(d):
        return date(y, m, last)
    return date(y, m, min(d.day, last))


def add_tenor(d: date, tenor: str) -> date:
    """Advance by a tenor string such as ``3M``, ``1Y``, ``2W``, ``10D``."""
    match = _TENOR_RE.match(tenor)
    if not match:
        raise ValueError(f"invalid tenor {tenor!r}")
    n, unit = int(match.group(1)), match.group(2).upper()
    if unit == "D":
        return d + timedelta(days=n)
    if unit == "W":
        return d + timedelta(weeks=n)
    if unit == "M":
        return add_months(d, n)
    return add_months(d, 12 * n)


def parse_date(value: str | date) -> date:
    """Strict ISO-8601 (YYYY-MM-DD) parsing at the trust boundary."""
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"invalid date {value!r} (expected YYYY-MM-DD)") from exc


def act365(d1: date, d2: date) -> float:
    """Curve time axis: ACT/365F years from ``d1`` to ``d2``."""
    return (d2 - d1).days / 365.0
