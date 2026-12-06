"""Day-count conventions.

Every convention is a pure function ``(d1, d2, ref_start, ref_end) -> years``
and is cross-checked against QuantLib 1.44 in ``tests/test_quantlib_parity.py``.

| Code            | Convention                          | Typical market              |
|-----------------|-------------------------------------|-----------------------------|
| ACT/ACT-ICMA    | Actual/Actual ICMA (Rule 251)       | Govt bonds (UST, Bund, Gilt)|
| ACT/ACT-ISDA    | Actual/Actual ISDA                  | Swaps                       |
| ACT/ACT-AFB     | Actual/Actual AFB (366 if 29-Feb)   | SEBI corporate bonds (India)|
| ACT/365F        | Actual/365 Fixed                    | INR money market, CP, CD    |
| ACT/360         | Actual/360                          | FRNs, USD/EUR money market  |
| 30/360-US       | 30/360 US (SIA, Feb EOM rule)       | US agencies, munis          |
| 30/360-BB       | 30/360 Bond Basis (ISDA 4.16(f))    | Indian G-Secs, Eurobonds    |
| 30E/360         | 30E/360 Eurobond                    | Euro corporates             |
| 30E/360-ISDA    | 30E/360 ISDA (needs maturity date)  | Euro swaps                  |

ICMA needs the *reference* (quasi-coupon) period so that stub coupons are
prorated against the nominal period and every regular period is exactly
``1/frequency`` years.
"""
from __future__ import annotations

from datetime import date
from enum import Enum

from .dates import add_months, is_leap


class DayCount(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_AFB = "ACT/ACT-AFB"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360-US"
    THIRTY_360_BB = "30/360-BB"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360-ISDA"

    @classmethod
    def parse(cls, text: str | "DayCount") -> "DayCount":
        if isinstance(text, cls):
            return text
        key = str(text).strip().upper().replace(" ", "").replace("_", "/").replace("ACTUAL", "ACT")
        if key in _ALIASES:
            return _ALIASES[key]
        raise ValueError(f"unknown day-count convention {text!r}")


_ALIASES: dict[str, DayCount] = {
    **{dc.value: dc for dc in DayCount},
    "ACT/ACT": DayCount.ACT_ACT_ICMA, "ACT/ACT/ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT-ISMA": DayCount.ACT_ACT_ICMA, "ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT/ISDA": DayCount.ACT_ACT_ISDA, "ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT/AFB": DayCount.ACT_ACT_AFB, "AFB": DayCount.ACT_ACT_AFB,
    "SEBI": DayCount.ACT_ACT_AFB,
    "ACT/365": DayCount.ACT_365F, "ACT/365FIXED": DayCount.ACT_365F,
    "30/360": DayCount.THIRTY_360_BB, "30/360-BOND": DayCount.THIRTY_360_BB,
    "30/360/BB": DayCount.THIRTY_360_BB, "BONDBASIS": DayCount.THIRTY_360_BB,
    "30/360/US": DayCount.THIRTY_360_US, "30U/360": DayCount.THIRTY_360_US,
    "30E/360/EUROBOND": DayCount.THIRTY_E_360, "EUROBOND": DayCount.THIRTY_E_360,
    "30E/360/ISDA": DayCount.THIRTY_E_360_ISDA,
}


def _last_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == (29 if is_leap(d.year) else 28)


def _thirty_360_days(d1: date, d2: date, dc: DayCount, termination: date | None) -> int:
    dd1, dd2 = d1.day, d2.day
    if dc is DayCount.THIRTY_360_US:
        # Order matters (SIA): Feb rule first, then the 31st rules.
        if _last_of_feb(d1):
            if _last_of_feb(d2):
                dd2 = 30
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
        if dd1 == 31:
            dd1 = 30
    elif dc is DayCount.THIRTY_360_BB:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 == 30:
            dd2 = 30
    elif dc is DayCount.THIRTY_E_360:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:  # 30E/360 ISDA
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
        if _last_of_feb(d1):
            dd1 = 30
        if d2 != termination and _last_of_feb(d2):
            dd2 = 30
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> float:
    y1, y2 = d1.year, d2.year
    dib1 = 366.0 if is_leap(y1) else 365.0
    dib2 = 366.0 if is_leap(y2) else 365.0
    total = float(y2 - y1 - 1)
    total += (date(y1 + 1, 1, 1) - d1).days / dib1
    total += (d2 - date(y2, 1, 1)).days / dib2
    return total


def _act_act_afb(d1: date, d2: date) -> float:
    """Whole years counted back from d2, remainder over 365/366 (29-Feb rule)."""
    new_d2, temp, whole = d2, d2, 0.0
    while temp > d1:
        temp = add_months(new_d2, -12)
        if temp.month == 2 and temp.day == 28 and is_leap(temp.year):
            temp = date(temp.year, 2, 29)
        if temp >= d1:
            whole += 1.0
            new_d2 = temp
    den = 365.0
    if is_leap(new_d2.year):
        feb29 = date(new_d2.year, 2, 29)
        if new_d2 > feb29 >= d1:
            den += 1.0
    elif is_leap(d1.year):
        feb29 = date(d1.year, 2, 29)
        if new_d2 > feb29 >= d1:
            den += 1.0
    return whole + (new_d2 - d1).days / den


def _act_act_icma(d1: date, d2: date, ref_start: date | None, ref_end: date | None) -> float:
    """ICMA Rule 251 with quasi-coupon decomposition for long/short stubs."""
    rs = ref_start or d1
    re_ = ref_end or d2
    if not (re_ > rs and re_ > d1):
        raise ValueError(f"invalid ICMA reference period {rs}..{re_} for {d1}..{d2}")
    months = round(12 * (re_ - rs).days / 365)
    if months == 0:
        rs, re_, months = d1, add_months(d1, 12), 12
    period = months / 12.0
    if d2 <= re_:
        if d1 >= rs:
            return period * (d2 - d1).days / (re_ - rs).days
        # long first coupon: split at the notional coupon date ``rs``
        prev_ref = add_months(rs, -months)
        if d2 > rs:
            return (_act_act_icma(d1, rs, prev_ref, rs)
                    + _act_act_icma(rs, d2, rs, re_))
        return _act_act_icma(d1, d2, prev_ref, rs)
    # d2 beyond the reference period: count the part up to ref_end (which
    # also covers a long first period, where QuantLib's legacy ISMA raises),
    # then whole notional periods, then the remainder.
    total = _act_act_icma(d1, re_, rs, re_)
    i = 0
    while True:
        new_start = add_months(re_, months * i)
        new_end = add_months(re_, months * (i + 1))
        if d2 < new_end:
            break
        total += period
        i += 1
    return total + _act_act_icma(new_start, d2, new_start, new_end)


def year_fraction(dc: DayCount, d1: date, d2: date,
                  ref_start: date | None = None, ref_end: date | None = None,
                  termination: date | None = None) -> float:
    """Signed year fraction from ``d1`` to ``d2`` under ``dc``."""
    if d1 == d2:
        return 0.0
    if dc in _THIRTY:
        # 30/360 is evaluated directly even when d2 < d1 (it is not
        # antisymmetric: 31-Jan -> 29-Jan is -1/360, 29-Jan -> 31-Jan is
        # +2/360). This matters only inside the stepwise yield exponent when
        # a payment rolls *before* its accrual date (Preceding conventions),
        # and matches QuantLib exactly.
        return _thirty_360_days(d1, d2, dc, termination) / 360.0
    if d2 < d1:
        return -year_fraction(dc, d2, d1, ref_start, ref_end, termination)
    if dc is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    if dc is DayCount.ACT_360:
        return (d2 - d1).days / 360.0
    if dc is DayCount.ACT_ACT_ICMA:
        return _act_act_icma(d1, d2, ref_start, ref_end)
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    return _act_act_afb(d1, d2)


_THIRTY = frozenset({DayCount.THIRTY_360_US, DayCount.THIRTY_360_BB, DayCount.THIRTY_E_360,
                     DayCount.THIRTY_E_360_ISDA})
