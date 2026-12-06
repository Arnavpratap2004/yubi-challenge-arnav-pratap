"""Business-day calendars and roll conventions.

A calendar is an immutable value: a weekend mask plus an explicit holiday
set loaded from market data (``data/holidays.csv``). There is no hidden
holiday feed, so a run is reproducible offline and two engines given the
same files see the same business days.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum

from .dates import end_of_month


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "unadjusted"
    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    MODIFIED_PRECEDING = "modified_preceding"

    @classmethod
    def parse(cls, text: str | "BusinessDayConvention") -> "BusinessDayConvention":
        if isinstance(text, cls):
            return text
        key = str(text).strip().lower().replace(" ", "_").replace("-", "_")
        aliases = {
            "none": cls.UNADJUSTED, "unadjusted": cls.UNADJUSTED,
            "f": cls.FOLLOWING, "following": cls.FOLLOWING,
            "mf": cls.MODIFIED_FOLLOWING, "modified_following": cls.MODIFIED_FOLLOWING,
            "modfollowing": cls.MODIFIED_FOLLOWING,
            "p": cls.PRECEDING, "preceding": cls.PRECEDING,
            "mp": cls.MODIFIED_PRECEDING, "modified_preceding": cls.MODIFIED_PRECEDING,
        }
        if key not in aliases:
            raise ValueError(f"unknown business-day convention {text!r}")
        return aliases[key]


@dataclass(frozen=True)
class Calendar:
    """Weekend + explicit-holiday calendar (hashable, immutable)."""

    name: str = "WEEKENDS"
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({5, 6})   # Saturday, Sunday

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def is_end_of_month(self, d: date) -> bool:
        return d.month != self.adjust(d + timedelta(days=1)).month

    def end_of_month(self, d: date) -> date:
        """Last business day of ``d``'s month."""
        return self.adjust(end_of_month(d), BusinessDayConvention.PRECEDING)

    def adjust(self, d: date,
               bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            out = self._roll(d, +1)
            if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and out.month != d.month:
                out = self._roll(d, -1)
            return out
        out = self._roll(d, -1)
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING and out.month != d.month:
            out = self._roll(d, +1)
        return out

    def advance_business_days(self, d: date, n: int) -> date:
        """T+n settlement. ``n == 0`` rolls a holiday forward (QuantLib rule)."""
        if n == 0:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        step = 1 if n > 0 else -1
        out = d
        for _ in range(abs(n)):
            out = self._roll(out + timedelta(days=step), step)
        return out

    def _roll(self, d: date, step: int) -> date:
        out = d
        while not self.is_business_day(out):
            out += timedelta(days=step)
        return out


WEEKENDS_ONLY = Calendar()
