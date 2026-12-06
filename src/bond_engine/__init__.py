"""Yubi Bond Pricing Engine (Problem 1).

Deterministic, vectorised fixed-income pricing: term sheets and market data
in; clean/dirty price, accrued, yield-to-maturity/-worst, z-spread,
duration, convexity, DV01, key-rate risk and price elasticity of demand
out, every number checked by a fail-closed invariant gate.
"""
from . import invariants
from .calendar import BusinessDayConvention, Calendar
from .curve import CurveError, YieldCurve
from .daycount import DayCount, year_fraction
from .demand import DemandModel, fit_demand
from .engine import BookResult, PricingEngine, Quote, QuoteType, Rejection, trade_ticket
from .termsheet import BondType, TermSheet, TermSheetError

__version__ = "2.0.0"

__all__ = [
    "BondType", "BookResult", "BusinessDayConvention", "Calendar", "CurveError", "DayCount",
    "DemandModel", "PricingEngine", "Quote", "QuoteType", "Rejection", "TermSheet",
    "TermSheetError", "YieldCurve", "fit_demand", "invariants", "trade_ticket", "year_fraction",
]
