"""Regenerate the synthetic parts of ./data deterministically.

* ``holidays.csv`` - fixed-date Indian market holidays (Republic Day,
  Maharashtra Day, Independence Day, Gandhi Jayanti, Christmas) 2020-2060.
  Lunar-calendar holidays (Holi, Diwali, Eid, ...) move every year and must
  come from the exchange's published calendar; they are omitted here.
* ``rfq.csv`` - a synthetic RFQ tape for the demand-elasticity model with a
  known true semi-elasticity (beta = 0.06 per bp), negative-binomial noise
  and genuine zero-fill requests. The estimator is tested to recover it.

Usage: python scripts/generate_sample_data.py
"""
from __future__ import annotations

import csv
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bond_engine.demand import simulate_rfqs  # noqa: E402

DATA = ROOT / "data"
TRUE_BETA = 0.06
FIXED_HOLIDAYS = [(1, 26, "Republic Day"), (5, 1, "Maharashtra Day"),
                  (8, 15, "Independence Day"), (10, 2, "Gandhi Jayanti"), (12, 25, "Christmas")]


def main() -> None:
    with (DATA / "holidays.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["calendar", "date", "description"])
        for year in range(2020, 2061):
            for m, d, name in FIXED_HOLIDAYS:
                w.writerow(["IN", date(year, m, d).isoformat(), name])

    with (DATA / "bonds.csv").open(newline="") as fh:
        inr = [r["bond_id"] for r in csv.DictReader(fh)
               if r["currency"] == "INR" and not r["bond_id"].startswith(("BAD", "DUP"))]
    ids, s, q = simulate_rfqs(n_bonds=len(inr), per_bond=40, beta=TRUE_BETA, seed=2026)
    rename = {f"B{i:03d}": b for i, b in enumerate(inr)}
    with (DATA / "rfq.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rfq_id", "bond_id", "pickup_bps", "quantity"])
        for k, (b, sk, qk) in enumerate(zip(ids, s, q)):
            w.writerow([f"RFQ{k:05d}", rename[b], f"{sk:.4f}", int(qk)])
    print(f"wrote holidays.csv and rfq.csv ({len(ids)} RFQs, true beta {TRUE_BETA}/bp)")


if __name__ == "__main__":
    main()
