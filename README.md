# Yubi Bond Pricing Engine (Problem 1: High-Precision Bond Pricing Engine)

A deterministic, vectorised bond pricing engine. It takes term sheets and market data in, and puts out clean/dirty price, accrued interest, YTM/YTW, z-spread, duration, convexity, DV01, key-rate durations and **price elasticity of demand**. Every number passes a fail-closed invariant gate before it leaves the engine, and the results match **QuantLib 1.44** on 400 randomised term sheets: worst price difference is 5e-11 per 100, which is the output rounding.

## One-command run

```bash
make run                     # docker build (pinned) + price the sample book end-to-end; results in ./out
```

Without `make` (e.g. Windows):

```bash
docker build -t yubi-bond-engine:2.0.0 . && docker run --rm -v "${PWD}/out:/app/out" yubi-bond-engine:2.0.0
```

Measured on Docker Desktop 4.101 (engine 29.10): first build 93 s, sample run 3 s, `verify` (188 tests) 84 s.

| Command | What it does |
|---|---|
| `make run` | Prices `data/` end-to-end, prints the book, writes `out/results.json`, `results.csv`, `rejections.csv` |
| `make test` | Runs the full suite in the container (188 tests, ~75 s): unit, invariants, QuantLib parity, robustness, stress, API |
| `make bench` | Throughput, latency percentiles and baselines; writes `reports/benchmark.json` (~4 min; `bench --quick` ~20 s) |
| `make serve` | Dashboard and JSON API on http://localhost:8000 |
| `make lint` | `ruff` (config in `pyproject.toml`); CI runs build, run, tests and lint on every push (`.github/workflows/ci.yml`) |

**Local run without Docker** (Python 3.12):

```bash
python -m venv .venv && .venv/bin/pip install --require-hashes --only-binary=:all: -r requirements.lock
PYTHONPATH=src .venv/bin/python -m bond_engine run        # or: verify | bench | serve | price | generate
```

On Windows PowerShell: `$env:PYTHONPATH="src"; .venv\Scripts\python -m bond_engine run`.

**Your own data:** `python -m bond_engine run --data-dir <dir> --valuation-date YYYY-MM-DD`. The directory needs `bonds.csv` and `curves.csv`; `quotes.csv`, `holidays.csv` and `rfq.csv` are optional. Column reference is [below](#input-schema). In Docker, mount it: `docker run --rm -v "${PWD}/mydata:/app/mydata" -v "${PWD}/out:/app/out" yubi-bond-engine:2.0.0 run --data-dir mydata --valuation-date 2026-12-04`.

**Stress run:** `python -m bond_engine generate --n 100000 --out out/stress` writes a complete, runnable folder (seeded random bonds and quotes plus the sample curves); price it with `run --data-dir out/stress --workers 8`.

## Execution flow

```
 holidays.csv ─► Calendar (weekends + explicit holidays, immutable)
 curves.csv ───► YieldCurve  zero rates or par bootstrap ─► log-linear DF, flat-forward tail
                              └─ policy gate: DF>0, forwards in [-5%,100%]   (bad curve = whole run fails)
 bonds.csv ────► TermSheet   strict parse + validation          (bad row = quarantined, line number kept)
                   │
                   ▼  build_legs (cached per immutable term sheet)
                 Schedule    backward generation from maturity, anchored (no EOM drift), stubs,
                   │         EOM rule, accrual vs payment conventions, ICMA reference periods
                 Legs        coupons + principal; one extra leg per call date (workouts)
                   │
 quotes.csv ───►   ▼  prepare(settlement)  T+n on the bond's calendar
                 Rows        live flows, ex-coupon zeroing, FRN projection, QuantLib-style
                   │         stepwise yield exponents, accrued, outstanding notional
                   ▼
                 Book (CSR columnar float64)   one NumPy pass per analytic, no per-bond Python loop
                   │  quote -> dirty (price-to-worst) -> yields per workout (safeguarded Newton)
                   │  -> YTW + workout -> z-spread -> yield risk + effective risk (curve bumps)
                   ▼
                 Invariant gate (vectorised, 10 checks) -> results | rejections (fail-closed)
                   │
 rfq.csv ──────► PPML demand model ─► price elasticity per bond, margin-optimal offer price
                   ▼
                 results.json / .csv, SHA-256 digest   |   dashboard + JSON API
```

| Module (`src/bond_engine/`) | Responsibility |
|---|---|
| `dates.py`, `calendar.py` | Month arithmetic with EOM rule; business-day calendars, 5 roll conventions, T+n |
| `daycount.py` | 9 conventions: ACT/ACT ICMA, ISDA, AFB (SEBI), ACT/365F, ACT/360, 30/360 US, Bond Basis, 30E/360, 30E/360 ISDA |
| `termsheet.py` | Frozen, self-validating contract (fixed, zero, FRN, amortising, callable) |
| `cashflows.py` | Schedules (QuantLib backward rule), legs, workouts, cached settlement-independent columns |
| `curve.py` | Log-linear discount curve, par bootstrap, shifts, key-rate bumps, policy checks |
| `prepare.py` | Settlement-specific rows: stepwise exponents, accrued (ex-coupon aware), FRN fixings |
| `kernel.py` | Columnar `Book`: price/yield/spread solves, analytic and effective risk |
| `invariants.py` | Fail-closed gate |
| `engine.py` | Orchestration, quote semantics, callables, demand outputs, single-bond drill-down, decimal trade ticket |
| `demand.py` | PPML demand estimator with bond fixed effects and robust SEs |
| `io.py`, `cli.py`, `server.py`, `static/` | Ingestion, CLI, stdlib HTTP API and dashboard |
| `reference.py`, `quantlib_bridge.py` | Independent scalar oracle and QuantLib adapter (tests and bench only) |
| `bench.py`, `synthetic.py` | Benchmarks; seeded random books across every convention |

## Financial conventions

* **Schedules:** generated backward from maturity as `maturity - k*tenor`. Front stubs appear for off-cycle issues; `first_coupon` gives long or short first periods; the end-of-month rule is optional. Accrual dates are unadjusted by default (bond market rule); payments roll by `payment_convention`. `maturity_convention` supports the SEBI rule: when maturity falls on a holiday, redemption moves to the preceding business day and the last coupon accrues only up to that day.
* **Coupons:** `nominal × rate × yf(accrual period, reference period)`. A regular ACT/ACT-ICMA coupon is exactly `rate/frequency`; stubs are prorated against the notional period.
* **Yield:** compounded at `yield_frequency` (default: the coupon frequency; annual for zero-coupon bonds) using the bond's own day count. Exponents are built stepwise flow by flow, exactly like QuantLib `CashFlows::npv`. `yield_compounding=simple` gives the money-market yield used for Indian T-bills and CP: `P = 100/(1 + y·d/365)`.
* **Curve price:** `dirty = Σ CF·DF(t)/DF(t_settle)·e^{-z(t-t_settle)}`. The time axis is ACT/365F from the valuation date; z-spread is continuously compounded.
* **Accrued:** taken over the coupon period containing settlement. Inside the ex-coupon (record-date) window it is negative and the coupon is dropped from the price.
* **Callables:** yield and spread quotes are priced to worst across maturity and every live call. YTW and the workout date are reported, and risk is measured to the workout. Pricing a callable from the curve gives the zero-volatility option-adjusted value (issuer exercise is optimal when rates are deterministic).
* **FRNs:** coupons are `nominal·(DF_s/DF_e − 1) + margin` (single-curve). The current period uses `index_fixing`; if it is missing, the engine uses a proxy and adds a warning to the result. Effective duration re-projects coupons under the bump, so FRN rate risk stops at the next reset.
* **Money:** analytics are float64 (error ~1e-14 on a price of 100); the trade ticket uses exact `Decimal` amounts rounded half-up to 0.01.
* **Settlement:** T+n business days on the bond's calendar; a when-issued trade settles on the issue date, rolled to a business day.

## Invariants (enforced at runtime, proven in `tests/`)

Runtime gate, per bond, on every run. Any failure quarantines the bond:

* outputs finite
* dirty price > 0
* yield round trip (`P(YTW) = dirty`, to 1e-9 relative)
* z-spread round trip
* price strictly decreasing and convex in yield
* YTW ≤ YTM
* |accrued| ≤ current coupon
* 0 ≤ Macaulay duration ≤ final flow time
* convexity ≥ 0

The shape checks (convexity, duration bounds, convex in yield) are theorems only for non-negative cash flows. They are skipped for the rare bond with a negative remaining flow (a negative-rate FRN coupon); every other check still applies.

Structural guarantees:

* **No double pricing:** a duplicate `bond_id` (compared case-insensitively) is ambiguous, so neither copy is priced.
* **One result per input:** every input bond ends up in exactly one of results or rejections.
* **No silent fallbacks:** a quote that is invalid, empty or duplicated quarantines its bond; only a *stale* quote falls back to the curve, and that is flagged in `warnings` and `price_source`.
* **Bulkheads:** one bad term sheet or quote never stops the book (any unexpected error is caught per bond and reported); bad shared market data (curve, holidays, missing file) stops the run with exit code 2 and no prices.
* **Determinism:** the same inputs give a bit-identical SHA-256 digest across runs, batch orders, batch compositions, and serial vs process-parallel builds. Outputs are rounded to their numerical precision, so the sample book's digest is also identical on Windows and in the Linux container.

| Test file | Proves |
|---|---|
| `test_quantlib_parity.py` | 400 random bonds (all day counts, rolls, EOM, stubs, ex-coupon, holidays, zero, amortising): schedules, accrued, price↔yield, duration, convexity, BPV, curve price and z-spread match QuantLib. Plus 200 bonds with explicit first coupons, adjusted accrual and yield frequency ≠ coupon frequency, and 60 callables whose YTW and workout match the minimum over QuantLib yield-to-call bonds |
| `test_invariants.py` | Property tests (Hypothesis): par bond = 100 on coupon dates; bootstrap reprices its inputs; FRN = par on reset for any curve; zero-coupon closed form; ex-coupon carry identity; callable ≤ bullet; ΣKRD = effective duration; face scaling; the gate catches corrupted numbers |
| `test_kernel_parity.py` | Vectorised kernel = scalar oracle (1e-12); bit-identical batch independence and order independence |
| `test_edge_cases.py` | Leap days, 30E/360-ISDA termination rule, modified-following month ends, 50y monthly bond, negative rates, yields from -0.9% to 250%, unsolvable/stale/future/insane quotes, bad curves, malformed records, decimal ticket |
| `test_demand.py` | PPML recovers the true beta, 95% CI coverage is ≈95% over 200 tapes, log-OLS bias demonstrated, degenerate tapes refused |
| `test_pipeline.py` | CLI end-to-end on sample data, exact quarantine set, digest reproducibility, fatal bad curve, HTTP API incl. 400/413/422, 20k-bond stress, parallel = serial |
| `test_robustness.py` | Hostile inputs: extra CSV fields, Latin-1 files, bad/empty/duplicate quotes, non-scalar JSON values, absurd dates, 3,000 garbage records priced end-to-end, bad tenors/holidays/par settings, missing files, `price` CLI errors, generate → run, T-bill simple yield, SEBI maturity accrual, when-issued settlement, linear-time drill-down, CSV round trip |

## Benchmarks (`reports/benchmark.json`)

Intel i3-N305 (8 cores, single process), Python 3.12.13, NumPy 2.5.5. Seeded synthetic book: 0.1–30y, every convention, ~35 flows per bond, mixed quote types.

| Bonds | Cash flows | Cold (new term sheets) | Warm (cached legs) | Kernel only | Invariant rejections |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 33,609 | 0.51 s (1.9k/s) | 0.15 s (6.8k/s) | 0.04 s | 0 |
| 10,000 | 347,381 | 5.17 s (1.9k/s) | 1.63 s (6.1k/s) | 0.53 s | 0 |
| 100,000 | 3,471,766 | 58.8 s (1.7k/s) | 20.6 s (4.8k/s) | 7.2 s | 0 |

* **Market-data tick** (new curve into an existing book, then re-project FRNs, solve yields and spreads, compute risk): 59.5k rows (a row is one bond workout) in 1.34 s, i.e. **44k rows/s and 1.30M cash flows/s**. Newton iterations: mean 5.5, max 7.
* **Yield solve vs QuantLib, like-for-like:** the same 1,381 fixed and zero bonds from the same prices. QuantLib `bondYield` takes 97.0 µs per bond (one call per bond through the Python bindings); the kernel takes 5.86 µs per bond in one batched call (16.5×). Yields agree to 1.8e-15. The kernel is also 62× faster than the scalar oracle, agreeing to 1.1e-15.
* **Single-bond latency** (full engine path): p50 2.0 ms, p99 3.6 ms warm. This is NumPy per-call overhead. A separate scalar fast path would be faster but would break the guarantee that a bond priced alone is bit-identical to the same bond in a batch, so the engine stays batch-first.
* **Parallel cold build** (ad-hoc run, not in `benchmark.json`): `--workers 8` cut a cold 50k book from 39.6 s to 14.6 s with an identical digest; `test_parallel_build_matches_serial` checks the digest equality. Workers use the `spawn` start method, which is safe in multi-threaded processes.

## Input schema

`bonds.csv`: `bond_id, issue_date, maturity, coupon_rate, frequency, day_count` are required. Optional: `bond_type` (fixed|zero|frn|amortizing|callable), `face`, `curve_id`, `calendar`, `accrual_convention`, `payment_convention`, `maturity_convention`, `end_of_month`, `first_coupon`, `ex_coupon_days`, `redemption`, `amortization` (`date:fraction;…`), `call_schedule` (`date:price;…`), `index_fixing`, `yield_frequency`, `yield_compounding` (compounded|simple), `settlement_days`, `currency`. Rates are decimals (0.0725 = 7.25%). Column order is free, unknown columns are kept as metadata, and UTF-8 (with or without BOM) and Windows-1252 files are accepted. JSON (a list of objects) works too.

`quotes.csv`: `bond_id, quote_type (clean|dirty|yield|spread|model), value, as_of`. Prices are per 100, spreads in bp. A quote older than `--max-quote-age` days falls back to the curve price, with a warning.
`curves.csv`: `curve_id, tenor (6M/10Y/years), rate, type (zero|par), compounding, frequency, day_count`.
`holidays.csv`: `calendar, date`.
`rfq.csv`: `bond_id, pickup_bps, quantity`.

The sample data is illustrative. Curve levels are plausible as of Dec-2026; `holidays.csv` contains fixed-date Indian holidays only; `rfq.csv` is synthetic with true β = 0.06/bp (regenerate with `scripts/generate_sample_data.py`). Rows named `BAD-*`, `DUP-*` and `GHOST-*` are deliberately invalid, to show quarantine.

## Repository layout

```
├── README.md  SUBMISSION.md  Dockerfile  Makefile  pyproject.toml  requirements.lock
├── src/bond_engine/        engine package (+ static/dashboard.html)
├── tests/                  188 automated tests
├── .github/workflows/      CI: docker build, one-command run, tests, lint
├── data/                   sample evaluation data
├── scripts/                deterministic sample-data generator
└── reports/benchmark.json  benchmark evidence
```
