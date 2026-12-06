**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Arnav Pratap
**Institution & Roll Identifier:** Vellore Institute of Technology (VIT), Vellore | 23BCE0891
**GitHub Repository Link:** https://github.com/Arnavpratap2004/yubi-challenge-arnav-pratap
**Target Commit Hash:** `d82d5998371496de5ad1f8e1dd57b1028dafa64f`

## 1. Problem Definition
Turn term sheets and market data into prices defensible to the basis point. The hard part is conventions (day counts, stubs, rolls, record dates, calls, amortisation, fixings), not discounting. Results must be reproducible, fast, and safe: a wrong number is worse than none. Price elasticity of demand (how investor demand responds to price) is estimated from RFQ data.

## 2. Solution Approach with Use Case
1. Drop `bonds.csv`, `curves.csv`, `quotes.csv` into a folder; run `make run`.
2. Bad rows are quarantined with a reason; the rest of the book still prices.
3. Each bond settles T+n on its calendar; any quote (clean, dirty, yield, spread, model) becomes a dirty price; callables are priced to worst; T-bills use money-market yield.
4. Outputs: YTM/YTW and workout, z-spread, duration, convexity, DV01, KRDs, demand elasticity and a margin-optimal offer price.
5. The invariant gate checks every bond; JSON/CSV output carries a SHA-256 digest.

**Trade-offs.** float64 over Decimal: ~1e-14 error on 100, and Decimal transcendentals are neither exact nor fast (settlement cash uses Decimal). NumPy over compiled code: one pinned dependency, still faster than QuantLib per bond. Quarantine a bad bond, but abort the run on a bad curve.

## 3. User Interface Design
CLI table and files; a stdlib dashboard (book, drill-down charts, pricer, curves, quarantine, demand); JSON API.

## 4. System Architecture & Technical Approach
* **Schedules:** QuantLib backward rule anchored at maturity, ICMA reference periods, one leg per call date.
* **Yield:** `P = Σ CFᵢ(1+y/m)^(−m·Tᵢ)`, where `Tᵢ` are stepwise day-count exponents identical to QuantLib's.
* **Curve:** log-linear DF, flat-forward tail; the par bootstrap reprices its instruments to 1e-10.
* **Kernel:** all flows in flat float64 arrays (CSR); each analytic is a few vector passes plus `add.reduceat`. Yield and z-spread use vectorised safeguarded Newton (bracket, bisection fallback, mean 5.5 iterations); converged rows freeze, so results are batch-independent.
* **Demand:** `E[Q]=exp(a_bond+β·pickup_bp)` fitted by PPML with bond fixed effects and HC1 SEs, which is consistent under heteroskedasticity and keeps zero-fill RFQs. Price elasticity is `ε=−β·10⁴/D_mod`; the optimal offer is `1/β` bp rich, capped by policy. Published only if the 95% CI excludes 0.

## 5. Invariants, Concurrency & Edge Conditions
Gate (runtime, every bond): finite outputs, dirty>0, `P(YTW)=dirty` and z-spread round trips (1e-9), price strictly decreasing and convex in yield, YTW≤YTM, |accrued|≤coupon, 0≤Macaulay≤final time, convexity≥0. No duplicate pricing; every input lands in exactly one of results or rejections.
Concurrency: curves and term sheets are immutable, shared lock-free by the threaded server; process-parallel builds are digest-identical to serial.
Tests (188): QuantLib parity on 660 random bonds incl. stubs and callables; properties (par=100, FRN=par at reset, ex-coupon carry, ΣKRD=effective duration); hostile inputs (bad quotes never silently become model prices, garbage records, broken curves exit cleanly); 20k-bond stress.

## 6. Empirical Benchmarks & Performance Metrics
Environment: i3-N305, single process, Python 3.12.13, NumPy 2.5.5; seeded synthetic book, all conventions, ~35 flows/bond.
* 100k bonds: cold 59 s, warm 20.6 s (kernel 7.2 s), 0 invariant rejections.
* Market tick: 44k rows/s, 1.30M flows/s.
* Yield solve, same 1,381 bonds: 16.5× QuantLib per bond, agreeing to 1.8e-15.
* Accuracy vs QuantLib: worst price diff 5e-11 (output rounding); duration and convexity 1e-9 relative.
* Demand model: 95% CI coverage ≈95% over 200 simulated tapes.

## 7. Trade-Off Analysis & Scalability Limits
* Cached legs trade memory for 3× faster re-pricing.
* Log-linear interpolation trades smooth forwards for no-arbitrage and additive KRDs.
* Callables use zero volatility; a Hull-White lattice would add option value.

**At 10× (1M bonds):** Python schedule generation (~10 min cold), per-row preparation and ~35M flows (~2.5 GB) are the bottlenecks. Remediation: persist legs as Arrow columns keyed by term-sheet hash; vectorise preparation with `searchsorted`; shard books by curve across processes (kernel unchanged); optionally a Numba/Rust kernel.

## 8. AI Assistance Audit Log
Tools: Kiro (Claude) for this build; two earlier AI-agent drafts were reviewed and their defects fixed.
* **AI bug, caught by QuantLib parity:** it assumed 30/360 is antisymmetric. It isn't: 31-Jan→29-Jan is −1/360, 29-Jan→31-Jan is +2/360. A bond with Preceding rolls mispriced by 3.1 cents. Fix: evaluate 30/360 directly for negative intervals; regression-tested.
* **Solver:** convergence was tested after the bracket test, so Newton fell back to bisection (63 iterations); reordering cut it to 10.
* **Found by an AI reviewer:** an invalid quote silently became a model price. Now it quarantines the bond.
* **Draft defects fixed:** EOM schedule drift (31-Aug→28-Feb→28-Aug); ICMA on adjusted dates paid 2.5275 not 2.5; FRN accrued always 0. Each has a regression test.
