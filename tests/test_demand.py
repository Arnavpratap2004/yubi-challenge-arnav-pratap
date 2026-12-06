"""Price elasticity of demand: the estimator is statistically validated, not asserted."""
from __future__ import annotations

import numpy as np
import pytest
from conftest import VAL, bond

from bond_engine import PricingEngine, Quote, QuoteType, fit_demand
from bond_engine.demand import DemandModel, DemandModelError, fit_log_ols, simulate_rfqs

TRUE_BETA = 0.06


def test_ppml_recovers_known_beta():
    ids, s, q = simulate_rfqs(n_bonds=60, per_bond=60, beta=TRUE_BETA, seed=1)
    m = fit_demand(ids, s, q)
    assert m.converged and m.identified
    assert abs(m.beta - TRUE_BETA) < 3 * m.se_beta
    assert m.n_zero > 0, "the tape must contain genuine zero-fill RFQs"


def test_ci95_coverage_is_nominal():
    """Across 200 independent tapes the 95% CI must cover the truth ~95% of the time."""
    hits = 0
    reps = 200
    for seed in range(reps):
        ids, s, q = simulate_rfqs(n_bonds=30, per_bond=30, beta=TRUE_BETA, seed=1000 + seed)
        lo, hi = fit_demand(ids, s, q).ci95
        hits += lo <= TRUE_BETA <= hi
    cover = hits / reps
    # binomial(200, 0.95): 3-sigma band is about +/- 4.6 points
    assert 0.89 <= cover <= 0.995, cover


def test_ppml_beats_log_ols_under_heteroskedasticity():
    """Why PPML: log-OLS drops zeros and is biased by Jensen's inequality."""
    ppml, ols = [], []
    for seed in range(40):
        ids, s, q = simulate_rfqs(n_bonds=40, per_bond=40, beta=TRUE_BETA, dispersion=0.3,
                                  seed=500 + seed)
        ppml.append(fit_demand(ids, s, q).beta)
        ols.append(fit_log_ols(ids, s, q))
    bias_ppml = abs(np.mean(ppml) - TRUE_BETA)
    bias_ols = abs(np.mean(ols) - TRUE_BETA)
    assert bias_ppml < 0.004
    assert bias_ols > 3 * bias_ppml


@pytest.mark.parametrize("ids,s,q,msg", [
    (["A"] * 10, list(range(10)), [1] * 10, "30"),
    (["A"] * 40, [1.0] * 40, list(range(40)), "variation"),
    (["A"] * 40, list(range(40)), [-1] * 40, ">= 0"),
    (["A"] * 40, [np.nan] * 40, [1] * 40, "finite"),
])
def test_degenerate_tapes_are_refused(ids, s, q, msg):
    with pytest.raises(DemandModelError, match=msg):
        fit_demand(ids, s, q)


def test_price_elasticity_scales_inversely_with_duration(curve):
    m = DemandModel(beta=0.05, se_beta=0.005, n_obs=500, n_bonds=10, n_zero=20,
                    dropped_bonds=0, iterations=8, converged=True)
    eng = PricingEngine({"TEST": curve}, VAL, demand=m)
    short = eng.price_book([bond(maturity=VAL.replace(year=2028))]).results[0]
    long_ = eng.price_book([bond(maturity=VAL.replace(year=2050))]).results[0]
    e_s = short["demand"]["price_elasticity_of_demand"]
    e_l = long_["demand"]["price_elasticity_of_demand"]
    assert e_s < e_l < -1                     # both elastic, short bond far more so
    assert e_s * short["modified_duration"] == pytest.approx(e_l * long_["modified_duration"], rel=1e-7)


def test_offer_price_respects_optimum_and_cap(curve):
    m = DemandModel(beta=0.05, se_beta=0.005, n_obs=500, n_bonds=10, n_zero=20,
                    dropped_bonds=0, iterations=8, converged=True)   # optimum: 20 bp rich
    eng = PricingEngine({"TEST": curve}, VAL, demand=m, max_markup_bps=25)
    r = eng.price_book([bond()], [Quote("T1", QuoteType.YIELD, 0.07)]).results[0]
    d = r["demand"]
    assert d["optimal_concession_bps"] == pytest.approx(-20.0)
    assert d["offer_yield"] == pytest.approx(0.07 - 0.0020, abs=1e-12)
    assert d["offer_clean_price"] > r["clean_price"] and not d["markup_capped"]
    capped = PricingEngine({"TEST": curve}, VAL, demand=m, max_markup_bps=5).price_book(
        [bond()], [Quote("T1", QuoteType.YIELD, 0.07)]).results[0]["demand"]
    assert capped["markup_capped"] and capped["optimal_concession_bps"] == -5


def test_unidentified_model_publishes_no_numbers(curve):
    weak = DemandModel(beta=0.01, se_beta=0.02, n_obs=40, n_bonds=2, n_zero=0,
                       dropped_bonds=0, iterations=5, converged=True)
    r = PricingEngine({"TEST": curve}, VAL, demand=weak).price_book([bond()]).results[0]
    assert r["demand"]["status"] == "unavailable"
