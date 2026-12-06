"""Price elasticity of demand, estimated from RFQ / order-book data.

Model. Investors respond to the *yield* they are offered relative to fair
value. For RFQ ``i`` on bond ``g`` with yield pick-up ``s_i`` (bp over the
engine's fair yield) and requested quantity ``Q_i >= 0``:

    E[Q_i | s_i] = exp(a_g + beta * s_i)

``a_g`` are bond fixed effects (issue size, rating, investor base), so
``beta`` is identified from within-bond variation only. ``beta`` is the
demand semi-elasticity per bp of yield.

Estimator. Poisson pseudo-maximum likelihood (PPML) solved by IRLS, with
heteroskedasticity-robust (HC1 sandwich) standard errors. PPML is
consistent whenever the conditional mean is right, whatever the variance
(Santos Silva & Tenreyro, 2006), and it keeps zero-fill RFQs. OLS on
``log Q`` must drop zeros and is biased under heteroskedasticity
(Jensen's inequality); ``tests/test_demand.py`` demonstrates both points.

Price elasticity. A bond's price responds to yield through its modified
duration, ``d ln P / dy = -D_mod``, so

    eps_P = d ln Q / d ln P = -beta * 1e4 / D_mod

i.e. one market-wide demand curve gives a bond-specific price elasticity.
Short bonds are very price-elastic; long bonds much less.

Pricing use case. A distributor (e.g. Yubi Wealth) holding inventory at
fair value maximises expected margin ``(P(s) - P_fair) * Q(s)``. With
exponential demand and ``P`` locally linear in yield the optimum is a
concession of ``s* = -1/beta`` bp (offer ``1/beta`` bp *rich* to fair),
equivalently the Lerner markup ``1 / (|eps_P| - 1)``. The engine reprices
the bond exactly at the offer yield and caps the markup by policy.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np


class DemandModelError(ValueError):
    pass


@dataclass(frozen=True)
class DemandModel:
    beta: float                 # d ln E[Q] / d(yield pick-up, bp)
    se_beta: float              # HC1 robust standard error
    n_obs: int
    n_bonds: int
    n_zero: int
    dropped_bonds: int
    iterations: int
    converged: bool
    method: str = "PPML-FE (Poisson pseudo-ML, bond fixed effects, HC1 robust SE)"

    @property
    def ci95(self) -> tuple[float, float]:
        return self.beta - 1.959963984540054 * self.se_beta, self.beta + 1.959963984540054 * self.se_beta

    @property
    def z_stat(self) -> float:
        return self.beta / self.se_beta if self.se_beta > 0 else math.inf

    @property
    def p_value(self) -> float:
        return math.erfc(abs(self.z_stat) / math.sqrt(2.0))

    @property
    def identified(self) -> bool:
        """Demand must slope the right way, significantly (95% CI above 0)."""
        return self.converged and self.ci95[0] > 0

    def price_elasticity(self, modified_duration: float) -> float:
        return -self.beta * 1e4 / modified_duration

    def price_elasticity_ci(self, modified_duration: float) -> tuple[float, float]:
        lo, hi = self.ci95
        return -hi * 1e4 / modified_duration, -lo * 1e4 / modified_duration

    @property
    def optimal_concession_bps(self) -> float:
        """Margin-maximising yield concession; negative = offer rich to fair."""
        return -1.0 / self.beta

    def to_dict(self) -> dict:
        out = asdict(self)
        out.update(ci95=list(self.ci95), z_stat=self.z_stat, p_value=self.p_value,
                   identified=self.identified,
                   optimal_concession_bps=self.optimal_concession_bps if self.beta > 0 else None)
        return out


def fit_demand(bond_ids: Sequence[str], pickup_bps: Sequence[float], quantity: Sequence[float],
               max_iter: int = 100, tol: float = 1e-10) -> DemandModel:
    """PPML with bond fixed effects via iteratively reweighted least squares."""
    s = np.asarray(pickup_bps, dtype=np.float64)
    q = np.asarray(quantity, dtype=np.float64)
    ids = np.asarray([str(b) for b in bond_ids])
    if not (len(s) == len(q) == len(ids)):
        raise DemandModelError("bond_ids, pickup_bps and quantity must have equal length")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(q))):
        raise DemandModelError("RFQ data must be finite")
    if np.any(q < 0):
        raise DemandModelError("quantities must be >= 0")
    if np.any(np.abs(s) > 1000):
        raise DemandModelError("yield pick-ups beyond +/-1000 bp look like bad data")

    # bonds with no positive quantity have an unbounded fixed effect: drop them
    groups, g = np.unique(ids, return_inverse=True)
    pos = np.bincount(g, weights=(q > 0).astype(float), minlength=len(groups)) > 0
    keep = pos[g]
    dropped = int((~pos).sum())
    s, q, g = s[keep], q[keep], g[keep]
    _, g = np.unique(g, return_inverse=True)
    n, k = len(s), int(g.max()) + 1 if len(g) else 0
    if n < 30 or k == 0:
        raise DemandModelError(f"need >= 30 usable RFQs, have {n}")
    within = s - (np.bincount(g, weights=s, minlength=k) / np.bincount(g, minlength=k))[g]
    if float(within @ within) <= 1e-12:
        raise DemandModelError("no within-bond variation in yield pick-up: beta unidentified")

    X = np.zeros((n, k + 1))
    X[:, 0] = s
    X[np.arange(n), g + 1] = 1.0
    mean_q = np.bincount(g, weights=q, minlength=k) / np.bincount(g, minlength=k)
    b = np.concatenate([[0.0], np.log(np.maximum(mean_q, 1e-12))])
    converged, iterations = False, 0
    for _ in range(max_iter):
        iterations += 1
        eta = np.clip(X @ b, -50, 50)
        mu = np.exp(eta)
        z = eta + (q - mu) / mu
        XtW = X.T * mu
        b_new = np.linalg.solve(XtW @ X, XtW @ z)
        step = float(np.max(np.abs(b_new - b)))
        b = b_new
        if step < tol:
            converged = True
            break
    mu = np.exp(np.clip(X @ b, -50, 50))
    A_inv = np.linalg.inv((X.T * mu) @ X)
    r = q - mu
    B = (X.T * r**2) @ X
    V = A_inv @ B @ A_inv * (n / max(n - (k + 1), 1))
    return DemandModel(beta=float(b[0]), se_beta=float(math.sqrt(max(V[0, 0], 0.0))),
                       n_obs=n, n_bonds=k, n_zero=int((q == 0).sum()), dropped_bonds=dropped,
                       iterations=iterations, converged=converged)


def fit_log_ols(bond_ids: Sequence[str], pickup_bps: Sequence[float],
                quantity: Sequence[float]) -> float:
    """Baseline for comparison only: within-bond OLS of log Q (zeros dropped)."""
    s = np.asarray(pickup_bps, dtype=np.float64)
    q = np.asarray(quantity, dtype=np.float64)
    ids = np.asarray([str(b) for b in bond_ids])
    m = q > 0
    s, lq, ids = s[m], np.log(q[m]), ids[m]
    _, g = np.unique(ids, return_inverse=True)
    cnt = np.bincount(g)
    sd = s - (np.bincount(g, weights=s) / cnt)[g]
    yd = lq - (np.bincount(g, weights=lq) / cnt)[g]
    return float(sd @ yd / (sd @ sd))


def simulate_rfqs(n_bonds: int = 40, per_bond: int = 30, beta: float = 0.06,
                  dispersion: float = 0.5, seed: int = 7) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Synthetic RFQ tape with known beta (negative-binomial noise, real zeros)."""
    rng = np.random.default_rng(seed)
    ids, s_all, q_all = [], [], []
    for b in range(n_bonds):
        a = rng.normal(1.5, 0.8)
        s = rng.uniform(-15, 15, per_bond)
        mu = np.exp(a + beta * s)
        # NB2 via Poisson-Gamma mixture: Var = mu + mu^2 / dispersion
        lam = rng.gamma(dispersion, mu / dispersion)
        q = rng.poisson(lam).astype(float)
        ids += [f"B{b:03d}"] * per_bond
        s_all.append(s)
        q_all.append(q)
    return ids, np.concatenate(s_all), np.concatenate(q_all)
