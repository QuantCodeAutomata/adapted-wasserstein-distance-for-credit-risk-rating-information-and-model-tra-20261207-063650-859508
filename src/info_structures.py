"""Discrete-time information structures (paper Section 3.1-3.2, Theorems 1.1, 3.1-3.3, 3.7, Props 3.5, 3.6).

Posterior laws mu on [0,1] with mean p are finite-support laws ``(values, probs)``.
"""

from __future__ import annotations

import numpy as np
import ot  # POT: exact discrete OT (ot.emd2)
from scipy.optimize import linprog

Law = tuple[np.ndarray, np.ndarray]


def law_mean(law: Law) -> float:
    return float(law[0] @ law[1])


def mad(law: Law, p: float) -> float:
    """E|Q - p| (Theorem 3.1)."""
    return float(law[1] @ np.abs(law[0] - p))


def aw2_squared_coarse_review(law: Law, p: float) -> float:
    """AW_2^2(P^0, P^mu) = int |q-p| mu(dq) (Theorem 3.1)."""
    assert abs(law_mean(law) - p) < 1e-10, "posterior law must be calibrated: mean p"
    return mad(law, p)


def w2_squared_bounds(law: Law, p: float) -> tuple[float, float]:
    """Bounds E|Q-p|^2 <= W_2^2 <= 2 E|Q-p|^2 of Theorem 3.2."""
    m2 = float(law[1] @ (law[0] - p) ** 2)
    return m2, 2.0 * m2


def mc_bicausal_cost(law: Law, p: float, n: int, rng: np.random.Generator) -> dict[str, float]:
    """Monte Carlo of the explicit optimal bicausal coupling of Theorem 3.1.

    Q ~ mu and W ~ U(0,1) independent; X_2 = 1{W<p} (coarse model, X = (p,p,X_2)) and
    D = 1{W<Q} (review model, Y = (p,Q,D)): the monotone coupling of Bernoulli(p) and Bernoulli(Q).
    Returns the cost sum_t |dX_t - dY_t|^2, the terminal disagreement P[X_2 != D] and E|Q-p|.
    """
    q = rng.choice(law[0], size=n, p=law[1])
    w = rng.random(n)
    x2 = (w < p).astype(float)
    d = (w < q).astype(float)
    cost = (q - p) ** 2 + ((x2 - p) - (d - q)) ** 2  # dX_1 = 0, dY_1 = Q-p; dX_2 = X_2-p, dY_2 = D-Q
    iso = (x2 != d).astype(float)
    return {"cost_mean": float(cost.mean()), "cost_se": float(cost.std(ddof=1) / np.sqrt(n)),
            "disagree_mean": float(iso.mean()), "disagree_se": float(iso.std(ddof=1) / np.sqrt(n)),
            "mad": mad(law, p)}


def w2_squared_ot(law: Law, p: float) -> float:
    """Ordinary W_2^2(P^0, P^mu) over path couplings with the increment-norm cost (Section 3.2, eq. 3.4 proof).

    Coarse paths (p,p,0),(p,p,1) with weights 1-p, p; review paths (p,q,d) with weights mu(q) P[D=d|q].
    Cost |dX - dY|^2 = (Q-p)^2 + (x_2 - d + q - p)^2. Solved exactly as a transport LP.
    """
    values, probs = law
    xs = np.array([0.0, 1.0])
    wx = np.array([1.0 - p, p])
    ys = [(q, d) for q in values for d in (0.0, 1.0)]
    wy = np.array([pr * (q if d == 1.0 else 1.0 - q) for q, pr in zip(values, probs) for d in (0.0, 1.0)])
    keep = wy > 1e-15
    ys = [y for y, k in zip(ys, keep) if k]
    wy = wy[keep] / wy[keep].sum()
    M = np.array([[(q - p) ** 2 + (x - d + q - p) ** 2 for (q, d) in ys] for x in xs])
    return float(ot.emd2(wx, wy, M))


def two_point_scaling(p: float, deltas: np.ndarray) -> dict[str, np.ndarray]:
    """AW_2 = sqrt(delta), W_2 = sqrt(2) delta for mu_delta (eq. 3.6); W_2 from the transport LP."""
    aw = np.empty_like(deltas)
    w2 = np.empty_like(deltas)
    for i, dl in enumerate(deltas):
        law = (np.array([p - dl, p + dl]), np.array([0.5, 0.5]))
        aw[i] = np.sqrt(aw2_squared_coarse_review(law, p))
        w2[i] = np.sqrt(w2_squared_ot(law, p))
    return {"aw2": aw, "w2": w2, "aw2_theory": np.sqrt(deltas), "w2_theory": np.sqrt(2.0) * deltas}


def hazard_perturbation_law(p: float, delta_t: float, eps: float, zeta: Law) -> Law:
    """Posterior Q_eps = exp(-lambda_R^eps Delta) with lambda_R^eps = lambda* + eps zeta + c_eps (eq. 3.7)."""
    z, pz = zeta
    assert abs(z @ pz) < 1e-12, "shock must be centred"
    lam_star = -np.log(p) / delta_t
    c_eps = np.log(pz @ np.exp(-delta_t * eps * z)) / delta_t
    lam = lam_star + eps * z + c_eps
    q = np.exp(-lam * delta_t)
    law = (q, pz.copy())
    assert abs(law_mean(law) - p) < 1e-12, "recalibration shift must restore E Q = p"
    return law


def asymptotics(p: float, delta_t: float, eps: float, zeta: Law) -> dict[str, float]:
    """Exact vs leading-order AW_2^2 and W_2 of Theorem 3.3 (W_2^2 = 2E|Q-p|^2 when |Q-p| <= 1/2)."""
    law = hazard_perturbation_law(p, delta_t, eps, zeta)
    z, pz = zeta
    e_abs, e_sq = float(pz @ np.abs(z)), float(pz @ z ** 2)
    aw_sq = aw2_squared_coarse_review(law, p)
    w2_sq = 2.0 * float(law[1] @ (law[0] - p) ** 2)
    aw_lead = p * delta_t * abs(eps) * e_abs
    w2_lead = np.sqrt(2.0) * p * delta_t * np.sqrt(e_sq) * abs(eps)
    return {"eps": eps, "aw2sq": aw_sq, "aw2sq_lead": aw_lead, "aw2sq_err_over_eps2": (aw_sq - aw_lead) / eps ** 2,
            "w2": float(np.sqrt(w2_sq)), "w2_lead": w2_lead, "w2_err_over_eps2": (np.sqrt(w2_sq) - w2_lead) / eps ** 2,
            "max_dev": float(np.max(np.abs(law[0] - p))), "ratio": float(np.sqrt(aw_sq) / np.sqrt(w2_sq))}


def mc_timing_cost(law: Law, p: float, n: int, rng: np.random.Generator) -> dict[str, float]:
    """Early vs late revelation (Theorem 3.7): X=(p,Q,Q,D) and Y=(p,p,Q~,D~), N=3.

    Q, Q~ i.i.d. ~ mu; D = 1{W<Q}, D~ = 1{W<Q~} with a common uniform W (monotone coupling of the final
    Bernoulli variables). Returns the simulated bicausal cost, P[D != D~] and E|Q - Q~|.
    """
    q = rng.choice(law[0], size=n, p=law[1])
    qt = rng.choice(law[0], size=n, p=law[1])
    w = rng.random(n)
    d, dt = (w < q).astype(float), (w < qt).astype(float)
    # increments: X: (Q-p, 0, D-Q); Y: (0, Q~-p, D~-Q~)
    cost = (q - p) ** 2 + (qt - p) ** 2 + ((d - q) - (dt - qt)) ** 2
    return {"cost_mean": float(cost.mean()), "cost_se": float(cost.std(ddof=1) / np.sqrt(n)),
            "disagree": float((d != dt).mean()), "e_abs_q_qt": expected_abs_diff(law), "mad": mad(law, p)}


def expected_abs_diff(law: Law) -> float:
    """E|Q - Q~| for Q, Q~ i.i.d. ~ mu."""
    v, pr = law
    return float(pr @ np.abs(v[:, None] - v[None, :]) @ pr)


def robust_call_closed_form(p: float, eta: float, k: np.ndarray) -> np.ndarray:
    """sup over mu in U_eta(p) of E(Q-k)_+ (Proposition 3.5)."""
    k = np.asarray(k, dtype=float)
    return np.where(k <= p, p - k + eta * k / (2 * p), eta * (1 - k) / (2 * (1 - p)))


def robust_three_point_law(p: float, eta: float) -> Law:
    """Maximising law mu*_eta on {0, p, 1} with masses eta/(2p), 1-..., eta/(2(1-p)) (Proposition 3.5)."""
    a, b = eta / (2 * p), eta / (2 * (1 - p))
    assert a + b <= 1.0
    return np.array([0.0, p, 1.0]), np.array([a, 1.0 - a - b, b])


def robust_call_lp(p: float, eta: float, k: float, grid: int) -> float:
    """Brute-force LP: max E(Q-k)_+ over laws on a grid of [0,1] with mean p and E|Q-p| <= eta."""
    x = np.union1d(np.linspace(0.0, 1.0, grid), [p, k])
    res = linprog(-np.maximum(x - k, 0.0), A_ub=np.abs(x - p)[None, :], b_ub=[eta],
                  A_eq=np.vstack([np.ones_like(x), x]), b_eq=[1.0, p], bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    return float(-res.fun)


def calibrate_sample(q: np.ndarray, p: float) -> np.ndarray:
    """Calibration-preserving map T_n (Proposition 3.6): rescale so that the sample mean equals p."""
    qbar = q.mean()
    if qbar >= p:
        return q * p / qbar
    return 1.0 - (1.0 - p) * (1.0 - q) / (1.0 - qbar)


def estimator_errors(law: Law, p: float, n: int, reps: int, rng: np.random.Generator) -> dict[str, float]:
    """Mean |AW_2^2(P^0, P_{mu_n^cal}) - AW_2^2(P^0, P^mu)| over `reps` samples of size n (Prop. 3.6)."""
    truth = aw2_squared_coarse_review(law, p)
    errs = np.empty(reps)
    cal_gap = 0.0
    for r in range(reps):
        q = rng.choice(law[0], size=n, p=law[1])
        qc = calibrate_sample(q, p)
        cal_gap = max(cal_gap, abs(qc.mean() - p))
        errs[r] = abs(np.mean(np.abs(qc - p)) - truth)
    return {"n": n, "mean_abs_error": float(errs.mean()), "bound": 1.0 / np.sqrt(n),
            "max_calibration_gap": cal_gap}
