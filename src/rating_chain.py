"""Finite-state rating chains used as bond-price models (paper Section 3.3, 4.6, 5).

A transition matrix has the non-default ratings ordered by credit quality in
rows/columns 0..n-1 and the absorbing default state in the last index n.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from src import config


def remove_withdrawn(raw_with_nr: np.ndarray) -> np.ndarray:
    """Proportional redistribution of the withdrawn (NR) column (Section 5.1).

    ``raw_with_nr`` has shape (n, n+2): n non-default columns, default, NR.
    Returns the (n+1, n+1) matrix with an absorbing default row appended.
    """
    raw = np.asarray(raw_with_nr, dtype=float)
    n = raw.shape[0]
    assert raw.shape == (n, n + 2)
    body = raw[:, : n + 1]
    mat = body / body.sum(axis=1, keepdims=True)
    full = np.zeros((n + 1, n + 1))
    full[:n] = mat
    full[n, n] = 1.0
    return full


def validate_chain(P: np.ndarray) -> None:
    """Assert that P is a stochastic matrix with absorbing default state."""
    assert P.ndim == 2 and P.shape[0] == P.shape[1]
    assert np.all(P >= -1e-12), "negative transition probability"
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-9), "rows must sum to one"
    assert np.isclose(P[-1, -1], 1.0), "default must be absorbing"


def reweight_matrix(P: np.ndarray, default_mult: np.ndarray | float,
                    down_mult: float = 1.0, up_mult: float = 1.0) -> np.ndarray:
    """Scale default probabilities, downgrades and upgrades; the diagonal absorbs the remainder.

    Used to build the stand-in regional/vintage matrices and the regime
    matrices of the PIT model (Section 5.1): off-diagonal non-default
    entries above (below) the diagonal are downgrades (upgrades).
    """
    n = P.shape[0] - 1
    out = P.copy()
    dm = np.broadcast_to(np.asarray(default_mult, dtype=float), (n,))
    for i in range(n):
        for j in range(n):
            if j > i:
                out[i, j] = P[i, j] * down_mult
            elif j < i:
                out[i, j] = P[i, j] * up_mult
        out[i, n] = P[i, n] * dm[i]
        out[i, i] = 0.0
        out[i, i] = 1.0 - out[i].sum()
        assert out[i, i] >= 0.0, "reweighting produced a negative diagonal"
    validate_chain(out)
    return out


def scale_default_column(P: np.ndarray, c: float) -> np.ndarray:
    """Scale the default column by c and renormalise the other transitions (Section 5.1)."""
    n = P.shape[0] - 1
    out = P.copy()
    d = P[:n, n]
    new_d = c * d
    assert np.all(new_d < 1.0), "scaled default probability exceeds one"
    out[:n, :n] = P[:n, :n] * ((1.0 - new_d) / (1.0 - d))[:, None]
    out[:n, n] = new_d
    validate_chain(out)
    return out


def survival_prob(P: np.ndarray, N: int) -> np.ndarray:
    """q(i) = P[R_N != default | R_0 = i] for every rating i (length n+1, default gives 0)."""
    n = P.shape[0] - 1
    alive = np.ones(n + 1)
    alive[n] = 0.0
    return np.linalg.matrix_power(P, N) @ alive


def calibrate_default_scale(P2: np.ndarray, rating: int, N: int, target_survival: float) -> tuple[np.ndarray, float]:
    """Scale the default column of P2 so that N-year survival from ``rating`` equals the target (Section 5.1)."""
    def gap(c: float) -> float:
        return survival_prob(scale_default_column(P2, c), N)[rating] - target_survival

    n = P2.shape[0] - 1
    c_max = 0.999999 / P2[:n, n].max()
    lo = 1e-6
    assert gap(lo) > 0 > gap(c_max) or gap(lo) * gap(c_max) < 0, "target survival not attainable by default scaling"
    c = brentq(gap, lo, c_max, xtol=1e-14, rtol=1e-13)
    return scale_default_column(P2, c), c


def hazards(P: np.ndarray) -> np.ndarray:
    """Hazard h_i = -log(1 - P(i, default)) of every non-default rating (Section 5.2)."""
    n = P.shape[0] - 1
    return -np.log1p(-P[:n, n])


def migration_matrix(P: np.ndarray) -> np.ndarray:
    """Renormalised non-default transitions P(i,i')/(1-P(i,0)) (Section 5.2)."""
    n = P.shape[0] - 1
    return P[:n, :n] / (1.0 - P[:n, n])[:, None]


def _gauss_legendre_unit(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(nodes)
    return 0.5 * (x + 1.0), 0.5 * w


def survival_kernel(P: np.ndarray, version: str, nodes: int = config.INTRA_QUAD_NODES) -> np.ndarray:
    """Survival-weighted one-period kernel K-hat(i,i') of eq. (4.35).

    review: the next year's rating (hence hazard h_i on the bucket) is known at the pin,
    so K-hat(i,i') = e^{-h_i} * Mig(i,i') = P(i,i') for non-default i'.
    intra: a single migration at a Uniform(0,1) time switches the hazard from h_i to h_i',
    K-hat(i,i') = Mig(i,i') * int_0^1 exp(-h_i u - h_i' (1-u)) du.
    """
    h = hazards(P)
    mig = migration_matrix(P)
    if version == "review":
        return np.exp(-h)[:, None] * mig
    if version == "intra":
        u, w = _gauss_legendre_unit(nodes)
        # int_0^1 exp(-h_i u - h_j (1-u)) du, evaluated by Gauss-Legendre quadrature
        expo = np.exp(-(h[:, None, None] * u[None, None, :] + h[None, :, None] * (1.0 - u)[None, None, :]))
        return mig * (expo @ w)
    raise ValueError(f"unknown version {version!r}")


def pin_prices(Khat: np.ndarray, horizon: int) -> np.ndarray:
    """Matrix whose column l is K-hat^l 1 for l = 0..horizon (eq. 4.36): pre-default prices of l-year bonds."""
    n = Khat.shape[0]
    cols = [np.ones(n)]
    for _ in range(horizon):
        cols.append(Khat @ cols[-1])
    return np.stack(cols, axis=1)


def survival_weights(Khat: np.ndarray, start: int, steps: int) -> np.ndarray:
    """w_k(i) = E[e^{-A_{t_k}} 1{R_{t_k}=i}] for k = 0..steps: shape (steps+1, n)."""
    w = np.zeros((steps + 1, Khat.shape[0]))
    w[0, start] = 1.0
    for k in range(steps):
        w[k + 1] = w[k] @ Khat
    return w


def monotonicity_violation(P: np.ndarray) -> float:
    """max over i<i', k of P[R_1<=k | i'] - P[R_1<=k | i] (Section 5.1); k runs over all states incl. default."""
    cdf = np.cumsum(P, axis=1)
    n = P.shape[0] - 1
    worst = 0.0
    for i in range(n + 1):
        for i2 in range(i + 1, n + 1):
            worst = max(worst, float(np.max(cdf[i2] - cdf[i])))
    return worst


def mobility_index(P: np.ndarray) -> float:
    """Jafry-Schuermann mobility index: average singular value of P - I (Section 5.1, [38])."""
    sv = np.linalg.svd(P - np.eye(P.shape[0]), compute_uv=False)
    return float(sv.mean())


def regime_matrices(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expansion and recession matrices of the PIT model (Section 5.1).

    The default column is replaced by regime-mean default rates and upgrades/downgrades are scaled by
    the ratio regime mean / long-run rate; regime means average (with stationary weights of the regime
    chain) back to the long-run matrix.
    """
    pi_rec = config.REGIME_P_EXP_TO_REC / (config.REGIME_P_EXP_TO_REC + 1.0 - config.REGIME_P_REC_TO_REC)
    ratio = np.asarray(config.PIT_DEFAULT_RATIO_REC_OVER_EXP, dtype=float)
    exp_def = 1.0 / ((1.0 - pi_rec) + pi_rec * ratio)
    rec_def = exp_def * ratio
    dn_rec, up_rec = config.PIT_DOWNGRADE_SCALE_REC, config.PIT_UPGRADE_SCALE_REC
    dn_exp = (1.0 - pi_rec * dn_rec) / (1.0 - pi_rec)
    up_exp = (1.0 - pi_rec * up_rec) / (1.0 - pi_rec)
    return (reweight_matrix(P, exp_def, dn_exp, up_exp), reweight_matrix(P, rec_def, dn_rec, up_rec))


def pit_chain(P_exp: np.ndarray, P_rec: np.ndarray) -> np.ndarray:
    """Chain on (rating, regime) pairs; state index = regime*(n+1) + rating, default absorbing in both regimes.

    The regime observed at date t drives the migration matrix of year t+1; the regime then moves
    as the two-state Markov chain independently of the rating move.
    """
    m = P_exp.shape[0]
    Q = np.array([[1.0 - config.REGIME_P_EXP_TO_REC, config.REGIME_P_EXP_TO_REC],
                  [1.0 - config.REGIME_P_REC_TO_REC, config.REGIME_P_REC_TO_REC]])
    mats = [P_exp, P_rec]
    big = np.zeros((2 * m, 2 * m))
    for g in range(2):
        for g2 in range(2):
            big[g * m:(g + 1) * m, g2 * m:(g2 + 1) * m] = Q[g, g2] * mats[g]
    return big


def pit_survival(P_big: np.ndarray, N: int) -> np.ndarray:
    """N-year survival probability for every (rating, regime) state of the PIT chain."""
    m = P_big.shape[0] // 2
    alive = np.ones(2 * m)
    alive[m - 1] = 0.0
    alive[2 * m - 1] = 0.0
    return np.linalg.matrix_power(P_big, N) @ alive


def rating_index(name: str) -> int:
    """Index of a rating name in config.RATINGS."""
    return config.RATINGS.index(name)
