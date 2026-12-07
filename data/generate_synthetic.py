"""Synthetic inputs for the discrete-time information experiments (Section 3).

Posterior laws mu on [0,1] with mean p are finite-support laws returned as (values, probabilities).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from src import config
from src import rating_chain as rc

Law = tuple[np.ndarray, np.ndarray]


def two_point_law(p: float, delta: float) -> Law:
    """mu_delta = (1/2) delta_{p-delta} + (1/2) delta_{p+delta} (eq. 3.5)."""
    assert 0 < delta <= min(p, 1 - p), "support must stay inside [0,1]"
    return np.array([p - delta, p + delta]), np.array([0.5, 0.5])


def asymmetric_three_point_law(p: float, a: float) -> Law:
    """Mean-p law on {p-a, p, 1} with weights fixed by the mean constraint (asymmetric example)."""
    up = 1.0 - p
    w_up = a / (a + up) * 0.5
    w_dn = w_up * up / a
    values = np.array([p - a, p, 1.0])
    probs = np.array([w_dn, 1.0 - w_dn - w_up, w_up])
    assert abs(values @ probs - p) < 1e-12 and np.all(probs >= 0)
    return values, probs


def uniform_law(p: float, a: float, points: int = 21) -> Law:
    """Discrete uniform on `points` equally spaced values of [p-a, p+a] (mean p)."""
    assert 0 < a <= min(p, 1 - p)
    return np.linspace(p - a, p + a, points), np.full(points, 1.0 / points)


def beta_law(p: float, shape: tuple[float, float] = (2.0, 5.0), points: int = 200) -> Law:
    """Beta(shape) shape rescaled affinely to mean p inside [0,1], discretised at equiprobable quantiles."""
    u = (np.arange(points) + 0.5) / points
    x = stats.beta(*shape).ppf(u)
    x = x - x.mean()
    scale = min(p, 1 - p) / max(abs(x.min()), abs(x.max()))
    return p + scale * x, np.full(points, 1.0 / points)


def centered_two_point_shock(zeta_bar: float = 1.0) -> Law:
    """Symmetric bounded centred shock zeta = +-zeta_bar with probability 1/2."""
    return np.array([-zeta_bar, zeta_bar]), np.array([0.5, 0.5])


def sample_law(law: Law, size: int, rng: np.random.Generator) -> np.ndarray:
    """I.i.d. draws from a finite-support law."""
    values, probs = law
    return rng.choice(values, size=size, p=probs)


# ---- Rating-system matrices (Section 5.1 inputs; the S&P CreditPro tables are proprietary)
# The long-run global average one-year matrix below is a rounded approximation of the published S&P global
# average table; regional, vintage and regime systems are derived from it with the multipliers in src/config.py.

# rows: AAA, AA, A, BBB, BB, B, CCC/C; columns: AAA, AA, A, BBB, BB, B, CCC/C, D, NR (percent)
GLOBAL_AVG_PCT = np.array([
    [87.17, 9.01, 0.52, 0.07, 0.08, 0.03, 0.05, 0.00, 3.07],
    [0.52, 87.38, 7.77, 0.40, 0.06, 0.07, 0.02, 0.02, 3.76],
    [0.03, 1.57, 88.48, 4.99, 0.28, 0.10, 0.02, 0.06, 4.47],
    [0.00, 0.09, 3.25, 86.30, 3.60, 0.45, 0.11, 0.15, 6.05],
    [0.01, 0.03, 0.12, 4.85, 78.44, 7.00, 0.45, 0.57, 8.53],
    [0.00, 0.03, 0.10, 0.22, 4.95, 74.66, 4.55, 3.45, 12.04],
    [0.00, 0.00, 0.10, 0.25, 0.60, 13.00, 43.50, 26.50, 16.05],
])


def global_average() -> np.ndarray:
    """Global average one-year matrix with withdrawn ratings redistributed proportionally (8x8)."""
    raw = GLOBAL_AVG_PCT[:, [0, 1, 2, 3, 4, 5, 6, 7, 8]] / 100.0
    P = rc.remove_withdrawn(raw)
    rc.validate_chain(P)
    return P


def us_average(P: np.ndarray) -> np.ndarray:
    """U.S. stand-in system: global matrix with default probabilities scaled by ``US_DEFAULT_MULT``."""
    return rc.reweight_matrix(P, config.US_DEFAULT_MULT)


def europe_average(P: np.ndarray) -> np.ndarray:
    """European stand-in system (lower defaults, slightly different migration intensity)."""
    return rc.reweight_matrix(P, config.EUROPE_DEFAULT_MULT, config.EUROPE_DOWN_MULT, config.EUROPE_UP_MULT)


def vintage_2024(P: np.ndarray) -> np.ndarray:
    """2024-vintage stand-in: no one-year defaults from A and above, more upgrades."""
    return rc.reweight_matrix(P, config.VINTAGE_DEFAULT_MULT, config.VINTAGE_DOWN_MULT, config.VINTAGE_UP_MULT)


def regimes(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(expansion, recession) matrices of the PIT model."""
    return rc.regime_matrices(P)
