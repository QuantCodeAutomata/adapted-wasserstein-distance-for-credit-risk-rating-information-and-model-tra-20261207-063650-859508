"""Synthetic inputs for the discrete-time information experiments (Section 3).

Posterior laws mu on [0,1] with mean p are finite-support laws returned as (values, probabilities).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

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
