"""Adapted default mismatch between Cox bond prices (paper Section 4.1-4.5).

Hazard paths are piecewise-constant arrays on a uniform grid of step ``dt``; integrals are exact for
such paths (cell sums), so no quadrature error enters when the paths are genuinely piecewise constant.
"""

from __future__ import annotations

import numpy as np


def cumulative(h: np.ndarray, dt: float) -> np.ndarray:
    """Integral of a piecewise-constant hazard on the grid t_i = i dt (length len(h)+1, starts at 0)."""
    return np.concatenate([[0.0], np.cumsum(h) * dt])


def mismatch_paths(a: np.ndarray, b: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """A_t, B_t, M_t, Psi_t(a,b) = e^{-A}+e^{-B}-2e^{-M}, Frechet term and slack kappa_t (eqs. 4.1-4.12)."""
    assert a.shape == b.shape and np.all(a >= 0) and np.all(b >= 0)
    A, B, M = cumulative(a, dt), cumulative(b, dt), cumulative(np.maximum(a, b), dt)
    psi = np.exp(-A) + np.exp(-B) - 2.0 * np.exp(-M)
    frechet = np.abs(np.exp(-A) - np.exp(-B))
    kappa = M - np.maximum(A, B)
    return {"A": A, "B": B, "M": M, "psi": psi, "frechet": frechet, "kappa": kappa,
            "slack": 2.0 * np.exp(-np.maximum(A, B)) * (1.0 - np.exp(-kappa))}


def common_shock_disagreement(a: np.ndarray, b: np.ndarray, dt: float, n: int, rng: np.random.Generator,
                              check_times: np.ndarray) -> np.ndarray:
    """Monte Carlo P[1{sigma>t} != 1{tau>t}] under the Marshall-Olkin common-shock coupling (Theorem 1.2(i)).

    rho_c, rho_a, rho_b are first points of independent Poisson processes with intensities min{a,b},
    (a-b)_+ and (b-a)_+; sigma = rho_c ^ rho_a and tau = rho_c ^ rho_b. The first point of an inhomogeneous
    Poisson clock with cumulative intensity C(t) is C^{-1}(E), E ~ Exp(1).
    """
    grid = np.arange(len(a) + 1) * dt

    def first_point(rate: np.ndarray) -> np.ndarray:
        C = cumulative(rate, dt)
        e = rng.exponential(size=n)
        t = np.full(n, np.inf)
        ok = e <= C[-1]
        if C[-1] > 0:
            idx = np.searchsorted(C, e[ok], side="left")
            idx = np.clip(idx, 1, len(C) - 1)
            frac = (e[ok] - C[idx - 1]) / np.where(C[idx] > C[idx - 1], C[idx] - C[idx - 1], 1.0)
            t[ok] = grid[idx - 1] + frac * dt
        return t

    rc = first_point(np.minimum(a, b))
    ra = first_point(np.maximum(a - b, 0.0))
    rb = first_point(np.maximum(b - a, 0.0))
    sigma, tau = np.minimum(rc, ra), np.minimum(rc, rb)
    return np.array([np.mean((sigma > t) != (tau > t)) for t in check_times])


def random_schedule(h: float, L: float, T: float, blocks: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """Random piecewise-constant hazard on [0,T] with values in [0,L] and integral exactly h.

    Block values x_i in [0,1] are drawn at random; the integral is matched by scaling x down, or by
    x -> x + s(1-x) (s found by bisection) when it must increase.
    """
    n = int(round(T / dt))
    assert h <= L * T + 1e-12 and n % blocks == 0
    x = rng.random(blocks) ** rng.uniform(0.3, 3.0)
    x = np.repeat(x, n // blocks)
    mass = x.sum() * dt * L
    if mass > h:
        x = x * h / mass
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            s = 0.5 * (lo + hi)
            if (x + s * (1 - x)).sum() * dt * L < h:
                lo = s
            else:
                hi = s
        x = x + hi * (1 - x)
    out = L * x
    out *= h / (out.sum() * dt) if out.sum() > 0 else 1.0
    return np.minimum(out, L)


def extremal_schedules(h_a: float, h_b: float, L: float, T: float, dt: float) -> dict[str, np.ndarray]:
    """Schedules attaining the sharp range (Theorem 4.6): constants for the minimum, a front-loaded and b
    back-loaded bang-bang pair for the maximum (cells are filled up to the cap L; one cell may be partial)."""
    n = int(round(T / dt))

    def fill(h: float) -> np.ndarray:
        v = np.zeros(n)
        full = int(np.floor(h / (L * dt) + 1e-12))
        v[:full] = L
        if full < n:
            v[full] = (h - full * L * dt) / dt
        return v

    return {"a_min": np.full(n, h_a / T), "b_min": np.full(n, h_b / T),
            "a_max": fill(h_a), "b_max": fill(h_b)[::-1].copy()}


def range_bounds(h_a: float, h_b: float, L: float, T: float) -> tuple[float, float]:
    """Sharp range of Psi_T over schedules with integrals h_a, h_b and cap L (eqs. 4.13-4.14)."""
    lo = abs(np.exp(-h_a) - np.exp(-h_b))
    hi = np.exp(-h_a) + np.exp(-h_b) - 2.0 * np.exp(-min(h_a + h_b, L * T))
    return float(lo), float(hi)


def l1_stability_gap(a: np.ndarray, b: np.ndarray, a2: np.ndarray, b2: np.ndarray, dt: float) -> tuple[float, float]:
    """(|Psi_T(a,b) - Psi_T(a~,b~)|, int(|a-a~| + |b-b~|)) for the L^1 stability bound (4.16)."""
    p1 = mismatch_paths(a, b, dt)["psi"][-1]
    p2 = mismatch_paths(a2, b2, dt)["psi"][-1]
    return float(abs(p1 - p2)), float((np.abs(a - a2) + np.abs(b - b2)).sum() * dt)


def example_4_12(beta: float, c: float, xi: float, dt: float = 1e-3) -> dict[str, float]:
    """Pure adaptation slack (Example 4.12): K=2, T-t_1 = 1, market hazard beta+c then beta-c, bootstrap beta.

    Psi_T = 2 e^{-Xi-beta}(1 - e^{-c/2}); the Frechet term and the roll residual vanish.
    """
    n = int(round(1.0 / dt))
    a = np.where(np.arange(n) < n // 2, beta + c, beta - c)
    b = np.full(n, beta)
    out = mismatch_paths(a, b, dt)
    w = np.exp(-xi)
    return {"psi_T_numeric": float(w * out["psi"][-1]), "psi_T_closed": float(2 * np.exp(-xi - beta) * (1 - np.exp(-c / 2))),
            "frechet_T": float(w * out["frechet"][-1]), "kappa_T": float(out["kappa"][-1])}


def filtered_hazard(lams: np.ndarray, probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """h_u = E[L e^{-L u}] / E[e^{-L u}] with respect to the survival-weighted law (eq. 4.31)."""
    w = probs[None, :] * np.exp(-np.outer(u, lams))
    return (w * lams[None, :]).sum(axis=1) / w.sum(axis=1)


def filtered_example(lams: list[float], probs: list[float], bucket: float, dt: float = 1e-4) -> dict[str, float]:
    """Numerical illustration of Section 4.5 (K=2, no hazard before the review at t_1, Xi = 0)."""
    lam, pr = np.asarray(lams), np.asarray(probs)
    assert abs(pr.sum() - 1) < 1e-12
    surv_T = float(pr @ np.exp(-lam * bucket))
    beta = -np.log(surv_T) / bucket  # bootstrap flat hazard, e^{-beta T} = E e^{-Lambda T} (eq. 4.20)
    mid = bucket / 2
    n = int(round(bucket / dt))
    u = (np.arange(n) + 0.5) * dt
    h = filtered_hazard(lam, pr, u)
    h_edge = filtered_hazard(lam, pr, np.array([0.0, bucket]))
    roll_residual = float(pr @ np.abs(np.exp(-lam * bucket) - surv_T))
    psi_flat = float(pr @ (np.exp(-lam * bucket) + surv_T - 2 * np.exp(-np.maximum(lam, beta) * bucket)))
    psi_filt = 0.0
    for l, w in zip(lam, pr):
        psi_filt += w * mismatch_paths(np.full(n, l), h, dt)["psi"][-1]
    # crossing time of h with the middle Lambda value
    mid_rating = float(np.sort(lam)[len(lam) // 2])
    cross = float(np.interp(mid_rating, h[::-1], u[::-1]))
    return {"beta_bootstrap": float(beta), "survival_T": surv_T, "roll_residual_E|eps|": roll_residual,
            "bootstrap_mid_survival": float(np.exp(-beta * mid)), "market_mid_survival": float(pr @ np.exp(-lam * mid)),
            "filtered_hazard_start": float(h_edge[0]), "filtered_hazard_end": float(h_edge[1]),
            "integral_h": float(h.sum() * dt), "beta_times_T": float(beta * bucket), "crossing_time": cross,
            "E_psi_flat_bootstrap": psi_flat, "E_psi_filtered": float(psi_filt)}
