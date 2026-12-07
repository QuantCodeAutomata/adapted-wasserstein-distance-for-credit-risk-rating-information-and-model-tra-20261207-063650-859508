"""Adapted Wasserstein distance between two Markov rating-chain bond-price models (Section 3.3).

Two systems are finite Markov chains (P, alive) with transition matrix P and a boolean vector
``alive`` marking non-default states. The bond price process of maturity N is X_t = q_t(R_t),
q_t = P^{N-t} alive. Both systems start at the same price p (calibration).

AW_2^2 is computed by the dynamic programme (3.17) (a transport problem per pair of states and date,
solved with POT's exact network simplex) and by the synchronous coupling of Theorem 3.10.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import ot  # POT: exact discrete optimal transport (ot.emd2)


def price_grid(P: np.ndarray, alive: np.ndarray, N: int) -> np.ndarray:
    """q_t(i) = P[R_N alive | R_t = i] for t = 0..N; shape (N+1, S)."""
    q = np.zeros((N + 1, P.shape[0]))
    q[N] = alive.astype(float)
    for t in range(N - 1, -1, -1):
        q[t] = P @ q[t + 1]
    return q


def _comonotone_plan(a: np.ndarray, b: np.ndarray, order_a: np.ndarray, order_b: np.ndarray) -> list[tuple[int, int, float]]:
    """Comonotone (quantile) coupling of two discrete laws, ordered by the given index orders."""
    plan = []
    ia = ib = 0
    ra = a[order_a[0]]
    rb = b[order_b[0]]
    while ia < len(order_a) and ib < len(order_b):
        m = min(ra, rb)
        if m > 0:
            plan.append((int(order_a[ia]), int(order_b[ib]), float(m)))
        ra -= m
        rb -= m
        if ra <= 1e-15:
            ia += 1
            ra = a[order_a[ia]] if ia < len(order_a) else 0.0
        if rb <= 1e-15:
            ib += 1
            rb = b[order_b[ib]] if ib < len(order_b) else 0.0
    return plan


def coupling_value(P1: np.ndarray, alive1: np.ndarray, s1: int,
                   P2: np.ndarray, alive2: np.ndarray, s2: int,
                   N: int, horizon: int | None = None, method: str = "dp") -> float:
    """AW_2^2 of the price processes of the two chains started in states s1, s2.

    horizon=None or N: full bond life, cost E|X_N - Y_N|^2 = pi[X_N != Y_N], terminal value
    V_{N-1}(x,y) = |x-y| (Theorem 3.8). horizon=t<N: processes stopped at t, terminal value
    V_t(x,y) = (x-y)^2 (martingale isometry; used for the straddle study).
    method: "dp" (linear programme at every step) or "sync" (synchronous coupling, Theorem 3.10).
    """
    assert method in ("dp", "sync")
    q1 = price_grid(P1, alive1, N)
    q2 = price_grid(P2, alive2, N)
    full = horizon is None or horizon == N
    T = N - 1 if full else horizon
    order1 = [np.argsort(q1[t], kind="stable") for t in range(N + 1)]
    order2 = [np.argsort(q2[t], kind="stable") for t in range(N + 1)]

    @lru_cache(maxsize=None)
    def V(t: int, i: int, j: int) -> float:
        if t == T:
            d = abs(q1[t, i] - q2[t, j])
            return float(d if full else d * d)
        a, b = P1[i], P2[j]
        sa, sb = np.flatnonzero(a > 0), np.flatnonzero(b > 0)
        if method == "sync":
            plan = _comonotone_plan(a, b, order1[t + 1][np.isin(order1[t + 1], sa)],
                                    order2[t + 1][np.isin(order2[t + 1], sb)])
            return float(sum(m * V(t + 1, u, v) for u, v, m in plan))
        if len(sa) == 1 or len(sb) == 1:
            return float(sum(a[u] * b[v] * V(t + 1, int(u), int(v)) for u in sa for v in sb))
        M = np.array([[V(t + 1, int(u), int(v)) for v in sb] for u in sa])
        return float(ot.emd2(a[sa] / a[sa].sum(), b[sb] / b[sb].sum(), M))

    value = V(0, s1, s2)
    V.cache_clear()
    return value


def aw2(P1, alive1, s1, P2, alive2, s2, N, horizon=None, method="dp") -> float:
    """Adapted Wasserstein distance AW_2 = sqrt(AW_2^2)."""
    return float(np.sqrt(max(coupling_value(P1, alive1, s1, P2, alive2, s2, N, horizon, method), 0.0)))


def aw2_squared_vs_coarse(P: np.ndarray, alive: np.ndarray, s: int, N: int) -> float:
    """AW_2^2(coarse, chain) = E|Y_{N-1} - p| (Theorem 3.1, eq. 3.4 with the law of Y_{N-1})."""
    q = price_grid(P, alive, N)
    law = np.linalg.matrix_power(P, N - 1)[s]
    return float(np.sum(law * np.abs(q[N - 1] - q[0, s])))


def bond_price_law(P: np.ndarray, alive: np.ndarray, s: int, N: int, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Law of the state at t and the corresponding bond prices X_t."""
    q = price_grid(P, alive, N)
    return np.linalg.matrix_power(P, t)[s], q[t]
