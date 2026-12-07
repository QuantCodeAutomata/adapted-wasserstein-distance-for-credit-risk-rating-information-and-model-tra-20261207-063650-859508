"""Review-date straddle price and hedge transfer between two rating systems (paper Section 5.1, Remark 3.11).

All quantities are exact matrix recursions on the finite chains. A system is a pair (P, alive) with start
state s; the bond (maturity N) has price X_t = q_t(R_t) and is a martingale. The claim is G_t = |X_t - X_0|.
"""

from __future__ import annotations

import numpy as np

from src.adapted_distance import price_grid


def _law(P: np.ndarray, s: int, t: int) -> np.ndarray:
    """State laws at dates 0..t: shape (t+1, S)."""
    law = np.zeros((t + 1, P.shape[0]))
    law[0, s] = 1.0
    for k in range(t):
        law[k + 1] = law[k] @ P
    return law


def straddle_price(P: np.ndarray, alive: np.ndarray, s: int, N: int, t: int) -> float:
    """E|X_t - X_0| for the bond of maturity N."""
    q = price_grid(P, alive, N)
    return float(_law(P, s, t)[t] @ np.abs(q[t] - q[0, s]))


def _claim_moments(P: np.ndarray, alive: np.ndarray, s: int, N: int, t: int) -> dict:
    """Conditional claim values M_k(i) = E[G | R_k = i] and one-step moments of the bond increments."""
    q = price_grid(P, alive, N)
    M = np.zeros((t + 1, P.shape[0]))
    M[t] = np.abs(q[t] - q[0, s])
    for k in range(t - 1, -1, -1):
        M[k] = P @ M[k + 1]
    dX = [q[k + 1][None, :] - q[k][:, None] for k in range(t)]  # dX[k][i,j] = X_{k+1}(j) - X_k(i)
    var = [(P * dX[k] ** 2).sum(axis=1) for k in range(t)]
    cov = [(P * dX[k] * M[k + 1][None, :]).sum(axis=1) for k in range(t)]  # E[dX_{k+1} M_{k+1} | R_k = i]
    return {"q": q, "M": M, "var": var, "cov": cov}


def variance_optimal_hedge(P: np.ndarray, alive: np.ndarray, s: int, N: int, t: int) -> list[np.ndarray]:
    """Variance-optimal holdings H_{k+1}(i) = E[dX M_{k+1}|i] / E[dX^2|i] of the bond, k = 0..t-1 (state-wise).

    The bond is a martingale, so the optimal quadratic hedge is the one-step regression of the claim's
    martingale on the bond increment; states with a frozen bond price (absorbed) hold nothing.
    """
    mom = _claim_moments(P, alive, s, N, t)
    return [np.where(mom["var"][k] > 1e-14, mom["cov"][k] / np.maximum(mom["var"][k], 1e-14), 0.0) for k in range(t)]


def hedge_rule_on_price_grid(P: np.ndarray, alive: np.ndarray, s: int, N: int, t: int) -> dict:
    """Variance-optimal rule of the system expressed as functions of the bond price (linear interpolation).

    Returns for every date k=0..t-1 the sorted price grid (reachable states only), the holdings on the grid,
    the sup norm K and the Lipschitz constant L_H (largest slope between adjacent grid prices).
    """
    q = price_grid(P, alive, N)
    law = _law(P, s, t)
    H = variance_optimal_hedge(P, alive, s, N, t)
    grids, values = [], []
    K, L = 0.0, 0.0
    for k in range(t):
        reach = law[k] > 1e-15
        prices = np.round(q[k][reach], 12)
        order = np.argsort(prices, kind="stable")
        xs, hs = prices[order], H[k][reach][order]
        ux, inv = np.unique(xs, return_inverse=True)
        uh = np.bincount(inv, weights=hs) / np.bincount(inv)
        grids.append(ux)
        values.append(uh)
        K = max(K, float(np.abs(uh).max()))
        if len(ux) > 1:
            L = max(L, float((np.abs(np.diff(uh)) / np.diff(ux)).max()))
    return {"grids": grids, "values": values, "K": K, "L_H": L}


def hedging_error(P: np.ndarray, alive: np.ndarray, s: int, N: int, t: int, rule: dict, m: float) -> float:
    """L^2 error ||G - m - sum_k H_{k+1}(X_k) dX_{k+1}|| of a price-grid rule under the chain (P, alive).

    E[(G - m - sum H dX)^2] = E G^2 - 2 m E G - 2 sum E[H E[dX M_{k+1}|R_k]] + m^2 + sum E[H^2 E[dX^2|R_k]],
    since the bond is a martingale and H is predictable.
    """
    mom = _claim_moments(P, alive, s, N, t)
    law = _law(P, s, t)
    q = mom["q"]
    EG = float(law[t] @ mom["M"][t])
    EG2 = float(law[t] @ mom["M"][t] ** 2)
    acc = EG2 - 2.0 * m * EG + m * m
    for k in range(t):
        h = np.interp(q[k], rule["grids"][k], rule["values"][k])
        acc += float(law[k] @ (h ** 2 * mom["var"][k])) - 2.0 * float(law[k] @ (h * mom["cov"][k]))
    assert acc > -1e-10, "negative second moment"
    return float(np.sqrt(max(acc, 0.0)))


def hedge_transfer(P1: np.ndarray, alive1: np.ndarray, s1: int, P2: np.ndarray, alive2: np.ndarray, s2: int,
                   N: int, t: int, aw2_value: float) -> dict:
    """Price difference, hedging errors R_2, R_1 and the bound (3.20) for the straddle at date t."""
    price1 = straddle_price(P1, alive1, s1, N, t)
    price2 = straddle_price(P2, alive2, s2, N, t)
    rule = hedge_rule_on_price_grid(P2, alive2, s2, N, t)
    R2 = hedging_error(P2, alive2, s2, N, t, rule, price2)
    R1 = hedging_error(P1, alive1, s1, N, t, rule, price2)
    c_t = np.sqrt(t * (t - 1) / 2.0)
    bound = (np.sqrt(t) + rule["K"] + c_t * rule["L_H"]) * aw2_value
    return {"price_1": price1, "price_2": price2, "abs_dprice": abs(price1 - price2), "R2": R2, "R1": R1,
            "abs_dR": abs(R1 - R2), "K": rule["K"], "L_H": rule["L_H"], "bound_3_20": float(bound),
            "price_bound_sqrt_t_AW2": float(np.sqrt(t) * aw2_value)}
