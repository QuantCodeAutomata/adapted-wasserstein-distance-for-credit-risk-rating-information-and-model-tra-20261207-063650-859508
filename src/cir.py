"""CIR intensity market model for the rolling bootstrap hedge (paper Section 5.2).

d lambda = kappa (theta - lambda) dt + sigma sqrt(lambda) dW, Euler scheme with full truncation, step dt.
Pre-default prices E[e^{-int lambda} | lambda_t] use the affine closed form of the CIR bond price.

Public signature
  cir_bucket_study(sigma, K, n, rng) -> dict(realised, frechet, adapted, mean_signed) per bucket k = 1..K-1
"""

from __future__ import annotations

import numpy as np

from src import config


def cir_bond_price(lam: np.ndarray | float, tau: float, sigma: float) -> np.ndarray | float:
    """E[exp(-int_0^tau lambda_s ds) | lambda_0 = lam] for the CIR process (affine closed form)."""
    kappa, theta = config.CIR_KAPPA, config.CIR_THETA
    g = np.sqrt(kappa ** 2 + 2 * sigma ** 2)
    e = np.exp(g * tau) - 1.0
    den = (g + kappa) * e + 2 * g
    Bt = 2 * e / den
    At = (2 * g * np.exp((kappa + g) * tau / 2) / den) ** (2 * kappa * theta / sigma ** 2)
    return At * np.exp(-Bt * lam)


def cir_bucket_study(sigma: float, K: int, n: int, rng: np.random.Generator) -> dict:
    """Realised residual, Frechet bound and adapted bound per bucket (t_k, t_{k+1}], k = 1..K-1.

    The realised quantity is E[e^{-A_{t_k}} |eps_k|] with eps_k = N_{k+1}[e^{-beta_{k+1}} - Ptilde_{t_k}(t_{k+1})],
    the survival-weighted form of E[1{tau>t_k}|eps_k|]; the bounds are evaluated pathwise (eq. 4.25, 4.27).
    """
    steps = int(round(1.0 / config.CIR_DT))
    P0 = np.array([cir_bond_price(config.CIR_LAMBDA0, float(t), sigma) for t in range(K + 1)])
    beta = np.full(K + 1, np.nan)
    beta[1:] = -np.log(P0[1:] / P0[:-1])
    N = np.array([np.exp(-beta[j + 1:].sum()) for j in range(K + 1)])
    kappa, theta, dt = config.CIR_KAPPA, config.CIR_THETA, config.CIR_DT
    lam = np.full(n, config.CIR_LAMBDA0)
    A_pin = np.zeros(n)
    acc = {"realised": [], "frechet": [], "adapted": [], "mean_signed": []}
    for k in range(K):  # bucket (t_k, t_{k+1}]
        lam_pin, A_start = lam.copy(), A_pin.copy()
        b = beta[k + 1]
        dA = np.zeros(n)
        dM = np.zeros(n)
        for _ in range(steps):
            lp = np.maximum(lam, 0.0)
            dA += lp * dt
            dM += np.maximum(lp, b) * dt
            lam = lam + kappa * (theta - lp) * dt + sigma * np.sqrt(lp * dt) * rng.standard_normal(n)
        A_pin = A_start + dA
        if k == 0:
            continue  # eps_k, bounds and residuals start at pin t_1; bucket 0 only evolves the state
        u_surv = np.exp(-A_start)
        eps = N[k + 1] * (np.exp(-b) - cir_bond_price(lam_pin, 1.0, sigma))
        eA = np.exp(-A_pin)
        eB = np.exp(-(A_start + b))
        eM = np.exp(-(A_start + dM))
        acc["realised"].append(float(np.mean(u_surv * np.abs(eps))))
        acc["mean_signed"].append(float(np.mean(u_surv * eps)))
        acc["frechet"].append(float(N[k + 1] * np.mean(np.abs(eA - eB))))
        acc["adapted"].append(float(N[k + 1] * np.mean(eA + eB - 2 * eM)))
    return acc
