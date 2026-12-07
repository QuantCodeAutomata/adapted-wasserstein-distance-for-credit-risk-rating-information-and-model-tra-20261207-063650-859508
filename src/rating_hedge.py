"""Rolling-bootstrap hedge in the rating-driven market models (paper Sections 4.4, 4.6, 5.2, 5.3).

Market models (rating driven, Section 4.6):
  review: the hazard h_i of the current rating is flat on the bucket and revealed at the pin;
  intra : one migration i -> i' at a Uniform(0,1) time switches the hazard from h_i to h_i'.
All pin expectations are exact matrix recursions of the survival kernel K-hat (eq. 4.35-4.36); only
path-dependent functionals (total cash, pathwise bound of Theorem 4.15) use Monte Carlo.

Public signatures
  bootstrap_curve(Khat, start, K) -> dict(w, P0, beta, N)
  bucket_bounds(P, version, curve, K) -> DataFrame[bucket k, realised, frechet, adapted, within_slack, crossing_slack]
  window_residuals(Khat, curve, K, m) -> list of eps_k^{(m)}(i) vectors, k = 1..K-1
  market_desk_weights(Khat, K, m) -> list of dict(k, theta, maturities) per rating, k = 0..K-2
  simulate_rating_paths(P, version, start, K, n, rng) -> dict(R, A)
  desk_total_cash(P, paths, curve, Khat, K, m, rng, market) -> dict(bootstrap, market, delta_abs, adapted)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import rating_chain as rc

U_GRID = 4000  # midpoint nodes for the migration-time integral inside a bucket


def bootstrap_curve(Khat: np.ndarray, start: int, K: int) -> dict:
    """Survival weights w_k(i), market survival P_0^A(t_k), bootstrap hazards beta_k (eq. 4.20) and N_k (eq. 4.21)."""
    w = rc.survival_weights(Khat, start, K)
    P0 = w.sum(axis=1)
    beta = np.full(K + 1, np.nan)
    beta[1:] = -np.log(P0[1:] / P0[:-1])  # unit bucket length
    N = np.array([np.exp(-beta[j + 1:].sum()) for j in range(K + 1)])  # N_j = e^{-(B_T - B_{t_j})}
    assert np.all(beta[1:] > 0), "bootstrap hazards must be positive"
    return {"w": w, "P0": P0, "beta": beta, "N": N}


def _bucket_functionals(h_from: np.ndarray, h_to: np.ndarray, beta: float, review: bool) -> tuple[np.ndarray, np.ndarray]:
    """E over the migration time of |e^{-a} - e^{-beta}| and of Psi = e^{-a} + e^{-beta} - 2 e^{-m} for each (i, i')."""
    if review:
        u = np.ones(1)
    else:
        u = (np.arange(U_GRID) + 0.5) / U_GRID
    hi = h_from[:, None, None]
    hj = h_to[None, :, None]
    a = hi * u + hj * (1 - u)
    m = np.maximum(hi, beta) * u + np.maximum(hj, beta) * (1 - u)
    frechet = np.abs(np.exp(-a) - np.exp(-beta)).mean(axis=2)
    psi = (np.exp(-a) + np.exp(-beta) - 2 * np.exp(-m)).mean(axis=2)
    return frechet, psi


def bucket_bounds(P: np.ndarray, version: str, curve: dict, K: int) -> pd.DataFrame:
    """Per bucket (t_k, t_{k+1}], k = 1..K-1, for m = 1: realised E[1{tau>t_k}|eps_k|], Frechet bound
    N_{k+1} E|e^{-A_u} - e^{-B_u^{(k)}}| (eq. 4.25), adapted bound N_{k+1} E[Psi] (eq. 4.27) and the decomposition
    adapted = realised + within-bucket slack + crossing slack (Section 5.2, Figure 2)."""
    h = rc.hazards(P)
    mig = rc.migration_matrix(P)
    Khat = rc.survival_kernel(P, version)
    prices = rc.pin_prices(Khat, 1)[:, 1]  # one-year pre-default price at each pin rating
    rows = []
    for k in range(1, K):
        w, beta, N = curve["w"][k], curve["beta"][k + 1], curve["N"][k + 1]
        eps = N * (np.exp(-beta) - prices)
        realised = float(w @ np.abs(eps))
        fr, psi = _bucket_functionals(h, h, beta, version == "review")
        frechet = N * float(w @ (mig * fr).sum(axis=1))
        adapted = N * float(w @ (mig * psi).sum(axis=1))
        rows.append({"bucket": f"({k},{k + 1}]", "k": k, "realised": realised, "frechet": frechet, "adapted": adapted,
                     "within_slack": frechet - realised, "crossing_slack": adapted - frechet})
    return pd.DataFrame(rows)


def _j(k: int, m: int, K: int) -> int:
    return min(k - 1 + m, K)


def window_residuals(Khat: np.ndarray, curve: dict, K: int, m: int) -> list[np.ndarray]:
    """eps_k^{(m)}(i) of eq. (4.32) for k = 1..K-1 as functions of the pin rating i."""
    prices = rc.pin_prices(Khat, K)
    N = curve["N"]
    out = []
    for k in range(1, K):
        jk, jk1 = _j(k, m, K), _j(k + 1, m, K)
        out.append(N[jk] * prices[:, jk - k] - N[jk1] * prices[:, jk1 - k])
    return out


def window_exact_abs(curve: dict, residuals: list[np.ndarray]) -> float:
    """sum_k E[1{tau>t_k}|eps_k^{(m)}|] = sum_k sum_i w_k(i)|eps_k(i)| (rating-measurable residuals)."""
    return float(sum(curve["w"][k] @ np.abs(e) for k, e in zip(range(1, len(residuals) + 1), residuals)))


def market_desk_weights(Khat: np.ndarray, K: int, m: int) -> list[dict]:
    """Minimum conditional second-moment hedge of the liability (Section 4.6).

    At pin k (k = 0..K-2), in rating i, hold theta_j units of each bond maturing at t_j, j = k+1..min(k+m, K), with
    value sum_j theta_j Ptilde_k(t_j)(i) = Ptilde_k(T)(i), minimising E[1{tau>t_{k+1}} e_{k+1}^2 | R_k = i] with
    e_{k+1} = sum_j theta_j Ptilde_{k+1}(t_j) - Ptilde_{k+1}(T); the conditional law of R_{k+1} is K-hat(i, .).
    Solved by Lagrange multipliers; the minimum-norm solution is used when the window vectors are collinear.
    """
    n = Khat.shape[0]
    prices = rc.pin_prices(Khat, K)
    out = []
    for k in range(0, K - 1):
        js = list(range(k + 1, min(k + m, K) + 1))
        D = np.stack([prices[:, j - k - 1] for j in js], axis=1)  # price at pin k+1 of each window bond, shape (n, |js|)
        liab = prices[:, K - k - 1]
        theta = np.zeros((n, len(js)))
        for i in range(n):
            wts = Khat[i]
            V = np.array([prices[i, j - k] for j in js])
            target = prices[i, K - k]
            G = D.T @ (wts[:, None] * D)
            g = D.T @ (wts * liab)
            kkt = np.block([[2 * G, V[:, None]], [V[None, :], np.zeros((1, 1))]])
            rhs = np.concatenate([2 * g, [target]])
            sol = np.linalg.lstsq(kkt, rhs, rcond=1e-13)[0]
            theta[i] = sol[:-1]
        out.append({"k": k, "theta": theta, "maturities": js})
    return out


def simulate_rating_paths(P: np.ndarray, version: str, start: int, K: int, n: int, rng: np.random.Generator) -> dict:
    """Rating at each pin R[:, k] and cumulative hazard A[:, k] = A_{t_k} for k = 0..K."""
    h = rc.hazards(P)
    mig = rc.migration_matrix(P)
    cdf = np.cumsum(mig, axis=1)
    R = np.empty((n, K + 1), dtype=np.int64)
    A = np.zeros((n, K + 1))
    U = np.ones((n, K))  # migration time inside each bucket (1 = at the right pin, i.e. reviews)
    R[:, 0] = start
    for k in range(K):
        r = R[:, k]
        nxt = np.minimum((rng.random(n)[:, None] > cdf[r]).sum(axis=1), len(h) - 1)
        if version == "review":
            inc = h[r]
        else:
            u = rng.random(n)
            U[:, k] = u
            inc = h[r] * u + h[nxt] * (1 - u)
        R[:, k + 1] = nxt
        A[:, k + 1] = A[:, k] + inc
    return {"R": R, "A": A, "U": U}


def desk_total_cash(P: np.ndarray, paths: dict, curve: dict, Khat: np.ndarray, K: int, m: int, rng: np.random.Generator,
                    market: list[dict]) -> dict:
    """Total cash sum_k 1{tau>t_k} (residual) of both desks on simulated paths, the pathwise bound sum_k E|Delta_k|
    (eq. 4.33) and the adapted bound on the right of (4.34), evaluated pathwise through Psi (Proposition 4.5)."""
    R, A, U = paths["R"], paths["A"], paths["U"]
    hz = rc.hazards(P)
    n = R.shape[0]
    clock = rng.exponential(size=n)  # tau = inf{t: A_t >= E}
    alive = A < clock[:, None]
    prices = rc.pin_prices(Khat, K)
    eps = window_residuals(Khat, curve, K, m)
    boot = np.zeros(n)
    mkt = np.zeros(n)
    N, beta = curve["N"], curve["beta"]
    delta_abs = 0.0
    adapted = 0.0
    adapted_next = 0.0
    dM = np.zeros((n, K + 1))  # int_{t_{l-1}}^{t_l} max(a_s, beta_l) ds
    for l in range(1, K + 1):
        dM[:, l] = np.maximum(hz[R[:, l - 1]], beta[l]) * U[:, l - 1] + np.maximum(hz[R[:, l]], beta[l]) * (1 - U[:, l - 1])
    for k in range(1, K):
        boot += alive[:, k] * eps[k - 1][R[:, k]]
        d = market[k - 1]  # desk decision at pin k-1 evaluated at the next pin k
        th = d["theta"][R[:, k - 1]]
        held = sum(th[:, c] * prices[R[:, k], j - k] for c, j in enumerate(d["maturities"]))
        mkt += alive[:, k] * (held - prices[R[:, k], K - k])
        jk, jk1 = _j(k, m, K), _j(k + 1, m, K)
        Bk = lambda j: (beta[k + 1:j + 1].sum() if j > k else 0.0)  # B_{t_j} - B_{t_k}
        term1 = N[jk1] * (np.exp(-(A[:, k] + Bk(jk1))) - np.exp(-A[:, jk1]))
        term2 = N[jk] * (np.exp(-(A[:, k] + Bk(jk))) - np.exp(-A[:, jk])) if jk > k else 0.0
        delta_abs += float(np.abs(term1 - term2).sum())

        def psi(j: int) -> np.ndarray:
            M_j = A[:, k] + dM[:, k + 1:j + 1].sum(axis=1)
            return np.exp(-A[:, j]) + np.exp(-(A[:, k] + Bk(j))) - 2 * np.exp(-M_j)

        adapted_next += N[jk1] * float(psi(jk1).sum())
        adapted += N[jk1] * float(psi(jk1).sum()) + (N[jk] * float(psi(jk).sum()) if jk > k else 0.0)
    return {"bootstrap": boot, "market": mkt, "delta_abs": delta_abs / n, "adapted": adapted / n,
            "adapted_next_term": adapted_next / n}
