"""Experiment 4: hedging with a liquidity window of m bonds (Section 5.3, Table 4, Proposition 4.16).

Run: python -m exp.exp4 [--full]   (executed configuration equals the paper's 10^6 paths)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src import rating_chain as rc
from src import rating_hedge as rh
from data import generate_synthetic as sm

RESULTS = Path(__file__).resolve().parents[1] / "results"
K = config.K_MATURITY


def krylov_singular_values(Khat: np.ndarray) -> np.ndarray:
    """Singular values of [1, K-hat 1, ..., K-hat^6 1] (Proposition 4.16)."""
    return np.linalg.svd(rc.pin_prices(Khat, K - 1), compute_uv=False)


def near_spanning(Khat: np.ndarray, width: int = 4) -> float:
    """Largest relative L2 distance of K-hat^l 1 (l > width-1 ... K-1) to the span of 'width' consecutive maturities."""
    V = rc.pin_prices(Khat, K - 1)
    worst = 0.0
    for start in range(0, K - width):
        B = V[:, start:start + width]
        for l in range(K):
            if start <= l < start + width:
                continue
            coef = np.linalg.lstsq(B, V[:, l], rcond=None)[0]
            worst = max(worst, np.linalg.norm(V[:, l] - B @ coef) / np.linalg.norm(V[:, l]))
    return float(worst)


def run_version(P: np.ndarray, version: str, n_paths: int, rng: np.random.Generator) -> pd.DataFrame:
    Khat = rc.survival_kernel(P, version)
    rows = []
    for start in config.EXP4_START_RATINGS:
        s = rc.rating_index(start)
        curve = rh.bootstrap_curve(Khat, s, K)
        for m in config.EXP4_WINDOWS:
            resid = rh.window_residuals(Khat, curve, K, m)
            exact = rh.window_exact_abs(curve, resid)
            market = rh.market_desk_weights(Khat, K, m)
            boot_abs = mkt_abs = bsum = msum = delta = adapted = adapted_next = 0.0
            done = 0
            while done < n_paths:
                nb = min(config.EXP4_BATCH, n_paths - done)
                paths = rh.simulate_rating_paths(P, version, s, K, nb, rng)
                out = rh.desk_total_cash(P, paths, curve, Khat, K, m, rng, market)
                boot_abs += np.abs(out["bootstrap"]).sum()
                mkt_abs += np.abs(out["market"]).sum()
                bsum += out["bootstrap"].sum()
                msum += out["market"].sum()
                delta += out["delta_abs"] * nb
                adapted += out["adapted"] * nb
                adapted_next += out["adapted_next_term"] * nb
                done += nb
            rows.append({"version": version, "start": start, "m": m, "sum_E_abs_eps": exact, "sum_E_abs_delta": delta / n_paths,
                         "adapted_bound": adapted / n_paths, "adapted_bound_next_term_only": adapted_next / n_paths, "bootstrap_total_cash": boot_abs / n_paths,
                         "market_total_cash": mkt_abs / n_paths, "bootstrap_mean_signed": bsum / n_paths,
                         "market_mean_signed": msum / n_paths, "paths": n_paths})
    return pd.DataFrame(rows)


def main() -> None:
    argparse.ArgumentParser().add_argument("--full", action="store_true")
    rng = np.random.default_rng(config.SEED + 4)
    RESULTS.mkdir(exist_ok=True)
    P = sm.global_average()
    rows = []
    for v in ("review", "intra"):
        Khat = rc.survival_kernel(P, v)
        sv = krylov_singular_values(Khat)
        rows += [{"version": v, "index": i + 1, "singular_value": x} for i, x in enumerate(sv)]
        rows.append({"version": v, "index": 0, "singular_value": near_spanning(Khat)})
    pd.DataFrame(rows).to_csv(RESULTS / "exp4_krylov.csv", index=False)
    table4 = pd.concat([run_version(P, v, config.EXP4_PATHS_RUN, rng) for v in ("intra", "review")], ignore_index=True)
    table4.to_csv(RESULTS / "exp4_table4.csv", index=False)
    print(pd.DataFrame(rows).to_string())
    print(table4.round(4).to_string())


if __name__ == "__main__":
    main()
