"""Experiment 3: Monte Carlo study of the rolling bootstrap hedge (Section 5.2, Table 3, Figure 2).

Run: python -m exp.exp3 [--full]   (the executed configuration equals the paper's; --full is accepted for symmetry)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import cir, config
from src import rating_chain as rc
from src import rating_hedge as rh
from data import generate_synthetic as sm

RESULTS = Path(__file__).resolve().parents[1] / "results"
K = config.K_MATURITY


def rating_table(P: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Exact Table 3 rows for the review and intra-year models and the per-bucket decomposition of every start."""
    rows, buckets, curves = [], [], {}
    for version, label in (("review", "Reviews at pins"), ("intra", "Intra-year migration")):
        Khat = rc.survival_kernel(P, version)
        for r in config.EXP3_START_RATINGS:
            curve = rh.bootstrap_curve(Khat, rc.rating_index(r), K)
            bb = rh.bucket_bounds(P, version, curve, K)
            tot = bb[["realised", "frechet", "adapted"]].sum()
            rows.append({"market_model": label, "start": r, "sum_E_abs_eps": tot["realised"], "frechet": tot["frechet"],
                         "adapted": tot["adapted"], "ratio": tot["realised"] / tot["adapted"]})
            bb.insert(0, "start", r)
            bb.insert(0, "market_model", label)
            buckets.append(bb)
            curves[(version, r)] = (Khat, curve)
    return pd.DataFrame(rows), pd.concat(buckets, ignore_index=True), curves


def cir_table(n: int, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for s in config.CIR_SIGMAS:
        acc = cir.cir_bucket_study(s, K, n, rng)
        rows.append({"market_model": f"CIR, sigma = {s}", "start": "-", "sum_E_abs_eps": sum(acc["realised"]),
                     "frechet": sum(acc["frechet"]), "adapted": sum(acc["adapted"]),
                     "ratio": sum(acc["realised"]) / sum(acc["adapted"]), "mean_signed_max": float(np.max(np.abs(acc["mean_signed"])))})
    return pd.DataFrame(rows)


def monte_carlo_checks(P: np.ndarray, curves: dict, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Simulated default frequencies, mean signed residual and total cash residual of the BB issuer."""
    rows = []
    figure_data = {}
    for version in ("review", "intra"):
        Khat, curve = curves[(version, "BB")]
        paths = rh.simulate_rating_paths(P, version, rc.rating_index("BB"), K, n, rng)
        clock = rng.exponential(size=n)
        alive = paths["A"] < clock[:, None]
        eps = rh.window_residuals(Khat, curve, K, 1)
        total = np.zeros(n)
        per_bucket = np.zeros(K - 1)
        for k in range(1, K):
            c = alive[:, k] * eps[k - 1][paths["R"][:, k]]
            total += c
            per_bucket[k - 1] = np.abs(c).mean()
        row = {"market_model": version, "start": "BB", "paths": n,
               "mc_default_1y": 1 - alive[:, 1].mean(), "mc_default_5y": 1 - alive[:, 5].mean(), "mc_default_7y": 1 - alive[:, 7].mean(),
               "exact_default_1y": 1 - curve["P0"][1], "exact_default_5y": 1 - curve["P0"][5], "exact_default_7y": 1 - curve["P0"][7],
               "mean_signed_total": total.mean(), "mean_signed_se": total.std() / np.sqrt(n),
               "E_abs_total_cash": np.abs(total).mean(), "sum_bucketwise_E_abs": per_bucket.sum(),
               "skewness_total": float(((total - total.mean()) ** 3).mean() / total.std() ** 3)}
        rows.append(row)
        figure_data[version] = total
    return pd.DataFrame(rows), figure_data


def figures(buckets: pd.DataFrame, total_intra: np.ndarray) -> None:
    bb = buckets[(buckets["market_model"] == "Intra-year migration") & (buckets["start"] == "BB")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(bb))
    axes[0].bar(x, bb["realised"], label=r"realised $E|\epsilon_k|$")
    axes[0].bar(x, bb["within_slack"], bottom=bb["realised"], label="within-bucket slack")
    axes[0].bar(x, bb["crossing_slack"], bottom=bb["realised"] + bb["within_slack"], label="crossing slack")
    axes[0].set_xticks(x, bb["bucket"])
    axes[0].set_xlabel("bucket")
    axes[0].set_ylabel("expected absolute residual")
    axes[0].set_title("Intra-year migration, start BB")
    axes[0].legend()
    counts, edges = np.histogram(total_intra, bins=200, density=True)
    mid = 0.5 * (edges[1:] + edges[:-1])
    ok = counts > 0
    axes[1].semilogy(mid[ok], counts[ok])
    axes[1].set_xlabel("total cash residual")
    axes[1].set_ylabel("density (log scale)")
    axes[1].set_title("Total cash residual, intra-year, BB")
    fig.tight_layout()
    fig.savefig(RESULTS / "exp3_figure2.png", dpi=150)
    plt.close(fig)


def main() -> None:
    argparse.ArgumentParser().add_argument("--full", action="store_true")
    n = config.EXP3_PATHS_RUN
    rng = np.random.default_rng(config.SEED)
    RESULTS.mkdir(exist_ok=True)
    P = sm.global_average()
    rt, buckets, curves = rating_table(P)
    ct = cir_table(n, rng)
    table3 = pd.concat([rt, ct], ignore_index=True)
    table3.to_csv(RESULTS / "exp3_table3.csv", index=False)
    buckets.to_csv(RESULTS / "exp3_buckets.csv", index=False)
    mc, fig_data = monte_carlo_checks(P, curves, n, rng)
    mc.to_csv(RESULTS / "exp3_mc_checks.csv", index=False)
    figures(buckets, fig_data["intra"])
    print(table3.round(4).to_string())
    print(buckets[buckets["start"] == "BB"].round(4).to_string())
    print(mc.round(5).T.to_string())


if __name__ == "__main__":
    main()
