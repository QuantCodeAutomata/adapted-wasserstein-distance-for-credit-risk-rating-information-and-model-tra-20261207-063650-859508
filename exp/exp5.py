"""Experiment 5: adapted Wasserstein distances between calibrated rating systems (Section 5.1).

Reproduces Table 1, Figure 1, the monotonicity / mobility diagnostics, the DP-vs-synchronous-coupling check and Table 2.
Run: python -m exp.exp5
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import adapted_distance as ad
from src import config
from src import rating_chain as rc
from data import generate_synthetic as sm
from src import straddle as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
N_STATES = len(config.RATINGS) + 1


def _alive(m: int, copies: int = 1) -> np.ndarray:
    a = np.ones(copies * m)
    for c in range(copies):
        a[(c + 1) * m - 1] = 0.0
    return a


def build_systems() -> dict:
    """Named systems: chain matrix, alive vector and the start-state map of each rating."""
    P = sm.global_average()
    exp_m, rec_m = sm.regimes(P)
    pit = rc.pit_chain(exp_m, rec_m)
    m = N_STATES
    one, two = _alive(m), _alive(m, 2)
    return {
        "global": (P, one, lambda r: r), "US": (sm.us_average(P), one, lambda r: r), "EU": (sm.europe_average(P), one, lambda r: r),
        "2024": (sm.vintage_2024(P), one, lambda r: r), "PIT": (pit, two, None),
        "PIT_exp": (pit, two, lambda r: r), "PIT_rec": (pit, two, lambda r: m + r),
        "expansion": (exp_m, one, None), "recession": (rec_m, one, None),
    }


COMPARISONS = {  # name -> (system 1, system 2 to be calibrated)
    "US_vs_Europe": ("US", "EU"), "Average_vs_2024": ("global", "2024"),
    "PIT_expansion_vs_TTC": ("PIT_exp", "global"), "PIT_recession_vs_TTC": ("PIT_rec", "global"),
}


def calibrated_pair(systems: dict, comp: str, rating: int, N: int):
    """System 1 and system 2 with default column scaled so both start at the same N-year bond price."""
    n1, n2 = COMPARISONS[comp]
    P1, a1, s1m = systems[n1]
    P2, a2, _ = systems[n2]
    s1 = s1m(rating)
    p = (np.linalg.matrix_power(P1, N) @ a1)[s1]
    P2c, scale = rc.calibrate_default_scale(P2, rating, N, p)
    return (P1, a1, s1), (P2c, a2, rating), scale


def distance_table(systems: dict) -> pd.DataFrame:
    """AW_2 (dynamic programme and synchronous coupling) for every comparison, rating and maturity."""
    rows = []
    for comp in COMPARISONS:
        for rname in config.EXP5_FIGURE_RATINGS:
            r = rc.rating_index(rname)
            for N in config.EXP5_MATURITIES:
                try:
                    (P1, a1, s1), (P2, a2, s2), scale = calibrated_pair(systems, comp, r, N)
                except AssertionError:
                    continue
                dp = ad.coupling_value(P1, a1, s1, P2, a2, s2, N, method="dp")
                sy = ad.coupling_value(P1, a1, s1, P2, a2, s2, N, method="sync")
                rows.append({"comparison": comp, "rating": rname, "N": N, "AW2": np.sqrt(dp), "AW2_sync": np.sqrt(sy),
                             "rel_diff_dp_sync": abs(sy - dp) / dp if dp > 0 else 0.0, "default_scale": scale})
    ttc, one, _ = systems["global"]
    for rname in config.EXP5_FIGURE_RATINGS:
        r = rc.rating_index(rname)
        for N in config.EXP5_MATURITIES:
            rows.append({"comparison": "TTC_vs_no_information", "rating": rname, "N": N,
                         "AW2": np.sqrt(ad.aw2_squared_vs_coarse(ttc, one, r, N)), "AW2_sync": np.nan,
                         "rel_diff_dp_sync": np.nan, "default_scale": np.nan})
    return pd.DataFrame(rows)


def table1(dist: pd.DataFrame) -> pd.DataFrame:
    """Table 1 layout: rows = comparison, columns = (N in {2,10}) x rating BBB/BB/B."""
    sub = dist[dist["rating"].isin(config.EXP5_TABLE_RATINGS) & dist["N"].isin([2, 10])]
    wide = sub.pivot_table(index="comparison", columns=["N", "rating"], values="AW2")
    wide = wide[[(n, r) for n in (2, 10) for r in config.EXP5_TABLE_RATINGS]]
    wide.columns = [f"N{n}_{r}" for n, r in wide.columns]
    return wide.reset_index()


def diagnostics(systems: dict) -> pd.DataFrame:
    """Monotonicity violation and mobility index of every matrix."""
    rows = []
    for name in ("global", "US", "EU", "2024", "expansion", "recession"):
        P = systems[name][0]
        rows.append({"matrix": name, "monotonicity_violation": rc.monotonicity_violation(P), "mobility_index": rc.mobility_index(P)})
    pit = systems["PIT"][0]
    m = N_STATES
    # regime model: violation within each regime matrix and of the regime-mixed one-step laws of the pair chain
    rows.append({"matrix": "regime_model", "monotonicity_violation": max(rc.monotonicity_violation(systems["expansion"][0]),
                                                                          rc.monotonicity_violation(systems["recession"][0])),
                 "mobility_index": np.nan})
    return pd.DataFrame(rows)


def table2(systems: dict) -> pd.DataFrame:
    """Review-date straddles on the five-year bond at t = 1 and t = 4 (Table 2)."""
    N = config.EXP5_STRADDLE_BOND_N
    rows = []
    for comp in ("US_vs_Europe", "Average_vs_2024", "PIT_recession_vs_TTC"):
        for rname in config.EXP5_TABLE_RATINGS:
            r = rc.rating_index(rname)
            (P1, a1, s1), (P2, a2, s2), _ = calibrated_pair(systems, comp, r, N)
            aw = float(np.sqrt(ad.coupling_value(P1, a1, s1, P2, a2, s2, N, method="dp")))
            for t in config.EXP5_STRADDLE_DATES:
                out = st.hedge_transfer(P1, a1, s1, P2, a2, s2, N, t, aw)
                rows.append({"comparison": comp, "rating": rname, "t": t, "AW2": aw, **out})
    return pd.DataFrame(rows)


def figure1(dist: pd.DataFrame) -> None:
    """Figure 1: AW_2 by initial rating and maturity, regional and recession-PIT-vs-TTC comparisons."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, comp, title in zip(axes, ("US_vs_Europe", "PIT_recession_vs_TTC"), ("U.S. vs Europe", "PIT (recession) vs TTC")):
        for rname in config.EXP5_FIGURE_RATINGS:
            d = dist[(dist["comparison"] == comp) & (dist["rating"] == rname)].sort_values("N")
            ax.plot(d["N"], d["AW2"], marker="o", label=rname)
        ax.set_title(title)
        ax.set_xlabel("bond maturity N (years)")
    axes[0].set_ylabel(r"$AW_2$")
    axes[1].legend(title="initial rating")
    fig.tight_layout()
    fig.savefig(RESULTS / "exp5_figure1.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    systems = build_systems()
    dist = distance_table(systems)
    dist.to_csv(RESULTS / "exp5_distances.csv", index=False)
    t1 = table1(dist)
    t1.to_csv(RESULTS / "exp5_table1.csv", index=False)
    diag = diagnostics(systems)
    diag.to_csv(RESULTS / "exp5_diagnostics.csv", index=False)
    summary = dist.dropna(subset=["rel_diff_dp_sync"]).groupby("comparison")["rel_diff_dp_sync"].max().rename("max_rel_diff_dp_sync")
    summary.reset_index().to_csv(RESULTS / "exp5_dp_vs_sync.csv", index=False)
    t2 = table2(systems)
    t2.to_csv(RESULTS / "exp5_table2.csv", index=False)
    figure1(dist)
    scales = dist[dist["comparison"] == "US_vs_Europe"]["default_scale"]
    print(t1.round(3).to_string())
    print(diag.round(4).to_string())
    print(summary.to_string())
    print("US/EU default scale range:", scales.min(), scales.max())
    print(t2.round(4).to_string())


if __name__ == "__main__":
    main()
