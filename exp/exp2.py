"""Experiment 2: adapted default mismatch Psi between Cox bond prices (Section 4.1-4.5).

Run: python -m exp.exp2
Writes aggregate tables and one static figure to results/ (exp2_*.csv, exp2_*.png).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src import cox_mismatch as cx

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _random_hazards(rng: np.random.Generator, dt: float, blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Two random piecewise-constant hazards on [0, T] with random integrals below the cap."""
    L, T = config.EXP2_RANGE_L, config.EXP2_HORIZON
    ha, hb = rng.uniform(0.05, 0.9 * L * T, size=2)
    return cx.random_schedule(ha, L, T, blocks, dt, rng), cx.random_schedule(hb, L, T, blocks, dt, rng)


def table_coupling(rng: np.random.Generator) -> pd.DataFrame:
    """Common-shock coupling attains Psi_t(a,b) for all t simultaneously; Frechet bound and slack identity."""
    dt = 1e-2  # Psi on a 1e-2 grid is exact for piecewise-constant paths whose blocks align with the grid
    times = np.array(config.EXP2_MC_CHECK_TIMES)
    rows = []
    for pair in range(config.EXP2_MC_PAIRS):
        a, b = _random_hazards(rng, dt, config.EXP2_RANGE_BLOCKS)
        m = cx.mismatch_paths(a, b, dt)
        idx = np.round(times / dt).astype(int)
        mc = cx.common_shock_disagreement(a, b, dt, config.EXP2_MC_PATHS, rng, times)
        for t, i, est in zip(times, idx, mc):
            se = np.sqrt(max(est * (1 - est), 1e-12) / config.EXP2_MC_PATHS)
            rows.append({"pair": pair, "t": t, "Psi_closed_form": m["psi"][i], "MC_disagreement": est, "MC_se": se,
                         "z_score": (est - m["psi"][i]) / se, "Frechet_phi": m["frechet"][i], "kappa": m["kappa"][i],
                         "Frechet_plus_slack": m["frechet"][i] + m["slack"][i],
                         "identity_error": abs(m["psi"][i] - m["frechet"][i] - m["slack"][i])})
    return pd.DataFrame(rows)


def table_range(rng: np.random.Generator) -> pd.DataFrame:
    """Sharp range of Psi_T under calibration: random schedules vs the bounds (4.13)-(4.14), extremal schedules."""
    dt, L, T = 1e-2, config.EXP2_RANGE_L, config.EXP2_HORIZON
    rows = []
    n_per = config.EXP2_RANGE_RANDOM_PAIRS // len(config.EXP2_RANGE_HAZARD_PAIRS)
    for h_a, h_b in config.EXP2_RANGE_HAZARD_PAIRS:
        lo, hi = cx.range_bounds(h_a, h_b, L, T)
        vals = np.empty(n_per)
        for i in range(n_per):
            a = cx.random_schedule(h_a, L, T, config.EXP2_RANGE_BLOCKS, dt, rng)
            b = cx.random_schedule(h_b, L, T, config.EXP2_RANGE_BLOCKS, dt, rng)
            vals[i] = cx.mismatch_paths(a, b, dt)["psi"][-1]
        e = cx.extremal_schedules(h_a, h_b, L, T, dt)
        rows.append({"h_a": h_a, "h_b": h_b, "L": L, "T": T, "lower_bound_4.13": lo, "upper_bound_4.14": hi,
                     "random_min": vals.min(), "random_max": vals.max(), "random_within_bounds": bool(vals.min() >= lo - 1e-9 and vals.max() <= hi + 1e-9),
                     "constant_schedule_Psi": cx.mismatch_paths(e["a_min"], e["b_min"], dt)["psi"][-1],
                     "bangbang_schedule_Psi": cx.mismatch_paths(e["a_max"], e["b_max"], dt)["psi"][-1]})
    df = pd.DataFrame(rows)
    equal = df[df["h_a"] == df["h_b"]]
    df["special_case_2e^-h(1-e^-h)"] = np.where((df["h_a"] == df["h_b"]) & (L * T >= 2 * df["h_a"]), 2 * np.exp(-df["h_a"]) * (1 - np.exp(-df["h_a"])), np.nan)
    assert len(equal) > 0
    return df


def table_stability(rng: np.random.Generator) -> pd.DataFrame:
    """L^1 stability (4.16) on random perturbations, and the sharpness example a=b=b~=0, a~=eps/T."""
    dt, T = 1e-2, config.EXP2_HORIZON
    n = int(round(T / dt))
    worst = 0.0
    viol = 0
    for _ in range(config.EXP2_STAB_TRIALS):
        a, b = _random_hazards(rng, dt, 10)
        a2 = np.maximum(a + rng.normal(0, 0.05, size=n) * (rng.random() < 0.5), 0)
        b2 = np.maximum(b + rng.normal(0, 0.05, size=n) * (rng.random() < 0.5), 0)
        gap, bound = cx.l1_stability_gap(a, b, a2, b2, dt)
        viol += gap > bound + 1e-12
        worst = max(worst, gap / bound if bound > 0 else 0.0)
    rows = [{"case": "random_perturbations", "eps": np.nan, "gap": np.nan, "L1_bound": np.nan, "ratio_gap_over_bound": worst,
             "violations": viol, "trials": config.EXP2_STAB_TRIALS}]
    zero = np.zeros(n)
    for eps in config.EXP2_SHARPNESS_EPS:
        gap, bound = cx.l1_stability_gap(zero, zero, np.full(n, eps / T), zero, dt)
        rows.append({"case": "sharpness_a=b=b~=0,a~=eps/T", "eps": eps, "gap": gap, "L1_bound": bound,
                     "ratio_gap_over_bound": gap / bound, "violations": int(gap > bound + 1e-12), "trials": 1})
    return pd.DataFrame(rows)


def table_example_4_12() -> pd.DataFrame:
    """Pure adaptation slack: analytic value, grid value and Poisson-clock Monte Carlo."""
    beta, c, xi = config.EXP2_EXAMPLE_BETA, config.EXP2_EXAMPLE_C, config.EXP2_EXAMPLE_XI
    r = cx.example_4_12(beta, c, xi)
    dt = 1e-2
    n = int(round(1.0 / dt))
    a = np.where(np.arange(n) < n // 2, beta + c, beta - c)
    mc = cx.common_shock_disagreement(a, np.full(n, beta), dt, config.EXP2_MC_PATHS, np.random.default_rng(config.SEED), np.array([1.0]))[0]
    r["psi_T_MC"] = float(np.exp(-xi) * mc)
    r["psi_T_paper"] = 0.0366
    r["kappa_T_expected_c/2"] = c / 2
    return pd.DataFrame([r])


def table_filtered() -> pd.DataFrame:
    """Survival-filtered model of Proposition 4.14 and its numerical illustration (Section 4.5)."""
    r = cx.filtered_example(config.EXP2_FILTER_LAMBDAS, config.EXP2_FILTER_PROBS, config.EXP2_FILTER_BUCKET)
    paper = {"roll_residual_E|eps|": 0.156597, "bootstrap_mid_survival": 0.865009, "market_mid_survival": 0.855133,
             "filtered_hazard_start": 0.068, "filtered_hazard_end": 0.049581, "crossing_time": 1.87, "E_psi_filtered": 0.159812,
             "E_psi_flat_bootstrap": 0.156597}
    return pd.DataFrame([{"quantity": k, "computed": v, "paper": paper.get(k, np.nan)} for k, v in r.items()])


def figure_range() -> None:
    """Psi_T range as a function of h_b for h_a fixed: bounds (4.13)-(4.14)."""
    L, T, h_a = config.EXP2_RANGE_L, config.EXP2_HORIZON, 0.5
    hb = np.linspace(0.02, 1.5, 100)
    b = np.array([cx.range_bounds(h_a, h, L, T) for h in hb])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(hb, b[:, 0], label="min (constant hazards)")
    ax.plot(hb, b[:, 1], label="max (bang-bang hazards)")
    ax.set_xlabel("$h_b$")
    ax.set_ylabel(r"$\Psi_T$")
    ax.set_title(f"Sharp range of $\\Psi_T$ ($h_a$={h_a}, L={L}, T={T})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp2_range.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(config.SEED)
    tables = {"exp2_coupling": table_coupling(rng), "exp2_range": table_range(rng), "exp2_stability": table_stability(rng),
              "exp2_example_4_12": table_example_4_12(), "exp2_filtered": table_filtered()}
    for name, df in tables.items():
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(name, len(df))
    figure_range()
    c = tables["exp2_coupling"]
    print("max |z|:", float(c["z_score"].abs().max()), "max identity error:", float(c["identity_error"].max()))
    print("range within bounds:", bool(tables["exp2_range"]["random_within_bounds"].all()))
    print(tables["exp2_stability"].to_string())
    print(tables["exp2_example_4_12"].to_string())
    print(tables["exp2_filtered"].to_string())


if __name__ == "__main__":
    main()
