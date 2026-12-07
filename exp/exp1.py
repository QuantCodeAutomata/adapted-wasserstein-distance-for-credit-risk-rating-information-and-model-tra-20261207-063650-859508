"""Experiment 1: discrete-time adapted vs ordinary Wasserstein distances for rating-review information structures.

Run: python -m exp.exp1
Writes aggregate tables and static figures to results/ (exp1_*.csv, exp1_*.png).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import generate_synthetic as gen
from src import config
from src import info_structures as info

RESULTS = Path(__file__).resolve().parents[1] / "results"


def named_laws(p: float) -> dict[str, info.Law]:
    """Posterior laws of mean p used in the illustrations (choice not specified in the paper)."""
    a = 0.5 * min(p, 1 - p)
    return {"two_point(delta=a)": gen.two_point_law(p, a),
            "uniform[p-a,p+a]": gen.uniform_law(p, a),
            "beta(2,5) rescaled": gen.beta_law(p),
            "three_point{p-a,p,1}": gen.asymmetric_three_point_law(p, a)}


def table_coupling_and_bounds(rng: np.random.Generator) -> pd.DataFrame:
    """Parts (a)-(b): Theorem 3.1 (Monte Carlo, bicausal coupling) and Theorem 3.2 (transport LP)."""
    rows = []
    for p in config.EXP1_P_VALUES:
        for name, law in named_laws(p).items():
            mc = info.mc_bicausal_cost(law, p, config.EXP1_MC_PATHS, rng)
            lo, hi = info.w2_squared_bounds(law, p)
            w2sq = info.w2_squared_ot(law, p)
            rows.append({"p": p, "law": name, "AW2sq_exact_E|Q-p|": mc["mad"],
                         "AW2sq_MC_disagreement": mc["disagree_mean"], "MC_se": mc["disagree_se"],
                         "bicausal_cost_MC": mc["cost_mean"],
                         "W2sq_LP": w2sq, "lower_E|Q-p|^2": lo, "upper_2E|Q-p|^2": hi,
                         "max|Q-p|": float(np.max(np.abs(law[0] - p))),
                         "bounds_hold": bool(lo - 1e-12 <= w2sq <= hi + 1e-12),
                         "upper_equality": bool(abs(w2sq - hi) < 1e-9)})
    return pd.DataFrame(rows)


def table_scaling(p: float = 0.5) -> pd.DataFrame:
    """Part (c): mu_delta sweep, AW_2 = sqrt(delta), W_2 = sqrt(2) delta."""
    dmax = config.EXP1_DELTA_MAX_FRAC * min(p, 1 - p)
    deltas = np.logspace(np.log10(config.EXP1_DELTA_MIN_FRAC * min(p, 1 - p)), np.log10(dmax), config.EXP1_DELTA_GRID_SIZE)
    res = info.two_point_scaling(p, deltas)
    df = pd.DataFrame({"delta": deltas, **res})
    df["ratio_AW2_over_W2"] = df["aw2"] / df["w2"]
    df["ratio_theory_(2delta)^-1/2"] = (2 * deltas) ** -0.5
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(deltas, df["aw2"], "o", label="AW$_2$ (exact)")
    ax.loglog(deltas, df["aw2_theory"], "-", label=r"$\sqrt{\delta}$")
    ax.loglog(deltas, df["w2"], "s", label="W$_2$ (transport LP)")
    ax.loglog(deltas, df["w2_theory"], "--", label=r"$\sqrt{2}\,\delta$")
    ax.set_xlabel(r"revision size $\delta$")
    ax.set_ylabel("distance")
    ax.set_title(r"Scale separation for $\mu_\delta$ (p=0.5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_scale_separation.png", dpi=150)
    plt.close(fig)
    return df


def table_asymptotics() -> pd.DataFrame:
    """Part (d): Theorem 3.3 with calibrated hazard perturbations."""
    zeta = gen.centered_two_point_shock(config.EXP1_ZETA_BAR)
    rows = []
    for p in config.EXP1_P_VALUES:
        for eps in config.EXP1_ASYMPTOTIC_EPS_GRID:
            r = info.asymptotics(p, config.EXP1_ASYMPTOTIC_DELTA_T, eps, zeta)
            r["p"] = p
            r["ratio_theory"] = np.sqrt(r["aw2sq_lead"]) / r["w2_lead"]
            rows.append(r)
    return pd.DataFrame(rows)


def table_timing(rng: np.random.Generator) -> pd.DataFrame:
    """Part (e): AW_2^2(P^E, P^L) = E|Q - Q~| and the sandwich E|Q-p| <= E|Q-Q~| <= 2E|Q-p|."""
    rows = []
    for p in config.EXP1_P_VALUES:
        for name, law in named_laws(p).items():
            mc = info.mc_timing_cost(law, p, config.EXP1_TIMING_MC_PATHS, rng)
            m = mc["mad"]
            rows.append({"p": p, "law": name, "E|Q-Q~|": mc["e_abs_q_qt"], "bicausal_cost_MC": mc["cost_mean"],
                         "cost_se": mc["cost_se"], "P[D!=D~]_MC": mc["disagree"],
                         "E|Q-p|": m, "2E|Q-p|": 2 * m,
                         "sandwich_holds": bool(m - 1e-12 <= mc["e_abs_q_qt"] <= 2 * m + 1e-12)})
    return pd.DataFrame(rows)


def table_robust() -> pd.DataFrame:
    """Part (f): robust call price over adapted balls (Proposition 3.5), closed form vs brute-force LP."""
    rows = []
    for p in config.EXP1_P_VALUES:
        for eta in config.EXP1_ROBUST_ETAS:
            law = info.robust_three_point_law(p, eta)
            for k in np.linspace(0.05, 0.95, config.EXP1_ROBUST_STRIKES):
                closed = float(info.robust_call_closed_form(p, eta, [k])[0])
                attained = float(law[1] @ np.maximum(law[0] - k, 0.0))
                lp = info.robust_call_lp(p, eta, k, config.EXP1_ROBUST_SUPPORT)
                rows.append({"p": p, "eta": eta, "k": k, "closed_form": closed, "mu*_price": attained,
                             "LP_sup": lp, "abs_err_LP": abs(lp - closed), "abs_err_mu*": abs(attained - closed)})
    return pd.DataFrame(rows)


def table_estimator(rng: np.random.Generator) -> pd.DataFrame:
    """Part (g): calibration-preserving estimator, mean absolute error vs 1/sqrt(n)."""
    rows = []
    for p in config.EXP1_P_VALUES:
        for name, law in named_laws(p).items():
            for n in config.EXP1_ESTIMATOR_N:
                r = info.estimator_errors(law, p, n, config.EXP1_ESTIMATOR_REPS, rng)
                rows.append({"p": p, "law": name, **r, "below_bound": r["mean_abs_error"] <= r["bound"]})
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for (p, name), g in df.groupby(["p", "law"]):
        ax.loglog(g["n"], g["mean_abs_error"], "o-", alpha=0.6, label=f"p={p}, {name}" if p == config.EXP1_P_VALUES[0] else None)
    ns = np.array(config.EXP1_ESTIMATOR_N, dtype=float)
    ax.loglog(ns, ns ** -0.5, "k--", label=r"$1/\sqrt{n}$ bound")
    ax.set_xlabel("sample size n")
    ax.set_ylabel(r"mean $|AW_2^2(P^0,P_{\mu_n^{cal}})-AW_2^2(P^0,P^\mu)|$")
    ax.set_title("Calibration-preserving estimator (Proposition 3.6)")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(RESULTS / "exp1_estimator_error.png", dpi=150)
    plt.close(fig)
    return df


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    RESULTS.mkdir(exist_ok=True)
    rng = np.random.default_rng(config.SEED)
    tables = {"exp1_coupling_and_bounds": table_coupling_and_bounds(rng), "exp1_scaling": table_scaling(),
              "exp1_asymptotics": table_asymptotics(), "exp1_timing": table_timing(rng),
              "exp1_robust_calls": table_robust(), "exp1_estimator": table_estimator(rng)}
    for name, df in tables.items():
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print(f"{name}: {len(df)} rows")
    c = tables["exp1_coupling_and_bounds"]
    print("max |MC disagreement - E|Q-p|| in se:", float(((c["AW2sq_MC_disagreement"] - c["AW2sq_exact_E|Q-p|"]).abs() / c["MC_se"]).max()))
    print("W2 bounds hold:", bool(c["bounds_hold"].all()), "| upper equality where max|Q-p|<=1/2:",
          bool(c.loc[c["max|Q-p|"] <= 0.5, "upper_equality"].all()))
    print("robust max err:", float(tables["exp1_robust_calls"]["abs_err_LP"].max()))
    print("estimator below bound:", bool(tables["exp1_estimator"]["below_bound"].all()))


if __name__ == "__main__":
    main()
