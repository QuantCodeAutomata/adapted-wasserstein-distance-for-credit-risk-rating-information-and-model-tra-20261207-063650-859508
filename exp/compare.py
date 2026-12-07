"""Comparison of the saved aggregate results with the values reported in the paper.

Run after exp1..exp5: python -m exp.compare. Verdict thresholds: reproduced if within 10% of the paper value
(or within the rounding of the reported digits); not reproduced if off by more than 50% or of opposite sign;
partially reproduced otherwise.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import paper_reference as ref

RESULTS = Path(__file__).resolve().parents[1] / "results"
MATURITY_COLS = ["N2_BBB", "N2_BB", "N2_B", "N10_BBB", "N10_BB", "N10_B"]


def rounding(paper: float) -> float:
    """Half a unit of the last reported digit of the paper's number."""
    text = f"{paper:.10g}"
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def verdict(ours: float, paper: float) -> str:
    """Verdict of one metric under the stated thresholds."""
    if abs(ours - paper) <= rounding(paper) or (paper != 0 and abs(ours - paper) <= 0.1 * abs(paper) and ours * paper >= 0):
        return "reproduced"
    if paper != 0 and (abs(ours - paper) > 0.5 * abs(paper) or ours * paper < 0):
        return "not reproduced"
    return "partially reproduced" if paper != 0 else "not reproduced"


def row(experiment: str, metric: str, ours: float, paper: float) -> dict:
    return {"experiment": experiment, "metric": metric, "ours": float(ours), "paper": float(paper), "verdict": verdict(float(ours), float(paper))}


def exp2_rows() -> list[dict]:
    filt = pd.read_csv(RESULTS / "exp2_filtered.csv").set_index("quantity")["computed"]
    rows = [row("exp2", f"filtered example: {k}", filt[k], v) for k, v in ref.FILTERED.items()]
    ex = pd.read_csv(RESULTS / "exp2_example_4_12.csv").iloc[0]
    rows.append(row("exp2", "Example 4.12 Psi_T (closed form)", ex["psi_T_closed"], ref.EXAMPLE_4_12_PSI_T))
    return rows


def exp3_rows() -> list[dict]:
    t3 = pd.read_csv(RESULTS / "exp3_table3.csv")
    rows = []
    for _, r in t3.iterrows():
        paper = ref.TABLE3[(r["market_model"], r["start"])]
        for name, ours, p in zip(["sum_E_abs_eps", "frechet", "adapted", "ratio"], [r["sum_E_abs_eps"], r["frechet"], r["adapted"], r["ratio"]], paper):
            rows.append(row("exp3", f"Table 3 {r['market_model']} {r['start']} {name}", ours, p))
    return rows


def exp4_rows() -> list[dict]:
    t4 = pd.read_csv(RESULTS / "exp4_table4.csv")
    rows = []
    for start, cols in ref.TABLE4_INTRA.items():
        sub = t4[(t4["version"] == "intra") & (t4["start"] == start)].set_index("m")
        for col, vals in cols.items():
            for m, p in enumerate(vals, start=1):
                if p is not None:
                    rows.append(row("exp4", f"Table 4 intra {start} m={m} {col}", sub.loc[m, col], p))
    sub = t4[(t4["version"] == "review") & (t4["start"] == "BB")].set_index("m")
    for col, vals in ref.TABLE4_REVIEW_BB.items():
        for m, p in enumerate(vals, start=1):
            rows.append(row("exp4", f"Review BB m={m} {col}", sub.loc[m, col], p))
    kry = pd.read_csv(RESULTS / "exp4_krylov.csv")
    sv = kry[(kry["version"] == "review") & (kry["index"] > 0)].sort_values("index")["singular_value"].to_numpy()
    for i, p in enumerate(ref.KRYLOV_SINGULAR_VALUES):
        rows.append(row("exp4", f"Krylov singular value {i + 1} (review)", sv[i], p))
    return rows


def exp5_rows() -> list[dict]:
    t1 = pd.read_csv(RESULTS / "exp5_table1.csv").set_index("comparison")
    rows = [row("exp5", f"Table 1 {name} {col}", t1.loc[name, col], p)
            for name, vals in ref.TABLE1.items() for col, p in zip(MATURITY_COLS, vals)]
    diag = pd.read_csv(RESULTS / "exp5_diagnostics.csv").set_index("matrix")
    rows += [row("exp5", f"monotonicity violation {k}", diag.loc[k, "monotonicity_violation"], v) for k, v in ref.MONOTONICITY.items()]
    rows += [row("exp5", f"mobility index {k}", diag.loc[k, "mobility_index"], v) for k, v in ref.MOBILITY.items()]
    t2 = pd.read_csv(RESULTS / "exp5_table2.csv")
    for (name, rating), vals in ref.TABLE2.items():
        one = t2[(t2["comparison"] == name) & (t2["rating"] == rating)].set_index("t")
        ours = [one.loc[1, "AW2"], one.loc[1, "abs_dprice"], one.loc[1, "R2"], one.loc[1, "R1"], one.loc[1, "bound_3_20"],
                one.loc[4, "abs_dprice"], one.loc[4, "R2"], one.loc[4, "R1"]]
        rows += [row("exp5", f"Table 2 {name} {rating} {col}", o, p) for col, o, p in zip(ref.TABLE2_COLUMNS, ours, vals)]
    return rows


def main() -> None:
    table = pd.DataFrame(exp2_rows() + exp3_rows() + exp4_rows() + exp5_rows())
    table["rel_diff"] = np.where(table["paper"] != 0, (table["ours"] - table["paper"]) / table["paper"].replace(0, np.nan), np.nan)
    table.to_csv(RESULTS / "paper_comparison.csv", index=False)
    summary = table.groupby(["experiment", "verdict"]).size().unstack(fill_value=0)
    summary.to_csv(RESULTS / "paper_comparison_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
