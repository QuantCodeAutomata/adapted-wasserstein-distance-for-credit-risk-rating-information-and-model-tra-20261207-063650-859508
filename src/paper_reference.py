"""Values reported in the paper, used only to build the comparison table of results/paper_comparison.csv."""

# Table 3 (Section 5.2): (sum E|eps_k|, Frechet bound, adapted bound, ratio) per market model and start rating
TABLE3 = {
    ("Reviews at pins", "BBB"): (0.0212, 0.0212, 0.0212, 1.00),
    ("Reviews at pins", "BB"): (0.0903, 0.0903, 0.0903, 1.00),
    ("Reviews at pins", "B"): (0.1962, 0.1962, 0.1962, 1.00),
    ("Intra-year migration", "BBB"): (0.0214, 0.0237, 0.0239, 0.89),
    ("Intra-year migration", "BB"): (0.0863, 0.0959, 0.0979, 0.88),
    ("Intra-year migration", "B"): (0.1467, 0.1948, 0.1993, 0.74),
    ("CIR, sigma = 0.04", "-"): (0.0247, 0.0281, 0.0299, 0.83),
    ("CIR, sigma = 0.08", "-"): (0.0481, 0.0547, 0.0582, 0.83),
    ("CIR, sigma = 0.12", "-"): (0.0689, 0.0785, 0.0835, 0.83),
}

# Table 4 (Section 5.3), intra-year model, m = 1..6 per start rating
TABLE4_INTRA = {
    "BB": {
        "sum_E_abs_eps": [0.0866, 0.0612, 0.0396, 0.0229, 0.0110, 0.0035],
        "sum_E_abs_delta": [0.0965, 0.0882, 0.0756, 0.0598, 0.0415, 0.0214],
        "bootstrap_total_cash": [0.0783, 0.0556, 0.0370, 0.0219, 0.0108, 0.0035],
        "market_total_cash": [0.0786, 0.0294, 0.0035, 0.0, 0.0, 0.0],
    },
    "B": {
        "sum_E_abs_eps": [None, 0.0659, 0.0335, 0.0195, 0.0097, 0.0033],
        "bootstrap_total_cash": [0.1335, 0.0626, 0.0320, 0.0190, 0.0096, 0.0032],
        "market_total_cash": [0.1339, 0.0311, 0.0003, 0.0, 0.0, 0.0],
    },
}
# Review model, start BB, m = 1..3 (Section 5.3)
TABLE4_REVIEW_BB = {
    "bootstrap_total_cash": [0.0825, 0.0588, 0.0395],
    "market_total_cash": [0.0827, 0.0357, 0.0036],
}
# Krylov singular values of [1, K 1, ..., K^6 1], review model (Section 5.3)
KRYLOV_SINGULAR_VALUES = [6.45, 0.61, 0.091, 4.3e-3, 8.1e-5, 9e-7, 6e-9]

# Table 1 (Section 5.1): AW_2 at N = 2 and N = 10 for BBB, BB, B
TABLE1 = {
    "US_vs_Europe": [0.033, 0.044, 0.125, 0.135, 0.200, 0.246],
    "Average_vs_2024": [0.027, 0.068, 0.128, 0.157, 0.291, 0.306],
    "PIT_expansion_vs_TTC": [0.029, 0.056, 0.106, 0.129, 0.220, 0.277],
    "PIT_recession_vs_TTC": [0.053, 0.103, 0.215, 0.166, 0.287, 0.364],
    "TTC_vs_no_information": [0.063, 0.134, 0.294, 0.261, 0.488, 0.666],
}
# Monotonicity violations (Section 5.1)
MONOTONICITY = {"global": 0.0003, "US": 0.0003, "EU": 0.0011, "2024": 0.0, "regime_model": 0.0016}
# Jafry-Schuermann mobility indices (Section 5.1)
MOBILITY = {"US": 0.160, "EU": 0.157, "global": 0.155, "2024": 0.110, "expansion": 0.137, "recession": 0.203}

# Survival-filtered example (Section 4.5)
FILTERED = {
    "roll_residual_E|eps|": 0.156597,
    "bootstrap_mid_survival": 0.865009,
    "market_mid_survival": 0.855133,
    "filtered_hazard_start": 0.068,
    "filtered_hazard_end": 0.049581,
    "crossing_time": 1.87,
    "E_psi_flat_bootstrap": 0.156597,
    "E_psi_filtered": 0.159812,
}
EXAMPLE_4_12_PSI_T = 0.0366

# Table 2 (Section 5.1): review-date straddles on a five-year bond. Columns: AW_2, then t=1 (|dPrice|, R_2, R_1, bound), then t=4 (|dPrice|, R_2, R_1).
TABLE2_COLUMNS = ["AW2", "t1_abs_dprice", "t1_R2", "t1_R1", "t1_bound", "t4_abs_dprice", "t4_R2", "t4_R1"]
TABLE2 = {
    ("US_vs_Europe", "BBB"): [0.073, 0.0004, 0.0034, 0.0034, 0.145, 0.0006, 0.0062, 0.0056],
    ("US_vs_Europe", "BB"): [0.120, 0.0015, 0.0211, 0.0191, 0.228, 0.0032, 0.0216, 0.0242],
    ("US_vs_Europe", "B"): [0.206, 0.0041, 0.0611, 0.0564, 0.366, 0.0139, 0.0554, 0.0769],
    ("Average_vs_2024", "BBB"): [0.075, 0.0012, 0.0031, 0.0029, 0.148, 0.0003, 0.0027, 0.0217],
    ("Average_vs_2024", "BB"): [0.173, 0.0025, 0.0135, 0.0164, 0.337, 0.0028, 0.0238, 0.0323],
    ("Average_vs_2024", "B"): [0.241, 0.0003, 0.0632, 0.0560, 0.436, 0.0167, 0.0372, 0.0749],
    ("PIT_recession_vs_TTC", "BBB"): [0.110, 0.0052, 0.0045, 0.0101, 0.217, 0.0011, 0.0071, 0.0088],
    ("PIT_recession_vs_TTC", "BB"): [0.211, 0.0160, 0.0247, 0.0388, 0.397, 0.0033, 0.0321, 0.0358],
    ("PIT_recession_vs_TTC", "B"): [0.330, 0.0479, 0.0743, 0.1004, 0.570, 0.0010, 0.0691, 0.0808],
}
