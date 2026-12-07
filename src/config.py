"""All experiment parameters (module-level variables only).

Each value carries its meaning, unit and source. "Not specified in the paper"
marks a choice made for the numerical illustration.
"""

SEED = 20240607  # master random seed; not specified in the paper

# ---------------------------------------------------------------- Experiment 1
EXP1_P_VALUES = [0.9, 0.7, 0.5]  # initial bond prices p in (0,1); not specified in the paper
EXP1_MC_PATHS = 400_000  # Monte Carlo draws for the bicausal coupling; not specified in the paper
EXP1_DELTA_GRID_SIZE = 25  # points of the log-spaced delta sweep (Section 3.1, eq. 3.6)
EXP1_DELTA_MIN_FRAC = 1e-4  # smallest delta as fraction of min(p, 1-p); not specified in the paper
EXP1_DELTA_MAX_FRAC = 0.5  # largest delta as fraction of min(p, 1-p) (delta < min(p,1-p) in the paper)
EXP1_ASYMPTOTIC_DELTA_T = 5.0  # time to maturity Delta after the review (years), Theorem 3.3; not specified
EXP1_ASYMPTOTIC_EPS_GRID = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]  # perturbation sizes eps, Theorem 3.3
EXP1_ZETA_BAR = 1.0  # bound of the centred shock zeta (symmetric +-1 two-point law); not specified
EXP1_ROBUST_ETAS = [0.02, 0.05, 0.1]  # adapted-ball radii eta = rho^2 (Proposition 3.5); not specified
EXP1_ROBUST_STRIKES = 21  # number of strikes k in [0,1]; not specified in the paper
EXP1_ROBUST_SUPPORT = 41  # grid size of the brute-force support for the robust-price LP; not specified
EXP1_ESTIMATOR_N = [10, 100, 1000, 10000]  # sample sizes n of Proposition 3.6
EXP1_ESTIMATOR_REPS = 2000  # independent samples per n; not specified in the paper
EXP1_TIMING_MC_PATHS = 400_000  # draws for the early/late coupling (Theorem 3.7); not specified

# ---------------------------------------------------------------- Experiment 2
EXP2_GRID_DT = 1e-3  # quadrature step for hazard integrals (years); not specified in the paper
EXP2_MC_PATHS = 4_000_000  # Monte Carlo draws for the common-shock coupling; not specified
EXP2_HORIZON = 5.0  # maturity T of the bucket (years) for the Monte Carlo check; not specified
EXP2_RANGE_L = 0.5  # intensity cap L for the range experiment; not specified in the paper
EXP2_RANGE_RANDOM_PAIRS = 20_000  # random admissible hazard pairs scanned (Theorem 4.6); not specified
EXP2_RANGE_BLOCKS = 50  # piecewise-constant blocks of the random schedules; not specified
EXP2_STAB_TRIALS = 20_000  # random perturbations for the L1 stability check (Theorem 4.7); not specified
EXP2_EXAMPLE_BETA = 0.08  # beta of Example 4.12
EXP2_EXAMPLE_C = 0.04  # c of Example 4.12
EXP2_EXAMPLE_XI = 0.0  # cumulative hazard Xi before the review, Example 4.12
EXP2_MC_CHECK_TIMES = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]  # dates t at which the coupling is checked; not specified
EXP2_MC_PAIRS = 4  # random hazard pairs (a,b) for the coupling check; not specified in the paper
EXP2_RANGE_HAZARD_PAIRS = [(0.3, 0.3), (0.5, 0.8), (0.2, 1.2), (1.0, 1.0), (1.5, 1.5)]  # (h_a,h_b) bucket-end integrals; not specified
EXP2_SHARPNESS_EPS = [1e-1, 1e-2, 1e-3, 1e-4]  # eps of the L1 sharpness example a=b=b~=0, a~=eps/T (Theorem 4.7)
EXP2_FILTER_LAMBDAS = [0.02, 0.06, 0.20]  # review-selected flat hazards Lambda (Section 4.5)
EXP2_FILTER_PROBS = [0.5, 0.3, 0.2]  # probabilities of the three Lambda values (Section 4.5)
EXP2_FILTER_BUCKET = 5.0  # length of the second bucket (years), Section 4.5

# ---------------------------------------------------------------- Rating chain (Experiments 3-5)
RATINGS = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C"]  # non-default categories ordered by credit quality (Section 5.1)
RECESSION_YEARS = [1990, 1991, 2001, 2002, 2008, 2009, 2020]  # regime = recession (Section 5.1)
SAMPLE_YEARS = 44  # 1981-2024 (Section 5.1)
REGIME_P_EXP_TO_REC = 0.111  # P(expansion -> recession) (Section 5.1)
REGIME_P_REC_TO_REC = 0.429  # P(recession -> recession) (Section 5.1)
# regime-to-long-run ratios used to build the PIT matrices (annual by-year S&P tables are not available;
# see results/RESULTS.md). Defaults: recession mean / expansion mean ratio per rating.
PIT_DEFAULT_RATIO_REC_OVER_EXP = [1.0, 1.0, 2.0, 2.5, 2.5, 2.3, 1.6]  # not specified in the paper
PIT_DOWNGRADE_SCALE_REC = 1.5  # recession mean / long-run downgrade rate; not specified in the paper
PIT_UPGRADE_SCALE_REC = 0.55  # recession mean / long-run upgrade rate; not specified in the paper
# regional / vintage stand-ins (multipliers applied to the global average matrix; not in the paper)
US_DEFAULT_MULT = 1.1
EUROPE_DEFAULT_MULT = [0.0, 0.0, 0.4, 0.5, 0.45, 0.45, 0.6]
EUROPE_DOWN_MULT = 1.2
EUROPE_UP_MULT = 1.35
VINTAGE_DEFAULT_MULT = [0.0, 0.0, 0.0, 0.5, 0.4, 1.3, 1.1]
VINTAGE_DOWN_MULT = 0.55
VINTAGE_UP_MULT = 0.55

# ---------------------------------------------------------------- Experiment 5
EXP5_MATURITIES = list(range(2, 11))  # bond maturities N (Figure 1)
EXP5_TABLE_RATINGS = ["BBB", "BB", "B"]  # rows of Table 1 / Table 2
EXP5_FIGURE_RATINGS = ["A", "BBB", "BB", "B", "CCC/C"]  # rows of Figure 1
EXP5_STRADDLE_BOND_N = 5  # bond maturity for the straddle study (Section 5.1)
EXP5_STRADDLE_DATES = [1, 4]  # straddle dates t (Section 5.1)
EXP5_MC_PATHS_SYNC = 0  # synchronous coupling is evaluated exactly (no Monte Carlo)

# ---------------------------------------------------------------- Experiments 3 and 4
K_MATURITY = 7  # bond maturity K in years with annual pins (Section 5.2)
EXP3_PATHS_PAPER = 200_000  # Monte Carlo paths (Section 5.2)
EXP3_PATHS_RUN = 200_000  # executed number of paths
CIR_KAPPA = 0.3  # mean-reversion speed (Section 5.2)
CIR_THETA = 0.03  # long-run mean (Section 5.2)
CIR_LAMBDA0 = 0.02  # initial intensity (Section 5.2)
CIR_SIGMAS = [0.04, 0.08, 0.12]  # volatilities (Section 5.2)
CIR_DT = 1.0 / 250.0  # Euler time step in years (Section 5.2)
EXP3_START_RATINGS = ["BBB", "BB", "B"]  # initial ratings of Table 3
EXP4_PATHS_PAPER = 1_000_000  # Monte Carlo paths (Section 5.3)
EXP4_PATHS_RUN = 1_000_000  # executed number of paths
EXP4_WINDOWS = [1, 2, 3, 4, 5, 6]  # liquidity windows m (Table 4)
EXP4_START_RATINGS = ["BB", "B"]  # initial ratings of Table 4
EXP4_BATCH = 100_000  # paths simulated per batch to bound memory; implementation choice
INTRA_QUAD_NODES = 400  # Gauss-Legendre nodes for the migration-time integral; implementation choice
