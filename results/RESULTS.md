# Results

Paper: Luca Di Persio and Francesco Mattesini, *Adapted Wasserstein Distance for Credit Risk: Rating Information and Model-Transfer Hedging*, arXiv:2611.18677v2 [q-fin.RM], 2026.

All numbers below come from the files saved in this directory by `bash reproduce.sh` (about 2 minutes). Verdict rule: *reproduced* if within 10% of the paper's value (same sign), *partially reproduced* if within 50%, *not reproduced* otherwise. Per-metric values are in `paper_comparison.csv`, counts in `paper_comparison_summary.csv`.

## Summary of verdicts

| experiment   |   not reproduced |   partially reproduced |   reproduced |
|:-------------|-----------------:|-----------------------:|-------------:|
| exp2         |                0 |                      0 |            9 |
| exp3         |                0 |                      9 |           27 |
| exp4         |                1 |                     11 |           42 |
| exp5         |               10 |                     52 |           51 |

Experiments 1 and 2 (identities and closed forms) are exact; Experiments 3-5 depend on the one-year transition matrices, which are approximations (see Deviations), so their agreement with the paper is approximate by construction.

## Experiment 1: adapted vs ordinary Wasserstein distances for rating-review information structures

Files: `exp1_coupling_and_bounds.csv`, `exp1_scaling.csv`, `exp1_asymptotics.csv`, `exp1_timing.csv`, `exp1_robust_calls.csv`, `exp1_estimator.csv`, `exp1_scale_separation.png`, `exp1_estimator_error.png`.

- Theorem 1.1 / 3.1 (a): over 12 test laws (p in 0.9, 0.7, 0.5; two-point, uniform, rescaled Beta, asymmetric three-point), the Monte Carlo disagreement probability under the explicit bicausal coupling equals E|Q-p| within 2.9 standard errors at most. Reproduced.
- (b) The linear program over path couplings gives E|Q-p|^2 <= W_2^2 <= 2E|Q-p|^2 in all 12 cases, with equality in the upper bound in all 12 (all have |Q-p| <= 1/2). Reproduced.
- (c) For the symmetric two-point law, AW_2 = sqrt(delta) and W_2 = sqrt(2) delta, ratio (2 delta)^(-1/2), to machine precision (`exp1_scaling.csv`, `exp1_scale_separation.png`). Reproduced.
- (d) Theorem 3.3: the remainders of both expansions, divided by eps^2, stay bounded (largest absolute value 3.4 for AW_2^2 and 4.8 for W_2 across p = 0.5, 0.7, 0.9; `exp1_asymptotics.csv`), consistent with O(eps^2). Reproduced.
- (e) AW_2^2(P^E, P^L) = E|Q - Q~|: simulated bicausal cost agrees within 1.9 standard errors; the sandwich E|Q-p| <= E|Q-Q~| <= 2E|Q-p| holds in every case. Reproduced.
- (f) Proposition 3.5: the closed-form robust call price equals the numerical supremum (linear program over finitely supported laws) and the value at the three-point law mu*_eta to 1.5e-15. Reproduced.
- (g) Proposition 3.6: the calibrated estimator keeps the calibration exactly (gap 8e-16), and the mean absolute error is below 1/sqrt(n) for n in 10, 100, 1000, 10000; the largest ratio error/bound is 0.17.

|   p | law                  |     n |   mean_abs_error |   bound |   max_calibration_gap | below_bound   |
|----:|:---------------------|------:|-----------------:|--------:|----------------------:|:--------------|
| 0.9 | two_point(delta=a)   |    10 |          0.00758 | 0.31623 |                     0 | True          |
| 0.9 | two_point(delta=a)   |   100 |          0.00157 | 0.1     |                     0 | True          |
| 0.9 | two_point(delta=a)   |  1000 |          0.0004  | 0.03162 |                     0 | True          |
| 0.9 | two_point(delta=a)   | 10000 |          0.00012 | 0.01    |                     0 | True          |
| 0.9 | uniform[p-a,p+a]     |    10 |          0.00455 | 0.31623 |                     0 | True          |
| 0.9 | uniform[p-a,p+a]     |   100 |          0.00133 | 0.1     |                     0 | True          |
| 0.9 | uniform[p-a,p+a]     |  1000 |          0.00042 | 0.03162 |                     0 | True          |
| 0.9 | uniform[p-a,p+a]     | 10000 |          0.00013 | 0.01    |                     0 | True          |
| 0.9 | beta(2,5) rescaled   |    10 |          0.00547 | 0.31623 |                     0 | True          |
| 0.9 | beta(2,5) rescaled   |   100 |          0.0018  | 0.1     |                     0 | True          |
| 0.9 | beta(2,5) rescaled   |  1000 |          0.00054 | 0.03162 |                     0 | True          |
| 0.9 | beta(2,5) rescaled   | 10000 |          0.00018 | 0.01    |                     0 | True          |
| 0.9 | three_point{p-a,p,1} |    10 |          0.01041 | 0.31623 |                     0 | True          |
| 0.9 | three_point{p-a,p,1} |   100 |          0.00357 | 0.1     |                     0 | True          |
| 0.9 | three_point{p-a,p,1} |  1000 |          0.0012  | 0.03162 |                     0 | True          |
| 0.9 | three_point{p-a,p,1} | 10000 |          0.00039 | 0.01    |                     0 | True          |
| 0.7 | two_point(delta=a)   |    10 |          0.02411 | 0.31623 |                     0 | True          |
| 0.7 | two_point(delta=a)   |   100 |          0.00538 | 0.1     |                     0 | True          |
| 0.7 | two_point(delta=a)   |  1000 |          0.00147 | 0.03162 |                     0 | True          |
| 0.7 | two_point(delta=a)   | 10000 |          0.00044 | 0.01    |                     0 | True          |
| 0.7 | uniform[p-a,p+a]     |    10 |          0.01391 | 0.31623 |                     0 | True          |
| 0.7 | uniform[p-a,p+a]     |   100 |          0.00401 | 0.1     |                     0 | True          |
| 0.7 | uniform[p-a,p+a]     |  1000 |          0.00121 | 0.03162 |                     0 | True          |
| 0.7 | uniform[p-a,p+a]     | 10000 |          0.00037 | 0.01    |                     0 | True          |
| 0.7 | beta(2,5) rescaled   |    10 |          0.01673 | 0.31623 |                     0 | True          |
| 0.7 | beta(2,5) rescaled   |   100 |          0.00529 | 0.1     |                     0 | True          |
| 0.7 | beta(2,5) rescaled   |  1000 |          0.00164 | 0.03162 |                     0 | True          |
| 0.7 | beta(2,5) rescaled   | 10000 |          0.00052 | 0.01    |                     0 | True          |
| 0.7 | three_point{p-a,p,1} |    10 |          0.0287  | 0.31623 |                     0 | True          |
| 0.7 | three_point{p-a,p,1} |   100 |          0.01038 | 0.1     |                     0 | True          |
| 0.7 | three_point{p-a,p,1} |  1000 |          0.00339 | 0.03162 |                     0 | True          |
| 0.7 | three_point{p-a,p,1} | 10000 |          0.00107 | 0.01    |                     0 | True          |
| 0.5 | two_point(delta=a)   |    10 |          0.04671 | 0.31623 |                     0 | True          |
| 0.5 | two_point(delta=a)   |   100 |          0.01162 | 0.1     |                     0 | True          |
| 0.5 | two_point(delta=a)   |  1000 |          0.0034  | 0.03162 |                     0 | True          |
| 0.5 | two_point(delta=a)   | 10000 |          0.00102 | 0.01    |                     0 | True          |
| 0.5 | uniform[p-a,p+a]     |    10 |          0.02518 | 0.31623 |                     0 | True          |
| 0.5 | uniform[p-a,p+a]     |   100 |          0.007   | 0.1     |                     0 | True          |
| 0.5 | uniform[p-a,p+a]     |  1000 |          0.00212 | 0.03162 |                     0 | True          |
| 0.5 | uniform[p-a,p+a]     | 10000 |          0.00066 | 0.01    |                     0 | True          |
| 0.5 | beta(2,5) rescaled   |    10 |          0.02816 | 0.31623 |                     0 | True          |
| 0.5 | beta(2,5) rescaled   |   100 |          0.00868 | 0.1     |                     0 | True          |
| 0.5 | beta(2,5) rescaled   |  1000 |          0.00281 | 0.03162 |                     0 | True          |
| 0.5 | beta(2,5) rescaled   | 10000 |          0.00087 | 0.01    |                     0 | True          |
| 0.5 | three_point{p-a,p,1} |    10 |          0.04255 | 0.31623 |                     0 | True          |
| 0.5 | three_point{p-a,p,1} |   100 |          0.01554 | 0.1     |                     0 | True          |
| 0.5 | three_point{p-a,p,1} |  1000 |          0.00531 | 0.03162 |                     0 | True          |
| 0.5 | three_point{p-a,p,1} | 10000 |          0.00163 | 0.01    |                     0 | True          |

## Experiment 2: adapted default mismatch Psi between Cox bonds

Files: `exp2_coupling.csv`, `exp2_range.csv`, `exp2_range.png`, `exp2_stability.csv`, `exp2_example_4_12.csv`, `exp2_filtered.csv`.

- Common-shock coupling: the simulated disagreement probability matches Psi_t(a,b) at all tested times (largest |z| = 1.44); the closed-form identity Psi = Frechet + slack holds to 2.6e-16; the Frechet lower bound holds.
- Sharp range under calibration: random admissible schedules stay inside the bounds (4.13)-(4.14), and the two extremal schedules attain them (`exp2_range.csv`, `exp2_range.png`).
- L^1 stability (4.16) holds on random perturbations and the sharpness example approaches ratio 1 (`exp2_stability.csv`).
- Example 4.12 and the survival-filtered model (Section 4.5), compared with the paper:

| metric                                   |    ours |   paper | verdict    |
|:-----------------------------------------|--------:|--------:|:-----------|
| filtered example: roll_residual_E|eps|   | 0.1566  | 0.1566  | reproduced |
| filtered example: bootstrap_mid_survival | 0.865   | 0.865   | reproduced |
| filtered example: market_mid_survival    | 0.8551  | 0.8551  | reproduced |
| filtered example: filtered_hazard_start  | 0.068   | 0.068   | reproduced |
| filtered example: filtered_hazard_end    | 0.04958 | 0.04958 | reproduced |
| filtered example: crossing_time          | 1.869   | 1.87    | reproduced |
| filtered example: E_psi_flat_bootstrap   | 0.1566  | 0.1566  | reproduced |
| filtered example: E_psi_filtered         | 0.1598  | 0.1598  | reproduced |
| Example 4.12 Psi_T (closed form)         | 0.03656 | 0.0366  | reproduced |

## Experiment 3: rolling bootstrap hedge (Section 5.2, Table 3, Figure 2)

Files: `exp3_table3.csv`, `exp3_buckets.csv`, `exp3_mc_checks.csv`, `exp3_figure2.png`. Configuration: 2e5 paths for the intra-year and CIR models, exact kernel recursions for the review model; Euler step 1/250 for CIR.

| metric                                         |    ours |   paper | verdict              |
|:-----------------------------------------------|--------:|--------:|:---------------------|
| Table 3 Reviews at pins BBB sum_E_abs_eps      | 0.02507 |  0.0212 | partially reproduced |
| Table 3 Reviews at pins BBB frechet            | 0.02507 |  0.0212 | partially reproduced |
| Table 3 Reviews at pins BBB adapted            | 0.02507 |  0.0212 | partially reproduced |
| Table 3 Reviews at pins BBB ratio              | 1       |  1      | reproduced           |
| Table 3 Reviews at pins BB sum_E_abs_eps       | 0.09944 |  0.0903 | partially reproduced |
| Table 3 Reviews at pins BB frechet             | 0.09944 |  0.0903 | partially reproduced |
| Table 3 Reviews at pins BB adapted             | 0.09944 |  0.0903 | partially reproduced |
| Table 3 Reviews at pins BB ratio               | 1       |  1      | reproduced           |
| Table 3 Reviews at pins B sum_E_abs_eps        | 0.1819  |  0.1962 | reproduced           |
| Table 3 Reviews at pins B frechet              | 0.1819  |  0.1962 | reproduced           |
| Table 3 Reviews at pins B adapted              | 0.1819  |  0.1962 | reproduced           |
| Table 3 Reviews at pins B ratio                | 1       |  1      | reproduced           |
| Table 3 Intra-year migration BBB sum_E_abs_eps | 0.02521 |  0.0214 | partially reproduced |
| Table 3 Intra-year migration BBB frechet       | 0.02802 |  0.0237 | partially reproduced |
| Table 3 Intra-year migration BBB adapted       | 0.02826 |  0.0239 | partially reproduced |
| Table 3 Intra-year migration BBB ratio         | 0.892   |  0.89   | reproduced           |
| Table 3 Intra-year migration BB sum_E_abs_eps  | 0.0948  |  0.0863 | reproduced           |
| Table 3 Intra-year migration BB frechet        | 0.105   |  0.0959 | reproduced           |
| Table 3 Intra-year migration BB adapted        | 0.1076  |  0.0979 | reproduced           |
| Table 3 Intra-year migration BB ratio          | 0.8814  |  0.88   | reproduced           |
| Table 3 Intra-year migration B sum_E_abs_eps   | 0.136   |  0.1467 | reproduced           |
| Table 3 Intra-year migration B frechet         | 0.1818  |  0.1948 | reproduced           |
| Table 3 Intra-year migration B adapted         | 0.1854  |  0.1993 | reproduced           |
| Table 3 Intra-year migration B ratio           | 0.7334  |  0.74   | reproduced           |
| Table 3 CIR, sigma = 0.04 - sum_E_abs_eps      | 0.02473 |  0.0247 | reproduced           |
| Table 3 CIR, sigma = 0.04 - frechet            | 0.02811 |  0.0281 | reproduced           |
| Table 3 CIR, sigma = 0.04 - adapted            | 0.0299  |  0.0299 | reproduced           |
| Table 3 CIR, sigma = 0.04 - ratio              | 0.827   |  0.83   | reproduced           |
| Table 3 CIR, sigma = 0.08 - sum_E_abs_eps      | 0.04808 |  0.0481 | reproduced           |
| Table 3 CIR, sigma = 0.08 - frechet            | 0.05472 |  0.0547 | reproduced           |
| Table 3 CIR, sigma = 0.08 - adapted            | 0.05816 |  0.0582 | reproduced           |
| Table 3 CIR, sigma = 0.08 - ratio              | 0.8266  |  0.83   | reproduced           |
| Table 3 CIR, sigma = 0.12 - sum_E_abs_eps      | 0.0689  |  0.0689 | reproduced           |
| Table 3 CIR, sigma = 0.12 - frechet            | 0.07845 |  0.0785 | reproduced           |
| Table 3 CIR, sigma = 0.12 - adapted            | 0.08341 |  0.0835 | reproduced           |
| Table 3 CIR, sigma = 0.12 - ratio              | 0.826   |  0.83   | reproduced           |

- Equality case of Theorem 4.11(iii): sum E|eps_k| = Frechet bound = adapted bound for the review model (ratio 1.00 for all three start ratings). Reproduced.
- Intra-year migration: the ratios 0.892, 0.881, 0.733 match the paper's 0.89, 0.88, 0.74; the within-bucket (conditional Jensen) slack dominates the crossing slack in every bucket (`exp3_buckets.csv`, BB start: e.g. bucket (1,2] realised 0.0067, within-bucket slack 0.0026, crossing slack 0.0003; paper 0.0059 / 0.0023 / 0.0003).
- CIR: all three volatilities reproduce the paper's bounds to three digits, and the ratio is about 0.83 independently of sigma.
- The absolute levels for the rating-driven models differ from the paper by up to 18% (BBB) because the transition matrix is an approximation; the review-model levels are 0.0251 / 0.0994 / 0.1819 against 0.0212 / 0.0903 / 0.1962.
- The total cash residual is right-skewed (`exp3_figure2.png`).
- Cumulative default probabilities of the review model from BB at 1, 5 and 7 years: 0.62%, 6.36%, 10.33% exact (Monte Carlo 0.60%, 6.38%, 10.36%), against 0.62%, 5.94%, 9.62% in the paper; the 5- and 7-year values are 7% above the paper's, consistent with the approximate matrix.
- Total cash residual for the intra-year BB start: expected absolute value 0.0844, below the bucket-wise sum 0.0949, as in the paper (0.078 vs 0.086), with levels about 9% higher; skewness 4.0 (review: 4.3). Mean signed residuals are 1.1e-4 (intra-year) and 3.7e-4 (review) with standard errors of 3e-4, i.e. zero within Monte Carlo error.

## Experiment 4: hedging with a liquidity window (Section 5.3, Table 4, Krylov analysis)

Files: `exp4_table4.csv`, `exp4_krylov.csv`. Configuration: 1e6 paths for the total-cash distributions, exact kernel recursions otherwise.

Krylov singular values of [1, K 1, ..., K^6 1], review model:

| metric                           |      ours |   paper | verdict              |
|:---------------------------------|----------:|--------:|:---------------------|
| Krylov singular value 1 (review) | 6.437     | 6.45    | reproduced           |
| Krylov singular value 2 (review) | 0.6141    | 0.61    | reproduced           |
| Krylov singular value 3 (review) | 0.09329   | 0.091   | reproduced           |
| Krylov singular value 4 (review) | 0.004934  | 0.0043  | partially reproduced |
| Krylov singular value 5 (review) | 0.0001067 | 8.1e-05 | partially reproduced |
| Krylov singular value 6 (review) | 1.311e-06 | 9e-07   | reproduced           |
| Krylov singular value 7 (review) | 1.033e-08 | 6e-09   | reproduced           |

The intra-year model gives singular values 6.45, 0.57, 0.085, 4.5e-3, 1.0e-4, 1.2e-6, 9.5e-9 (`exp4_krylov.csv`).

Table 4 and the review-model comparison (start BB and B, m = 1..6):

| metric                                    |      ours |   paper | verdict              |
|:------------------------------------------|----------:|--------:|:---------------------|
| Table 4 intra BB m=1 sum_E_abs_eps        | 0.0948    |  0.0866 | reproduced           |
| Table 4 intra BB m=2 sum_E_abs_eps        | 0.06666   |  0.0612 | reproduced           |
| Table 4 intra BB m=3 sum_E_abs_eps        | 0.04288   |  0.0396 | reproduced           |
| Table 4 intra BB m=4 sum_E_abs_eps        | 0.0246    |  0.0229 | reproduced           |
| Table 4 intra BB m=5 sum_E_abs_eps        | 0.01173   |  0.011  | reproduced           |
| Table 4 intra BB m=6 sum_E_abs_eps        | 0.00373   |  0.0035 | reproduced           |
| Table 4 intra BB m=1 sum_E_abs_delta      | 0.1049    |  0.0965 | reproduced           |
| Table 4 intra BB m=2 sum_E_abs_delta      | 0.09575   |  0.0882 | reproduced           |
| Table 4 intra BB m=3 sum_E_abs_delta      | 0.08182   |  0.0756 | reproduced           |
| Table 4 intra BB m=4 sum_E_abs_delta      | 0.0644    |  0.0598 | reproduced           |
| Table 4 intra BB m=5 sum_E_abs_delta      | 0.04462   |  0.0415 | reproduced           |
| Table 4 intra BB m=6 sum_E_abs_delta      | 0.02294   |  0.0214 | reproduced           |
| Table 4 intra BB m=1 bootstrap_total_cash | 0.08438   |  0.0783 | reproduced           |
| Table 4 intra BB m=2 bootstrap_total_cash | 0.05994   |  0.0556 | reproduced           |
| Table 4 intra BB m=3 bootstrap_total_cash | 0.03972   |  0.037  | reproduced           |
| Table 4 intra BB m=4 bootstrap_total_cash | 0.02346   |  0.0219 | reproduced           |
| Table 4 intra BB m=5 bootstrap_total_cash | 0.01146   |  0.0108 | reproduced           |
| Table 4 intra BB m=6 bootstrap_total_cash | 0.003726  |  0.0035 | reproduced           |
| Table 4 intra BB m=1 market_total_cash    | 0.08462   |  0.0786 | reproduced           |
| Table 4 intra BB m=2 market_total_cash    | 0.02952   |  0.0294 | reproduced           |
| Table 4 intra BB m=3 market_total_cash    | 0.004162  |  0.0035 | partially reproduced |
| Table 4 intra BB m=4 market_total_cash    | 7.527e-06 |  0      | reproduced           |
| Table 4 intra BB m=5 market_total_cash    | 4.576e-08 |  0      | reproduced           |
| Table 4 intra BB m=6 market_total_cash    | 7.269e-09 |  0      | reproduced           |
| Table 4 intra B m=2 sum_E_abs_eps         | 0.06362   |  0.0659 | reproduced           |
| Table 4 intra B m=3 sum_E_abs_eps         | 0.0367    |  0.0335 | reproduced           |
| Table 4 intra B m=4 sum_E_abs_eps         | 0.02183   |  0.0195 | partially reproduced |
| Table 4 intra B m=5 sum_E_abs_eps         | 0.01084   |  0.0097 | partially reproduced |
| Table 4 intra B m=6 sum_E_abs_eps         | 0.003605  |  0.0033 | reproduced           |
| Table 4 intra B m=1 bootstrap_total_cash  | 0.1255    |  0.1335 | reproduced           |
| Table 4 intra B m=2 bootstrap_total_cash  | 0.05812   |  0.0626 | reproduced           |
| Table 4 intra B m=3 bootstrap_total_cash  | 0.0355    |  0.032  | partially reproduced |
| Table 4 intra B m=4 bootstrap_total_cash  | 0.02107   |  0.019  | partially reproduced |
| Table 4 intra B m=5 bootstrap_total_cash  | 0.01059   |  0.0096 | partially reproduced |
| Table 4 intra B m=6 bootstrap_total_cash  | 0.003599  |  0.0032 | partially reproduced |
| Table 4 intra B m=1 market_total_cash     | 0.1258    |  0.1339 | reproduced           |
| Table 4 intra B m=2 market_total_cash     | 0.03491   |  0.0311 | partially reproduced |
| Table 4 intra B m=3 market_total_cash     | 0.0005358 |  0.0003 | not reproduced       |
| Table 4 intra B m=4 market_total_cash     | 2.968e-06 |  0      | reproduced           |
| Table 4 intra B m=5 market_total_cash     | 1.388e-06 |  0      | reproduced           |
| Table 4 intra B m=6 market_total_cash     | 9.516e-09 |  0      | reproduced           |
| Review BB m=1 bootstrap_total_cash        | 0.08895   |  0.0825 | reproduced           |
| Review BB m=2 bootstrap_total_cash        | 0.06352   |  0.0588 | reproduced           |
| Review BB m=3 bootstrap_total_cash        | 0.04265   |  0.0395 | reproduced           |
| Review BB m=1 market_total_cash           | 0.08922   |  0.0827 | reproduced           |
| Review BB m=2 market_total_cash           | 0.03701   |  0.0357 | reproduced           |
| Review BB m=3 market_total_cash           | 0.004356  |  0.0036 | partially reproduced |

Qualitative conclusions confirmed: with one instrument the two desks are nearly identical; the market desk halves the error at m = 2, reduces it by an order of magnitude at m = 3 and is exact to four digits from m = 4; the bootstrap desk roughly halves its error per additional year. The one metric not reproduced (market desk, start B, m = 3: 0.00054 against 0.0003) is a difference of 2e-4 in absolute terms.

## Experiment 5: adapted Wasserstein distances between calibrated rating systems (Section 5.1, Tables 1-2, Figure 1)

Files: `exp5_table1.csv`, `exp5_table2.csv`, `exp5_distances.csv`, `exp5_dp_vs_sync.csv`, `exp5_diagnostics.csv`, `exp5_figure1.png`.

Table 1 (AW_2, N = 2 and N = 10):

| metric                                |    ours |   paper | verdict              |
|:--------------------------------------|--------:|--------:|:---------------------|
| Table 1 US_vs_Europe N2_BBB           | 0.01947 |   0.033 | partially reproduced |
| Table 1 US_vs_Europe N2_BB            | 0.0464  |   0.044 | reproduced           |
| Table 1 US_vs_Europe N2_B             | 0.1089  |   0.125 | partially reproduced |
| Table 1 US_vs_Europe N10_BBB          | 0.1065  |   0.135 | partially reproduced |
| Table 1 US_vs_Europe N10_BB           | 0.1879  |   0.2   | reproduced           |
| Table 1 US_vs_Europe N10_B            | 0.2275  |   0.246 | reproduced           |
| Table 1 Average_vs_2024 N2_BBB        | 0.02722 |   0.027 | reproduced           |
| Table 1 Average_vs_2024 N2_BB         | 0.08074 |   0.068 | partially reproduced |
| Table 1 Average_vs_2024 N2_B          | 0.1114  |   0.128 | partially reproduced |
| Table 1 Average_vs_2024 N10_BBB       | 0.159   |   0.157 | reproduced           |
| Table 1 Average_vs_2024 N10_BB        | 0.3027  |   0.291 | reproduced           |
| Table 1 Average_vs_2024 N10_B         | 0.301   |   0.306 | reproduced           |
| Table 1 PIT_expansion_vs_TTC N2_BBB   | 0.02132 |   0.029 | partially reproduced |
| Table 1 PIT_expansion_vs_TTC N2_BB    | 0.04417 |   0.056 | partially reproduced |
| Table 1 PIT_expansion_vs_TTC N2_B     | 0.09443 |   0.106 | partially reproduced |
| Table 1 PIT_expansion_vs_TTC N10_BBB  | 0.1139  |   0.129 | partially reproduced |
| Table 1 PIT_expansion_vs_TTC N10_BB   | 0.2002  |   0.22  | reproduced           |
| Table 1 PIT_expansion_vs_TTC N10_B    | 0.2528  |   0.277 | reproduced           |
| Table 1 PIT_recession_vs_TTC N2_BBB   | 0.04156 |   0.053 | partially reproduced |
| Table 1 PIT_recession_vs_TTC N2_BB    | 0.08594 |   0.103 | partially reproduced |
| Table 1 PIT_recession_vs_TTC N2_B     | 0.1872  |   0.215 | partially reproduced |
| Table 1 PIT_recession_vs_TTC N10_BBB  | 0.1502  |   0.166 | reproduced           |
| Table 1 PIT_recession_vs_TTC N10_BB   | 0.2669  |   0.287 | reproduced           |
| Table 1 PIT_recession_vs_TTC N10_B    | 0.3407  |   0.364 | reproduced           |
| Table 1 TTC_vs_no_information N2_BBB  | 0.06655 |   0.063 | reproduced           |
| Table 1 TTC_vs_no_information N2_BB   | 0.1369  |   0.134 | reproduced           |
| Table 1 TTC_vs_no_information N2_B    | 0.308   |   0.294 | reproduced           |
| Table 1 TTC_vs_no_information N10_BBB | 0.2781  |   0.261 | reproduced           |
| Table 1 TTC_vs_no_information N10_BB  | 0.5003  |   0.488 | reproduced           |
| Table 1 TTC_vs_no_information N10_B   | 0.6713  |   0.666 | reproduced           |

Dynamic programme vs synchronous coupling (maximal relative difference over ratings A..CCC/C and N = 2..10): see `exp5_dp_vs_sync.csv`: regional 2.3e-4 (paper bound 5e-5), vintage 9.5e-8 (6e-11), cycle 2.6e-6 and 9.5e-6 (6.4e-4). The two methods agree to small relative differences; the paper's bounds are met only in the cycle comparison. Default-column scaling factors for the European system lie between 1.86 and 2.57 (paper: about 1.4 to 3).

Monotonicity diagnostics and mobility indices:

| metric                              |      ours |   paper | verdict              |
|:------------------------------------|----------:|--------:|:---------------------|
| monotonicity violation global       | 0.0001901 |  0.0003 | partially reproduced |
| monotonicity violation US           | 0.0001901 |  0.0003 | partially reproduced |
| monotonicity violation EU           | 0.0003696 |  0.0011 | not reproduced       |
| monotonicity violation 2024         | 0.0001694 |  0      | reproduced           |
| monotonicity violation regime_model | 0.0002542 |  0.0016 | not reproduced       |
| mobility index US                   | 0.1678    |  0.16   | reproduced           |
| mobility index EU                   | 0.1622    |  0.157  | reproduced           |
| mobility index global               | 0.1616    |  0.155  | reproduced           |
| mobility index 2024                 | 0.1236    |  0.11   | partially reproduced |
| mobility index expansion            | 0.153     |  0.137  | partially reproduced |
| mobility index recession            | 0.2096    |  0.203  | reproduced           |

Table 2 (review-date straddles on a five-year bond): verdict counts by column, from `paper_comparison.csv`; the full values are in `exp5_table2.csv`.

| kind          |   not reproduced |   partially reproduced |   reproduced |
|:--------------|-----------------:|-----------------------:|-------------:|
| AW2           |                0 |                      4 |            5 |
| t1_R1         |                0 |                      5 |            4 |
| t1_R2         |                0 |                      3 |            6 |
| t1_abs_dprice |                3 |                      6 |            0 |
| t1_bound      |                0 |                      4 |            5 |
| t4_R1         |                1 |                      5 |            3 |
| t4_R2         |                1 |                      4 |            4 |
| t4_abs_dprice |                3 |                      5 |            1 |

The qualitative findings hold: price differences are small compared with the bound sqrt(t) AW_2; the bound at t = 1 has the right order, at t = 4 it exceeds 20 in the cases shown in `exp5_table2.csv` and is uninformative (L_H of order 3e2 to 7e2 in the regional case); hedge transfer changes the hedging error by much more than it changes the price in several cases.

## Deviations from the paper

- **Data.** The paper uses the proprietary S&P CreditPro matrices (global, U.S., Europe, 2024 vintage, annual default and migration rates). They are not available, so the long-run global average one-year matrix is a hand-entered rounded approximation of the published S&P global average, with withdrawn ratings removed by proportional redistribution as in the paper. All numbers of Experiments 3-5 that depend on it inherit this approximation; the review-model Table 3 levels (up to 18% above the paper for BBB) are the visible consequence. The cause of the remaining level differences was not isolated beyond this, since the exact matrix is unavailable.
- **Regional and vintage systems.** The U.S., European and 2024 matrices are constructed from the global matrix by multiplying default, downgrade and upgrade probabilities (multipliers in `src/config.py`, rows renormalised). The paper does not give these. The European and vintage multipliers were chosen by comparing the resulting Table 1 distances and mobility indices with the paper's values, so the Table 1 rows for U.S. vs Europe and Average vs 2024 are fitted, not independent confirmations. Vintage down/up multipliers of 0.45 were tried and rejected because BBB at N = 10 could then not be calibrated by default scaling. The monotonicity violations of the European and regime systems come out smaller than reported (0.00037 vs 0.0011; 0.00025 vs 0.0016) because the stand-in matrices lack the small top-category jumps into CCC/C that the paper identifies as the cause.
- **Point-in-time regime model.** Annual by-year S&P rates are not available. The expansion and recession matrices are built from the average matrix with recession/expansion default-rate ratios and upgrade/downgrade scalings listed in `src/config.py` (not specified in the paper); the regime chain uses the paper's transition probabilities (0.111, 0.429). The paper does not state the initial regime distribution; the stationary distribution of this chain is used.
- **Straddle hedge (Table 2).** The paper does not spell out the numerical procedure of the variance-optimal hedge; a per-state quadratic hedge with linear interpolation on the price grid of system 2 is used. Table 2 results are partly off (8 metrics not reproduced, mainly the price differences, which are of order 1e-3 and sensitive to the matrices).
- **Intra-year migration.** One migration per year at a Uniform(0,1) time; the survival-weighted kernel is evaluated by exact Gauss-Legendre integration over the migration time instead of simulation.
- **Experiment 1 and 2 settings.** The paper does not specify the posterior laws, values of p, sample sizes or time grids; the values chosen are listed in `src/config.py`.
- **Monte Carlo seeds and size.** Full paper sizes are used (2e5 paths in Experiment 3, 1e6 in Experiment 4); `--full` selects them and the same commands are in `reproduce.sh`.

## Not reproduced

- Exact S&P-based values of Tables 1-3 and the monotonicity violations of the European and regime systems (see Deviations): the proprietary matrices are unavailable.
- The paper's Table 2 entries listed as "not reproduced" in `paper_comparison.csv` (Average vs 2024 price differences and four-year hedge errors, and the four-year price difference for PIT recession vs TTC with start B).
- The paper's Figure 2 density estimation method is not specified; `exp3_figure2.png` uses a histogram density on a logarithmic scale.
