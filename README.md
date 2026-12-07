# Adapted Wasserstein Distance for Credit Risk: Rating Information and Model-Transfer Hedging

Paper: Luca Di Persio and Francesco Mattesini, *Adapted Wasserstein Distance for Credit Risk: Rating Information and Model-Transfer Hedging*, arXiv:2611.18677v2 [q-fin.RM], 2026.

This repository replicates the numerical results of the paper: discrete-time adapted vs ordinary Wasserstein distances for rating reviews (Section 3), the adapted default mismatch between Cox bonds (Section 4), the rolling bootstrap hedge Monte Carlo study (Section 5.2), hedging with a liquidity window of m bonds (Section 5.3) and the adapted distances between S&P-based rating systems (Section 5.1, Tables 1-2).

No market data is used. The S&P CreditPro matrices are proprietary, so the one-year transition matrices are hand-built approximations (see `results/RESULTS.md`); all other inputs are synthetic or defined by the paper.

## Layout

- `src/` library modules (`config.py` holds every parameter): information structures (`info_structures.py`), Cox mismatch (`cox_mismatch.py`), rating chains (`rating_chain.py`), adapted distance DP and synchronous coupling (`adapted_distance.py`), straddle hedging (`straddle.py`), rolling hedge and window desks (`rating_hedge.py`), CIR simulation (`cir.py`), paper values for comparison (`paper_reference.py`).
- `data/generate_synthetic.py` builds the synthetic rating systems (regional, vintage, regime matrices).
- `exp/` experiment scripts, `tests/` pytest tests, `results/` aggregate tables, static figures and `RESULTS.md`.

## Usage

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"
python -m exp.exp1            # Section 3 identities, asymptotics, robust calls, estimator
python -m exp.exp2            # Section 4 default mismatch, range, stability, survival-filtered model
python -m exp.exp3 --full     # Section 5.2, Table 3, Figure 2 (2e5 paths)
python -m exp.exp4 --full     # Section 5.3, Table 4, Krylov analysis (1e6 paths)
python -m exp.exp5            # Section 5.1, Tables 1-2, Figure 1
python -m exp.compare         # comparison with the paper's reported values
bash reproduce.sh             # all of the above (about 2 minutes)
```

Experiment commands overwrite the files in `results/`.
