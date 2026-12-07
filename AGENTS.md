# Guide for coding agents

Implements the numerical results of Di Persio & Mattesini, "Adapted Wasserstein Distance for Credit Risk: Rating Information and Model-Transfer Hedging" (arXiv:2611.18677v2).

## Layout
- `src/` flat library modules; `src/config.py` has all parameters as module-level variables (full paper values and executed values side by side where they differ; `--full` selects paper values).
- `data/generate_synthetic.py` synthetic rating systems; no market data and no API keys are needed.
- `exp/exp1.py` ... `exp/exp5.py` experiments, `exp/compare.py` builds `results/paper_comparison*.csv` from `src/paper_reference.py`.
- `tests/` pytest tests; `results/` aggregate CSV tables, PNG figures, `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest -m "not market_data"`
- Experiments: `python -m exp.exp1`, `exp2`, `exp3 --full`, `exp4 --full`, `exp5`, `exp.compare`; or `bash reproduce.sh`.

## Conventions
- Parameters only in `src/config.py`; no `sys.path` edits; run from the repository root.
- Never commit time series, caches or `.html` plots; results hold only aggregate tables and static images.
- If market data is ever added, load it only through `data/data_loader.py` with keys in an uncommitted `.env`.
- Experiment commands overwrite `results/` files; numbers and verdicts in `results/RESULTS.md` must be checked against the new files and updated by hand.
