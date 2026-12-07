#!/usr/bin/env bash
# Runs the tests and every experiment in the paper configuration, then the comparison with the paper.
set -e
python -m pytest -q -m "not market_data"
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3 --full
python -m exp.exp4 --full
python -m exp.exp5
python -m exp.compare
