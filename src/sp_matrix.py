"""Rating-system matrices for Sections 5.1-5.3.

The S&P Global Ratings 2024 default and transition study (CreditPro) is proprietary and cannot be
downloaded, so the long-run global average one-year matrix below is a rounded approximation of the
published 1981-2023 global average table (percent, columns AAA..CCC/C, D, NR). The regional and vintage
systems and the regime matrices are derived from it by the multipliers in ``src.config``.
"""

from __future__ import annotations

import numpy as np

from src import config
from src import rating_chain as rc

# rows: AAA, AA, A, BBB, BB, B, CCC/C; columns: AAA, AA, A, BBB, BB, B, CCC/C, D, NR (percent)
GLOBAL_AVG_PCT = np.array([
    [87.17, 9.01, 0.52, 0.07, 0.08, 0.03, 0.05, 0.00, 3.07],
    [0.52, 87.38, 7.77, 0.40, 0.06, 0.07, 0.02, 0.02, 3.76],
    [0.03, 1.57, 88.48, 4.99, 0.28, 0.10, 0.02, 0.06, 4.47],
    [0.00, 0.09, 3.25, 86.30, 3.60, 0.45, 0.11, 0.15, 6.05],
    [0.01, 0.03, 0.12, 4.85, 78.44, 7.00, 0.45, 0.57, 8.53],
    [0.00, 0.03, 0.10, 0.22, 4.95, 74.66, 4.55, 3.45, 12.04],
    [0.00, 0.00, 0.10, 0.25, 0.60, 13.00, 43.50, 26.50, 16.05],
])


def global_average() -> np.ndarray:
    """Global average one-year matrix with withdrawn ratings redistributed proportionally (8x8)."""
    raw = GLOBAL_AVG_PCT[:, [0, 1, 2, 3, 4, 5, 6, 7, 8]] / 100.0
    P = rc.remove_withdrawn(raw)
    rc.validate_chain(P)
    return P


def us_average(P: np.ndarray) -> np.ndarray:
    """U.S. stand-in system: global matrix with default probabilities scaled by ``US_DEFAULT_MULT``."""
    return rc.reweight_matrix(P, config.US_DEFAULT_MULT)


def europe_average(P: np.ndarray) -> np.ndarray:
    """European stand-in system (lower defaults, slightly different migration intensity)."""
    return rc.reweight_matrix(P, config.EUROPE_DEFAULT_MULT, config.EUROPE_DOWN_MULT, config.EUROPE_UP_MULT)


def vintage_2024(P: np.ndarray) -> np.ndarray:
    """2024-vintage stand-in: no one-year defaults from A and above, more upgrades."""
    return rc.reweight_matrix(P, config.VINTAGE_DEFAULT_MULT, config.VINTAGE_DOWN_MULT, config.VINTAGE_UP_MULT)


def regimes(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(expansion, recession) matrices of the PIT model."""
    return rc.regime_matrices(P)
