"""Tests of the rating-chain, adapted-distance, straddle and rolling-hedge components (Sections 4.4-4.6, 5)."""

import numpy as np
import pytest

from data import generate_synthetic as gs
from src import adapted_distance as ad
from src import rating_chain as rc
from src import rating_hedge as rh
from src import straddle as sd


@pytest.fixture(scope="module")
def P() -> np.ndarray:
    return gs.global_average()


def _alive(m: int) -> np.ndarray:
    a = np.ones(m, dtype=bool)
    a[-1] = False
    return a


def test_matrix_is_stochastic_with_absorbing_default(P):
    assert np.allclose(P.sum(axis=1), 1.0)
    assert P[-1, -1] == 1.0 and np.all(P >= 0)


def test_survival_kernel_review_equals_transition_matrix(P):
    K = rc.survival_kernel(P, "review")
    assert np.allclose(K, P[:-1, :-1])


def test_survival_kernel_intra_matches_closed_form_migration_time_integral(P):
    h, mig = rc.hazards(P), rc.migration_matrix(P)
    Ki = rc.survival_kernel(P, "intra")
    i, j = 3, 4
    closed = mig[i, j] * (np.exp(-h[i]) - np.exp(-h[j])) / (h[j] - h[i])  # int_0^1 exp(-h_i u - h_j (1-u)) du
    assert Ki[i, j] == pytest.approx(closed, rel=1e-10)
    assert np.allclose(np.diag(Ki), np.diag(rc.survival_kernel(P, "review")))  # no migration: same one-year survival


def test_pin_prices_are_decreasing_in_maturity(P):
    prices = rc.pin_prices(rc.survival_kernel(P, "review"), 7)
    assert np.all(np.diff(prices, axis=1) <= 1e-12)
    assert np.allclose(prices[:, 0], 1.0)


def test_calibrate_default_scale_matches_target(P):
    P2 = gs.europe_average(P)
    r, N = rc.rating_index("BB"), 5
    target = rc.survival_prob(P, N)[r]
    P2c, c = rc.calibrate_default_scale(P2, r, N, target)
    assert rc.survival_prob(P2c, N)[r] == pytest.approx(target, abs=1e-10)
    assert np.allclose(P2c.sum(axis=1), 1.0)


def test_aw2_is_zero_for_identical_systems_and_dp_matches_sync_closely(P):
    s, N = rc.rating_index("BB"), 5
    alive = _alive(P.shape[0])
    assert ad.coupling_value(P, alive, s, P, alive, s, N) == pytest.approx(0.0, abs=1e-12)
    P2c, _ = rc.calibrate_default_scale(gs.europe_average(P), s, N, rc.survival_prob(P, N)[s])
    dp = ad.coupling_value(P, alive, s, P2c, alive, s, N, method="dp")
    sync = ad.coupling_value(P, alive, s, P2c, alive, s, N, method="sync")
    assert dp > 0 and dp <= sync + 1e-12
    assert abs(sync - dp) / dp < 1e-2


def test_tight_coupling_vs_coarse_for_one_step_equals_mad(P):
    s, N = rc.rating_index("B"), 2
    alive = _alive(P.shape[0])
    q = ad.price_grid(P, alive, N)
    expected = float(P[s] @ np.abs(q[1] - q[0, s]))
    assert ad.aw2_squared_vs_coarse(P, alive, s, N) == pytest.approx(expected)


def test_straddle_price_is_nonnegative_and_hedge_errors_are_finite(P):
    s, N, t = rc.rating_index("BBB"), 5, 1
    alive = _alive(P.shape[0])
    assert sd.straddle_price(P, alive, s, N, t) > 0
    out = sd.hedge_transfer(P, alive, s, gs.vintage_2024(P), alive, s, N, t, 0.1)
    assert np.isfinite([out["R1"], out["R2"], out["bound_3_20"]]).all()
    assert out["R2"] >= 0 and out["abs_dprice"] <= out["price_bound_sqrt_t_AW2"] * 10


def test_bootstrap_curve_is_calibrated_and_equality_case_of_theorem_4_11(P):
    K = 7
    Kr = rc.survival_kernel(P, "review")
    start = rc.rating_index("BB")
    curve = rh.bootstrap_curve(Kr, start, K)
    assert curve["P0"][0] == pytest.approx(1.0)
    assert np.all(np.diff(curve["P0"]) < 0)
    bounds = rh.bucket_bounds(P, "review", curve, K)
    assert np.allclose(bounds["frechet"], bounds["adapted"], rtol=1e-9)  # reviews at pins: equality case


def test_adapted_bound_dominates_frechet_in_intra_year_model(P):
    K = 7
    Ki = rc.survival_kernel(P, "intra")
    curve = rh.bootstrap_curve(Ki, rc.rating_index("BB"), K)
    bounds = rh.bucket_bounds(P, "intra", curve, K)
    assert np.all(bounds["adapted"] >= bounds["frechet"] - 1e-12)
    assert np.all(bounds["adapted"] >= bounds["realised"] - 1e-12)


def test_market_desk_is_exact_once_window_spans_krylov_space(P):
    K = 7
    Kr = rc.survival_kernel(P, "review")
    w = rh.market_desk_weights(Kr, K, 6)
    prices = rc.pin_prices(Kr, K)
    k0 = w[0]
    i = rc.rating_index("BB")
    value = sum(k0["theta"][i, a] * prices[i, j - k0["k"]] for a, j in enumerate(k0["maturities"]))
    assert value == pytest.approx(prices[i, K - k0["k"]], rel=1e-8)  # value matching at the pin
