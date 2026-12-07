"""Tests of the discrete-time information results (Section 3) and the Cox-mismatch results (Section 4)."""

import numpy as np
import pytest

from data import generate_synthetic as gs
from src import cox_mismatch as cm
from src import info_structures as info


def test_aw2_squared_equals_mad_and_mc_coupling():
    rng = np.random.default_rng(0)
    law = gs.uniform_law(0.7, 0.2)
    out = info.mc_bicausal_cost(law, 0.7, 200_000, rng)
    exact = info.aw2_squared_coarse_review(law, 0.7)
    assert exact == pytest.approx(info.mad(law, 0.7))
    assert any(abs(v - exact) < 0.004 for v in out.values() if isinstance(v, float))


def test_w2_bounds_and_upper_equality_for_small_revisions():
    law = gs.two_point_law(0.5, 0.2)
    lo, hi = info.w2_squared_bounds(law, 0.5)
    w2sq = info.w2_squared_ot(law, 0.5)
    assert lo - 1e-9 <= w2sq <= hi + 1e-9
    assert w2sq == pytest.approx(hi, rel=1e-6)  # |Q-p| <= 1/2


def test_scale_separation_two_point():
    deltas = np.array([1e-4, 1e-2])
    out = info.two_point_scaling(0.5, deltas)
    assert np.allclose(out["aw2"], np.sqrt(deltas))
    assert np.allclose(out["w2"], np.sqrt(2) * deltas, rtol=1e-6)


def test_hazard_perturbation_is_calibrated_and_asymptotics_hold():
    zeta = gs.centered_two_point_shock(1.0)
    p, dt = 0.8, 3.0
    law = info.hazard_perturbation_law(p, dt, 0.01, zeta)
    assert info.law_mean(law) == pytest.approx(p, abs=1e-12)
    res = info.asymptotics(p, dt, 0.001, zeta)
    assert res["aw2sq"] == pytest.approx(p * dt * 0.001, rel=2e-2)


def test_early_late_sandwich():
    law = gs.beta_law(0.6)
    mad_ = info.mad(law, 0.6)
    eq = info.expected_abs_diff(law)
    assert mad_ <= eq + 1e-12 <= 2 * mad_ + 1e-12


def test_robust_call_closed_form_matches_lp():
    p, eta = 0.7, 0.05
    for k in (0.2, 0.7, 0.9):
        cf = float(info.robust_call_closed_form(p, eta, np.array([k]))[0])
        assert info.robust_call_lp(p, eta, k, 41) == pytest.approx(cf, abs=1e-6)


def test_calibration_preserving_estimator_keeps_mean_and_error_below_bound():
    rng = np.random.default_rng(1)
    law = gs.two_point_law(0.9, 0.05)
    q = rng.choice(law[0], size=50, p=law[1])
    assert info.calibrate_sample(q, 0.9).mean() == pytest.approx(0.9, abs=1e-12)
    out = info.estimator_errors(law, 0.9, 100, 200, rng)
    assert out["mean_abs_error"] < out["bound"]


def test_psi_is_disagreement_probability_and_frechet_decomposition():
    dt = 1e-2
    n = 300
    a = np.full(n, 0.05)
    b = np.where(np.arange(n) < n // 2, 0.1, 0.0)
    r = cm.mismatch_paths(a, b, dt)
    assert np.all(r["psi"] >= r["frechet"] - 1e-12)
    assert np.allclose(r["psi"], r["frechet"] + r["slack"])
    mc = cm.common_shock_disagreement(a, b, dt, 200_000, np.random.default_rng(2), np.array([1.5, 3.0]))
    assert mc[1] == pytest.approx(r["psi"][-1], abs=0.005)


def test_range_bounds_attained_by_extremal_schedules():
    h_a, h_b, L, T, dt = 0.5, 0.8, 0.5, 5.0, 1e-2
    lo, hi = cm.range_bounds(h_a, h_b, L, T)
    s = cm.extremal_schedules(h_a, h_b, L, T, dt)
    psi_min = cm.mismatch_paths(s["a_min"], s["b_min"], dt)["psi"][-1]
    psi_max = cm.mismatch_paths(s["a_max"], s["b_max"], dt)["psi"][-1]
    assert psi_min == pytest.approx(lo, abs=1e-6) and psi_max == pytest.approx(hi, abs=1e-6)


def test_l1_stability_never_violated():
    rng = np.random.default_rng(3)
    for _ in range(200):
        a, b, a2, b2 = (rng.random(50) * 0.3 for _ in range(4))
        gap, bound = cm.l1_stability_gap(a, b, a2, b2, 0.1)
        assert gap <= bound + 1e-12


def test_example_4_12_value():
    out = cm.example_4_12(0.08, 0.04, 0.0)
    assert out["psi_T_closed"] == pytest.approx(2 * np.exp(-0.08) * (1 - np.exp(-0.02)), rel=1e-9)
    assert out["psi_T_numeric"] == pytest.approx(0.0366, abs=5e-5)


def test_filtered_example_paper_numbers():
    out = cm.filtered_example([0.02, 0.06, 0.20], [0.5, 0.3, 0.2], 5.0)
    assert out["roll_residual_E|eps|"] == pytest.approx(0.156597, abs=2e-6)
    assert out["bootstrap_mid_survival"] == pytest.approx(0.865009, abs=2e-6)
    assert out["filtered_hazard_end"] == pytest.approx(0.049581, abs=2e-6)
    assert out["E_psi_filtered"] == pytest.approx(0.159812, abs=2e-6)
