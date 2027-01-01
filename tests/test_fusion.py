import numpy as np
import pytest

from fusion import error_rates, eer, fuse, simulate


def test_error_rates_acceptance_rule():
    fmr, fnmr = error_rates(
        np.array([2.0, 3.0]), np.array([0.0, 1.0]), np.array([1.5])
    )
    assert fmr[0] == 0
    assert fnmr[0] == 0


def test_error_rates_at_extreme_thresholds():
    fmr, fnmr = error_rates([2.0, 3.0], [0.0, 1.0], [-1.0, 4.0])
    np.testing.assert_array_equal(fmr, [1.0, 0.0])
    np.testing.assert_array_equal(fnmr, [0.0, 1.0])


def test_error_rates_reject_empty_or_non_finite_scores():
    with pytest.raises(ValueError):
        error_rates([], [0.0], [0.5])
    with pytest.raises(ValueError):
        error_rates([1.0], [np.nan], [0.5])


def test_simulation_is_reproducible_and_validates_counts():
    genuine_a, impostor_a = simulate(n_genuine=20, n_impostor=30, seed=5)
    genuine_b, impostor_b = simulate(n_genuine=20, n_impostor=30, seed=5)
    np.testing.assert_array_equal(genuine_a, genuine_b)
    np.testing.assert_array_equal(impostor_a, impostor_b)
    with pytest.raises(ValueError):
        simulate(n_genuine=0)


def test_fusion_returns_all_expected_rules():
    genuine, impostor = simulate(n_genuine=100, n_impostor=200)
    results = fuse(genuine, impostor)
    assert set(results) == {"sum", "max", "min", "weighted"}
    for genuine_scores, impostor_scores in results.values():
        assert genuine_scores.shape == (100,)
        assert impostor_scores.shape == (200,)
        assert np.isfinite(genuine_scores).all()
        assert np.isfinite(impostor_scores).all()


def test_fusion_rejects_wrong_shape():
    with pytest.raises(ValueError):
        fuse(np.ones((5, 2)), np.ones((8, 2)))


def test_weighted_fusion_beats_best_single_on_fixed_simulation():
    genuine, impostor = simulate()
    weighted_genuine, weighted_impostor = fuse(genuine, impostor)["weighted"]
    best_single_eer = min(
        eer(genuine[:, index], impostor[:, index]) for index in range(3)
    )
    assert eer(weighted_genuine, weighted_impostor) < best_single_eer
