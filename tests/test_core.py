import numpy as np

from absorption_invariance import (
    absorption_probabilities,
    alpha_deform,
    corridor_chain,
    deloop,
    mean_steps,
    validate_blocks,
    variance_steps,
    verify_invariance,
    verify_statewise_invariance,
)


def test_corridor_chain_returns_valid_row_stochastic_blocks() -> None:
    Q, R = corridor_chain()

    Q_valid, R_valid = validate_blocks(Q, R)

    assert Q_valid.shape == (3, 3)
    assert R_valid.shape == (3, 2)
    assert np.allclose(Q_valid.sum(axis=1) + R_valid.sum(axis=1), 1.0)


def test_deloop_produces_zero_transient_self_loop_diagonal() -> None:
    Q, R = corridor_chain()

    Q0, _, _ = deloop(Q, R)

    assert np.allclose(np.diag(Q0), 0.0)


def test_alpha_zero_equals_delooped_chain() -> None:
    Q, R = corridor_chain()
    Q0, R0, _ = deloop(Q, R)

    Q_alpha, R_alpha = alpha_deform(Q, R, 0.0)

    assert np.allclose(Q_alpha, Q0)
    assert np.allclose(R_alpha, R0)


def test_alpha_one_equals_original_chain() -> None:
    Q, R = corridor_chain()

    Q_alpha, R_alpha = alpha_deform(Q, R, 1.0)

    assert np.allclose(Q_alpha, Q)
    assert np.allclose(R_alpha, R)


def test_absorption_probabilities_are_invariant_for_scalar_alphas() -> None:
    Q, R = corridor_chain(theta=0.5, self_loops=(0.2, 0.2, 0.2))

    ok, max_error = verify_invariance(Q, R, [0.0, 0.25, 0.5, 0.75, 1.0])

    assert ok
    assert max_error <= 1e-10


def test_absorption_probabilities_are_invariant_for_statewise_alphas() -> None:
    Q, R = corridor_chain(theta=0.5, self_loops=(0.1, 0.3, 0.0))

    ok, max_error = verify_statewise_invariance(Q, R)

    assert ok
    assert max_error <= 1e-10


def test_corridor_left_absorption_probabilities_match_closed_form() -> None:
    theta = 0.5
    Q, R = corridor_chain(theta=theta, self_loops=(0.2, 0.2, 0.2))

    B = absorption_probabilities(Q, R)

    expected_left = np.array([0.5 + theta / 2.0, theta, theta / 2.0])
    assert np.allclose(B[:, 0], expected_left)


def test_mean_and_variance_steps_have_expected_shape_and_values() -> None:
    Q, _ = corridor_chain(theta=0.5, self_loops=(0.2, 0.2, 0.2))

    t = mean_steps(Q)
    v = variance_steps(Q)

    assert t.shape == (3,)
    assert v.shape == (3,)
    assert np.all(np.isfinite(t))
    assert np.all(np.isfinite(v))
    assert np.all(v >= -1e-10)
