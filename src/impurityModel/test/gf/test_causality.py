"""``ed.causality``: which functions violate causality, by how much, and what the user is told about it."""

import numpy as np
import pytest

from impurityModel.ed.causality import find_violation


def on_mesh(*matrices):
    return np.array(matrices, dtype=complex)


def poles(residues, energies, z):
    """The causal function ``sum_k R_k / (z - e_k)`` for positive semidefinite residues ``R_k``."""
    return sum(residue / (z[:, None, None] - energy) for residue, energy in zip(residues, energies))


def random_poles(seed, n=3, n_poles=5):
    rng = np.random.default_rng(seed)
    vectors = rng.normal(size=(n_poles, n)) + 1j * rng.normal(size=(n_poles, n))
    return [np.outer(v, v.conj()) for v in vectors], rng.uniform(-1, 1, n_poles)


@pytest.mark.parametrize(
    "z", [np.linspace(-2, 2, 41) + 0.05j, 1j * np.linspace(0.01, 5, 30)], ids=["real", "Matsubara"]
)
def test_a_function_with_positive_spectral_weight_is_causal(z):
    """Complex residues: its matrix elements have imaginary parts of either sign, only its eigenvalues do not."""
    G = poles(*random_poles(0), z)
    assert np.any(G[:, 0, 1].imag > 0) and np.any(G[:, 0, 1].imag < 0)
    assert find_violation(G) is None


def test_a_negative_weight_is_found_at_its_place_and_with_its_size():
    F = on_mesh([[-1j, 0], [0, -4j]], [[-1j, 0], [0, 0.5 + 0.2j]], [[-1j, 0], [0, -1j]])
    violation = find_violation(F)
    assert (violation.index, violation.ranges, violation.n_mesh) == (1, ((1, 1),), 3)
    assert violation.value == pytest.approx(0.2)
    assert violation.ratio == pytest.approx(0.2 / 4)
    np.testing.assert_allclose(violation.shares, [0, 1], atol=1e-12)


def test_a_violation_between_orbitals_is_found_although_every_diagonal_element_is_fine():
    F = on_mesh([[-1j, 0], [0, -1j]], [[-1j, 3j], [3j, -1j]])
    assert np.all(np.diagonal(F, axis1=1, axis2=2).imag < 0)
    violation = find_violation(F)
    assert violation.value == pytest.approx(2) and violation.ratio == pytest.approx(2)
    np.testing.assert_allclose(violation.shares, [0.5, 0.5])
    assert "only between orbitals" in violation.describe([0.0, 0.1], [4, 7])


def test_an_orbital_with_a_large_weight_does_not_hide_a_violation_on_a_nearly_empty_one():
    F = on_mesh(np.diag([-1e3j, -2e-3j]), np.diag([-1e3j, 2e-3j]))
    assert find_violation(F).ratio == pytest.approx(1.0, rel=1e-3)


def test_the_size_does_not_depend_on_the_units_of_an_orbital():
    """Both orbitals of the violating pair are measured in their own size."""
    F = on_mesh([[-1j, 0], [0, -1j]], [[-1j, 3j], [3j, -1j]])
    scale = np.diag([1.0, 10.0])
    assert find_violation(scale @ F @ scale).ratio == pytest.approx(find_violation(F).ratio, rel=1e-6)


@pytest.mark.parametrize("error, seen", [(1e-7, False), (1e-5, True)])
def test_a_rounding_error_of_the_terms_it_was_computed_from_is_no_violation(error, seen):
    """A self-energy that should vanish is what rounding left of the difference of two large functions."""
    g_inv = on_mesh([[1e4 - 1j]], [[2e4 - 1j]])
    sigma = on_mesh([[0]], [[1j * error]])
    violation = find_violation(sigma, {"G0^-1": g_inv + sigma, "G^-1": g_inv})
    assert (violation is not None) == seen


@pytest.mark.parametrize("bad", [np.nan, np.inf, complex(0, np.nan)])
def test_a_number_that_is_not_finite_is_always_a_violation(bad):
    F = on_mesh(np.diag([-1j, -1j]), np.diag([-1j, bad]), np.diag([-1j, -1j]))
    violation = find_violation(F)
    assert violation.ratio == np.inf and violation.index == 1
    assert violation.describe([0.0, 0.1, 0.2], [0, 1]) == "not a finite number at 1 of 3 frequencies (0.1)"


def test_the_text_names_the_frequencies_the_orbitals_and_the_terms():
    mesh = np.linspace(-1, 1, 21)
    sigma = np.full((21, 2, 2), 0, dtype=complex)
    sigma[:] = np.diag([-1j, -2j])
    sigma[3:6, 1, 1] = [1e-3j, 4e-3j, 1e-3j]
    sigma[20, 1, 1] = 1e-3j
    g_inv = np.zeros_like(sigma) - 5j * np.eye(2)
    text = find_violation(sigma, {"G0^-1": g_inv + sigma, "G^-1": g_inv}).describe(mesh, [6, 8])
    assert text.splitlines() == [
        "positive imaginary part at 4 of 21 frequencies (-0.7 to -0.5, 1)",
        "  worst at w = -0.6: 0.004, 2.0e-03 of the largest imaginary part of orbital 8",
        "  it is the difference of Im(G0^-1) = -4.996 and Im(G^-1) = -5",
    ]


def test_many_ranges_are_abbreviated_and_matsubara_frequencies_carry_their_i():
    sigma = -1j * np.ones((20, 1, 1))
    sigma[::2] = 0.5j
    text = find_violation(sigma).describe(1j * np.arange(1, 21) / 10, [0])
    assert "at 10 of 20 frequencies (0.1i, ... (8 more) ..., 1.9i)" in text
    assert "worst at w = 0.1i: 0.5" in text


def test_a_function_that_is_zero_is_causal():
    assert find_violation(np.zeros((4, 2, 2), dtype=complex)) is None
