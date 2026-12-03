"""Tests for the static double-counting schemes: fll_dc, amf_dc, sigma_inf_dc.

Dimer model shared with test_fixed_dc.py: two impurity spin-orbitals at energy EPS with a
Hubbard interaction U (J = 0, single spatial orbital), weakly coupled (hopping v) to two
valence bath spin-orbitals at energy EPS_B, chosen so the interacting/non-interacting ground
state has both impurity spin-orbitals occupied (N -> 2):

    fll_dc       -> U (N - 1/2) I = 4.5 I
    amf_dc       -> Sigma_static(u4, I) = 3 I           (uniform trial rho at N/n_imp = 1)
    sigma_inf_dc -> Sigma_static(u4, rho_imp) ~= 3 I     (rho_imp ~= I here, so agrees with AMF)

A split-dimer variant (impurity levels EPS1 != EPS2, deep valence baths so both still fill)
distinguishes Held's actual (anisotropic) density matrix from AMF/FLL's uniform trial: AMF and
FLL agree on a single uniform shift while Held's Sigma_static, evaluated at the true (diagonal
but unequal) occupations, produces different values for the two levels.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.dc_static import amf_dc, fll_dc, nominal_dc, sigma_inf_dc
from impurityModel.ed.model import ImpurityModel

EPS = -1.0
U = 3.0
EPS_B = -4.0

_SCHEMES: list[Callable[..., Any]] = [fll_dc, amf_dc, sigma_inf_dc]
_SCHEMES_WITH_FILLING: list[tuple[Callable[..., Any], dict[str, Any]]] = [
    (fll_dc, {"n": 1.0}),
    (amf_dc, {"n": 1.0}),
    (sigma_inf_dc, {"rho": np.eye(2, dtype=complex) * 0.5}),
]


def build_dimer_model(v, dc=None):
    h0 = np.zeros((4, 4), dtype=complex)
    for s in range(2):
        imp, bath = s, 2 + s
        h0[imp, imp] = EPS
        h0[bath, bath] = EPS_B
        h0[imp, bath] = v
        h0[bath, imp] = v
    u4 = np.zeros((4, 4, 4, 4), dtype=complex)
    u4[0, 1, 0, 1] = U
    u4[1, 0, 1, 0] = U
    return ImpurityModel.from_solver_matrix(
        h0,
        2,
        dc=dc,
        u4=u4,
        rot_to_spherical=np.eye(2, dtype=complex),
        bath_valence_conduction=([2, 3], []),
    )


def build_split_dimer_model(v, eps1, eps2, eps_b):
    h0 = np.zeros((4, 4), dtype=complex)
    h0[0, 0] = eps1
    h0[1, 1] = eps2
    h0[2, 2] = eps_b
    h0[3, 3] = eps_b
    h0[0, 2] = v
    h0[2, 0] = v
    h0[1, 3] = v
    h0[3, 1] = v
    u4 = np.zeros((4, 4, 4, 4), dtype=complex)
    u4[0, 1, 0, 1] = U
    u4[1, 0, 1, 0] = U
    return ImpurityModel.from_solver_matrix(
        h0,
        2,
        dc=None,
        u4=u4,
        rot_to_spherical=np.eye(2, dtype=complex),
        bath_valence_conduction=([2, 3], []),
    )


def test_fll_dc_dimer_matches_analytic_uniform_shift():
    model = build_dimer_model(v=0.01)
    dc = fll_dc(model, tau=1e-3, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, 4.5 * np.eye(2), atol=1e-4)


def test_amf_dc_dimer_matches_analytic_uniform_shift():
    model = build_dimer_model(v=0.01)
    dc = amf_dc(model, tau=1e-3, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, 3.0 * np.eye(2), atol=1e-4)


def test_sigma_inf_dc_dimer_agrees_with_amf_when_occupation_is_uniform():
    model = build_dimer_model(v=0.01)
    dc = sigma_inf_dc(model, tau=1e-3, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, 3.0 * np.eye(2), atol=1e-4)


def test_split_dimer_distinguishes_held_from_uniform_schemes():
    model = build_split_dimer_model(v=0.001, eps1=-1.0, eps2=5.0, eps_b=-100.0)

    fll = fll_dc(model, tau=1e-4, rank=MPI.COMM_WORLD.rank)
    amf = amf_dc(model, tau=1e-4, rank=MPI.COMM_WORLD.rank)
    held = sigma_inf_dc(model, tau=1e-4, rank=MPI.COMM_WORLD.rank)

    assert np.allclose(fll, 1.5 * np.eye(2), atol=1e-3)
    assert np.allclose(amf, 1.5 * np.eye(2), atol=1e-3)
    # Held uses the actual (anisotropic) occupation: one level empty, one full.
    assert np.isclose(held[0, 0].real, 0.0, atol=1e-3)
    assert np.isclose(held[1, 1].real, 3.0, atol=1e-3)
    assert not np.allclose(held, amf, atol=0.1)


def test_fll_dc_explicit_n_u_j_needs_no_u4():
    h0 = np.zeros((4, 4), dtype=complex)
    h0[0, 0] = EPS
    h0[1, 1] = EPS
    h0[2, 2] = EPS_B
    h0[3, 3] = EPS_B
    h0[0, 2] = 0.01
    h0[2, 0] = 0.01
    h0[1, 3] = 0.01
    h0[3, 1] = 0.01
    model_no_u4 = ImpurityModel.from_solver_matrix(
        h0, 2, dc=None, u4=None, rot_to_spherical=np.eye(2, dtype=complex), bath_valence_conduction=([2, 3], [])
    )
    dc = fll_dc(model_no_u4, n=2.0, u=U, j=0.0, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, 4.5 * np.eye(2))


def test_sigma_inf_dc_explicit_rho_matches_amf_explicit_n():
    model = build_dimer_model(v=0.01)
    held = sigma_inf_dc(model, rho=np.eye(2, dtype=complex), rank=MPI.COMM_WORLD.rank)
    amf = amf_dc(model, n=2.0, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(held, amf)


def test_amf_dc_explicit_n_matches_uniform_trial():
    model = build_dimer_model(v=0.01)
    dc = amf_dc(model, n=2.0, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, 3.0 * np.eye(2))


def test_static_schemes_ignore_model_dc():
    # The DFT reference is the Fermi filling of the RAW h0 -- model.dc must not feed back into
    # it (the NiO n0 == 10 bug family). With dc = -3 the OLD h0 - dc reference pushed the
    # impurity level to +2 (empty, N ~ 0) and FLL settled at U(0 - 1/2) = -1.5; the raw-h0
    # occupation is N = 2 regardless of model.dc, so all three schemes must match the dc=None
    # fixture exactly.
    model = build_dimer_model(v=0.01)
    model_shifted = build_dimer_model(v=0.01, dc=-3.0 * np.eye(2, dtype=complex))
    assert np.allclose(
        fll_dc(model_shifted, tau=1e-3, rank=MPI.COMM_WORLD.rank), fll_dc(model, tau=1e-3, rank=MPI.COMM_WORLD.rank)
    )
    assert np.allclose(
        amf_dc(model_shifted, tau=1e-3, rank=MPI.COMM_WORLD.rank), amf_dc(model, tau=1e-3, rank=MPI.COMM_WORLD.rank)
    )
    assert np.allclose(
        sigma_inf_dc(model_shifted, tau=1e-3, rank=MPI.COMM_WORLD.rank),
        sigma_inf_dc(model, tau=1e-3, rank=MPI.COMM_WORLD.rank),
    )
    assert np.allclose(fll_dc(model_shifted, tau=1e-3, rank=MPI.COMM_WORLD.rank), 4.5 * np.eye(2), atol=1e-4)


def test_fll_dc_raises_without_u4_when_uj_not_overridden():
    h0 = np.zeros((2, 2), dtype=complex)
    h0[0, 0] = EPS
    h0[1, 1] = EPS_B
    model = ImpurityModel.from_solver_matrix(
        h0, 1, dc=None, u4=None, rot_to_spherical=np.eye(1, dtype=complex), bath_valence_conduction=([1], [])
    )
    with pytest.raises(ValueError, match="u4"):
        fll_dc(model, n=1.0, rank=MPI.COMM_WORLD.rank)


def test_amf_dc_raises_without_u4():
    h0 = np.zeros((2, 2), dtype=complex)
    h0[0, 0] = EPS
    h0[1, 1] = EPS_B
    model = ImpurityModel.from_solver_matrix(
        h0, 1, dc=None, u4=None, rot_to_spherical=np.eye(1, dtype=complex), bath_valence_conduction=([1], [])
    )
    with pytest.raises(ValueError, match="u4"):
        amf_dc(model, n=1.0, rank=MPI.COMM_WORLD.rank)


def _half_filled_model(v=0.1):
    """Impurity levels at the Fermi level, so the reference filling is genuinely fractional."""
    h0 = np.zeros((4, 4), dtype=complex)
    for s in range(2):
        imp, bath = s, 2 + s
        h0[imp, imp] = 0.0
        h0[bath, bath] = EPS_B
        h0[imp, bath] = v
        h0[bath, imp] = v
    u4 = np.zeros((4, 4, 4, 4), dtype=complex)
    u4[0, 1, 0, 1] = U
    u4[1, 0, 1, 0] = U
    return ImpurityModel.from_solver_matrix(
        h0, 2, dc=None, u4=u4, rot_to_spherical=np.eye(2, dtype=complex), bath_valence_conduction=([2, 3], [])
    )


@pytest.mark.parametrize("scheme", _SCHEMES)
def test_static_dc_warns_when_the_reference_filling_saturates(scheme, capsys):
    """All three schemes default to the DFT reference; only the search used to warn about it.

    The reference is the Fermi filling of the *discretized* h0, which pins at the full shell for
    a coarse bath fit (NiO: 8.63 at 15 bath states per block, exactly 10.0 at 1 and 5). FLL
    evaluated one electron off is wrong by U*dN - J*dN/2 -- several eV, enough to move NiO from
    Mott-insulating to nearly metallic -- and it was wrong silently: the warning lived inside
    fixed_occupation_dc and the static formulas never saw it.
    """
    scheme(build_dimer_model(v=0.1), tau=1e-3, rank=MPI.COMM_WORLD.rank)
    out = capsys.readouterr().out
    if MPI.COMM_WORLD.rank != 0:
        # The warning is deliberately rank-0-only, so a redundant non-root run of this unmarked
        # test sees nothing. Assert that rather than the message: a warning printed once per
        # rank would bury the log on a large run.
        assert "saturated" not in out, out
        return
    assert "saturated" in out and "N0 = 2.0000" in out, out
    # The advice must match the scheme family: these take the value directly, not a target line.
    assert "n=" in out or "rho=" in out, out


@pytest.mark.parametrize("scheme", _SCHEMES)
def test_static_dc_is_quiet_on_an_unsaturated_reference(scheme, capsys):
    scheme(_half_filled_model(), tau=1e-3, rank=MPI.COMM_WORLD.rank)
    assert "saturated" not in capsys.readouterr().out


@pytest.mark.parametrize("scheme, kwargs", _SCHEMES_WITH_FILLING)
def test_static_dc_does_not_warn_when_the_caller_supplies_the_filling(scheme, kwargs, capsys):
    """A caller that passed its own occupation has already made the choice the warning is about."""
    scheme(build_dimer_model(v=0.1), tau=1e-3, rank=MPI.COMM_WORLD.rank, **kwargs)
    assert "saturated" not in capsys.readouterr().out


# --- M4: nominal_dc ------------------------------------------------------------------


def test_nominal_dc_matches_fll_at_the_nominal_occupation():
    """nominal_dc is exactly fll_dc evaluated at the given nominal occupation, not the DFT
    reference -- verified against the dimer's known analytic FLL formula, U(N - 1/2)."""
    model = build_dimer_model(v=0.01)
    dc = nominal_dc(model, 2.0, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, fll_dc(model, n=2.0, rank=MPI.COMM_WORLD.rank), atol=1e-12)
    assert np.allclose(dc, 4.5 * np.eye(2), atol=1e-4)


def test_nominal_dc_ignores_the_saturated_reference():
    """The whole point: nominal_dc needs no reference filling at all, so a saturated (or
    otherwise unreliable) DFT reference cannot perturb it -- unlike fll_dc's own default."""
    model = build_dimer_model(v=0.1)  # the fixture whose raw-h0 reference saturates at N=2
    dc_at_one = nominal_dc(model, 1.0, rank=MPI.COMM_WORLD.rank)
    dc_at_two = nominal_dc(model, 2.0, rank=MPI.COMM_WORLD.rank)
    assert not np.allclose(dc_at_one, dc_at_two)
    assert np.allclose(dc_at_one, fll_dc(model, n=1.0, rank=MPI.COMM_WORLD.rank), atol=1e-12)


def test_nominal_dc_never_warns_about_saturation(capsys):
    scheme_model = build_dimer_model(v=0.1)
    nominal_dc(scheme_model, 2.0, rank=MPI.COMM_WORLD.rank)
    assert "saturated" not in capsys.readouterr().out


def test_nominal_dc_accepts_explicit_u_j_without_u4():
    h0 = np.zeros((4, 4), dtype=complex)
    h0[0, 0] = EPS
    h0[1, 1] = EPS
    h0[2, 2] = EPS_B
    h0[3, 3] = EPS_B
    h0[0, 2] = 0.01
    h0[2, 0] = 0.01
    h0[1, 3] = 0.01
    h0[3, 1] = 0.01
    model_no_u4 = ImpurityModel.from_solver_matrix(
        h0, 2, dc=None, u4=None, rot_to_spherical=np.eye(2, dtype=complex), bath_valence_conduction=([2, 3], [])
    )
    dc = nominal_dc(model_no_u4, 2.0, u=U, j=0.0, rank=MPI.COMM_WORLD.rank)
    assert np.allclose(dc, 4.5 * np.eye(2))


def _two_shell_model():
    h = np.zeros((20, 20), dtype=complex)
    for o in range(6):
        h[o, o] = -60.0
    for o in range(6, 16):
        h[o, o] = -1.0
    for b in range(4):
        h[16 + b, 16 + b] = -4.0
    u4 = np.zeros((16, 16, 16, 16), dtype=complex)
    u4[6, 7, 6, 7] = u4[7, 6, 7, 6] = 3.0
    return ImpurityModel.from_solver_matrix(h, 16, u4=u4, rot_to_spherical=np.eye(16), shell_ls=(1, 2))


def test_sigma_inf_dc_is_the_multishell_scheme_and_returns_the_full_matrix():
    rho = np.zeros((16, 16), dtype=complex)
    rho[np.arange(6), np.arange(6)] = 1.0
    dc = sigma_inf_dc(_two_shell_model(), rho=rho, rank=MPI.COMM_WORLD.rank)
    assert dc.shape == (16, 16)
