"""The model's supplied spin ladder reaches the solver basis of every valence driver.

The self-energy once passed ``model.operators`` to the spin-pair resolution while the susceptibility and the
double-counting criteria did not, so on a model whose spin pairing only the supplied ``S_+`` reveals, chi and
the DC solved a ground state with a lower symmetry grade (and other spin pairs) than the self-energy's.

The fixture is built so that nothing but the supplied operators finds the pairing: degenerate impurity levels
(any pairing is consistent with the one-body part), a Hubbard ``U n_dn n_up`` on the supplied pairs only (so the
index conventions' pairs break SU(2)), and a ``rot_to_spherical`` that is a generic unitary (no rotation path).
Each driver is stopped right after it derived its solver basis.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import dc_occupation, dc_sector_context, gs_problem
from impurityModel.ed.local_operators import LocalOperators
from impurityModel.ed.model import BasisOptions, ImpurityModel, Meshes, SolverOptions
from impurityModel.ed.solver_basis import solver_basis_for

N_IMP = 6
PAIRS = ((0, 5), (1, 3), (2, 4))  # (dn, up): neither the adjacent nor the halves index convention


def _model(with_operators):
    n = 2 * N_IMP
    h = np.zeros((n, n), dtype=complex)
    for k, (dn, up) in enumerate(PAIRS):  # bath dn of pair k at 6 + k, its up at 9 + k: the bath's halves convention
        for imp, bath in ((dn, N_IMP + k), (up, N_IMP + 3 + k)):
            h[imp, imp] = -1.0
            h[bath, bath] = -2.0
            h[imp, bath] = h[bath, imp] = 0.5
    u4 = np.zeros((N_IMP,) * 4, dtype=complex)
    for dn, up in PAIRS:
        u4[dn, up, dn, up] = u4[up, dn, up, dn] = 2.0
    sz = np.zeros((N_IMP, N_IMP), dtype=complex)
    s_plus = np.zeros_like(sz)
    for dn, up in PAIRS:
        sz[dn, dn], sz[up, up], s_plus[up, dn] = -0.5, 0.5, 1.0
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(N_IMP, N_IMP)) + 1j * rng.normal(size=(N_IMP, N_IMP)))
    return ImpurityModel.from_solver_matrix(
        h,
        N_IMP,
        u4=u4,
        rot_to_spherical=q,
        bath_valence_conduction=(list(range(N_IMP, n)), []),
        operators=LocalOperators(sz=sz, s_plus=s_plus, source="index") if with_operators else None,
    )


BASIS = BasisOptions(nominal_occ={1: 3}, truncation_threshold=1000)


class _Caught(Exception):
    def __init__(self, sb):
        super().__init__("solver basis derived")
        self.sb = sb


def _stop_after_solver_basis(monkeypatch):
    def stop(sb, *args, **kwargs):
        raise _Caught(sb)

    monkeypatch.setattr(gs_problem, "build_valence_problem", stop)  # self-energy and susceptibility
    monkeypatch.setattr(dc_occupation, "_check_active_shells", stop)
    monkeypatch.setattr(dc_sector_context, "_check_active_shells", stop)


def test_the_fixture_needs_the_supplied_operators():
    """Without the operators the layout falls to sz_only on the wrong pairs: the fixture discriminates."""
    supplied = solver_basis_for(_model(True), BASIS, comm=None, verbosity=0).spin_layout
    assert (supplied.grade, supplied.imp_source, supplied.imp_pairs) == ("su2", "operators", PAIRS)
    bare = solver_basis_for(_model(False), BASIS, comm=None, verbosity=0).spin_layout
    assert bare.grade != "su2" and bare.imp_pairs != PAIRS


def _selfenergy(model):
    from impurityModel.ed.selfenergy import calc_selfenergy

    calc_selfenergy(model, Meshes(w=np.linspace(-1, 1, 3)), BASIS, SolverOptions(), comm=None)


def _susceptibility(model):
    from impurityModel.ed.susceptibility import calc_susceptibility_workflow

    calc_susceptibility_workflow(model, Meshes(w=np.linspace(-1, 1, 3)), BASIS, SolverOptions(), comm=None)


def _occupation_dc(model):
    dc_occupation.fixed_occupation_dc(model, BASIS, SolverOptions(), occupation=3.0, comm=MPI.COMM_SELF)


def _peak_dc(model):
    from impurityModel.ed.dc_peak import fixed_peak_dc

    fixed_peak_dc(model, BASIS, SolverOptions(), peak_position=0.0, comm=MPI.COMM_SELF)


@pytest.mark.parametrize("driver", [_selfenergy, _susceptibility, _occupation_dc, _peak_dc])
def test_every_valence_driver_solves_with_the_supplied_spin_ladder(driver, monkeypatch):
    _stop_after_solver_basis(monkeypatch)
    with pytest.raises(_Caught) as caught:
        driver(_model(True))
    layout = caught.value.sb.spin_layout
    assert (layout.grade, layout.imp_source, layout.imp_pairs) == ("su2", "operators", PAIRS)
