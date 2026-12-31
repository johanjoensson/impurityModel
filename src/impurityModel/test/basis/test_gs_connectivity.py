"""``gs_connectivity``: the ground-state cap's model-dependent inputs are measured, not borrowed."""

import inspect
import types
from pathlib import Path

import pytest
from mpi4py import MPI

from impurityModel.ed import cap_policy, gs_connectivity
from impurityModel.ed import memory_estimate as me
from impurityModel.ed.density_matrices import key_words, occupied
from impurityModel.ed.gs_connectivity import measure_gs_connectivity
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.memory_estimate import GsConnectivity
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.support.comms import COMMS
from impurityModel.test.symmetry.test_seed_sectors import BATH_STATES, IMPURITY_ORBITALS, _hamiltonian


def _measure(h_op, comm=None):
    return measure_gs_connectivity(h_op, IMPURITY_ORBITALS, BATH_STATES, {0: 2}, comm)


@pytest.mark.parametrize("comm", COMMS)
def test_the_connectivity_is_measured_and_bounded_by_what_an_operator_can_reach(comm):
    got = _measure(_hamiltonian(), comm)
    assert got.measured and got.probe_dets > got.seed_dets > 0
    assert 1.0 <= got.selection_fanout <= got.nnz_per_state <= got.probe_dets
    # Far below the SrMnO3 constants this replaces: a two-orbital toy connects a handful of rows.
    assert got.nnz_per_state < me._UNMEASURED_NNZ_PER_STATE
    assert got.selection_fanout < me._UNMEASURED_SELECTION_FANOUT


def _seeds_by_hand(occupations, block, create):
    """How many determinants with one electron more, or less, in ``block`` any of the given ones reaches."""
    reached = set()
    for row in occupations:
        for orbital in block:
            if bool(row[orbital]) != create:
                other = row.copy()
                other[orbital] ^= 1
                reached.add(other.tobytes())
    return len(reached)


@pytest.mark.parametrize("comm", COMMS)
def test_the_largest_set_of_seeds_is_measured_on_the_probe(monkeypatch, comm):
    probed = []

    class Spy(ManyBodyOperator):
        def apply_block(self, state, *args):
            probed.append(occupied(key_words(state, 64), 64))
            return super().apply_block(state, *args)

    def measure(blocks):
        return measure_gs_connectivity(_hamiltonian(), IMPURITY_ORBITALS, BATH_STATES, {0: 2}, comm, blocks=blocks)

    monkeypatch.setattr(gs_connectivity, "ManyBodyOperator", Spy)
    impurity = sorted(o for blocks in IMPURITY_ORBITALS.values() for block in blocks for o in block)
    both, narrow, none = measure([impurity[:1], impurity]), measure([impurity[:1]]), measure(None)
    assert (none.seed_fanout, none.seed_width) == (0.0, 0)
    assert (both.seed_width, narrow.seed_width) == (len(impurity), 1)
    assert 0 < narrow.seed_fanout <= 1 < both.seed_fanout
    if comm is None or comm.rank == 0:
        by_hand = max(_seeds_by_hand(probed[0], impurity, create) for create in (True, False))
        assert both.seed_fanout == pytest.approx(by_hand / len(probed[0]))


def test_a_chemical_potential_shift_does_not_move_the_connectivity():
    """The double-counting search applies ``H - mu N_imp``; its cap must be the self-energy's."""
    base = _measure(_hamiltonian())
    terms = dict(_hamiltonian())
    for orbital in (o for blocks in IMPURITY_ORBITALS.values() for block in blocks for o in block):
        key = ((orbital, "c"), (orbital, "a"))
        terms[key] = terms.get(key, 0) - 0.37
    shifted = _measure(ManyBodyOperator(terms))
    assert (shifted.nnz_per_state, shifted.selection_fanout, shifted.seed_dets) == (
        base.nnz_per_state,
        base.selection_fanout,
        base.seed_dets,
    )


@pytest.mark.mpi
def test_every_rank_gets_the_same_numbers():
    got = _measure(_hamiltonian(), MPI.COMM_WORLD)
    gathered = MPI.COMM_WORLD.allgather((got.nnz_per_state, got.selection_fanout, got.probe_dets))
    assert len(set(gathered)) == 1


def test_the_measured_connectivity_sizes_the_cap_and_the_log_says_so(monkeypatch, capsys):
    monkeypatch.setattr(
        cap_policy, "settle_memory_limit", lambda comm: MemoryLimit(1, free=5 * 2**30, growth=5 * 2**29)
    )
    measured = GsConnectivity(nnz_per_state=12.0, selection_fanout=4.0, probe_dets=15_000, seed_dets=100, seconds=0.5)
    called = []

    def lazy():
        called.append(1)
        return measured

    policy, _ = cap_policy.resolve_cap_policy(None, 100, verbose=True, connectivity=lazy)
    unmeasured, _ = cap_policy.resolve_cap_policy(None, 100, verbose=True)
    out = capsys.readouterr().out
    assert called == [1]
    assert policy.gs > unmeasured.gs
    assert "measured on this model" in out and "UNMEASURED" in out


def test_a_cap_the_user_set_is_not_measured():
    """The probe is only worth its seconds when a cap is sized or reported from it."""
    called = []
    cap_policy.resolve_cap_policy(50_000, 100, verbose=False, log="derived", connectivity=lambda: called.append(1))
    assert called == []


def test_every_driver_hands_its_solver_basis_connectivity_to_the_cap_resolver():
    """The double-counting search and the self-energy must size one cap from one set of numbers."""
    from impurityModel.ed import (
        dc_occupation,
        dc_sector_context,
        groundstate,
        gs_problem,
        selfenergy,
        susceptibility,
    )

    # Self-energy and susceptibility resolve their cap inside the valence ground-state stage.
    for module in (gs_problem, dc_sector_context, dc_occupation):
        src = Path(module.__file__).read_text()
        assert "connectivity=solver_basis_connectivity(sb, comm)" in src, module.__name__
        assert "resolve_cap_policy(" in src, module.__name__
    src = Path(groundstate.__file__).read_text()
    assert "connectivity=lambda: measure_gs_connectivity(" in src and "resolve_cap_policy(" in src
    for module in (selfenergy, susceptibility):
        assert "solve_valence_ground_state(" in Path(module.__file__).read_text(), module.__name__


def test_the_blocks_of_the_greens_functions_reach_the_probe(monkeypatch):
    """Their seeds are what the ground state has to leave room for."""
    from impurityModel.ed import spectroscopy

    sb = types.SimpleNamespace(
        h=_hamiltonian(), impurity_orbitals=IMPURITY_ORBITALS, bath_states=BATH_STATES, nominal_occ={0: 2},
        seed_window=None, block_structure=types.SimpleNamespace(blocks=[[0, 1], [2]]),
    )  # fmt: skip
    got = gs_connectivity.solver_basis_connectivity(sb)()
    assert got.seed_fanout > 0 and got.seed_width == 2
    ground_state = inspect.getsource(spectroscopy.solve_spectroscopy_ground_state)
    assert "blocks=block_structure.blocks" in ground_state


def test_the_window_width_is_the_lowest_levels_degeneracy_of_the_seed():
    got = _measure(_hamiltonian())
    assert got.window_states >= 1
    assert "states in the lowest level" in got.describe()


@pytest.mark.parametrize("comm", COMMS)
def test_the_probe_leaves_the_callers_restrictions_on_the_operator(comm):
    """H-GS13: the probe ran on rank 0 only and reset the shared operator's restrictions to None there."""
    from impurityModel.ed.eigensolvers import Lowest
    from impurityModel.ed.groundstate import build_basis_and_solver
    from impurityModel.ed.ManyBodyUtils import ManyBodyState

    h_op = _hamiltonian()
    basis, _ = build_basis_and_solver(
        h_op, IMPURITY_ORBITALS, BATH_STATES, {0: 2}, tau=0, chain_restrict=True, truncation_threshold=None,
        comm=None, verbose=False, frozen_occupations=None, weighted_restrictions=None, slaterWeightMin=0,
        manifold=Lowest(),
    )  # fmt: skip
    seed = ManyBodyState(dict.fromkeys(basis.local_basis, 1.0))
    impurity = frozenset(o for blocks in IMPURITY_ORBITALS.values() for block in blocks for o in block)
    h_op.set_restrictions({impurity: (2, 2)})  # the impurity charge is pinned: no hop onto or off it
    before = sorted(k.get_hash() for k in h_op.apply_block(seed, 0.0).keys())
    h_op.set_restrictions(None)
    assert len(h_op.apply_block(seed, 0.0)) > len(before), "the restriction must cut, or the test is vacuous"
    h_op.set_restrictions({impurity: (2, 2)})
    _measure(h_op, comm)
    after = sorted(k.get_hash() for k in h_op.apply_block(seed, 0.0).keys())
    assert after == before
