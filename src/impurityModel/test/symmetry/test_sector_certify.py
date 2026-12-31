r"""``sector_solver``: every symmetry class that can hold the ground state is expanded, and the lowest wins.

The fixture is ``test_seed_sectors``' two-orbital crossover model, where a single expansion from the
seed's lowest state is trapped in the atomic (high-spin) multiplet. The oracle is exact
diagonalization of the whole sector.
"""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.eigensolvers import Lowest
from impurityModel.ed.groundstate import build_basis_and_solver
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.sector_certify import certification_plan, certify_sector
from impurityModel.test.support.comms import COMMS
from impurityModel.test.symmetry.test_seed_sectors import (
    BATH_STATES,
    IMPURITY_ORBITALS,
    _exact_ground_energy,
    _hamiltonian,
)

EXPAND = dict(dense_cutoff=1000, slaterWeightMin=0, de2_min=0, e_pt2_tol=1e-12)


def _seed(h_op, comm):
    basis, _solver = build_basis_and_solver(
        h_op,
        IMPURITY_ORBITALS,
        BATH_STATES,
        {0: 2},
        tau=0,
        chain_restrict=False,
        truncation_threshold=None,
        comm=comm,
        verbose=False,
        frozen_occupations=None,
        weighted_restrictions=None,
        slaterWeightMin=0,
        manifold=Lowest(),
    )
    return basis


def _certify(h_op, comm):
    basis = _seed(h_op, comm)
    plan = certification_plan(h_op, basis)
    es, _psis, _cb, _cs, verdicts = certify_sector(
        h_op, basis, plan, expand_kwargs=EXPAND, dense_cutoff=1000, slater_weight_min=0
    )
    e0 = float(np.min(es))
    return (e0 if comm is None else comm.bcast(e0, root=0)), plan, verdicts


def _single_expansion(h_op, comm):
    basis = _seed(h_op, comm)
    solver = CIPSISolver(basis)
    solver.expand(h_op, Lowest(), **EXPAND)
    es, _psis = solver.get_eigenvectors(h_op, Lowest(), dense_cutoff=1000, slaterWeightMin=0, reuse_last=True)
    e0 = float(np.min(es))
    return e0 if comm is None else comm.bcast(e0, root=0)


@pytest.mark.parametrize("comm", COMMS)
def test_certification_reaches_the_ground_state_a_single_expansion_misses(comm):
    h_op = _hamiltonian()
    exact = _exact_ground_energy(h_op)
    trapped = _single_expansion(_hamiltonian(), comm)
    assert trapped > exact + 1e-3, "the fixture no longer traps a single expansion"
    energy, plan, _verdicts = _certify(_hamiltonian(), comm)
    assert plan.su2
    assert abs(energy - exact) < 1e-8


@pytest.mark.parametrize("comm", COMMS)
def test_certification_without_spin_symmetry_uses_the_parity_labels(comm):
    """``spin_mixing`` breaks ``S`` and ``S_z``: only the orbital parity is left to split the seed."""
    exact = _exact_ground_energy(_hamiltonian(spin_mixing=0.3))
    energy, plan, _verdicts = _certify(_hamiltonian(spin_mixing=0.3), comm)
    assert not plan.su2
    assert all(job.two_sz is None for job in plan.jobs)
    assert abs(energy - exact) < 1e-8


@pytest.mark.mpi
def test_the_verdicts_are_identical_on_every_rank():
    _energy, plan, verdicts = _certify(_hamiltonian(), MPI.COMM_WORLD)
    gathered = MPI.COMM_WORLD.allgather([(v.job, v.energy) for v in verdicts])
    assert all(g == gathered[0] for g in gathered)
    assert all(p == plan.jobs for p in MPI.COMM_WORLD.allgather(plan.jobs))


def _solve_sector(h_op, comm, manifold):
    from impurityModel.ed.groundstate import solve_sector

    result = solve_sector(
        h_op,
        IMPURITY_ORBITALS,
        BATH_STATES,
        {0: 2},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=manifold,
        comm=comm,
        verbose=False,
        slaterWeightMin=0,
        de2_min=0,
        e_pt2_tol=1e-12,
    )
    e0 = float(np.min(np.real(result.es)))
    return (e0 if comm is None else comm.bcast(e0, root=0)), result


@pytest.mark.parametrize("comm", COMMS)
def test_solve_sector_certifies_by_default_and_the_switch_restores_a_single_expansion(comm, monkeypatch):
    exact = _exact_ground_energy(_hamiltonian())
    certified, _result = _solve_sector(_hamiltonian(), comm, Lowest())
    monkeypatch.setattr("impurityModel.ed.memory_estimate.SECTOR_CERTIFY", False)
    single, _result = _solve_sector(_hamiltonian(), comm, Lowest())
    assert abs(certified - exact) < 1e-8
    assert single > exact + 1e-3


@pytest.mark.parametrize("comm", COMMS)
def test_the_certified_thermal_manifold_holds_the_whole_ground_multiplet(comm, monkeypatch):
    """``Within`` merges the winner, its spin partners and the classes in the window: a degenerate
    ground multiplet comes back complete, whatever row the winning class expanded."""
    from impurityModel.ed.eigensolvers import Within

    h_op = _hamiltonian(mu=-5.0)  # a triplet ground level: its rows span three S_z
    exact = np.sort(np.real(_exact_spectrum(h_op)))
    multiplicity = int(np.sum(exact - exact[0] < 1e-8))
    assert multiplicity > 1, "the fixture's ground level is not degenerate"
    _e0, result = _solve_sector(_hamiltonian(mu=-5.0), comm, Within(1e-6))
    got = np.sort(np.real(result.es))
    assert len(got) == multiplicity
    np.testing.assert_allclose(got, exact[:multiplicity], atol=1e-8)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("mu", [0.0, -5.0])
@pytest.mark.parametrize("empty", [0, 2])
def test_a_restriction_on_one_orbital_of_a_spin_pair_leaves_no_total_spin_to_certify_by(comm, mu, empty):
    """``H`` conserves total spin, but not once an orbital of one spin is kept empty. The ground state can then be in
    a row of larger ``|S_z|`` alone, which is expanded only if the plan knows. It was not, 0.77 too high."""
    from impurityModel.ed.spin_pairs import impurity_spin_pairs

    h_op = _hamiltonian(mu=mu)
    window = [({empty: 1}, (0, 0))]
    seed = _seed(h_op, comm)
    basis = seed.clone(
        initial_basis=[det for det in seed.local_basis if not det.to_bytearray()[0] >> (7 - empty) & 1],
        weighted_restrictions=window,
    )
    plan = certification_plan(h_op, basis)
    assert not plan.su2 and len({job.two_sz for job in plan.jobs}) > 1
    es = certify_sector(h_op, basis, plan, expand_kwargs=EXPAND, dense_cutoff=1000, slater_weight_min=0)[0]
    e0 = float(np.min(es)) if comm is None else comm.bcast(float(np.min(es)), root=0)
    assert abs(e0 - _exact_spectrum(_hamiltonian(mu=mu), empty=empty)[0]) < 1e-8
    # One that treats both orbitals of the pair alike leaves total spin a symmetry.
    pair = next(pair for pair in impurity_spin_pairs(IMPURITY_ORBITALS) if empty in pair)
    alike = seed.clone(weighted_restrictions=[(dict.fromkeys(pair, 1), (0, 2))])
    assert certification_plan(h_op, alike).su2


def _exact_spectrum(h_op, empty=None):
    import itertools

    from impurityModel.ed.ManyBodyUtils import ManyBodyState, SlaterDeterminant, applyOp
    from impurityModel.test.symmetry.test_seed_sectors import N_ELECTRONS, N_ORB

    dets = []
    for occupied in itertools.combinations([o for o in range(N_ORB) if o != empty], N_ELECTRONS):
        chunk = 0
        for orb in occupied:
            chunk |= 1 << (63 - orb)
        dets.append(SlaterDeterminant((chunk,)))
    index = {det: i for i, det in enumerate(dets)}
    h_op.set_restrictions(None)
    h_op.set_weighted_restrictions(None)
    h = np.zeros((len(dets), len(dets)), dtype=complex)
    for j, det in enumerate(dets):
        for key, row in applyOp(h_op, ManyBodyState({det: 1.0}), cutoff=0).items():
            if key in index:
                h[index[key], j] += row[0]
    return np.linalg.eigvalsh(h)


def _verdict(k, energy, n_imp, residual=0.0, stopped=False):
    from impurityModel.ed.sector_certify import CertificationJob, ClassVerdict

    job = CertificationJob(two_sz=k, parity=(), seed_class=None, n_seed=1)
    return job, ClassVerdict(job, energy, 10, residual, False, False, n_imp, stopped)


def test_the_store_keeps_the_classes_that_can_still_win_and_widens_with_the_shift():
    from impurityModel.ed.sector_certify import CertificationPlan
    from impurityModel.ed.sector_solver import SectorPlanStore

    jobs, verdicts = zip(_verdict(0, -1.00, 8.6), _verdict(1, -0.95, 8.7), _verdict(2, -0.50, 8.6))
    store = SectorPlanStore()
    assert store.jobs_at("N6", 0.0) is None, "an uncertified sector must be certified in full"
    store.record("N6", CertificationPlan(list(jobs), {}, [], False, {}), 0.0, verdicts)
    # At the certified shift only the leader is within its error bar.
    assert store.jobs_at("N6", 0.0) == {0}
    # 0.1 away: the runner-up (0.05 above, falling 0.1 * 0.1 faster) is predicted 0.04 above, inside
    # the margin 0.1 * (0.1 spread + 0.5 safety) = 0.06; the third class (0.5 above) is not.
    assert store.jobs_at("N6", 0.1) == {0, 1}
    # Far away every class can have crossed: certify them all again.
    assert store.jobs_at("N6", 2.0) == {0, 1, 2}
    store.clear()
    assert store.jobs_at("N6", 0.05) is None


@pytest.mark.parametrize("comm", COMMS)
def test_a_second_shift_through_the_store_expands_fewer_classes_and_finds_the_same_energy(comm, monkeypatch):
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.ed.sector_solver import SectorPlanStore

    expansions = {"n": 0}
    real = CIPSISolver.expand

    def counting(self, *args, **kwargs):
        expansions["n"] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CIPSISolver, "expand", counting)

    def solve(mu, store):
        result = solve_sector(
            _hamiltonian(mu=mu),
            IMPURITY_ORBITALS,
            BATH_STATES,
            {0: 2},
            tau=0,
            chain_restrict=False,
            dense_cutoff=1000,
            manifold=Lowest(),
            comm=comm,
            verbose=False,
            slaterWeightMin=0,
            de2_min=0,
            e_pt2_tol=1e-12,
            plan_store=store,
            shift=mu,
        )
        e0 = float(np.min(np.real(result.es)))
        return e0 if comm is None else comm.bcast(e0, root=0)

    store = SectorPlanStore()
    solve(0.0, store)
    full = expansions["n"]
    expansions["n"] = 0
    stored = solve(0.01, store)
    partial = expansions["n"]
    fresh = solve(0.01, None)
    assert partial < full
    assert abs(stored - fresh) < 1e-10
    assert abs(stored - _exact_ground_energy(_hamiltonian(mu=0.01))) < 1e-8


@pytest.mark.parametrize("comm", COMMS)
def test_the_store_is_reused_only_at_its_own_accuracy(comm, monkeypatch):
    """A record says which classes can win *at the accuracy and seed it was certified with*. At a
    different ``e_pt2_tol`` the sector is certified in full again. The seed is always of one impurity
    occupation (the old mixed-valence widening is gone), so the record is reused unconditionally."""
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.ed.sector_solver import SectorPlanStore

    expansions = {"n": 0}
    real = CIPSISolver.expand

    def counting(self, *args, **kwargs):
        expansions["n"] += 1
        return real(self, *args, **kwargs)

    monkeypatch.setattr(CIPSISolver, "expand", counting)

    def solve(mu, store, e_pt2_tol=1e-12):
        expansions["n"] = 0
        solve_sector(
            _hamiltonian(mu=mu),
            IMPURITY_ORBITALS,
            BATH_STATES,
            {0: 2},
            tau=0,
            chain_restrict=False,
            dense_cutoff=1000,
            manifold=Lowest(),
            comm=comm,
            verbose=False,
            slaterWeightMin=0,
            de2_min=0,
            e_pt2_tol=e_pt2_tol,
            plan_store=store,
            shift=mu,
        )
        return expansions["n"]

    store = SectorPlanStore()
    full = solve(0.0, store)
    assert solve(0.01, store) < full, "the store did not skip a class at its own accuracy"
    assert solve(0.01, store, e_pt2_tol=1e-11) == full, "a record was reused at another accuracy"


@pytest.mark.parametrize("comm", COMMS)
def test_a_sector_too_large_to_certify_is_counted_as_uncertified(comm, monkeypatch):
    """A seed above ``GS_CERTIFY_MAX_SEED`` is solved by one expansion; the store says so, so the
    result record can, and a sector that is certified is counted as such."""
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.ed.sector_solver import SectorPlanStore

    def solve(store):
        solve_sector(
            _hamiltonian(),
            IMPURITY_ORBITALS,
            BATH_STATES,
            {0: 2},
            tau=0,
            chain_restrict=False,
            dense_cutoff=1000,
            manifold=Lowest(),
            comm=comm,
            verbose=False,
            slaterWeightMin=0,
            de2_min=0,
            e_pt2_tol=1e-12,
            plan_store=store,
        )
        counts = store.summary()
        return {key: counts[key] for key in ("certified_sectors", "uncertified_sectors", "recertified_sectors")}

    monkeypatch.setenv("GS_CERTIFY_MAX_SEED", "1")
    counts = solve(SectorPlanStore())
    assert counts == {"certified_sectors": 0, "uncertified_sectors": 1, "recertified_sectors": 0}, counts
    monkeypatch.delenv("GS_CERTIFY_MAX_SEED")
    counts = solve(SectorPlanStore())
    assert counts == {"certified_sectors": 1, "uncertified_sectors": 0, "recertified_sectors": 0}, counts


def test_with_spin_orbit_coupling_neither_spin_label_is_assumed_and_the_answer_is_exact():
    """Spin need not be a good quantum number: with a spin-mixing term neither ``S`` nor ``S_z`` is
    detected, only the parities split the seed, and the certified energy is still the exact one."""
    import itertools

    from impurityModel.ed.basis_transcription import build_dense_matrix
    from impurityModel.ed.manybody_basis import Basis
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1, soc=0.08)
    n_orb, n_imp_el = 20, 6
    dets = [
        sum((1 << (7 - o % 8)) << (8 * (2 - o // 8)) for o in occ).to_bytes(3, "big")
        for occ in itertools.combinations(range(n_orb), n_imp_el + 10)
    ]
    h_op.set_restrictions(None)
    h_op.set_weighted_restrictions(None)
    exact = float(np.linalg.eigvalsh(build_dense_matrix(Basis(imp, baths, initial_basis=dets, verbose=False), h_op))[0])
    basis, _solver = build_basis_and_solver(
        h_op,
        imp,
        baths,
        {0: n_imp_el},
        tau=0,
        chain_restrict=False,
        truncation_threshold=None,
        comm=None,
        verbose=False,
        frozen_occupations=None,
        weighted_restrictions=None,
        slaterWeightMin=1e-12,
        manifold=Lowest(),
    )
    plan = certification_plan(h_op, basis)
    # A per-determinant floor, not a residual target: 29 class expansions, seconds rather than minutes.
    loose = dict(dense_cutoff=1000, slaterWeightMin=1e-12, de2_min=1e-6, e_pt2_tol=None)
    assert not plan.su2 and all(job.two_sz is None for job in plan.jobs)
    es, *_rest = certify_sector(h_op, basis, plan, expand_kwargs=loose, dense_cutoff=1000, slater_weight_min=1e-12)
    assert abs(float(np.min(es)) - exact) < 1e-5


def test_a_cycle_hook_ends_the_expansion():
    """``CIPSISolver.cycle_hook`` is what lets a leaked class stop: ``True`` ends ``expand`` there."""
    h_op = _hamiltonian()
    solver = CIPSISolver(_seed(h_op, None))
    seed_size = len(solver.basis)
    calls = []
    solver.cycle_hook = lambda sv, e_ref, psi_refs: calls.append(len(sv.basis)) or True
    solver.expand(h_op, Lowest(), **EXPAND)
    assert solver.stopped_early and calls == [seed_size] and len(solver.basis) == seed_size


def test_a_spin_and_orbitally_degenerate_thermal_level_comes_back_whole(monkeypatch):
    """Review regression: cubic d7 with one bath set has an 8-fold ground level (spin x orbital). The
    certified ``Within`` returned 5 of its states -- spin partners were generated from the winning
    class only, so the other in-window class's rows stayed at seed quality -- where a plain
    expansion returns all 8. Exact diagonalization of the whole sector is the oracle."""
    import itertools

    from impurityModel.ed.basis_transcription import build_dense_matrix
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.ed.manybody_basis import Basis
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    n_imp_el, n_orb = 7, 20
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1)
    dets = [
        sum((1 << (7 - o % 8)) << (8 * (2 - o // 8)) for o in occ).to_bytes(3, "big")
        for occ in itertools.combinations(range(n_orb), n_imp_el + 10)
    ]
    h_op.set_restrictions(None)
    h_op.set_weighted_restrictions(None)
    exact = np.linalg.eigvalsh(build_dense_matrix(Basis(imp, baths, initial_basis=dets, verbose=False), h_op))
    multiplicity = int(np.sum(exact - exact[0] < 1e-6))
    assert multiplicity == 8 and exact[multiplicity] - exact[0] > 0.1
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1)
    result = solve_sector(
        h_op,
        imp,
        baths,
        {0: n_imp_el},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Within(1e-6),
        comm=None,
        verbose=False,
        slaterWeightMin=0,
        de2_min=0,
        e_pt2_tol=1e-8,
    )
    got = np.sort(np.real(result.es))
    assert len(got) == multiplicity
    np.testing.assert_allclose(got, exact[:multiplicity], atol=1e-6)
    check = result.solver.manifold_check
    assert (check["found"], check["expected"], check["window_complete"]) == (8, 8, True)


def test_a_thermal_manifold_short_of_its_level_is_reported(monkeypatch, capsys):
    """The completeness check, fed the 8-fold cubic d7 level with three of its states dropped: the
    two hard labels at the winning energy, times the ``2S + 1 = 4`` of its ``<S^2>``, bound it at 8."""
    from impurityModel.ed import sector_solver
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    seen = {}
    real = sector_solver.manifold_deficit

    def keep(plan, verdicts, es, psis, basis):
        seen.update(plan=plan, verdicts=verdicts, es=es, psis=psis, basis=basis)
        return real(plan, verdicts, es, psis, basis)

    monkeypatch.setattr(sector_solver, "manifold_deficit", keep)
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1)
    solve_sector(
        h_op,
        imp,
        baths,
        {0: 7},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Within(1e-6),
        comm=None,
        verbose=False,
        slaterWeightMin=0,
        de2_min=0,
        e_pt2_tol=1e-8,
    )
    order = np.argsort(np.real(seen["es"]))[:5]
    short = real(
        seen["plan"], seen["verdicts"], np.asarray(seen["es"])[order], seen["psis"].select(list(order)), seen["basis"]
    )
    assert short == (5, 8)


@pytest.mark.parametrize("eps_b", [-1.0, -1.5, -3.0])
def test_labels_with_equal_seed_spectra_but_different_baths_are_both_expanded(eps_b):
    """Review regression: two orbitals with the same onsite level and hybridization but differently
    fitted bath levels give two parity labels with identical seed spectra of ``P H P`` and
    ``P H Q H P`` -- the bath energies enter only through ``Q H Q``. Deduplicating on those spectra
    expanded one label only and missed the ground state by 0.04 (``eps_b = -1.5``) to 0.12 (-3.0)."""
    from impurityModel.ed import atomic_physics
    from impurityModel.ed.interaction_models import kanamori_u4
    from impurityModel.ed.lie_algebra import tensors_to_operator
    from impurityModel.test.symmetry.test_seed_sectors import N_IMP, N_ORB

    def hamiltonian():
        h = np.zeros((N_ORB, N_ORB), dtype=complex)
        for spin in range(2):
            for orbital, eps in enumerate((-1.0, eps_b)):
                i = orbital + 2 * spin
                h[i + N_IMP, i + N_IMP] = eps
                h[i, i + N_IMP] = h[i + N_IMP, i] = 0.8
        u = ManyBodyOperator(atomic_physics.getUop_from_rspt_u4(kanamori_u4(2, 4.0, 0.8)))
        return tensors_to_operator(h) + u

    exact = _exact_ground_energy(hamiltonian(), n_electrons=5)
    h_op = hamiltonian()
    basis, _solver = build_basis_and_solver(
        h_op,
        IMPURITY_ORBITALS,
        BATH_STATES,
        {0: 1},
        tau=0,
        chain_restrict=False,
        truncation_threshold=None,
        comm=None,
        verbose=False,
        frozen_occupations=None,
        weighted_restrictions=None,
        slaterWeightMin=0,
        manifold=Lowest(),
    )
    plan = certification_plan(h_op, basis)
    es, *_rest = certify_sector(h_op, basis, plan, expand_kwargs=EXPAND, dense_cutoff=1000, slater_weight_min=0)
    assert abs(float(np.min(es)) - exact) < 1e-8


def test_a_class_held_by_the_cap_marks_the_sector_solve_cap_bound(monkeypatch):
    """A class can lose *because* the cap held it high. The sector solve callers read (the DC's cap
    calibration through ``truncation_report``) must say so even when the winner itself was unbound."""
    from impurityModel.ed import groundstate
    from impurityModel.ed.sector_certify import CertificationJob, ClassVerdict

    real = groundstate.solve_certified

    def with_a_capped_loser(*args, **kwargs):
        es, psis, sb, solver, verdicts = real(*args, **kwargs)
        assert solver.truncation_report is None, "the fixture's winner is capped itself"
        loser = ClassVerdict(
            CertificationJob(0, (1,), None, 1), es[0] + 1.0, 10, 0.0, True, False,
            truncation_report={"cap_hit": True, "threshold": 10, "memory_bound": False},
        )  # fmt: skip
        return es, psis, sb, solver, [*verdicts, loser]

    monkeypatch.setattr(groundstate, "solve_certified", with_a_capped_loser)
    _e0, result = _solve_sector(_hamiltonian(), None, Lowest())
    report = result.solver.truncation_report
    assert report is not None and report["cap_hit"] and "losing_class" in report


def test_a_tangent_violation_replaces_the_stored_record_and_is_a_full_certification(monkeypatch):
    """The recertification after a tangent violation is a full one: it replaces the stale record (mu and
    verdicts) and, being full, runs the window-overtake check the partial solve skips (review C4)."""
    from impurityModel.ed import groundstate
    from impurityModel.ed.sector_solver import SectorPlanStore

    store = SectorPlanStore()

    def solve(shift):
        return groundstate.solve_sector(
            _hamiltonian(),
            IMPURITY_ORBITALS,
            BATH_STATES,
            {0: 2},
            tau=0,
            chain_restrict=False,
            dense_cutoff=1000,
            manifold=Lowest(),
            comm=None,
            verbose=False,
            slaterWeightMin=0,
            de2_min=0,
            e_pt2_tol=1e-12,
            plan_store=store,
            shift=shift,
        )

    solve(0.0)
    (key,) = store.records
    first = store.records[key]
    assert len(first.plan.jobs) > 1
    store.overtake = None
    only_calls = []
    real = groundstate.solve_certified

    def spy(*args, **kwargs):
        only_calls.append(kwargs.get("only"))
        return real(*args, **kwargs)

    monkeypatch.setattr(groundstate, "solve_certified", spy)
    monkeypatch.setattr(SectorPlanStore, "violated", lambda self, key, mu, verdicts: True)
    monkeypatch.setattr(SectorPlanStore, "jobs_at", lambda self, key, mu, window=0.0: {0})
    solve(0.05)
    assert only_calls == [{0}, None], only_calls
    assert store.records[key] is not first and store.records[key].mu == 0.05
    assert key in store.recertified
    assert store.overtake is not None, "the full recertification must run the overtake check"


def test_a_leaked_class_stops_only_once_it_has_settled_near_a_finished_one():
    from impurityModel.ed.sector_certify import LEAK_ENERGY_TOL, LEAK_PLATEAU_TOL, _has_leaked

    finished = [-1.0]
    near = -1.0 + 0.5 * LEAK_ENERGY_TOL
    assert _has_leaked(0.0, near, near + 0.1 * LEAK_PLATEAU_TOL, finished)
    # Still descending through the band: it may be on its way to a new, lower level.
    assert not _has_leaked(0.0, near, near + 10 * LEAK_PLATEAU_TOL, finished)
    # Still in its own class, or not near any finished level.
    assert not _has_leaked(0.9, near, near, finished)
    assert not _has_leaked(0.0, -0.5, -0.5, finished)


def test_the_store_expands_a_stopped_class_with_the_class_it_leaked_into():
    from impurityModel.ed.sector_certify import CertificationPlan
    from impurityModel.ed.sector_solver import SectorPlanStore

    # Class 2 leaked into class 1's state (stopped near -0.95): its energy bounds nothing.
    jobs, verdicts = zip(_verdict(0, -1.00, 8.6), _verdict(1, -0.95, 8.7), _verdict(2, -0.9496, 8.6, stopped=True))
    store = SectorPlanStore()
    store.record("N6", CertificationPlan(list(jobs), {}, [], False, {}), 0.0, verdicts)
    assert store.jobs_at("N6", 0.0) == {0}
    assert store.jobs_at("N6", 0.1) == {0, 1, 2}


def test_a_solve_above_its_certified_tangent_is_a_violation():
    from impurityModel.ed.sector_certify import CertificationPlan
    from impurityModel.ed.sector_solver import SectorPlanStore

    jobs, verdicts = zip(_verdict(0, -1.00, 8.6), _verdict(1, -0.95, 8.7))
    store = SectorPlanStore()
    store.record("N6", CertificationPlan(list(jobs), {}, [], False, {}), 0.0, verdicts)
    # At mu = 0.01 the tangent predicts -1.086 for class 0; landing there is fine, 0.01 above is not.
    _job, on_tangent = _verdict(0, -1.0 - 0.01 * 8.6, 8.6)
    _job, above = _verdict(0, -1.0 - 0.01 * 8.6 + 0.01, 8.6)
    assert not store.violated("N6", 0.01, [on_tangent])
    assert store.violated("N6", 0.01, [above])


def test_the_ground_state_certifies_its_winning_sector_once(monkeypatch):
    """``solve_ground_state``'s walk and thermal solve share one store and one handoff: the thermal solve does not
    expand every class of the sector a second time."""
    from impurityModel.ed import sector_certify, sector_solver
    from impurityModel.test.support.ground_state import solve_ground_state

    calls = {"n": 0}
    real = sector_certify._expand_job

    def counted(*args, **kwargs):
        calls["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(sector_certify, "_expand_job", counted)

    def run():
        calls["n"] = 0
        gs = solve_ground_state(
            _hamiltonian(), IMPURITY_ORBITALS, BATH_STATES, {0: 2}, tau=1e-3, slaterWeightMin=0, comm=None,
            verbose=0, de2_min=0, e_pt2_tol=1e-12, use_hf_seed=False,
        )  # fmt: skip
        return np.sort(np.real(gs.es)), calls["n"]

    es_shared, n_shared = run()
    # Fresh: no store record and no walk certificate (:class:`sector_solver.GsHandoff`) to start from.
    monkeypatch.setattr(sector_solver.SectorPlanStore, "jobs_at", lambda self, key, mu, window=0.0: None)
    monkeypatch.setattr(sector_solver.GsHandoff, "take", lambda self, *a, **k: None)
    es_fresh, n_fresh = run()
    assert n_shared < n_fresh
    np.testing.assert_allclose(es_shared, es_fresh, atol=1e-10)


def test_the_window_overtake_is_the_crossover_measured_against_the_window(monkeypatch):
    """The crossover toy's winner overtakes the seed-lowest class (the atomic triplet): the ratio is
    that overtake, in units of the winner's own spread, over the window's ``window / sigma_max`` --
    so it halves when the window factor doubles, and is positive here."""
    from impurityModel.ed.sector_certify import window_overtake

    monkeypatch.delenv("GS_CERTIFY_WINDOW", raising=False)
    ratios = []
    for factor in ("3", "6"):
        monkeypatch.setenv("GS_CERTIFY_WINDOW_FACTOR", factor)
        _energy, plan, verdicts = _certify(_hamiltonian(), None)
        ratios.append(window_overtake(plan, verdicts))
    assert ratios[0] is not None and ratios[0] > 0.0, ratios
    assert ratios[1] == pytest.approx(ratios[0] / 2, rel=1e-6)


def test_the_ranking_rule_never_settles_the_nio_d6_winner_and_bounds_a_loser_above_it():
    """Pass 1's stopping rule against recorded NiO 10-bath d6 trajectories (per-cycle class energies).

    The winner's drops shrink once (0.021) before it crosses into the ground state (0.042, 0.064):
    no prefix of its trajectory may count as settled, or pass 1 would rank the ground state 0.13
    high. A loser that has settled must be bounded above the winner's energy, or pass 2 would waste
    a full expansion on it."""
    from impurityModel.ed.sector_certify import _ranking_remaining

    winner = [-41.09834, -42.45474, -42.97355, -43.13595, -43.15667, -43.19871, -43.26283, -43.32773, -43.32777]
    assert all(_ranking_remaining(winner[: k + 1]) is None for k in range(len(winner) - 1))
    loser = [-41.38547, -42.46083, -43.01510, -43.14906, -43.16474, -43.16816, -43.18348, -43.19211, -43.19666,
             -43.19897, -43.20010, -43.20066, -43.20094, -43.20103, -43.20105]  # fmt: skip
    settled = [k for k in range(len(loser)) if _ranking_remaining(loser[: k + 1]) is not None]
    assert settled, "the loser never settled"
    k = settled[0]
    assert loser[k] - _ranking_remaining(loser[: k + 1]) > winner[-1] + 0.05
    assert _ranking_remaining([-1.0, -1.0005, -1.0004, -1.0006]) is None  # a rise is not settling


def test_a_class_whose_state_left_its_class_is_marked_leaked_even_unstopped(monkeypatch):
    """A class that converged into another class's state without being stopped (nothing had finished
    there yet) carries that state's energy; at another shift it may stay in its own state, far
    above, which the store read as a broken tangent (NiO d5: 0.18 above, the sector re-certified).
    Its verdict must say it leaked, so the store neither checks nor trusts it."""
    from impurityModel.ed import seed_sectors

    monkeypatch.setattr(seed_sectors, "class_weight", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr("impurityModel.ed.sector_certify._has_leaked", lambda *args: False)
    _energy, _plan, verdicts = _certify(_hamiltonian(), None)
    classed = [v for v in verdicts if v.job.seed_class is not None]
    assert classed, "the fixture has no class expansions"
    assert all(v.stopped_early for v in classed)


def test_davidson_runs_only_where_a_class_penalty_holds_the_expansion(monkeypatch):
    """Davidson stays in its start's symmetry sector, so it is safe only under a ``ClassPenalty``.

    A label with at most one class in the window is expanded whole (``seed_class=None``) with no
    penalty: a plain expansion inside the hard label, where spin and orbital traps remain and
    only Lanczos growing the generic start vector escapes them. A dense cutoff of 1 sends every
    solve down the sparse path, where the choice is made.
    """
    h_op = _hamiltonian()
    basis = _seed(h_op, None)
    plan = certification_plan(h_op, basis)
    assert any(job.seed_class is None for job in plan.jobs)
    calls = []
    original = CIPSISolver._solve_lowest

    def record(self, *args, **kwargs):
        calls.append((self.davidson, self.matrix_hook is not None))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(CIPSISolver, "_solve_lowest", record)
    sparse = dict(EXPAND, dense_cutoff=1)
    es, *_rest = certify_sector(h_op, basis, plan, expand_kwargs=sparse, dense_cutoff=1, slater_weight_min=0)
    assert any(davidson for davidson, _ in calls)
    assert any(not hooked for _, hooked in calls)
    assert all(hooked for davidson, hooked in calls if davidson), calls
    assert abs(float(np.min(es)) - _exact_ground_energy(h_op)) < 1e-8


def test_a_class_verdict_below_the_dense_cutoff_is_a_lanczos_solve_on_rank_0(monkeypatch):
    """The verdict -- the unpenalized lowest state of a class basis, in whatever sector -- is solved
    by Lanczos from the generic start vector (never Davidson), serially on rank 0 below the dense
    cutoff, and is exact. ``CLASS_DENSE_MAX=1`` puts this fixture's small bases above that threshold."""
    import impurityModel.ed.cipsi_solver as cs

    monkeypatch.setattr(cs, "CLASS_DENSE_MAX", 1)
    h_op = _hamiltonian()
    basis = _seed(h_op, None)
    plan = certification_plan(h_op, basis)
    calls = []
    original = CIPSISolver._solve_lowest

    def record(self, *args, serial=False, **kwargs):
        calls.append((self.davidson, serial))
        return original(self, *args, serial=serial, **kwargs)

    monkeypatch.setattr(CIPSISolver, "_solve_lowest", record)
    es, *_rest = certify_sector(h_op, basis, plan, expand_kwargs=EXPAND, dense_cutoff=1000, slater_weight_min=0)
    assert (False, True) in calls, calls
    assert abs(float(np.min(es)) - _exact_ground_energy(h_op)) < 1e-8


@pytest.mark.parametrize("comm", COMMS)
def test_a_sparse_lowest_solve_of_few_nonzeros_runs_on_rank_0(comm, monkeypatch):
    """Above the dense cutoff, a ``Lowest`` solve whose operator has at most ``LOWEST_SERIAL_NNZ``
    nonzeros is gathered onto rank 0 (``serial``): distributed, every iteration of so small a
    problem is collective waiting. Above the bound it stays distributed; the energy is the same."""
    import impurityModel.ed.cipsi_solver as cs

    h_op = _hamiltonian()
    energies = []
    calls = []
    original = cs.solve_lowest

    def record(*args, serial=False, **kwargs):
        calls.append(serial)
        return original(*args, serial=serial, **kwargs)

    monkeypatch.setattr(cs, "solve_lowest", record)
    for bound, expected in ((cs.LOWEST_SERIAL_NNZ, True), (0, False)):
        monkeypatch.setattr(cs, "LOWEST_SERIAL_NNZ", bound)
        calls.clear()
        solver = CIPSISolver(_seed(h_op, comm))
        es, _psis = solver.get_eigenvectors(h_op, Lowest(), dense_cutoff=1, slaterWeightMin=0)
        assert calls == [expected]
        energies.append(float(np.min(es)))
    assert abs(energies[0] - energies[1]) < 1e-10


def _union_size_at_the_window_solve(monkeypatch, cap, capsys=None):
    """``(sizes of the basis the thermal window's expansion starts on, the solve's result)`` on cubic d7."""
    from impurityModel.ed import sector_solver
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    sizes = []
    real = sector_solver.CIPSISolver

    class Spy(real):
        def expand(self, h_op, manifold, **kwargs):
            sizes.append(self.basis.size)
            return super().expand(h_op, manifold, **kwargs)

    monkeypatch.setattr(sector_solver, "CIPSISolver", Spy)
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1)
    result = solve_sector(
        h_op,
        imp,
        baths,
        {0: 7},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Within(1e-6),
        comm=None,
        verbose=False,
        slaterWeightMin=0,
        de2_min=0,
        e_pt2_tol=1e-8,
        truncation_threshold=cap,
    )
    return sizes, result


def test_the_thermal_union_is_built_within_the_cap_and_unchanged_when_it_fits(monkeypatch):
    """The window solve costs more per determinant than a class expansion, so the union it starts on must
    not pass the cap (it used to: whole classes and all their spin partners went in before the first check,
    and only the expansion's exit truncated). A union that fits is the same set as before."""
    natural, wide = _union_size_at_the_window_solve(monkeypatch, 100_000)
    union = natural[-1]
    assert wide.solver.manifold_check["found"] == 8 and wide.solver.manifold_check["expected"] == 8
    assert wide.solver.manifold_check["window_complete"], wide.solver.manifold_check
    assert union == 240  # the seed's 120 determinants and the partner rows of the 8-fold level

    cap = union - 40  # under what the winning level's classes and their partner rows need
    sizes, capped = _union_size_at_the_window_solve(monkeypatch, cap)
    # The union does not fit, so the window is solved block by block (hard labels are exact symmetries), each
    # under the full cap: every expansion starts within the cap and the whole 8-fold level is found.
    assert sizes[-1] <= cap < union, (sizes[-1], cap, union)
    check = capped.solver.manifold_check
    assert check["found"] == check["expected"] == 8, check
    assert check["window_complete"], check
    report = capped.solver.truncation_report
    assert report is not None and report["union_cut"]["per_label"] == 2
    assert not report["cap_bound"]
    es = np.asarray(capped.es)
    assert np.ptp(es) < 1e-8
    assert np.allclose(es, np.asarray(wide.es), atol=1e-8)
    assert wide.solver.truncation_report is None or "union_cut" not in wide.solver.truncation_report
    assert wide.solver.convergence_report["manifold_check"]["window_complete"]


@pytest.mark.parametrize("tail, rerun", [(0.010, False), (0.020, True)])
def test_pass_2_reruns_a_ranked_class_only_if_its_bound_reaches_the_lowest_energy(monkeypatch, tail, rerun):
    """A ranked class at ``E`` may still fall by ``tail`` to ``lower = E - tail``; pass 2 continues it
    only if that bound reaches the lowest energy found, within the class's own error bar.

    The class sits 0.015 above a converged winner with no expansion residual. With ``tail = 0.010``
    its bound stays 0.005 above the winner: it cannot win and must not be continued. With
    ``tail = 0.020`` the bound reaches 0.005 below the winner, and it must be. The ranking ``tail`` is
    already in ``lower``; ``ClassVerdict.residual_pt2`` carries it too, so counting that residual as
    the error bar as well widens the reach to ``2 * tail``."""
    from types import SimpleNamespace

    from impurityModel.ed import sector_certify
    from impurityModel.ed.sector_certify import CertificationJob, CertificationPlan, ClassVerdict

    e_win, e_ranked = -1.0, -1.0 + 0.015
    jobs = [CertificationJob(None, (0,), None, 1), CertificationJob(None, (1,), None, 1)]
    plan = CertificationPlan(jobs, {}, [], False, {})
    calls = []

    def fake_expand_job(h_op, basis, plan, job, finished, *args, rank=False, keys=None, window=None, **_):
        k = jobs.index(job)
        calls.append((k, rank))
        if k == 0 or not rank:
            verdict = ClassVerdict(job, e_win if k == 0 else e_ranked, 1, 0.0, False, False)
        else:
            verdict = ClassVerdict(job, e_ranked, 1, tail, False, False, ranked=True, lower=e_ranked - tail)
        ended_on = SimpleNamespace(packed_keys=lambda: [], weighted_restrictions=None)
        return verdict, np.array([verdict.energy]), None, ended_on, None

    monkeypatch.setattr(sector_certify, "_expand_job", fake_expand_job)
    basis = SimpleNamespace(is_distributed=False, comm=None, weighted_restrictions=None, truncation_threshold=np.inf)
    h_op = SimpleNamespace(set_weighted_restrictions=lambda w: None)
    certify_sector(h_op, basis, plan, expand_kwargs={}, dense_cutoff=1000, slater_weight_min=0)
    assert ((1, False) in calls) == rerun, calls


def test_a_verbose_certification_reports_each_class_by_pass_and_ends_with_a_table(capsys):
    h_op = _hamiltonian()
    basis = _seed(h_op, None)
    plan = certification_plan(h_op, basis)
    certify_sector(h_op, basis, plan, expand_kwargs=EXPAND, dense_cutoff=1000, slater_weight_min=0, verbose=True)
    out = capsys.readouterr().out
    n_expanded = sum(1 for job in plan.jobs if job.image_of is None)
    assert out.count("[pass 1]") == n_expanded
    assert "PT2" in out and " s)" in out
    table = out.split("class table:")[1]
    assert table.count("\n    2Sz=") == len(plan.jobs)  # every job, mirrors included


@pytest.mark.parametrize("comm", COMMS)
def test_a_closed_shell_seed_is_widened_so_the_other_symmetry_class_is_expanded(comm, monkeypatch):
    """Review S1: one determinant spans one symmetry class and ``H|seed>`` never leaves it. The sector
    here (4 impurity electrons, 2 valence) has its ground state in a class the seed cannot reach; the
    seed is widened by its single excitations, re-planned on more than one job, and the solve is exact."""
    from impurityModel.ed import groundstate, sector_certify, sector_solver
    from impurityModel.test.support import gs_oracle

    h_op, imp, bath, _N0, n_orb, n_val, _ = gs_oracle.pinned_model(11, 77)
    plans = []
    real = sector_certify.certification_plan

    def spy(*args, **kwargs):
        plans.append(real(*args, **kwargs))
        return plans[-1]

    monkeypatch.setattr(groundstate, "certification_plan", spy)
    result = groundstate.solve_sector(
        h_op,
        imp,
        bath,
        {0: 4},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Lowest(),
        comm=comm,
        verbose=False,
        truncation_threshold=np.inf,
        plan_store=sector_solver.SectorPlanStore(),
    )
    exact = gs_oracle.exact_spectra(h_op, n_orb)[4 + n_val][0]
    assert len(plans) == 2 and len(plans[0].jobs) == 1 and len(plans[1].jobs) > 1
    assert float(np.min(np.real(result.es))) == pytest.approx(exact, abs=1e-6)


@pytest.mark.parametrize("comm", COMMS)
def test_a_closed_shell_seed_whose_widening_is_too_big_is_counted_as_uncertified(comm, monkeypatch):
    """Review S1, large seeds: when the single excitations do not fit under GS_CERTIFY_MAX_SEED the seed
    stays as it is, and the sector is reported uncertified instead of recorded as certified."""
    from impurityModel.ed import groundstate, sector_solver
    from impurityModel.test.support import gs_oracle

    monkeypatch.setenv("GS_CERTIFY_MAX_SEED", "5")
    h_op, imp, bath, _N0, _n_orb, _n_val, _ = gs_oracle.pinned_model(11, 77)
    store = sector_solver.SectorPlanStore()
    groundstate.solve_sector(
        h_op,
        imp,
        bath,
        {0: 4},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Lowest(),
        comm=comm,
        verbose=False,
        truncation_threshold=np.inf,
        plan_store=store,
    )
    assert len(store.uncertified) == 1 and not store.records


def test_the_window_check_counts_the_levels_above_the_lowest_one():
    """A CrI3-shaped window: three levels of distinct energy, one hard label each. Two states in hand against
    the three the classes make is flagged; the lowest level alone (``expected = 1``) would not be (review C7)."""
    from impurityModel.ed.sector_solver import window_deficit

    verdicts = [_verdict(k, e, 8.0)[1] for k, e in enumerate((-1.00, -0.99, -0.98))]
    assert window_deficit(verdicts, np.array([-1.0, -0.99]), 0.05, 1) == (2, 3)
    assert window_deficit(verdicts, np.array([-1.0, -0.99, -0.98]), 0.05, 1) == (3, 3)
    # A class outside the window, or one that leaked into another's state, adds nothing.
    far = _verdict(3, -0.5, 8.0)[1]
    _job, leaked = _verdict(4, -0.985, 8.0, stopped=True)
    assert window_deficit([*verdicts, far, leaked], np.array([-1.0, -0.99, -0.98]), 0.05, 1) == (3, 3)


def test_a_class_that_holds_two_window_states_makes_the_window_expect_both():
    """CrI3's reduced cluster: three classes, four states in the window. A class's converged levels count, so
    the expected count is 4 where one state per label said 3 (review C7); two classes of one label may share
    states, so they add by maximum, not by sum."""
    from dataclasses import replace

    from impurityModel.ed.sector_solver import window_deficit

    v = [_verdict(k, e, 8.0)[1] for k, e in enumerate((-1.00, -0.99, -0.98))]
    v[1] = replace(v[1], levels=(-0.99, -0.97))
    assert window_deficit(v, np.array([-1.0, -0.99, -0.98]), 0.05, 1) == (3, 4)
    assert window_deficit(v, np.array([-1.0, -0.99, -0.98, -0.97]), 0.05, 1) == (4, 4)
    twin = _verdict(1, -0.99, 8.0)[1]  # the same label (k=1), another class with the same two states
    twin = replace(twin, levels=(-0.99, -0.97))
    assert window_deficit([*v, twin], np.array([-1.0, -0.99, -0.98, -0.97]), 0.05, 1) == (4, 4)


def test_the_first_window_solve_is_prepared_for_what_the_classes_have_found():
    """Each class inside the window counts with its levels there and stands for whole multiplets. Classes within their
    error bars of each other may share a level, whose copies the start block has to exceed."""
    from dataclasses import replace

    from impurityModel.ed.sector_solver import _MOST_COPIES, expected_window

    v = [_verdict(k, e, 8.0)[1] for k, e in enumerate((-1.0, -1.0 + 5e-6, -0.98, -0.5))]
    v[0] = replace(v[0], levels=(-1.0, -0.97))
    _job, leaked = _verdict(4, -0.99, 8.0, stopped=True)
    v.append(leaked)
    assert expected_window(v, 0.05, 1) == (4, 2)
    assert expected_window(v, 0.05, 5) == (20, 10)
    assert expected_window(v, 0.05, 5, labels={(2, ())}) == (5, 5)
    assert expected_window(v, 0.05, 40) == (160, _MOST_COPIES)
    assert expected_window(v, 0.6, 1) == (5, 2)


@pytest.mark.mpi
@pytest.mark.parametrize("cap, widths", [(np.inf, [16]), (700, [11, 6])])
def test_a_window_of_certified_classes_is_solved_once(monkeypatch, cap, widths):
    """The 15-fold level of a cubic d6 shell, in one basis or in blocks of 10 and 5 states: the classes tell how many
    copies there are, so the start block has one column more and no fallback looks for others."""
    from impurityModel.ed import eigensolvers
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    solves, real = [], eigensolvers.trlm

    def spy(psi0, *args, **kwargs):
        if kwargs.get("window") is not None:
            solves.append((psi0.shape[1], kwargs["num_wanted"], kwargs.get("locked") is not None))
        return real(psi0, *args, **kwargs)

    monkeypatch.setattr(eigensolvers, "trlm", spy)
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1, real_cubic=True)
    result = solve_sector(
        h_op, imp, baths, {0: 6}, tau=0, chain_restrict=False, dense_cutoff=100, manifold=Within(1e-6),
        comm=MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None, verbose=False, slaterWeightMin=0, de2_min=0,
        e_pt2_tol=1e-8, truncation_threshold=cap,
    )  # fmt: skip
    check = result.solver.manifold_check
    assert check["certified"] and check["found"] == check["expected"] == 15
    assert solves == [(width, width - 1 + 10, False) for width in widths]


def test_a_class_is_in_the_window_by_its_own_error_bar_not_the_largest_residual_of_another(monkeypatch):
    """Review B2: the window's membership is ``E - E_min <= within + own error``; a loose class elsewhere used to
    widen the margin of every class (``within + max residual``) and admit a class the window does not contain."""
    from impurityModel.ed.sector_certify import EXPANSION_ENERGY_FLOOR, _classes_in_window

    verdict_of = {}
    for k, (energy, residual) in enumerate([(0.0, 1e-2), (0.2, 1e-9), (0.3, 0.4), (5e-4, 1e-9)]):
        verdict_of[k] = _verdict(k, energy, 4, residual)[1]
    keys = {k: object() for k in verdict_of}
    inside = _classes_in_window(verdict_of, keys, 0.0, 1e-3)
    # 0: the winner. 3: 5e-4 <= 1e-3. 2: 0.3 <= within + its own 0.4. 1: 0.2 > 1e-3 + 1e-9 + floor, although the
    # largest residual (0.4) in the sector would have admitted it.
    assert inside == [0, 3, 2]
    assert 1e-3 + 1e-9 + EXPANSION_ENERGY_FLOOR < 0.2
    assert _classes_in_window(verdict_of, {0: keys[0], 1: keys[1]}, 0.0, 1e-3) == [0]


def test_a_leaked_class_is_in_the_window_only_if_the_class_whose_state_it_ended_in_is():
    """NiO: a class outside the window (27.4 mRy, window 23) was kept there because its state had leaked into another
    class's, and its error bar was extrapolated from a trajectory between the two states (9 mRy). Its symmetry block
    was then solved for nothing. The class that has the state as its own knows its energy better, if there is one."""
    from dataclasses import replace

    from impurityModel.ed.sector_certify import CertificationJob, _classes_in_window

    def verdict(label, seed_class, energy, error, leaked=False):
        job = CertificationJob(two_sz=label, parity=(), seed_class=seed_class, n_seed=1)
        return replace(_verdict(0, energy, 4, error, stopped=leaked)[1], job=job)

    def inside(*others):
        verdict_of = dict(enumerate([verdict(0, 0, 0.0, 1e-5), *others]))
        return _classes_in_window(verdict_of, dict.fromkeys(verdict_of), 0.0, 23.0e-3)

    leaked = verdict(1, 1, 27.377e-3, 9.0e-3, leaked=True)
    assert inside(leaked) == [0, 1], "the only class that has seen the state"
    assert inside(leaked, verdict(1, 0, 27.367e-3, 1e-5)) == [0]
    assert inside(leaked, verdict(2, 0, 27.367e-3, 1e-5)) == [0, 1], "a state of another hard label is another state"
    assert inside(leaked, verdict(1, 0, 27.380e-3, 1e-5)) == [0, 1], "its state lies below that class's"
    assert inside(leaked, verdict(1, 0, 25.0e-3, 1e-5)) == [0, 1], "too far below to be the state it ended in"
    # Which of two classes just below it leaked into is not known: the one that may still fall furthest counts.
    assert inside(leaked, verdict(1, 0, 27.367e-3, 1e-5), verdict(1, 2, 27.0e-3, 5e-3)) == [0, 3, 1]
    # A class that did not leak has a state of its own, whatever lies next to it; and one in the window by its energy
    # is in it.
    own = verdict(1, 1, 27.377e-3, 9.0e-3)
    assert inside(own, verdict(1, 0, 27.367e-3, 1e-5)) == [0, 1]
    assert inside(verdict(1, 1, 22.8e-3, 9e-3, leaked=True), verdict(1, 0, 22.7e-3, 1e-5)) == [0, 2, 1]


def test_the_window_warning_names_the_memory_when_it_held_a_class():
    """A class held by the memory limit cannot be helped by a larger cap: the advice must not say so
    (CrI3 -n 4 printed "raise the cap" while the memory, not the cap, had stopped it)."""
    from types import SimpleNamespace

    from impurityModel.ed.sector_solver import _raise_cap_advice

    held = _raise_cap_advice([SimpleNamespace(memory_bound=False), SimpleNamespace(memory_bound=True)], widen="x")
    free = _raise_cap_advice([SimpleNamespace(memory_bound=False)], widen="x")
    assert "memory limit" in held and "will not help" in held
    assert "Raise the determinant cap" in free and "memory" not in free


def test_the_verdict_occupation_is_counted_over_the_orbitals_it_is_asked_for():
    """``occupation_orbitals`` sets what ``ClassVerdict.n_imp`` counts (the energy's slope in a shift that acts on
    those orbitals only); ``None`` is the whole impurity."""
    h_op = _hamiltonian()
    basis = _seed(h_op, None)
    plan = certification_plan(h_op, basis)

    def n_imp(orbitals):
        *_, verdicts = certify_sector(
            h_op,
            basis,
            plan,
            expand_kwargs=EXPAND,
            dense_cutoff=1000,
            slater_weight_min=0,
            occupation_orbitals=orbitals,
        )
        return [v.n_imp for v in verdicts]

    whole, one = n_imp(None), n_imp([0])
    assert min(whole) > 2.0 and max(one) <= 1.0 + 1e-9


@pytest.mark.parametrize("comm", COMMS)
def test_solve_sector_counts_the_plan_stores_active_orbitals(comm, monkeypatch):
    """The store's ``active_orbitals`` reach ``solve_certified`` on the certification and, when a class
    contradicts its record, on the recertification: drop either and the slope is counted over the wrong orbitals."""
    from impurityModel.ed import groundstate
    from impurityModel.ed.sector_solver import SectorPlanStore

    seen = []
    real = groundstate.solve_certified

    def spy(*args, **kwargs):
        seen.append(kwargs.get("occupation_orbitals", "missing"))
        return real(*args, **kwargs)

    monkeypatch.setattr(groundstate, "solve_certified", spy)
    store = SectorPlanStore(active_orbitals=[0, 1])
    for mu in (0.0, 0.01):
        groundstate.solve_sector(
            _hamiltonian(mu=mu), IMPURITY_ORBITALS, BATH_STATES, {0: 2},
            tau=0, chain_restrict=False, dense_cutoff=1000, manifold=Lowest(), comm=comm, verbose=False,
            slaterWeightMin=0, de2_min=0, e_pt2_tol=1e-12, plan_store=store, shift=mu,
        )  # fmt: skip
    assert seen and all(o == (0, 1) for o in seen), seen


@pytest.mark.parametrize(
    "check, why",
    [
        ({"found": 3, "expected": 3, "multiplet_split": {"spread": 1e-3}}, "multiplet_split"),
        ({"found": 2, "expected": 3, "multiplet_split": None}, "incomplete_manifold"),
        ({"found": 3, "expected": 3, "window_complete": False}, "incomplete_manifold"),
        ({"found": 3, "expected": 3, "certified": False}, "uncertified"),
        ({"found": 3, "expected": 3, "multiplet_split": None, "window_complete": True, "certified": True}, None),
    ],
)
def test_a_degraded_manifold_is_not_reported_converged(check, why):
    """``converged`` said True while the manifold was split, incomplete or uncertified (review GS8)."""
    from types import SimpleNamespace

    from impurityModel.ed.sector_solver import _record_union_cut

    solver = SimpleNamespace(
        convergence_report={"converged": True, "limited_by": None, "residual_pt2": 0.0},
        manifold_check=check,
        truncation_report=None,
    )
    _record_union_cut(solver, None, None, 10)
    assert solver.convergence_report["converged"] is (why is None)
    assert solver.convergence_report["limited_by"] == why


@pytest.mark.mpi
@pytest.mark.parametrize("comm", COMMS)
def test_an_uncertified_ground_state_sector_is_announced_once_at_every_verbosity(comm, monkeypatch, capsys):
    """B10: the walk names an uncertified sector only under verbose; the ground state built on it says so always."""
    from impurityModel.ed.sector_solver import SectorPlanStore
    from impurityModel.test.support.ground_state import solve_ground_state

    store = SectorPlanStore()

    def solve():
        solve_ground_state(
            _hamiltonian(), IMPURITY_ORBITALS, BATH_STATES, {0: 2}, tau=0.01, slaterWeightMin=0, comm=comm,
            verbose=0, plan_store=store,
        )  # fmt: skip
        return capsys.readouterr().out

    monkeypatch.setenv("GS_CERTIFY_MAX_SEED", "1")
    first, second = solve(), solve()
    root = comm is None or comm.rank == 0
    assert (first.count("not certified: its seed is above GS_CERTIFY_MAX_SEED") == 1) == root
    assert "GS_CERTIFY_MAX_SEED" not in second  # once per sector and store
    monkeypatch.delenv("GS_CERTIFY_MAX_SEED")
    store.clear()
    assert "not certified: its seed" not in solve()  # a certified sector is not announced


@pytest.mark.mpi
@pytest.mark.parametrize("cap", [894, 794, 700, 600])
def test_a_cubic_d6_level_split_across_labels_stays_whole_under_a_cap_below_the_thermal_union(monkeypatch, cap):
    """Real-cubic d6 has a 15-fold level whose members live in different hard labels, which no orbit of the
    detected group ties. One common cut of the thermal union (994 determinants) kept 10 of the 15 (the FeO
    shape); solving the window per label block, each under the full cap, keeps all of them degenerate. A block
    starts from the determinants of the seed that are its own."""
    from impurityModel.ed import sector_solver
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    seeds, union = [], sector_solver.add_classes
    monkeypatch.setattr(
        sector_solver, "add_classes", lambda seed, *a: seeds.append(set(seed.local_basis)) or union(seed, *a)
    )
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1, real_cubic=True)
    result = solve_sector(
        h_op,
        imp,
        baths,
        {0: 6},
        tau=0,
        chain_restrict=False,
        dense_cutoff=1000,
        manifold=Within(1e-6),
        comm=MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None,
        verbose=False,
        slaterWeightMin=0,
        de2_min=0,
        e_pt2_tol=1e-8,
        truncation_threshold=cap,
    )
    whole, *blocks = seeds
    assert len(blocks) >= 2 and all(block < whole for block in blocks)
    assert len(set().union(*blocks)) == sum(map(len, blocks))
    check = result.solver.manifold_check
    assert check["found"] == check["expected"] == 15, check
    es = np.sort(np.real(result.es))
    assert np.ptp(es[:15]) < 1e-9 * max(1.0, abs(es[0])), np.ptp(es[:15])
    assert result.solver.truncation_report["union_cut"]["per_label"] >= 2
    assert result.solver.convergence_report["converged"] is True
    window = result.solver.convergence_report["window"]
    assert window["width"] == 1e-6 and window["n_states"] == len(result.es) >= 15, window
    assert window["next_level_above"] is None or window["next_level_above"] > window["width"], window


def _window_of_a_cubic_shell(monkeypatch, n, cap, window, **model):
    """``(energies, window of every expansion)`` of a sector solved block by block, against its solve without a cap."""
    from impurityModel.ed import sector_solver
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    widths = []

    class Spy(sector_solver.CIPSISolver):
        def expand(self, h_op, manifold, **kwargs):
            widths.append(manifold.max_energy)
            return super().expand(h_op, manifold, **kwargs)

    monkeypatch.setattr(sector_solver, "CIPSISolver", Spy)
    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1, **model)

    def solve(truncation_threshold):
        widths.clear()
        result = solve_sector(
            h_op, imp, baths, {0: n}, tau=0, chain_restrict=False, dense_cutoff=100, manifold=Within(window),
            comm=MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None, verbose=False, slaterWeightMin=0, de2_min=0,
            e_pt2_tol=1e-8, truncation_threshold=truncation_threshold,
        )  # fmt: skip
        words, held = result.basis.chunks_per_state, result.basis.packed_keys().words
        for mine in result.psis.packed_keys(words).reshape(-1, words):
            assert (held == mine).all(axis=1).any(), "a state has a determinant that its basis lacks"
        return np.sort(np.real(result.es)), list(widths)

    want, one = solve(np.inf)
    assert one == [window], "premise: without a cap the window is solved at once"
    es, blocks = solve(cap)
    assert len(es) == len(want)
    np.testing.assert_allclose(es, want, atol=1e-6)
    return es - es[0], blocks


@pytest.mark.mpi
def test_a_block_is_solved_only_as_far_as_the_window_reaches_above_its_own_lowest_state(monkeypatch):
    """Cubic d6: two blocks hold the ground level, the lowest state of the third lies 1.0 above it. Of a window of 1.05
    only 0.05 is left there."""
    es, widths = _window_of_a_cubic_shell(monkeypatch, 6, 900, 1.05, real_cubic=True)
    assert len(es) == 25 and es[14] < 1e-6 and es[15] > 0.9
    assert widths[:2] == [1.05, 1.05] and widths[2:] == [pytest.approx(1.05 - es[15], abs=1e-3)]


@pytest.mark.mpi
def test_a_block_lying_lower_than_its_classes_said_is_solved_for_the_whole_window(monkeypatch):
    """Cubic d7: both blocks hold the ground level, and the second another one 0.95 above it. With a bound on its lowest
    state that is 0.9 too high, a reach of 0.08 would miss that level."""
    from impurityModel.ed import sector_solver

    monkeypatch.setattr(sector_solver, "_state_bound", lambda v, verdicts: v.energy + 0.9)
    es, widths = _window_of_a_cubic_shell(monkeypatch, 7, 200, 0.98)
    assert widths == [0.98, pytest.approx(0.08, abs=1e-6), 0.98]
    assert np.count_nonzero(np.abs(es - 0.952) < 1e-3) == 2


@pytest.mark.mpi
def test_a_spin_orbit_window_is_split_by_parity_blocks_when_the_union_exceeds_the_cap(monkeypatch):
    """With spin-orbit coupling the labels carry no 2 S_z: a block's node must not either (a node keyed on the
    determinant's S_z found no label of the window, review S2 H1)."""
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1, real_cubic=True, soc=0.15)
    result = solve_sector(
        h_op, imp, baths, {0: 6}, tau=0, chain_restrict=False, dense_cutoff=1000, manifold=Within(1e-6),
        comm=MPI.COMM_WORLD if MPI.COMM_WORLD.size > 1 else None, verbose=False, slaterWeightMin=0, de2_min=0,
        e_pt2_tol=1e-8, truncation_threshold=700,
    )  # fmt: skip
    check = result.solver.manifold_check
    assert check["found"] == check["expected"], check
    assert result.solver.truncation_report["union_cut"]["per_label"] >= 2


def test_a_per_label_solve_with_a_degraded_manifold_is_not_converged():
    """The blocks converged one by one, but a merged level with missing states is not a converged state."""
    from types import SimpleNamespace

    from impurityModel.ed.sector_solver import _record_union_cut

    def fake(found):
        return SimpleNamespace(
            truncation_report={"cycles": 1, "cap_bound": False},
            convergence_report={"converged": True},
            manifold_check={"found": found, "expected": 5, "multiplet_split": None, "certified": True},
        )

    solver = fake(4)
    _record_union_cut(solver, {"per_label": 2}, 100, 90)
    assert solver.convergence_report["converged"] is False
    assert solver.convergence_report["limited_by"] == "incomplete_manifold"
    assert solver.truncation_report["union_cut"]["per_label"] == 2

    healthy = fake(5)
    _record_union_cut(healthy, {"per_label": 2}, 100, 90)
    assert healthy.convergence_report["converged"] is True


@pytest.mark.mpi
@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason="compares a distributed solve with a serial one")
def test_the_per_label_window_does_not_depend_on_the_rank_count(monkeypatch):
    """The per-label window solve on all ranks finds the energies and the level a serial solve finds.

    (A rank owning no determinant is not forced here: the d6 fixture spreads over three ranks.)"""
    from impurityModel.ed.eigensolvers import Within
    from impurityModel.ed.groundstate import solve_sector
    from impurityModel.test.support.cubic_d_shell import cubic_d_shell

    _h, h_op, imp, baths = cubic_d_shell(n_bath_sets=1, real_cubic=True)

    def run(comm):
        r = solve_sector(
            h_op, imp, baths, {0: 6}, tau=0, chain_restrict=False, dense_cutoff=1000, manifold=Within(1e-6),
            comm=comm, verbose=False, slaterWeightMin=0, de2_min=0, e_pt2_tol=1e-8, truncation_threshold=600,
        )  # fmt: skip
        return np.sort(np.real(r.es))[:15], r.solver.manifold_check["found"], r.solver.truncation_report["union_cut"]

    dist = run(MPI.COMM_WORLD)
    serial = run(MPI.COMM_SELF)
    assert dist[1] == serial[1] == 15
    assert dist[2]["per_label"] == serial[2]["per_label"]
    assert np.allclose(dist[0], serial[0], atol=1e-8)
