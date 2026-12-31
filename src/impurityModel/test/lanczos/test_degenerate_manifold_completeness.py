"""A degenerate level with more copies than the start block has columns must still come back whole.

Block Lanczos started from ``p`` generic vectors reaches at most ``p`` copies of an exactly degenerate
eigenvalue: the Krylov space ``span{Q0, H Q0, H^2 Q0, ...}`` meets the eigenspace in
``rank(P Q0)`` dimensions, where ``P`` projects onto it. Found on the
SrMnO3 gap double-counting search (cap 8000, tau = 0.0025, thermal window 23 meV): a 10-fold level
17.6 meV above an exactly 5-fold ground level came back with 4 to 9 of its 10 copies, every one
converged to 1e-13. ``_energy_cut_indices`` certifies a manifold only by finding a state beyond the
cut, which it did, so nothing downstream saw the hole -- and a thermal manifold with missing copies
gives wrong Boltzmann weights, a wrong CIPSI selection and wrong Green's-function seeds.

The Hamiltonian here is that spectrum with no physics attached: ``U diag(lambda) U^H`` over a
one-particle determinant space, handed to ``get_eigenvectors`` as ``h_matrix``.
"""

import numpy as np
import pytest
import scipy.sparse as sps
from mpi4py import MPI

from impurityModel.ed.basis_transcription import build_state
from impurityModel.ed.BlockLanczosCore import block_inner
from impurityModel.ed.cipsi_solver import CIPSISolver
from impurityModel.ed.DistributedSparseMatrix import DistributedSparseMatrix
from impurityModel.ed.eigensolvers import Lowest, Within
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator

N_ORB = 64
GROUND = 5  # exactly degenerate ground level
EXCITED = 10  # exactly degenerate level inside the window, wider than the start block
E_EXCITED = 0.0176
CUT = 0.023  # the SrMnO3 window: energy_cut(tau=0.0025)
N_WINDOW = GROUND + EXCITED


def _singlet(orbital):
    b = bytearray(N_ORB // 8)
    b[orbital // 8] |= 1 << (7 - orbital % 8)
    return bytes(b)


@pytest.fixture(scope="module")
def system():
    comm = MPI.COMM_WORLD
    basis = Basis(
        impurity_orbitals={0: [list(range(N_ORB))]},
        bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=[_singlet(o) for o in range(N_ORB)],
        verbose=False,
        comm=comm,
    )
    n = len(basis)
    rng = np.random.default_rng(11)
    evals = np.concatenate([np.zeros(GROUND), np.full(EXCITED, E_EXCITED), np.linspace(0.12, 3.0, n - N_WINDOW)])
    U = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    h = (U * evals) @ U.conj().T
    h = 0.5 * (h + h.conj().T)
    return basis, sps.csr_matrix(h), U, evals


def _solve(basis, h, manifold, *, start=None, expected=None, dense_cutoff=10):
    """``get_eigenvectors`` on ``h``, from the columns ``start`` of an earlier solve if there was one. ``expected``: the
    states, and the copies of a level, that the solver is told to prepare its first window solve for."""
    psi_refs = None
    if start is not None:
        local = np.asarray(list(basis.local_indices), dtype=int)
        psi_refs = build_state(basis, start[local].T)
    solver = CIPSISolver(basis)
    if expected is not None:
        solver.expect_window(*expected)
    dummy = ManyBodyOperator({((0, "c"), (0, "a")): 0.0})
    h = DistributedSparseMatrix.from_scipy(
        sps.csc_array(h)[:, list(basis.local_indices)], basis.comm if basis.is_distributed else None, basis.offset
    )
    return solver.get_eigenvectors(
        dummy, manifold, psi_refs=psi_refs, h_matrix=h, dense_cutoff=dense_cutoff, slaterWeightMin=1e-12
    )


def _spy_trlm(monkeypatch):
    """Whether each Krylov solve from here on is a fallback round, one that has converged states locked."""
    from impurityModel.ed import eigensolvers

    rounds, real = [], eigensolvers.trlm

    def spy(*args, **kwargs):
        rounds.append(kwargs.get("locked") is not None)
        return real(*args, **kwargs)

    monkeypatch.setattr(eigensolvers, "trlm", spy)
    return rounds


def _assert_orthonormal_and_ascending(basis, e_ref, psis):
    """No eigenstate returned twice, and the order callers take columns by position in."""
    e = np.real(np.asarray(e_ref))
    assert np.all(np.diff(e) >= 0), f"eigenvalues not ascending: {e}"
    gram = block_inner(psis, psis, basis.is_distributed, basis.comm)
    np.testing.assert_allclose(gram, np.eye(len(e)), atol=1e-8)


@pytest.mark.mpi
@pytest.mark.parametrize("known", [False, True])
def test_a_degenerate_level_wider_than_the_block_comes_back_whole(system, known):
    """Whether or not the states of the ground level are known from the last cycle."""
    basis, h, U, evals = system
    e_ref, psis = _solve(basis, h, Within(CUT), start=U[:, :GROUND] if known else None)
    e = np.real(e_ref)
    assert len(e) == N_WINDOW, (
        f"the thermal window holds {N_WINDOW} states ({GROUND} ground + {EXCITED} at {E_EXCITED}); "
        f"got {len(e)}: {np.round(e, 5)}"
    )
    np.testing.assert_allclose(e, evals[:N_WINDOW], atol=1e-9)
    _assert_orthonormal_and_ascending(basis, e_ref, psis)


@pytest.mark.mpi
def test_a_lowest_request_on_a_degenerate_level_returns_exactly_one_state(system):
    """``Lowest`` -- the occupation walk and every double-counting sector solve. The one state asked
    for belongs to a 5-fold level. The completeness probe once ran here, locked only that one,
    "found" the other computed copies in the complement and returned them next to their originals:
    9 ground states for a 5-fold level, Gram error 0.76. A ``Lowest`` request claims nothing about
    the level's multiplicity and returns one state."""
    basis, h, U, _evals = system
    e_ref, psis = _solve(basis, h, Lowest(), start=U[:, :GROUND])
    assert len(e_ref) == psis.width == 1
    np.testing.assert_allclose(np.real(e_ref), [0.0], atol=1e-9)
    _assert_orthonormal_and_ascending(basis, e_ref, psis)


@pytest.mark.mpi
def test_a_level_just_above_the_cut_is_not_returned_twice():
    """A level within the degeneracy tolerance above the cut: outside the window, inside the probe's
    boundary. Left out of the locked set it was re-found, the found copies' energies landed at or
    below the cut, and the final cut kept both them and their originals -- a thermal level counted
    twice."""
    comm = MPI.COMM_WORLD
    basis = Basis(
        impurity_orbitals={0: [list(range(N_ORB))]},
        bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=[_singlet(o) for o in range(N_ORB)],
        verbose=False,
        comm=comm,
    )
    n = len(basis)
    rng = np.random.default_rng(12)
    edge = CUT + 5e-10  # the degeneracy tolerance here is 1e-9
    evals = np.concatenate([np.zeros(GROUND), np.full(3, edge), np.linspace(0.12, 3.0, n - GROUND - 3)])
    U = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    h = (U * evals) @ U.conj().T
    h = sps.csr_matrix(0.5 * (h + h.conj().T))
    e_ref, psis = _solve(basis, h, Within(CUT))
    _assert_orthonormal_and_ascending(basis, e_ref, psis)
    assert np.sum(np.abs(np.real(e_ref) - edge) < 1e-6) <= 3


@pytest.mark.mpi
@pytest.mark.parametrize("expected, rounds", [((GROUND, GROUND), 0), (None, 1)])
def test_a_solve_prepared_for_the_widest_level_needs_no_fallback(system, monkeypatch, expected, rounds):
    """Five copies are certified by six generic columns, in the one window solve. Four cannot tell whether there is a
    fifth, and a second solve looks for it."""
    basis, h, _U, evals = system
    solves = _spy_trlm(monkeypatch)
    e_ref, _psis = _solve(basis, h, Within(E_EXCITED / 2), expected=expected)
    np.testing.assert_allclose(np.real(e_ref), evals[:GROUND], atol=1e-9)
    assert solves == [False] + [True] * rounds


def _window_solve(system, *, n_random, max_energy=CUT):
    from impurityModel.ed import eigensolvers

    basis, h, _U, _evals = system
    comm = basis.comm if basis.is_distributed else None
    h_dist = DistributedSparseMatrix.from_scipy(sps.csc_array(h)[:, list(basis.local_indices)], comm, basis.offset)
    hashes = np.fromiter((state.get_hash() for state in basis.local_basis), dtype=np.uint64)
    return eigensolvers.solve_window(
        h_dist,
        comm,
        hashes,
        max_energy=max_energy,
        deg_tol=1e-8,
        tol=1e-11,
        num_wanted=4,
        n_global=len(basis),
        n_random=n_random,
    )


@pytest.mark.mpi
@pytest.mark.parametrize("n_random", [1, 2, 9])
def test_a_level_wider_than_the_start_block_is_completed_by_the_fallback(system, monkeypatch, n_random):
    """10 copies against 2 generic columns, or 9: the first solve finds as many as it has columns, the fallback the
    rest. The states found before stay in memory beside the fallback's Krylov space."""
    from impurityModel.ed import eigensolvers

    held, real = [], eigensolvers.trlm

    def spy(*args, locked, **kwargs):
        out = real(*args, locked=locked, **kwargs)
        held.append((0 if locked is None else locked.shape[1]) + out.columns)
        return out

    monkeypatch.setattr(eigensolvers, "trlm", spy)
    eig = _window_solve(system, n_random=n_random)
    evals = system[3]
    assert eig.certified
    assert len(held) > 1 and eig.krylov_columns == max(held)
    assert eig.n_in == N_WINDOW
    np.testing.assert_allclose(eig.e[:N_WINDOW], evals[:N_WINDOW], atol=1e-9)
    assert eig.max_multiplicity == EXCITED


@pytest.mark.mpi
@pytest.mark.parametrize("n_random", [2, EXCITED])
def test_a_level_with_as_many_copies_as_columns_is_not_certified_by_itself(system, monkeypatch, n_random):
    """Without its fallback the solve misses copies, or cannot know that it has them all, and says so."""
    from impurityModel.ed import eigensolvers

    monkeypatch.setattr(eigensolvers, "_MAX_FALLBACK_ROUNDS", 0)
    eig = _window_solve(system, n_random=n_random)
    assert not eig.certified
    assert (eig.n_in == N_WINDOW) == (n_random == EXCITED)


@pytest.mark.mpi
def test_the_multiplicity_found_sizes_the_next_solves_random_block(system, monkeypatch):
    """A second solve with ``R = max_multiplicity + 1`` certifies without any fallback."""
    first = _window_solve(system, n_random=2)
    solves = _spy_trlm(monkeypatch)
    second = _window_solve(system, n_random=first.max_multiplicity + 1)
    assert second.certified and second.n_in == N_WINDOW
    assert solves == [False]


def _small_system(n_orb, copies):
    comm = MPI.COMM_WORLD
    basis = Basis(
        impurity_orbitals={0: [list(range(n_orb))]},
        bath_states=({0: [[]]}, {0: [[]]}),
        initial_basis=[_bit(n_orb, o) for o in range(n_orb)],
        verbose=False,
        comm=comm,
    )
    n = len(basis)
    rng = np.random.default_rng(3)
    evals = np.concatenate([np.zeros(copies), 1.0 + np.arange(n - copies)])
    U = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    h = (U * evals) @ U.conj().T
    return basis, sps.csr_matrix(0.5 * (h + h.conj().T)), U, evals


def _bit(n_orb, orbital):
    b = bytearray((n_orb + 7) // 8)
    b[orbital // 8] |= 1 << (7 - orbital % 8)
    return bytes(b)


@pytest.mark.mpi
@pytest.mark.parametrize("n_orb, copies", [(8, 6), (8, 7), (16, 6), (16, 12)])
def test_a_fallback_wider_than_the_complement_still_finds_every_copy(n_orb, copies):
    """The fallback's fresh block is sized on the room the locked vectors leave, not on ``2 k_max``.

    ``n = 8`` with a 6-fold level: 4 copies are found and locked, 4 dimensions remain, the old block was
    8 wide. trlm refused that depth, the refusal was read as "complement empty", and a window missing two
    copies came back certified (review C2'). Complete, or not certified -- never both wrong and certified.
    """
    system = _small_system(n_orb, copies)
    eig = _window_solve(system, n_random=2, max_energy=0.1)
    assert eig.n_in == copies or not eig.certified, (eig.n_in, eig.certified)
    assert eig.certified and eig.n_in == copies


def test_trlm_with_a_locked_set_solves_in_its_complement():
    """``locked`` restricts TRLM to the orthogonal complement: it returns the next states up.

    Locks the ground level and part of the degenerate one; the solve must return the remaining
    copies first, then the rest of the spectrum, all exact, and none of it may overlap the locked
    set. The start block is as wide as the remaining multiplicity (7), since a block of width p
    reaches at most p copies of a degenerate level -- the limit the completeness probe works around
    by locking and probing again. ``m`` is small so the answer has to come through the restart
    continuation; the locked set used to leak back in there (the ground level reappeared as the
    "lowest" state) when the continuation projected against it before the CGS against its own basis.
    """
    from impurityModel.ed.trlm import trlm

    rng = np.random.default_rng(5)
    n = 120
    evals = np.concatenate([np.zeros(GROUND), np.full(EXCITED, E_EXCITED), np.linspace(0.12, 3.0, n - N_WINDOW)])
    U = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))[0]
    h = sps.csr_matrix(0.5 * ((U * evals) @ U.conj().T + ((U * evals) @ U.conj().T).conj().T))
    n_locked = GROUND + 3
    locked = U[:, :n_locked]
    psi0 = rng.standard_normal((n, 7)) + 1j * rng.standard_normal((n, 7))

    vals, vecs, status, _n_in, _columns = trlm(
        psi0, h, None, num_wanted=9, max_subspace_blocks=4, tol=1e-10, max_restarts=200, locked=locked
    )

    assert status == "converged" or status.endswith("converged"), status
    np.testing.assert_allclose(np.sort(vals.real), evals[n_locked : n_locked + 9], atol=1e-9)
    np.testing.assert_allclose(locked.conj().T @ vecs, 0, atol=1e-10)


def test_the_vectorized_probe_hash_matches_the_scalar_one():
    """The probe's start block must be the same pseudo-random numbers at any rank count and on any
    platform, so its vectorized splitmix64 has to agree with the scalar one bit for bit."""
    from impurityModel.ed.eigensolvers import _splitmix64, _splitmix64_array

    x = np.random.default_rng(0).integers(0, 2**63, 1000, dtype=np.int64).astype(np.uint64) * np.uint64(
        2
    ) + np.uint64(1)
    x = np.concatenate([x, np.array([0, 1, 2**64 - 1], dtype=np.uint64)])
    np.testing.assert_array_equal(_splitmix64_array(x), np.array([_splitmix64(int(v)) for v in x], dtype=np.uint64))


def _lowest_solve(system, *, warm, calls=None, monkeypatch=None, tol=1e-11):
    from impurityModel.ed import eigensolvers

    basis, h, U, _evals = system
    comm = basis.comm if basis.is_distributed else None
    h_dist = DistributedSparseMatrix.from_scipy(sps.csc_array(h)[:, list(basis.local_indices)], comm, basis.offset)
    hashes = np.fromiter((state.get_hash() for state in basis.local_basis), dtype=np.uint64)
    local = np.asarray(list(basis.local_indices), dtype=int)
    if calls is not None:
        real = eigensolvers.trlm

        def counting(psi0, *args, **kwargs):
            calls.append(psi0.shape[1])
            return real(psi0, *args, **kwargs)

        monkeypatch.setattr(eigensolvers, "trlm", counting)
    return eigensolvers.solve_lowest(
        h_dist,
        comm,
        hashes,
        warm=np.ascontiguousarray(U[local, :GROUND]) if warm else None,
        tol=tol,
        n_global=len(basis),
    )


@pytest.mark.mpi
@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_lowest_returns_one_pair_of_a_degenerate_level_in_one_narrow_solve(system, warm, monkeypatch):
    """A 5-fold ground level: the energy is exact, one eigensolve runs, and its block is at most two wide.

    The Lanczos path (``eigensolvers._LOWEST_SOLVER = "trlm"``); Davidson is the next test."""
    monkeypatch.setattr("impurityModel.ed.eigensolvers._LOWEST_SOLVER", "trlm")
    calls = []
    eig = _lowest_solve(system, warm=warm, calls=calls, monkeypatch=monkeypatch)
    assert eig.certified
    assert len(eig.e) == 1 and eig.vecs.shape[1] == 1 and eig.n_in == 1
    np.testing.assert_allclose(eig.e[0], system[3][0], atol=1e-9)
    assert len(calls) == 1 and calls[0] <= 2


@pytest.mark.mpi
@pytest.mark.parametrize("warm", [True, False], ids=["warm", "cold"])
def test_davidson_returns_one_exact_pair_of_a_degenerate_level_without_lanczos(system, warm, monkeypatch):
    """The Davidson ``Lowest`` solver on the same 5-fold level: certified, exact, and no Lanczos fallback."""
    monkeypatch.setattr("impurityModel.ed.eigensolvers._LOWEST_SOLVER", "davidson")
    calls = []
    eig = _lowest_solve(system, warm=warm, calls=calls, monkeypatch=monkeypatch)
    assert eig.certified
    assert len(eig.e) == 1 and eig.vecs.shape[1] == 1 and eig.n_in == 1
    np.testing.assert_allclose(eig.e[0], system[3][0], atol=1e-9)
    assert calls == [], "Davidson fell back to Lanczos"


@pytest.mark.mpi
def test_an_unknown_lowest_solver_is_rejected_not_read_as_lanczos(system, monkeypatch):
    """``_LOWEST_SOLVER`` outside ``auto``/``davidson``/``trlm`` raises; a typo once meant Lanczos."""
    monkeypatch.setattr("impurityModel.ed.eigensolvers._LOWEST_SOLVER", "davidsn")
    with pytest.raises(ValueError, match="_LOWEST_SOLVER='davidsn'"):
        _lowest_solve(system, warm=True, calls=[], monkeypatch=monkeypatch)


@pytest.mark.mpi
def test_davidson_from_an_exact_eigenvector_stops_at_roundoff_without_lanczos(system, monkeypatch):
    """A residual tolerance below roundoff is floored at the operator's scale: an exact start converges.

    Unfloored, no iteration could reach ``tol=0``, the correction lay in the space already and was
    renormalized into noise, and the solve ran ``DAVIDSON_MAX_ITER`` iterations before Lanczos took over.
    """
    monkeypatch.setattr("impurityModel.ed.eigensolvers._LOWEST_SOLVER", "davidson")
    calls = []
    eig = _lowest_solve(system, warm=True, calls=calls, monkeypatch=monkeypatch, tol=0.0)
    assert eig.certified
    np.testing.assert_allclose(eig.e[0], system[3][0], atol=1e-9)
    assert calls == [], "Davidson fell back to Lanczos"


@pytest.mark.mpi
def test_a_davidson_that_does_not_converge_hands_over_to_lanczos(system, monkeypatch):
    """Out of iterations, Davidson's best vector seeds one Lanczos solve, which certifies the exact pair."""
    from impurityModel.ed import eigensolvers

    monkeypatch.setattr("impurityModel.ed.eigensolvers._LOWEST_SOLVER", "davidson")
    monkeypatch.setattr(eigensolvers, "DAVIDSON_MAX_ITER", 1)
    calls = []
    eig = _lowest_solve(system, warm=False, calls=calls, monkeypatch=monkeypatch)
    assert eig.certified
    np.testing.assert_allclose(eig.e[0], system[3][0], atol=1e-9)
    assert len(calls) == 1


def test_within_thermal_is_the_energy_cut():
    from impurityModel.ed.average import energy_cut
    from impurityModel.ed.eigensolvers import Lowest, Within

    assert Within.thermal(0.0025).max_energy == energy_cut(0.0025)
    assert Within(0.1) == Within(0.1) and Within(0.1) != Lowest()


@pytest.mark.mpi
def test_the_dense_branch_keeps_a_degenerate_group_straddling_the_window_edge_whole(system):
    """The dense branch cuts with the same rule as the Krylov branch: a window edge inside the 10-fold
    excited level absorbs the whole level instead of bisecting it (``eigensystem``'s own cut did)."""
    basis, h, _U, evals = system
    ground = _solve(basis, h, Within(E_EXCITED / 2), dense_cutoff=10**6)[0]
    assert len(ground) == GROUND
    # The edge sits exactly on the excited level, where roundoff scatters its copies to either side of it.
    inside = _solve(basis, h, Within(E_EXCITED), dense_cutoff=10**6)[0]
    assert len(inside) == N_WINDOW
    np.testing.assert_allclose(np.real(inside), evals[:N_WINDOW], atol=1e-9)


@pytest.mark.mpi
def test_a_lowest_result_is_read_back_not_solved_again(system, monkeypatch):
    """``reuse_last`` serves a ``Lowest`` request from the previous ``Lowest`` solve (same generation)."""
    import impurityModel.ed.cipsi_solver as cs

    basis, h, _U, _evals = system
    solver = CIPSISolver(basis)
    dummy = ManyBodyOperator({((0, "c"), (0, "a")): 0.0})
    h_dist = DistributedSparseMatrix.from_scipy(
        sps.csc_array(h)[:, list(basis.local_indices)], basis.comm if basis.is_distributed else None, basis.offset
    )
    calls = []
    real = cs.solve_lowest
    monkeypatch.setattr(cs, "solve_lowest", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    # `reuse_last` refuses a caller-supplied h_matrix (it cannot vouch for the operator), so build it the normal way.
    monkeypatch.setattr(solver, "_build_h_matrix", lambda H: h_dist)
    first = solver.get_eigenvectors(dummy, Lowest(), dense_cutoff=10, slaterWeightMin=1e-12)
    second = solver.get_eigenvectors(dummy, Lowest(), dense_cutoff=10, slaterWeightMin=1e-12, reuse_last=True)
    assert len(calls) == 1
    np.testing.assert_allclose(np.real(first[0]), np.real(second[0]))
    # A `Lowest` result does not cover a window request.
    solver.get_eigenvectors(dummy, Within(0.0), dense_cutoff=10, slaterWeightMin=1e-12, reuse_last=True)
    assert solver.eig.manifold == Within(0.0)
