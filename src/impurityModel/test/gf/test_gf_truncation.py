"""Tests for the truncation_threshold cap on the sparse-kernel Green's function
(SupportPolicy: freeze-growth + importance-ranked boundary admission).

The strong oracle: once the cap freezes the recurrence support, the returned
continued fraction must equal the dense resolvent of H projected onto the retained
determinant set (P H P) — exactly, not approximately."""

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import gf_recurrence, gf_solvers, node_memory
from impurityModel.ed.basis_transcription import build_dense_matrix
from impurityModel.ed.gf_primitives import SupportDecisions
from impurityModel.ed.gf_solvers import block_Green_sparse
from impurityModel.ed.greens_function import SupportPolicy, calc_G
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, SlaterDeterminant
from impurityModel.ed.memory_estimate import K_OVER_P_ESTIMATE, matrix_need_bytes
from impurityModel.ed.node_memory import MemoryLimit
from impurityModel.test.support.comms import COMMS
from impurityModel.test.support.gf_switches import set_gf_switches
from impurityModel.test.support.memory import PretendProcess

DELTA = 0.1
OMEGA = np.linspace(-8.0, 8.0, 41)


#: ``gf_convergence.GF_FULL_REORT_MAX``: as shipped, a support as small as here is solved again, exactly; with 0 the
#: recurrence goes on without reorthogonalization, as on a large one.
_FULL_REORT_MAX = pytest.param(None, id="small"), pytest.param(0, id="as if large")


def _det(occupied):
    """Determinant with the given orbitals occupied (MSB-first: orbital i = bit 7-i)."""
    b = 0
    for i in occupied:
        b |= 1 << (7 - i)
    return SlaterDeterminant.from_bytes(bytes([b]))


def _siam_6():
    """Single-impurity Anderson model, 6 spin-orbitals (0,1 imp; 2,3 val; 4,5 cond)."""
    ed_, u, ev, ec, v = -1.0, 4.0, -3.0, 3.0, 0.5
    terms = {}
    for o in (0, 1):
        terms[((o, "c"), (o, "a"))] = ed_
    for o in (2, 3):
        terms[((o, "c"), (o, "a"))] = ev
    for o in (4, 5):
        terms[((o, "c"), (o, "a"))] = ec
    terms[((0, "c"), (1, "c"), (1, "a"), (0, "a"))] = u
    for a, b in ((0, 2), (1, 3), (0, 4), (1, 5)):
        terms[((a, "c"), (b, "a"))] = v
        terms[((b, "c"), (a, "a"))] = v
    return ManyBodyOperator(terms)


_IMP = {0: [[0, 1]]}
_BATHS = ({0: [[2, 3]]}, {0: [[4, 5]]})


def _seeds():
    """Two seed columns in the N=3 sector (the reachable space is the full sector, 20 dets)."""
    return [
        ManyBodyState({_det([0, 2, 3]): 1.0 + 0j, _det([1, 2, 3]): 0.5 + 0j}),
        ManyBodyState({_det([0, 1, 2]): 1.0 + 0j}),
    ]


def _excited_basis(cap, comm=None):
    seed_support = sorted({state for s in _seeds() for state in s})
    return Basis(
        _IMP,
        _BATHS,
        initial_basis=seed_support,
        truncation_threshold=cap,
        comm=comm,
        verbose=False,
    )


def _redistribute_as_width1(basis, states, n):
    """Redistribute ``n`` seeds through width-1 blocks on every rank, then unpack back to
    flat states. A bare ManyBodyState() placeholder for a non-owning rank is the width-0
    polymorphic zero once the flat and block classes merge (Phase 7 step 3), an
    asymmetric mismatch against another rank's populated (eventually width-1) seeds that
    would deadlock redistribute_psis' collective. from_states forces an explicit width-1
    block -- empty or not -- on every rank instead."""
    blocks = (
        [ManyBodyState.from_states([s]) for s in states]
        if states is not None
        else [ManyBodyState(width=1) for _ in range(n)]
    )
    return [blk.to_states()[0] for blk in basis.redistribute_psis(*blocks)]


def _run_capped(cap, reort=None, comm=None, memory=None, **kwargs):
    basis = _excited_basis(cap, comm=comm)
    basis.memory_limit = memory
    # redistribute_psis SUMS per-rank contributions (production seeds are partial per
    # rank), so only rank 0 may provide the full amplitudes here.
    seeds_full = _seeds()
    seeds = _redistribute_as_width1(basis, seeds_full if comm is None or comm.rank == 0 else None, len(seeds_full))
    info = {}
    kwargs.setdefault("verbose", False)
    alphas, betas, r = block_Green_sparse(
        _siam_6(),
        seeds,
        basis,
        DELTA,
        reort=reort,
        cap_info=info,
        **kwargs,
    )
    return calc_G(alphas, betas, r, OMEGA, 0.0, DELTA), info


def _dense_reference_on(retained_keys, comm=None):
    """G(w) = V^dag ((w + i*delta) - H)^{-1} V on the space spanned by retained_keys."""
    basis = Basis(_IMP, _BATHS, initial_basis=sorted(retained_keys), comm=comm, verbose=False)
    H = np.asarray(build_dense_matrix(basis, _siam_6()))
    index = {det: i for i, det in enumerate(sorted(retained_keys))}
    V = np.zeros((len(index), len(_seeds())), dtype=complex)
    for j, seed in enumerate(_seeds()):
        for det, amp in seed.items():
            V[index[det], j] = amp[0]
    G = np.empty((len(OMEGA), V.shape[1], V.shape[1]), dtype=complex)
    for k, w in enumerate(OMEGA):
        G[k] = V.conj().T @ np.linalg.solve((w + 1j * DELTA) * np.eye(len(index)) - H, V)
    return G


def test_cap_above_reachable_space_is_identity():
    """A cap the recurrence never reaches must not change the result at all -- bit for bit."""
    g_uncapped, info_u = _run_capped(np.inf)
    g_capped, info_c = _run_capped(1000)
    assert not info_u["cap_hit"] and not info_c["cap_hit"]
    np.testing.assert_array_equal(g_capped, g_uncapped)


def test_uncapped_matches_dense_full_sector():
    """Sanity: the uncapped GF equals the dense resolvent on the full N=3 sector."""
    g, _ = _run_capped(np.inf)
    # the reachable space: run once capped-with-huge-cap to collect the retained keys
    _, info = _run_capped(1000)
    retained = info["proxy"].retained_keys()
    # H conserves N_up and N_dn separately; the seeds span (N_dn, N_up) = (2,1) + (1,2),
    # two 9-determinant sectors of the 20-determinant N=3 space.
    assert len(retained) == 18
    np.testing.assert_allclose(g, _dense_reference_on(retained), atol=1e-10)


@pytest.mark.parametrize("full_reort_max", _FULL_REORT_MAX)
@pytest.mark.parametrize("reort", [None, True])
@pytest.mark.parametrize("cap", [6, 12, 17])
def test_capped_gf_equals_dense_php_resolvent(cap, reort, full_reort_max, monkeypatch):
    """The oracle: the capped GF is the exact GF of H projected on the retained set."""
    set_gf_switches(monkeypatch, full_reort_max=full_reort_max)
    g, info = _run_capped(cap, reort=reort)
    assert info["cap_hit"]
    assert info["retained_size"] <= cap
    retained = info["proxy"].retained_keys()
    assert len(retained) == info["retained_size"]
    np.testing.assert_allclose(g, _dense_reference_on(retained), atol=1e-9)
    # causality: Im G_ii <= 0 on the retarded mesh
    assert np.all(np.diagonal(g.imag, axis1=1, axis2=2) <= 1e-12)


@pytest.mark.parametrize("full_reort_max", _FULL_REORT_MAX)
def test_cap_at_seed_size_freezes_immediately(full_reort_max, monkeypatch):
    """cap == initial basis size: nothing new is ever admitted; still exact on P."""
    set_gf_switches(monkeypatch, full_reort_max=full_reort_max)
    basis = _excited_basis(np.inf)
    seed_size = basis.size
    g, info = _run_capped(seed_size)
    assert info["cap_hit"] and info["retained_size"] <= seed_size
    np.testing.assert_allclose(g, _dense_reference_on(info["proxy"].retained_keys()), atol=1e-9)


def test_admission_prefers_large_amplitude_rows():
    """Unit test of the overflow bisection on a hand-built proxy (no MPI)."""

    class _FakeBasis:
        comm = memory_limit = None
        is_distributed = False

        def __init__(self, local):
            self.local_basis = local
            self.size = len(local)
            self.n_bytes = 1

        def redistribute_block(self, block):
            return block

        def redistribute_psis(self, *blocks):
            return list(blocks)

    seed_dets = [_det([0, 1, 2])]
    proxy = SupportPolicy(_FakeBasis(seed_dets), cap=3)
    incoming = ManyBodyState.from_states(
        [
            ManyBodyState(
                {
                    _det([0, 1, 2]): 1.0 + 0j,  # already retained
                    _det([0, 1, 3]): 0.9 + 0j,  # strongest candidate
                    _det([0, 1, 4]): 0.5 + 0j,  # second
                    _det([0, 1, 5]): 0.1 + 0j,  # should be rejected (cap leaves 2 slots)
                    _det([0, 2, 3]): 0.05 + 0j,  # rejected
                }
            )
        ]
    )
    out = proxy.redistribute_block(incoming)
    assert proxy.cap_hit and proxy.retained_size == 3
    kept = set(proxy.retained_keys())
    assert kept == {_det([0, 1, 2]), _det([0, 1, 3]), _det([0, 1, 4])}
    assert len(out) == 3  # the block was projected onto the retained set
    # post-freeze: new rows are dropped, retained rows pass
    later = ManyBodyState.from_states([ManyBodyState({_det([0, 1, 3]): 1.0 + 0j, _det([1, 2, 3]): 2.0 + 0j})])
    out2 = proxy.redistribute_block(later)
    assert len(out2) == 1
    assert proxy.retained_size == 3


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_a_tied_slot_at_the_cap_goes_to_the_smaller_key(order):
    """One slot left, two candidates with the same amplitude: the freeze admits the smaller key,
    whatever the row order or rounding -- not neither (under-filling the cap), not whichever rounding
    made larger."""

    class _FakeBasis:
        comm = memory_limit = None
        is_distributed = False

        def __init__(self, local):
            self.local_basis = local
            self.size = len(local)
            self.n_bytes = 1

        def redistribute_block(self, block):
            return block

    seed = _det([0, 1, 2])
    tied = [_det([0, 1, 3]), _det([0, 1, 4])]
    eps = np.finfo(float).eps
    amps = [0.5 * (1 + eps), 0.5 * (1 - eps)]
    proxy = SupportPolicy(_FakeBasis([seed]), cap=2)
    rows = {tied[i]: complex(amps[j]) for i, j in zip((0, 1), order)}
    rows[_det([0, 2, 3])] = 0.1 + 0j
    proxy.redistribute_block(ManyBodyState.from_states([ManyBodyState(rows)]))
    smaller = min(tied, key=lambda k: bytes(k.to_bytearray()))
    assert proxy.cap_hit and proxy.retained_size == 2
    assert set(proxy.retained_keys()) == {seed, smaller}


@pytest.mark.parametrize(
    "chunks",
    [
        # A row's amplitude summed over the chunks that reach it: A gets 0.3 + 0.3.
        [{"A": 0.3, "B": 0.5}, {"A": 0.3, "C": 0.4}],
        [{"A": 0.6}, {"B": 0.5, "C": 0.4}],
        [{"A": 0.6, "B": 0.5, "C": 0.4}],
    ],
)
def test_the_cap_crossing_step_is_decided_on_full_amplitudes_whatever_the_chunking(chunks):
    """Admission at the cap ranks a row on its amplitude summed over the step's chunks.

    Decided chunk by chunk (``APPLY_ROW_CHUNKS`` > 1), the first chunking above froze on B (0.5 beats A's
    partial 0.3), the others on A -- and since how rows split into chunks follows how they are spread over
    ranks, a capped unit froze on a different set in every colour layout. Between ``begin_step`` and
    ``finish_step`` the proxy sees the summed output, so all three keep A.
    """

    class _FakeBasis:
        comm = memory_limit = None
        is_distributed = False

        def __init__(self, local):
            self.local_basis = local
            self.size = len(local)
            self.n_bytes = 1

        def redistribute_block(self, block):
            return block

    names = {"A": _det([0, 1, 3]), "B": _det([0, 1, 4]), "C": _det([0, 1, 5])}
    seed = _det([0, 1, 2])
    proxy = SupportPolicy(_FakeBasis([seed]), cap=2)
    proxy.begin_step()
    wp = None
    for chunk in chunks:
        piece = proxy.redistribute_block(
            ManyBodyState.from_states([ManyBodyState({names[k]: complex(v) for k, v in chunk.items()})])
        )
        wp = piece if wp is None else wp + piece
    wp = proxy.finish_step(wp)
    assert proxy.cap_hit and proxy.retained_size == 2
    assert set(proxy.retained_keys()) == {seed, names["A"]}
    assert len(wp) == 1  # the step's output was projected onto the retained set (A; the seed row is absent)


@pytest.mark.mpi
@pytest.mark.parametrize("full_reort_max", _FULL_REORT_MAX)
def test_capped_gf_mpi_matches_dense_php(full_reort_max, monkeypatch):
    """Distributed run: cap respected, collective decisions consistent, oracle holds.

    With 2+ ranks and a small cap, some rank will own few or zero retained rows —
    the empty-rank edge case must not deadlock or diverge."""
    set_gf_switches(monkeypatch, full_reort_max=full_reort_max)
    comm = MPI.COMM_WORLD
    for cap in (6, 12):
        g, info = _run_capped(cap, comm=comm)
        assert info["cap_hit"]
        assert info["retained_size"] <= cap
        # retained keys are rank-local; gather for the dense reference
        local = info["proxy"].retained_keys()
        gathered = comm.allgather(local)
        retained = sorted({k for part in gathered for k in part})
        assert len(retained) == info["retained_size"]
        g_ref = _dense_reference_on(retained)  # serial dense reference on every rank
        np.testing.assert_allclose(g, g_ref, atol=1e-9)


@pytest.mark.mpi
def test_capped_gf_mpi_matches_serial():
    """Same model, same cap: the MPI result agrees with the serial-equivalent physics
    (identical retained sets need not hold near ties; here amplitudes are distinct)."""
    comm = MPI.COMM_WORLD
    g_mpi, info = _run_capped(12, comm=comm)
    g_serial, info_serial = _run_capped(12, comm=None)
    np.testing.assert_allclose(g_mpi, g_serial, atol=1e-8)
    assert info["retained_size"] == info_serial["retained_size"]


def test_array_path_probe_respects_cap():
    """block_Green (array kernel): the probe loop must stop within ONE H-application
    batch of crossing truncation_threshold, not run all five probe rounds first."""
    from impurityModel.ed.gf_solvers import block_Green

    cap = 5
    basis = _excited_basis(cap)
    hOp = _siam_6()
    # One full H fanout from the initial basis: the largest support any single
    # probe batch can add before the in-loop cap check fires.
    probe = ManyBodyState.from_states([ManyBodyState(dict.fromkeys(basis.local_basis, 1.0 + 0j))])
    one_fanout = set(basis.local_basis) | set(hOp.apply_block(probe, 0).support_keys(0.0))
    assert cap < len(one_fanout) < 18  # the cap must bind inside the first probe round

    alphas, betas, r = block_Green(hOp, _seeds(), basis, DELTA, False, verbose=False)
    assert basis.size > cap  # the cap was crossed (expansion did happen)
    assert basis.size <= len(one_fanout)  # ...but by at most one apply batch
    g = calc_G(alphas, betas, r, OMEGA, 0.0, DELTA)
    assert np.all(np.diagonal(g.imag, axis1=1, axis2=2) <= 1e-12)


def test_array_path_stops_growing_where_the_memory_is_used_up(monkeypatch):
    """It asks before the basis grows. Every solve takes 1000 bytes for each determinant here: none takes more than it
    may, and the last one is on all the determinants there were bytes for."""
    process, solved = PretendProcess(monkeypatch), []
    real = gf_solvers.block_green_impl

    def solve(basis, *args):
        solved.append(basis.size)
        process.spike(1000 * basis.size)
        return real(basis, *args)

    monkeypatch.setattr(gf_solvers, "block_green_impl", solve)

    def grow(may_take):
        solved.clear()
        basis = _excited_basis(np.inf)
        basis.memory_limit = MemoryLimit(may_take)
        info = {}
        gf_solvers.block_Green(_siam_6(), _seeds(), basis, DELTA, False, verbose=False, info=info)
        assert solved[-1] == basis.size
        return basis.size, info["memory_frozen"]

    everything, stopped = grow(1e12)
    assert not stopped and grow(1000 * everything) == (everything, False)
    reached = set()
    for n in range(solved[0], everything):
        size, stopped = grow(1000 * n + 999)
        assert stopped and size <= n
        reached.add(size)
    assert len(reached) > 2, "premise: the memory ends the growth at several sizes"


def _kernel_on_proxy(cap, stop_on_freeze, comm=None, max_iter=50):
    """Run the bare sparse kernel on a capped proxy; returns (alphas, betas, status, proxy, resume state)."""
    from impurityModel.ed.basis_transcription import build_state
    from impurityModel.ed.BlockLanczosCore import block_lanczos
    from impurityModel.ed.gf_primitives import _distributed_seed_qr

    basis = _excited_basis(np.inf, comm=comm)
    seeds_full = _seeds()
    seeds = _redistribute_as_width1(basis, seeds_full if comm is None or comm.rank == 0 else None, len(seeds_full))
    psi_local, _ = _distributed_seed_qr(basis, seeds, 0)
    psi = build_state(basis, psi_local.T, slaterWeightMin=0)
    proxy = SupportPolicy(basis, cap)
    proxy.stop_on_freeze = stop_on_freeze
    alphas, betas, Q, widths, status = block_lanczos(
        psi,
        _siam_6(),
        proxy,
        lambda *a, **k: False,
        verbose=False,
        max_iter=max_iter,
        return_widths=True,
        return_status=True,
        store_krylov=False,
        reort=False,
    )
    return alphas, betas, status, proxy, (psi, Q, widths)


def test_kernel_stops_at_the_freeze_and_resumes_bit_identically(monkeypatch):
    """``stop_on_freeze`` ends the recurrence on the step that froze the support, with a state the
    usual resume protocol continues from: stop + resume == one uninterrupted run, bit for bit."""
    from impurityModel.ed.BlockLanczosCore import block_lanczos

    monkeypatch.setenv("APPLY_ROW_CHUNKS", "1")
    # Below the block where the 12-row capped support closes (6 with the local pass: an exact invariant subspace,
    # which the run without it never detected), so the uninterrupted run is a budget stop.
    n_total = 5
    a_full, b_full, status_full, proxy_full, _ = _kernel_on_proxy(12, stop_on_freeze=False, max_iter=n_total)
    assert proxy_full.cap_hit and status_full == "max_iter" and len(a_full) == n_total

    a_stop, b_stop, status, proxy, (psi, Q, widths) = _kernel_on_proxy(12, stop_on_freeze=True, max_iter=n_total)
    assert status == "frozen" and proxy.frozen
    assert 0 < len(a_stop) < n_total
    proxy.stop_on_freeze = False
    a_res, b_res, *_rest, status_res = block_lanczos(
        psi,
        _siam_6(),
        proxy,
        lambda *a, **k: False,
        verbose=False,
        max_iter=n_total - len(a_stop),
        return_widths=True,
        return_status=True,
        alphas_init=a_stop,
        betas_init=b_stop,
        Q_init=Q,
        block_widths_init=widths,
        store_krylov=False,
        reort=False,
    )
    assert status_res == "max_iter"
    np.testing.assert_array_equal(np.asarray(a_res), np.asarray(a_full))
    np.testing.assert_array_equal(np.asarray(b_res), np.asarray(b_full))


def test_kernel_without_stop_on_freeze_runs_through_the_freeze():
    _, _, status, proxy, _ = _kernel_on_proxy(12, stop_on_freeze=False)
    assert proxy.frozen and status != "frozen"


@pytest.mark.mpi
def test_kernel_stops_at_the_freeze_on_the_same_step_on_every_rank():
    comm = MPI.COMM_WORLD
    alphas, _, status, _proxy, _ = _kernel_on_proxy(6, stop_on_freeze=True, comm=comm)
    assert status == "frozen"
    assert len(set(comm.allgather(len(alphas)))) == 1


def _assert_php_oracle(g, info, comm=None):
    local = info["proxy"].retained_keys()
    retained = sorted({k for part in (comm.allgather(local) if comm is not None else [local]) for k in part})
    np.testing.assert_allclose(g, _dense_reference_on(retained), atol=1e-9)


def test_a_pruned_unit_that_the_cap_froze_is_exact_on_what_it_kept():
    g, info = _run_capped(12, prune_tol=0.05)
    assert info["cap_hit"]
    _assert_php_oracle(g, info)


@pytest.mark.parametrize("rule", [{}, {"prune_tol": 1e-3}])
def test_a_unit_that_memory_froze_is_exact_on_what_it_kept(rule, monkeypatch):
    """With room for the start but none to grow into."""
    monkeypatch.setattr(SupportDecisions, "memory_for", lambda self, n_new, *more: 0)
    g, info = _run_capped(1000, memory=MemoryLimit(2**62), **rule)
    assert info["memory_frozen"] and info["retained_size"] == _excited_basis(np.inf).size
    _assert_php_oracle(g, info)


@pytest.mark.parametrize("comm", COMMS)
@pytest.mark.parametrize("rule", [{}, {"prune_tol": 1e-3}])
def test_a_unit_without_the_memory_to_grow_at_all_runs_on_its_seeds(rule, comm, monkeypatch, empty_node):
    """The rows outside the basis are then never made: only ``P H P`` on the seeds, which the ground state left room
    for. A cap that the user has set is final: such a unit grows to it all the same."""
    from impurityModel.ed import DistributedSparseMatrix as matrices

    made, products = [], []
    real = gf_recurrence.DistributedSparseMatrix

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    def matvec(self, *args, rows="all", **kwargs):
        products.append(rows)
        return multiply(self, *args, rows=rows, **kwargs)

    multiply = matrices.DistributedSparseMatrix.matvec
    monkeypatch.setattr(matrices.DistributedSparseMatrix, "matvec", matvec)
    monkeypatch.setattr(gf_recurrence, "DistributedSparseMatrix", spy)
    seeds = _excited_basis(np.inf).size
    ranks = 1 if comm is None else comm.size
    basis = _excited_basis(np.inf, comm=comm)
    n_p = int(np.ceil(seeds / ranks))
    n_k = int(K_OVER_P_ESTIMATE * n_p)
    fanout = gf_solvers.mean_fanout(basis, _siam_6())
    need = int(matrix_need_bytes(n_p, n_k, fanout, n_k * ranks, ranks, len(_seeds())))
    g, info = _run_capped(1000, memory=MemoryLimit(need - 1, node_ranks=ranks), comm=comm, **rule)
    assert set(products) == {"P"}
    assert info["memory_frozen"] and info["cap_hit"] and info["retained_size"] == seeds
    assert [m.keep_frontier for m in made] == [False] and made[0].n_k_local == made[0].n_p_local
    _assert_php_oracle(g, info, comm)
    for enough in (MemoryLimit(need, node_ranks=ranks), MemoryLimit(1, node_ranks=ranks, enforced=False)):
        made.clear()
        monkeypatch.setattr(SupportDecisions, "memory_for", lambda self, n_new, *more: n_new)
        _g, info = _run_capped(1000, memory=enough, comm=comm, **rule)
        assert not info["memory_frozen"] and info["retained_size"] > seeds, enough


@pytest.mark.parametrize("comm", COMMS)
def test_rows_outside_a_final_basis_are_dropped_from_the_matrix(comm, monkeypatch):
    """Nobody reads them any more, and they are most of what a product would scatter. A closed basis has none."""
    set_gf_switches(monkeypatch, full_reort_max=0)
    for reort in (None, True):
        g, info = _run_capped(12, reort=reort, comm=comm)
        assert info["cap_hit"] and not info["matrix"].keep_frontier
        _assert_php_oracle(g, info, comm)


@pytest.fixture
def empty_node(monkeypatch):
    """The process holds nothing and the node has all the memory there is: a limit is then what is left of it."""
    monkeypatch.setattr(MemoryLimit, "held", lambda self: 0)
    monkeypatch.setattr(node_memory, "node_available_bytes", lambda: 2**60)


def test_the_frozen_matrix_is_compared_with_what_is_left(empty_node):
    basis, op = _excited_basis(np.inf), _siam_6()
    assert gf_solvers._frozen_matrix_fits(basis, op), "no limit"
    need = gf_solvers._frozen_matrix_need(len(basis.local_basis), gf_solvers.mean_fanout(basis, op), basis.size, 1, 1)
    for left, fits in ((need, True), (need - 1, False)):
        basis.memory_limit = MemoryLimit(left)
        assert gf_solvers._frozen_matrix_fits(basis, op) == fits


def test_the_frozen_matrix_need_counts_the_exchange_buffers_on_more_than_one_rank():
    """The graph exchange holds row-sized send and receive buffers, at least one column wide: up to
    every other rank's rows out and this rank's rows in from each other rank. With almost no stored
    elements they are what the need is made of; a serial run has none."""
    n_global, n_local, ranks = 4_000_000, 1_000_000, 4
    serial = gf_solvers._frozen_matrix_need(n_local, 1e-6, n_local, 1, 1)
    distributed = gf_solvers._frozen_matrix_need(n_local, 1e-6, n_global, ranks, 1)
    exchange = 16 * ((n_global - n_local) + n_local * (ranks - 1) + n_local)
    assert distributed - serial == pytest.approx(exchange, rel=1e-6)


@pytest.mark.mpi
def test_the_frozen_matrix_fits_on_all_ranks_or_none_including_empty_ones(empty_node):
    """A rank that owns no determinant still enters every reduction, and all ranks agree: the fan-out is the mean over
    all of them, and the need the mean on a node."""
    comm = MPI.COMM_WORLD
    basis, op = _excited_basis(np.inf, comm=comm), _siam_6()
    fanout = gf_solvers.mean_fanout(basis, op)
    assert len(set(comm.allgather(fanout))) == 1 and fanout > 1
    need = gf_solvers._frozen_matrix_need(len(basis.local_basis), fanout, basis.size, comm.size, 1)
    mean = sum(comm.allgather(int(need))) / comm.size
    for left, fits in ((mean + 1, True), (mean - 1, False)):
        basis.memory_limit = MemoryLimit(left, node_ranks=comm.size)
        assert comm.allgather(gf_solvers._frozen_matrix_fits(basis, op)) == [fits] * comm.size
