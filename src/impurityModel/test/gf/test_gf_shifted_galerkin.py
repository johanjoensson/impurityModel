"""``ShiftedGalerkin``: the per-shift Galerkin solutions of the GF recurrence, against dense linear algebra.

The blocks come from the real ``gf_recurrence.lanczos_step`` (TSQR deflation included), so the conventions of
``alpha`` and ``beta`` are the recurrence's, not a hand-built T's. The oracle is ``V_j (z - T_j)^{-1} E_1`` from a
dense solve and the existing ``_shifted_tridiag_solutions`` (same conventions, banded).
"""

import numpy as np
import pytest

from impurityModel.ed.gf_recurrence import lanczos_step
from impurityModel.ed.gf_shift_recycling import ShiftedGalerkin, _shifted_tridiag_solutions
from impurityModel.ed.node_memory import current_rss_bytes
from impurityModel.ed.TSQR import DEFLATE_TOL_SEEDS
from impurityModel.test.support.memory import leave_a_hole_in_the_heap, resident_peak

N = 48
ZS = [0.3 + 0.2j, -0.4 + 0.05j, 0.1 - 0.3j, -1.2 - 0.02j]  # both half planes (the removal side has Im z < 0)


def _hermitian(complex_valued, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N, N)) + (1j * rng.standard_normal((N, N)) if complex_valued else 0)
    return (a + a.conj().T) / 2


def _seeds(h, deflating):
    rng = np.random.default_rng(11)
    first = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    if not deflating:
        second = rng.standard_normal(N) + 1j * rng.standard_normal(N)
    else:  # an exact eigenvector: the block Krylov space loses a column after one step
        second = np.linalg.eigh(h)[1][:, 3]
        first = first - second * (second.conj() @ first)
    q = np.column_stack([first, second])
    return np.linalg.qr(q)[0] if not deflating else q / np.linalg.norm(q, axis=0)


def _run(h, q0, steps, galerkin):
    x, x_prev, beta_prev = q0, None, None
    alphas, betas, widths, blocks = [], [], [], []
    for _ in range(steps):
        alpha, x_next, beta, k = lanczos_step(
            lambda v: h @ v, x, x_prev, beta_prev, scale=np.linalg.norm(h, 2), deflate_tol=DEFLATE_TOL_SEEDS
        )
        galerkin.step(x, alpha, beta_prev)
        alphas.append(alpha)
        widths.append(x.shape[1])
        blocks.append(x)
        if k <= 0:
            return alphas, betas, widths, blocks, None
        betas.append(beta)
        res = galerkin.residuals(beta)
        yield alphas, betas, widths, blocks, x_next, res
        x_prev, beta_prev, x = x, beta, x_next


def _dense_t(alphas, betas, widths):
    starts = np.concatenate([[0], np.cumsum(widths)]).astype(int)
    t = np.zeros((starts[-1], starts[-1]), dtype=complex)
    for i, a in enumerate(alphas):
        t[starts[i] : starts[i + 1], starts[i] : starts[i + 1]] = a
        if i < len(betas) and i + 1 < len(widths):
            b = betas[i]
            t[starts[i + 1] : starts[i + 2], starts[i] : starts[i + 1]] = b
            t[starts[i] : starts[i + 1], starts[i + 1] : starts[i + 2]] = b.conj().T
    return t


@pytest.mark.parametrize("complex_h", [False, True])
@pytest.mark.parametrize("deflating", [False, True])
def test_the_solutions_equal_the_dense_galerkin_solves_at_every_step(complex_h, deflating):
    h = _hermitian(complex_h)
    q0 = _seeds(h, deflating)
    g = ShiftedGalerkin(ZS, N)
    seen_deflation = False
    for alphas, betas, widths, blocks, _x_next, res in _run(h, q0, 6, g):
        if min(widths) < 2:
            seen_deflation = True
        v = np.concatenate(blocks, axis=1)
        t = _dense_t(alphas, betas[:-1], widths)
        e1 = np.zeros((t.shape[0], 2), dtype=complex)
        e1[:2] = np.eye(2)
        for z, x in zip(ZS, g.solutions()):
            want = v @ np.linalg.solve(z * np.eye(t.shape[0]) - t, e1)
            np.testing.assert_allclose(x, want, atol=1e-10)
        # The scalar residual is the true one: (z - H) x - q0 = -v_{j+1} b d^-1 zeta, so its norm per column.
        for i, z in enumerate(ZS):
            true = np.linalg.norm((z * np.eye(N) - h) @ g.solutions()[i] - q0, axis=0)
            np.testing.assert_allclose(res[i], true, rtol=1e-6, atol=1e-9)
    assert seen_deflation == deflating


def test_the_residual_agrees_with_the_banded_batch_solver():
    h = _hermitian(True)
    q0 = _seeds(h, False)
    g = ShiftedGalerkin(ZS, N)
    for alphas, betas, widths, _blocks, _x, res in _run(h, q0, 5, g):  # noqa: B007
        pass
    a = np.zeros((len(alphas), 2, 2), dtype=complex)
    b = np.zeros_like(a)
    for i, al in enumerate(alphas):
        a[i] = al
        b[i] = betas[i]
    _y, rn = _shifted_tridiag_solutions(a, b, widths, np.eye(2, dtype=complex), ZS)
    np.testing.assert_allclose(np.linalg.norm(res, axis=1), rn, rtol=1e-6)


def test_rows_admitted_late_are_zero_padded():
    h = _hermitian(False)
    q0 = _seeds(h, False)
    g = ShiftedGalerkin(ZS, 10)
    g.step(q0[:10], np.eye(2), None)
    g.pad_rows(N)
    assert all(x.shape[0] == N and not x[10:].any() for x in g.solutions())


@pytest.mark.parametrize("cap", [10**9, 2500])
def test_the_hook_in_the_recurrence_tracks_a_growing_support(cap, monkeypatch):
    """Stepped from ``block_lanczos_discovered`` on the chain (the support grows under it, or is frozen by the cap),
    every shift's solution has the right shape and its scalar residual is the true residual of ``(z - P H P) X = Q_1``
    at the convergence monitor's stop, capped or not."""
    from impurityModel.ed import gf_recurrence
    from impurityModel.test.support.gf_chain_fixtures import run_chain

    made = {}
    real = gf_recurrence.block_lanczos_discovered

    def wrapped(matrix, support, q0, converged, **kw):
        g = made.setdefault("g", ShiftedGalerkin(ZS, q0.shape[0]))
        g.reset(q0.shape[0])
        made["q0"] = q0.copy()
        kw.pop("shifted", None)  # the unit passes its own (None here); the test steps its accumulator
        kw.pop("shifted_rtol", None)
        out = real(matrix, support, q0, converged, shifted=g, **kw)
        made["last"] = g
        return out

    monkeypatch.setattr(gf_recurrence, "block_lanczos_discovered", wrapped)
    _a, _b, _r, info = run_chain(cap=cap)
    g, matrix, q0 = made["last"], info["matrix"], made["q0"]
    sols = g.solutions()
    assert len(sols) == len(ZS) and sols[0].shape[1] == q0.shape[1]
    assert sols[0].shape[0] <= matrix.n_p_local
    # The seeds are the first rows; the support only grew by appending, so q0 padded with zeros is the right-hand side.
    n_p = matrix.n_p_local
    rhs = np.zeros((n_p, q0.shape[1]), dtype=complex)
    rhs[: q0.shape[0]] = q0
    plan = matrix.exchange_plan(q0.shape[1], "t", rows="P")
    for z, x in zip(ZS, sols):
        full = np.zeros((n_p, x.shape[1]), dtype=complex)
        full[: x.shape[0]] = x
        resid = z * full - matrix.matvec(np.ascontiguousarray(full), rows="P", plan=plan) - rhs
        # Measured at the GF monitor's stop: 1e-7..1e-9 at |Im z| >= 0.2, 1e-3 at |Im z| = 0.05 / 0.02.
        assert np.linalg.norm(resid, axis=0).max() < (1e-5 if abs(z.imag) >= 0.2 else 1e-2), (z, cap)


def _numpy_step(zs, state, v, alpha, beta_prev):
    """The recurrence of the class docstring in plain numpy, one shift at a time (the fused kernel's oracle)."""
    w = v.shape[1]
    out = []
    for i, z in enumerate(zs):
        if beta_prev is None:
            d, zeta, p = z * np.eye(w) - alpha, np.eye(w, dtype=complex), v
        else:
            d_inv_prev, zeta_prev, p_prev, _x = state[i]
            bd = beta_prev @ d_inv_prev
            d = z * np.eye(w) - alpha - bd @ beta_prev.conj().T
            zeta, p = bd @ zeta_prev, v + p_prev @ beta_prev.conj().T
        d_inv = np.linalg.inv(d)
        p = p @ d_inv
        x = p @ zeta + (0 if beta_prev is None else state[i][3])
        out.append((d_inv, zeta, p, x))
    return out


def test_the_fused_update_equals_the_per_shift_numpy_recurrence_across_width_changes():
    """Random complex blocks whose width changes 3 -> 3 -> 2 -> 2 (a deflation), non-Hermitian ``alpha``/``beta``
    so that a transposed or unconjugated ``beta`` cannot cancel."""
    rng = np.random.default_rng(5)
    n, widths = 37, [3, 3, 2, 2]
    g = ShiftedGalerkin(ZS, n)
    state = None
    for k, w in enumerate(widths):
        beta_prev = (
            None
            if k == 0
            else 0.4 * (rng.standard_normal((w, widths[k - 1])) + 1j * rng.standard_normal((w, widths[k - 1])))
        )
        v = rng.standard_normal((n, w)) + 1j * rng.standard_normal((n, w))
        alpha = rng.standard_normal((w, w)) + 1j * rng.standard_normal((w, w))
        g.step(v, alpha, beta_prev)
        state = _numpy_step(ZS, state, v, alpha, beta_prev)
        for x, (_di, _ze, _p, x_ref) in zip(g.solutions(), state):
            np.testing.assert_allclose(x, x_ref, rtol=1e-11, atol=1e-11)


def test_the_fused_kernel_refuses_mismatched_shapes_and_accepts_read_only_input():
    from impurityModel.ed.SparseScatter import shifted_update

    n, nz, w, p = 5, 2, 3, 3
    c = lambda *shape: np.ones(shape, dtype=complex)  # noqa: E731
    args = [c(n, nz, w), c(n, nz, w), np.zeros((n, nz, p), dtype=complex), c(n, w), c(w, w), c(nz, w, w), c(nz, w, p)]
    shifted_update(*args, False)  # consistent
    for index, bad in ((5, c(nz, w, w + 1)), (6, c(nz, w + 1, p)), (6, c(nz + 1, w, p)), (0, c(n, nz + 1, w))):
        wrong = list(args)
        wrong[index] = bad
        with pytest.raises(ValueError, match="shifted_update"):
            shifted_update(*wrong, False)
    ro = list(args)
    for index in (0, 3, 4, 5, 6):
        ro[index] = ro[index].copy()
        ro[index].flags.writeable = False
    shifted_update(*ro, False)  # read-only inputs are only read


def test_a_second_first_block_needs_a_reset_and_growth_appends_a_chunk_without_moving_rows():
    rng = np.random.default_rng(1)
    g = ShiftedGalerkin([0.3 + 0.1j, -0.2 - 0.1j])
    alpha = np.eye(2, dtype=complex)
    g.step(rng.standard_normal((10, 2)) + 0j, alpha)
    with pytest.raises(ValueError, match="reset"):
        g.step(rng.standard_normal((10, 2)) + 0j, alpha)
    g2 = ShiftedGalerkin([0.3 + 0.1j])
    with pytest.raises(ValueError, match="first block"):
        g2.step(rng.standard_normal((10, 2)) + 0j, alpha, beta_prev=np.eye(2, dtype=complex))
    g.reset(10)
    g.step(rng.standard_normal((10, 2)) + 0j, alpha)
    beta = np.eye(2, dtype=complex)
    first = g._xc[0]
    g.step(rng.standard_normal((11, 2)) + 0j, alpha, beta)  # a chunk is appended (11 > capacity 10) ...
    assert len(g._xc) == len(g._pc) == 2 and g._xc[0] is first, "the stored rows are never moved"
    g.step(rng.standard_normal((12, 2)) + 0j, alpha, beta)  # ... and the next row lands inside it
    assert len(g._xc) == 2 and g.n_rows == 12
    sols = g.solutions()  # consolidates the chunks, once
    assert len(g._xc) == 1 and sols[0].shape[0] == 12 and np.shares_memory(sols[0], g._xc[0])
    assert g.nbytes == g._xc[0].nbytes + g._pc[0].nbytes


def _accumulate(h, q0, steps, zs, mask_at=None, mask=None):
    """Step a ShiftedGalerkin with ``w = H v`` (what the growth scorer does); return it with the dense T and V."""
    g = ShiftedGalerkin(zs, N)
    x, x_prev, beta_prev = q0, None, None
    alphas, betas, widths, blocks = [], [], [], []
    for i in range(steps):
        alpha, x_next, beta, k = lanczos_step(
            lambda v: h @ v, x, x_prev, beta_prev, scale=np.linalg.norm(h, 2), deflate_tol=DEFLATE_TOL_SEEDS
        )
        g.step(h @ x, alpha, beta_prev)
        alphas.append(alpha)
        widths.append(x.shape[1])
        blocks.append(x)
        if mask_at == i:
            g.keep(mask)
        if k <= 0:
            break
        betas.append(beta)
        x_prev, beta_prev, x = x, beta, x_next
    return g, alphas, betas, widths, blocks


@pytest.mark.parametrize("deflating", [False, True])
@pytest.mark.parametrize("drop", [False, True])
def test_stepping_with_the_matvec_output_accumulates_H_X(deflating, drop):
    """Linear in the Lanczos block: the accumulator stepped with ``w = H v`` holds ``H X`` exactly, before and after a
    mesh point is dropped (the plan's 1e-10 check)."""
    h = _hermitian(True)
    q0 = _seeds(h, deflating)
    mask = np.array([True, False, True, True])
    g, alphas, betas, widths, blocks = _accumulate(h, q0, 6, ZS, 2 if drop else None, mask)
    zs = np.asarray(ZS)[mask] if drop else np.asarray(ZS)
    v = np.concatenate(blocks, axis=1)
    t = _dense_t(alphas, betas[: len(alphas) - 1], widths)
    e1 = np.zeros((t.shape[0], 2), dtype=complex)
    e1[:2] = np.eye(2)
    assert len(g.solutions()) == len(zs)
    for z, rho in zip(zs, g.solutions()):
        want = h @ (v @ np.linalg.solve(z * np.eye(t.shape[0]) - t, e1))
        np.testing.assert_allclose(rho, want, atol=1e-10)


def test_dropping_shifts_gives_their_memory_back():
    """Also when the process has a hole in its heap where the accumulator would fit.

    A copy of what stays in one of the two chunks would be an eighth of ``taken``. The rows on their way take up to
    12 MB whatever the size, so the chunks are large enough for a tenth to be well above that."""
    rows, n_z, w = 40_000, 40, 4
    leave_a_hole_in_the_heap()
    g = ShiftedGalerkin(np.arange(n_z) + 0.1j, rows)
    g.step(np.ones((rows, w), dtype=complex), np.eye(w, dtype=complex))
    wanted = [c[:, ::4].copy() for c in g._xc + g._pc]
    held, taken = current_rss_bytes(), g.nbytes
    _, more = resident_peak(lambda: g.keep(np.arange(n_z) % 4 == 0))
    assert taken == 2 * 16 * rows * n_z * w
    assert more < 0.1 * taken and held - current_rss_bytes() > 0.7 * taken
    for kept, want in zip(g._xc + g._pc, wanted):
        np.testing.assert_array_equal(kept, want)


def test_shifts_are_dropped_in_the_accumulators_own_memory(monkeypatch):
    """They go when the memory is used up, so a copy of what stays is out of the question. The rows in use keep their
    numbers, the ones to come are zero, and what was freed is given back."""
    from impurityModel.ed import gf_shift_recycling

    monkeypatch.setattr(gf_shift_recycling, "_NARROW_ROWS", 3)
    rng = np.random.default_rng(1)
    zs, mask = np.linspace(-1, 1, 7) + 0.1j, np.array([True, False, True, False, True, False, True])
    alpha, beta = np.diag([0.3, -0.4]).astype(complex), np.eye(2, dtype=complex)
    blocks = [rng.standard_normal((n, 2)) + 0j for n in (10, 11, 11, 12, 14)]

    def run(narrow_at, zs, rows=0):
        g = ShiftedGalerkin(zs, rows, dtype=np.complex64)
        for i, v in enumerate(blocks):
            g.step(v, alpha, None if i == 0 else beta)
            if i == narrow_at:
                before = g.nbytes
                assert len(g._xc) == 2 and g._capacity == g.n_rows + 1, "premise: rows that are not in use yet"
                g.keep(mask)
                assert g.nbytes == before * 4 // 7
        return g

    whole, narrowed, small = run(None, zs), run(2, zs), run(None, zs[mask])
    for i, (x, y) in enumerate(zip(narrowed.solutions(), small.solutions())):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x, whole.solutions()[2 * i])
    # A rank without a row has nothing to move.
    empty = ShiftedGalerkin(zs, 0)
    empty.step(np.zeros((0, 2), dtype=complex), alpha)
    empty.keep(mask)
    assert empty.n_z == 4 and empty.nbytes == 0


def test_keep_refuses_an_empty_or_misshapen_mask():
    g = ShiftedGalerkin(ZS, N)
    with pytest.raises(ValueError):
        g.keep(np.zeros(len(ZS), dtype=bool))
    with pytest.raises(ValueError):
        g.keep(np.ones(len(ZS) + 1, dtype=bool))


@pytest.mark.parametrize("storage, rtol", [(np.complex128, 1e-8), (np.complex64, 1e-5)])
@pytest.mark.parametrize("deflating", [False, True])
def test_the_growth_scorer_scores_equal_the_dense_formula_row_by_row(deflating, storage, rtol, monkeypatch):
    """``GrowthScorer`` fed the recurrence's blocks, ``alpha`` and ``beta`` and the matvec output scores every row as
    ``max_k sum_c |(H X)_fc|^2 / |z_k - H_ff| / ||G(z_k)||`` with ``X = V (z - T)^-1 E_1`` -- the slot alignment, the
    norm and the max over the mesh, against dense linear algebra."""
    from impurityModel.ed import gf_growth_score
    from impurityModel.ed.gf_growth_score import GrowthScorer

    # The accumulator's storage: single precision by default (the scores only rank rows), double to check the algebra.
    monkeypatch.setattr(gf_growth_score, "PT2_ACC_DTYPE", storage)
    h = _hermitian(True)
    q0 = _seeds(h, deflating)
    sc = GrowthScorer(np.asarray(ZS), 1e-3, None, every=1)
    x, x_prev, beta_prev = q0, None, None
    alphas, betas, widths, blocks = [], [], [], []
    for _ in range(5):
        alpha, x_next, beta, k = lanczos_step(
            lambda v: h @ v, x, x_prev, beta_prev, scale=np.linalg.norm(h, 2), deflate_tol=DEFLATE_TOL_SEEDS
        )
        sc.stash(h @ x)
        sc.fold(alpha, beta)
        alphas.append(alpha)
        betas.append(beta)
        widths.append(x.shape[1])
        blocks.append(x)
        if k <= 0:
            break
        x_prev, beta_prev, x = x, beta, x_next
    n = len(alphas)
    v = np.concatenate(blocks, axis=1)
    t = _dense_t(alphas, betas[: n - 1], widths)
    e1 = np.zeros((t.shape[0], 2), dtype=complex)
    e1[:2] = np.eye(2)
    diag = np.real(np.diag(h))
    want = np.zeros(N)
    for z in ZS:
        r = np.linalg.solve(z * np.eye(t.shape[0]) - t, e1)
        rho = h @ (v @ r)
        gn = np.linalg.norm(e1.T @ r)
        want = np.maximum(want, (np.abs(rho) ** 2).sum(axis=1) / abs(z - diag) / gn)
    got, _mass = sc.scores(np.arange(N), diag)
    assert sc.acc.dtype == storage
    np.testing.assert_allclose(got, want, rtol=rtol)


@pytest.mark.parametrize("width", [1, 2])
def test_folding_several_blocks_in_one_sweep_equals_stepping_them_one_by_one(width):
    """``step_many`` is ``step`` block after block: the batched sweep (one width, rows that grow from block to block)
    and its block-by-block fallback (the first block of a recurrence, a width change in the queue)."""
    rng = np.random.default_rng(3)

    def block(rows, w, w_prev):
        v = rng.standard_normal((rows, w)) + 1j * rng.standard_normal((rows, w))
        a = rng.standard_normal((w, w))
        b = None if w_prev is None else 0.3 * (rng.standard_normal((w, w_prev)) + 1j * rng.standard_normal((w, w_prev)))
        return v, (a + a.T) / 2 + 0j, b

    queue = [block(9, width, None), block(9, width, width), block(11, width, width), block(14, width, width)]
    tail = [block(14, width, width), block(15, width, width)]
    narrow = [block(15, 1, width)] if width > 1 else []
    one, many = ShiftedGalerkin(ZS, 9), ShiftedGalerkin(ZS, 9)
    for b in queue + tail + narrow:
        one.step(*b)
    many.step_many(queue[:1])
    many.step_many(queue[1:])
    many.step_many(tail + narrow)
    assert many.n_steps == one.n_steps and many.n_rows == one.n_rows
    for got, want in zip(many.solutions(), one.solutions()):
        np.testing.assert_allclose(got, want, atol=1e-12)
    np.testing.assert_allclose(many.residuals(np.eye(1)), one.residuals(np.eye(1)), atol=1e-12)


def test_a_block_shorter_than_the_accumulator_is_zero_on_the_rows_it_lacks():
    """Rows admitted earlier and absent from a block (never the engine's case, the kernel's contract): no padded copy
    is made, and the result is that of the block padded with zeros."""
    rng = np.random.default_rng(4)
    v0 = rng.standard_normal((8, 2)) + 0j
    v1 = rng.standard_normal((5, 2)) + 0j
    alpha, beta = np.eye(2) * 0.2 + 0j, np.eye(2) * 0.4 + 0j
    short, padded = ShiftedGalerkin(ZS, 8), ShiftedGalerkin(ZS, 8)
    for g, v in ((short, v1), (padded, np.concatenate((v1, np.zeros((3, 2)))))):
        g.step(v0, alpha, None)
        g.step(v, alpha, beta)
    for got, want in zip(short.solutions(), padded.solutions()):
        np.testing.assert_array_equal(got, want)


def test_an_accumulator_that_starts_with_no_rows_takes_the_rows_it_is_given_later():
    """A rank that owns no determinant at the first block holds an empty first chunk; the rows it receives afterwards
    must be folded and read like any other (they were skipped: the retained set depended on the rank count)."""
    rng = np.random.default_rng(11)
    blocks = []
    for j in range(3):
        a = rng.standard_normal((2, 2))
        blocks.append((rng.standard_normal((5, 2)) + 0j, a + a.T, None if j == 0 else rng.standard_normal((2, 2)) + 0j))
    late, full = ShiftedGalerkin(ZS, 0), ShiftedGalerkin(ZS, 5)
    late.step(np.zeros((0, 2), dtype=complex), blocks[0][1], None)
    full.step(np.zeros((5, 2), dtype=complex), blocks[0][1], None)
    for v, alpha, beta in blocks[1:]:
        late.step(v, alpha, beta)
        full.step(v, alpha, beta)
    assert late.n_rows == 5 and sum(x.shape[0] for _o, x in late.solution_chunks()) == 5
    assert np.abs(full.solutions()[0]).max() > 0
    for got, want in zip(late.solutions(), full.solutions()):
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


def test_the_scores_of_an_accumulator_grown_in_chunks_equal_those_of_one_array():
    """The scoring kernel is called once per row chunk with the chunk's first K slot: the scores and the per-point
    mass are those of the consolidated accumulator, and a slot past its rows scores zero."""
    from impurityModel.ed.gf_growth_score import GrowthScorer

    rng = np.random.default_rng(5)
    sc = GrowthScorer(np.asarray(ZS), 1e-3, None, every=1)
    alpha, beta = np.eye(2) * 0.2 + 0j, np.eye(2) * 0.4 + 0j
    for rows in (6, 9, 13, 20):
        sc.stash(rng.standard_normal((rows, 2)) + 1j * rng.standard_normal((rows, 2)))
        sc.fold(alpha, beta)
    assert len(sc.acc._xc) > 2
    slots = np.array([19, 0, 7, 25, 12, 5, 6], dtype=np.int64)
    diag = rng.standard_normal(len(slots))
    s, mass = sc.scores(slots, diag)
    sols = sc.acc.solutions()
    assert len(sc.acc._xc) == 1
    s_one, mass_one = sc.scores(slots, diag)
    np.testing.assert_array_equal(s, s_one)
    np.testing.assert_allclose(mass, mass_one, rtol=1e-13)
    gn = sc.gnorm()
    ok = slots < 20
    want = np.zeros((len(ZS), len(slots)))
    for k, x in enumerate(sols):
        want[k, ok] = (np.abs(x[slots[ok]].astype(complex)) ** 2).sum(axis=1) / np.abs(ZS[k] - diag[ok]) / gn[k]
    np.testing.assert_allclose(s, want.max(axis=0), rtol=1e-12)
    np.testing.assert_allclose(mass, want.sum(axis=1), rtol=1e-12)
    assert s[3] == 0.0


def test_a_single_precision_accumulator_holds_half_the_bytes_and_the_same_solutions_to_rounding():
    h = _hermitian(True)
    q0 = _seeds(h, False)
    single, double = ShiftedGalerkin(ZS, N, dtype=np.complex64), ShiftedGalerkin(ZS, N)
    x, x_prev, beta_prev = q0, None, None
    for _ in range(5):
        alpha, x_next, beta, _k = lanczos_step(
            lambda v: h @ v, x, x_prev, beta_prev, scale=np.linalg.norm(h, 2), deflate_tol=DEFLATE_TOL_SEEDS
        )
        for g in (single, double):
            g.step(x, alpha, beta_prev)
        x_prev, beta_prev, x = x, beta, x_next
    assert 2 * single.nbytes == double.nbytes and single.solutions()[0].dtype == np.complex64
    for got, want in zip(single.solutions(), double.solutions()):
        np.testing.assert_allclose(got, want, atol=1e-5 * np.abs(want).max())
    with pytest.raises(ValueError, match="dtype"):
        ShiftedGalerkin(ZS, N, dtype=float)
