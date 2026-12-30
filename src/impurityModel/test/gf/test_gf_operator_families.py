"""The operator-family seam of :func:`get_Greens_function` (the self-energy estimator hook).

A family ``X`` resolved through ``operator_families`` must give the full ``len(X) x len(X)``
Green's function ``G_ab(z) = <X_a (z - H + E)^-1 X_b^dag> + <X_b^dag (z + H - E)^-1 X_a>``,
checked against the exact Lehmann oracle, whichever kernel runs it.
"""

import contextlib
import functools
import io
import types

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.greens_function import get_Greens_function, get_greens_function_moments, impurity_operator_family
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator
from impurityModel.ed.sigma import get_hcorr_v_hbath, get_Sigma_moments
from impurityModel.ed.sigma_estimators import ImprovedEstimator
from impurityModel.test.support.gf_branch_oracle import LehmannOracle, cached_oracle, distribute, two_orbital_model

TAU = 0.3
N_STATES = 3
DELTA = 0.2
IW = 1j * np.pi * TAU * (2 * np.arange(10) + 1)
W = np.linspace(-6.0, 6.0, 17)
#: A bath orbital of the nb1 model that hybridizes with impurity orbital 0 (block [0, 1]).
BATH = 4


def family_reference(oracle, removal_ops, idx, z):
    """Oracle G of the family ``X = removal_ops``: addition side minus the transposed removal side."""
    addition_ops = [op.adjoint() for op in removal_ops]
    g_add = oracle.transition_tensor(addition_ops, +1, idx, TAU, z)
    g_rem = oracle.transition_tensor(removal_ops, -1, idx, TAU, -z)
    return g_add - np.transpose(g_rem, (0, 2, 1))


def run_gf(comm, families, *, sparse=True, model=1):
    oracle, (hOp, imp, baths, _n_orb, _n0, blocks) = cached_oracle(model)
    idx, es = oracle.thermal_states(N_STATES)
    basis = Basis(imp, baths, initial_basis=oracle.gs.dets, comm=comm, verbose=False)
    psis = distribute(basis, oracle.psis(idx))
    with contextlib.redirect_stdout(io.StringIO()):
        gs_iw, gs_w, report = get_Greens_function(
            matsubara_mesh=IW,
            omega_mesh=W,
            psis=psis,
            es=list(es),
            tau=TAU,
            basis=basis,
            hOp=hOp,
            delta=DELTA,
            blocks=blocks,
            verbose=False,
            verbose_extra=False,
            reort=None,
            dN=None,
            occ_cutoff=1e-12,
            slaterWeightMin=0.0,
            sparse=sparse,
            num_wanted=N_STATES,
            operator_families=families,
        )
    return oracle, idx, blocks, gs_iw, gs_w, report


def root_verdict(comm, check):
    """Run ``check`` on root, where the gathered G lives, and raise on every rank if it fails."""
    message = None
    if comm.rank == 0:
        try:
            check()
        except AssertionError as err:
            message = str(err)
    message = comm.bcast(message, root=0)
    if message is not None:
        raise AssertionError(message)


def _with_bath(block):
    """The plain family of ``block`` plus one bath orbital: a non-trivial, still canonical, width."""
    add, rem = impurity_operator_family(block)
    return (
        add + [ManyBodyOperator({((BATH, "c"),): 1})],
        rem + [ManyBodyOperator({((BATH, "a"),): 1})],
    )


def test_the_family_reference_is_the_oracle_greens_function_for_the_plain_family():
    """The oracle composition used below reduces to the oracle's own G for plain ``c``."""
    oracle, (_h, _i, _b, _n, _n0, blocks) = cached_oracle(1)
    idx, _es = oracle.thermal_states(N_STATES)
    for block in blocks:
        ref = family_reference(oracle, impurity_operator_family(block)[1], idx, IW)
        np.testing.assert_allclose(ref, oracle.greens_function(block, idx, TAU, IW), rtol=0, atol=1e-12)


@pytest.mark.parametrize("comm_kind", ["self", pytest.param("world", marks=pytest.mark.mpi)])
def test_an_explicit_plain_family_is_bitwise_the_default(comm_kind):
    comm = MPI.COMM_SELF if comm_kind == "self" else MPI.COMM_WORLD
    *_, gs_iw, gs_w, _ = run_gf(comm, None)
    *_, fs_iw, fs_w, _ = run_gf(comm, impurity_operator_family)

    def check():
        for a, b in zip(gs_iw + gs_w, fs_iw + fs_w):
            np.testing.assert_array_equal(a, b)

    root_verdict(comm, check)


KERNELS = [True, False]


# The array cells also guard ledger C12: block [2, 3]'s bath column deflates inside the growing
# basis, which the expansion probe used to miss.
@pytest.mark.parametrize("sparse", KERNELS)
@pytest.mark.parametrize("comm_kind", ["self", pytest.param("world", marks=pytest.mark.mpi)])
def test_a_wider_family_resolves_its_full_greens_function(sparse, comm_kind):
    comm = MPI.COMM_SELF if comm_kind == "self" else MPI.COMM_WORLD
    oracle, idx, blocks, gs_iw, gs_w, report = run_gf(comm, _with_bath, sparse=sparse)

    def check():
        for block, g_iw, g_w in zip(blocks, gs_iw, gs_w):
            removal = _with_bath(block)[1]
            assert g_iw.shape == (len(IW), len(block) + 1, len(block) + 1)
            for g, z in ((g_iw, IW), (g_w, W + 1j * DELTA)):
                ref = family_reference(oracle, removal, idx, z)
                np.testing.assert_allclose(g, ref, rtol=0, atol=2e-6 * np.max(np.abs(ref)))
        # The sum rule is checked on the plain c part only; the bath column must not break it.
        sum_rules = [d for d in report.diagnostics if d.name == "sum_rule"]
        assert len(sum_rules) == len(blocks)
        assert all(d.severity.name == "OK" for d in sum_rules), [d.value for d in sum_rules]

    root_verdict(comm, check)


def test_a_family_narrower_than_its_block_is_rejected():
    def narrow(block):
        add, rem = impurity_operator_family(block)
        return add[:1], rem[:1]

    with pytest.raises(ValueError, match="at least len"):
        run_gf(MPI.COMM_SELF, narrow)


# --------------------------------------------------------------------------------------------
# The improved estimator's family [c, q'] with q' = [c, H_int] - static c.
# --------------------------------------------------------------------------------------------


def _split_model(u):
    """``two_orbital_model``'s ``H`` at interaction ``u``, with its one-body part ``h0`` and ``H_int``."""
    hOp, imp, baths, n_orb, n0, blocks = two_orbital_model(1, u=u)
    h0 = two_orbital_model(1, u=0.0)[0]
    return hOp, h0, hOp - h0, imp, baths, n_orb, n0, blocks


@functools.lru_cache(maxsize=None)
def _split_oracle(u):
    hOp, h0, h_int, imp, baths, n_orb, n0, blocks = _split_model(u)
    return LehmannOracle(hOp, imp, baths, n_orb, n0), (hOp, h0, h_int, imp, baths, n_orb, n0, blocks)


def _run_improved(comm, u, iw, w=None, *, taken_out=1.0, sparse=True):
    """The Green's functions of the improved estimator's operators, with this fraction of the static self-energy taken
    out of ``[c, H_int]``, and what they are compared with."""
    oracle, (hOp, h0, h_int, imp, baths, _n, _n0, blocks) = _split_oracle(u)
    idx, es = oracle.thermal_states(N_STATES)
    basis = Basis(imp, baths, initial_basis=oracle.gs.dets, comm=comm, verbose=False)
    psis = distribute(basis, oracle.psis(idx))
    # Production's own static self-energy, M1 - hcorr from the exact moments, in the solver basis and unmasked.
    n_imp = sum(len(b) for b in imp[0])
    n_bath = sum(len(b) for side in baths for b in side[0])
    M = get_greens_function_moments(psis, list(es), TAU, basis, hOp, list(range(n_imp)))
    hcorr, v, _vd, h_bath = get_hcorr_v_hbath(h0, {0: n_imp}, {0: n_bath})
    sigma_inf, sigma_1, _ = get_Sigma_moments(M, hcorr, v, h_bath)
    estimator = ImprovedEstimator(taken_out * sigma_inf)
    solver_basis = types.SimpleNamespace(h_int=h_int)
    with contextlib.redirect_stdout(io.StringIO()):
        gs_iw, gs_w, report = get_Greens_function(
            matsubara_mesh=iw,
            omega_mesh=w,
            psis=psis,
            es=list(es),
            tau=TAU,
            basis=basis,
            hOp=hOp,
            delta=DELTA,
            blocks=blocks,
            verbose=False,
            verbose_extra=False,
            reort=None,
            dN=None,
            occ_cutoff=1e-12,
            slaterWeightMin=0.0,
            sparse=sparse,
            num_wanted=N_STATES,
            operator_families=lambda block: estimator.operator_families(block, solver_basis),
        )
    families = [estimator.operator_families(block, solver_basis)[1] for block in blocks]
    return types.SimpleNamespace(
        oracle=oracle,
        idx=idx,
        blocks=blocks,
        families=families,
        gs_iw=gs_iw,
        gs_w=gs_w,
        report=report,
        sigma_inf=sigma_inf,
        sigma_1=sigma_1,
    )


@pytest.mark.parametrize("u", [2.5, 0.0])
@pytest.mark.parametrize("sparse", [True, False])
@pytest.mark.parametrize("comm_kind", ["self", pytest.param("world", marks=pytest.mark.mpi)])
def test_the_improved_estimator_family_resolves_its_full_greens_function(u, sparse, comm_kind):
    """All four ``n x n`` blocks of the ``[c, q']`` Green's function match the oracle.

    Comparing only the ``c`` block would pass with ``q'`` of the wrong sign or adjoint; the cross
    blocks are what pins them. At ``u = 0`` every ``q'`` is zero, half of each seed deflates, and
    the ``q'`` rows and columns must come back zero -- with an empty half on some rank at ``-n 3``.
    """
    comm = MPI.COMM_SELF if comm_kind == "self" else MPI.COMM_WORLD
    run = _run_improved(comm, u, IW, W, sparse=sparse)

    def check():
        for block, removal, g_iw, g_w in zip(run.blocks, run.families, run.gs_iw, run.gs_w):
            n = len(block)
            assert g_iw.shape == (len(IW), 2 * n, 2 * n)
            for g, z in ((g_iw, IW), (g_w, W + 1j * DELTA)):
                ref = family_reference(run.oracle, removal, run.idx, z)
                np.testing.assert_allclose(g, ref, rtol=0, atol=2e-6 * np.max(np.abs(ref)))
                exact = run.oracle.greens_function(block, run.idx, TAU, z)
                np.testing.assert_allclose(g[:, :n, :n], exact, rtol=0, atol=1e-5)
                if u == 0.0:
                    assert np.max(np.abs(g[:, n:, :])) == 0 and np.max(np.abs(g[:, :, n:])) == 0

    root_verdict(comm, check)


@pytest.mark.parametrize("taken_out", [0.0, 1.0])
@pytest.mark.parametrize("comm_kind", ["self", pytest.param("world", marks=pytest.mark.mpi)])
def test_the_total_weight_of_the_improved_family_is_the_moments_of_the_self_energy(taken_out, comm_kind):
    """``<{q', c^dag}>`` is what is left of the static self-energy in ``q'``, and the rest of ``<{q', q'^dag}>`` the
    first moment of the self-energy. The references are production's, from the exact spectral moments.

    Holding by construction once ``H_int = H - h0``, this pins the wiring: the ``H_int`` the family is built from is the
    interaction the Dyson estimator subtracts ``h0`` for. The report's weights must be the ``1/z`` tail of the function.
    """
    comm = MPI.COMM_SELF if comm_kind == "self" else MPI.COMM_WORLD
    z = np.array([1e6j])
    run = _run_improved(comm, 2.5, z, taken_out=taken_out)

    def check():
        assert np.max(np.abs(run.sigma_inf)) > 0.1  # the interaction is on, so this is not 0 == 0
        for block, g, weight in zip(run.blocks, run.gs_iw, run.report.weights):
            n, ix = len(block), np.ix_(block, block)
            left = (1 - taken_out) * run.sigma_inf[ix]
            np.testing.assert_allclose(z[0] * g[0], weight, atol=1e-4)
            np.testing.assert_allclose(weight[:n, :n], np.eye(n), atol=1e-10)
            np.testing.assert_allclose(weight[n:, :n], left, atol=2e-6)  # the static part is taken out rounded
            np.testing.assert_allclose(weight[n:, n:] - left @ left, run.sigma_1[ix], atol=1e-5)

    root_verdict(comm, check)
