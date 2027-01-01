"""Opt-in benchmark of the block apply on the solver Hamiltonian of a real calculation.

Run:  python -m pytest -m benchmark -s src/impurityModel/test/operators/test_apply_workload_bench.py

The operator is the one the Green's-function Lanczos applies (``prepare_solver_basis`` of a stored workload, FCC Ni
with 15 baths per orbital unless ``--bench-opt WORKLOAD=name`` says otherwise), under occupation windows on the outer
part of each bath and an excitation budget. The block is the support the matvec reaches from the nominal determinant
after a few generations. It prints microseconds per input row for block widths 1, 2 and 4 (what the Green's-function
path uses) and the cost of each kind of operator term, and checks the block apply against the independent reference
(``apply_reference``) on a sample of rows.
"""

import random
import time

import numpy as np
import pytest

from impurityModel.ed.basis_restrictions import build_weighted_restrictions, excitation_budget_restriction
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState, OccupationWindow, SlaterDeterminant
from impurityModel.ed.solver_basis import prepare_solver_basis
from impurityModel.test.support.bench_opts import bench_opt
from impurityModel.test.support.real_workload import build_options, load_workload

from .apply_reference import (
    assert_matches,
    block_from_orbital_sets,
    block_to_orbital_sets,
    orbitals_from_chunks,
    reference_apply,
)

pytestmark = pytest.mark.benchmark

EXCITATION_BUDGET = 6


def _windows(sb):
    """At most two holes in the outer third of each set of filled baths, and two electrons in that of the empty ones."""
    filled, empty = (
        [orbs[len(orbs) - len(orbs) // 3 :] for sets in side.values() for orbs in sets] for side in sb.bath_states
    )
    windows = {frozenset(orbs): (len(orbs) - 2, len(orbs)) for orbs in filled if len(orbs) > 2}
    return windows | {frozenset(orbs): (0, 2) for orbs in empty if len(orbs) > 2}


@pytest.fixture(scope="module")
def problem():
    """``(sb, windows, weighted, psi)``: the prepared workload, its restrictions, and a block's support."""
    model, _, basis, _ = build_options(load_workload(bench_opt("WORKLOAD", "fcc_ni_15")))
    sb = prepare_solver_basis(
        model.h0,
        model.dc,
        model.u4,
        model.impurity_orbitals,
        basis.nominal_occ,
        rot_to_spherical=model.rot_to_spherical,
        verbosity=0,
    )
    weights, (lo, hi) = excitation_budget_restriction(sb.bath_states, EXCITATION_BUDGET)
    windows, weighted = _windows(sb), [(weights, (lo - 1, hi + 1))]
    window = OccupationWindow(windows, weighted)

    filled, empty = ([o for sets in side.values() for orbs in sets for o in orbs] for side in sb.bath_states)
    impurity = {group: [o for orbs in sets for o in orbs] for group, sets in sb.impurity_orbitals.items()}
    occupied = filled + [o for group, orbs in impurity.items() for o in orbs[: sb.nominal_occ[group]]]
    n_orb = len(filled) + len(empty) + sum(map(len, impurity.values()))
    chunks = [0] * ((n_orb + 63) // 64)
    for o in occupied:
        chunks[o // 64] |= 1 << (63 - o % 64)
    psi = ManyBodyState({SlaterDeterminant(tuple(chunks)): 1.0 + 0j})
    for _ in range(8):
        psi = sb.h.apply_block(psi, 0.0, None, window)
        if len(psi) > 20_000:
            break
    return sb, windows, weighted, psi


def _block(psi, width):
    rng = np.random.default_rng(0)
    n = len(psi)
    return ManyBodyState.from_keys_and_amps(psi, rng.standard_normal((n, width)) + 1j * rng.standard_normal((n, width)))


def _timed(op, blk, window, reps=4):
    best = 1e9
    for _ in range(reps):
        t0 = time.perf_counter()
        op.apply_block(blk, 0.0, None, window)
        best = min(best, time.perf_counter() - t0)
    return best


def test_the_block_apply_matches_the_reference_on_a_sample(problem):
    sb, windows, weighted, psi = problem
    random.seed(2)
    rng = np.random.default_rng(1)
    keys = [tuple(k) for k in psi.keys()]
    states = {
        orbitals_from_chunks(k): rng.standard_normal(2) + 1j * rng.standard_normal(2) for k in random.sample(keys, 400)
    }
    n_chunks = len(keys[0])
    window = OccupationWindow(windows, weighted)
    got = block_to_orbital_sets(sb.h.apply_block(block_from_orbital_sets(states, n_chunks), 0.0, None, window))
    ref = reference_apply(sb.h.to_dict(), states, n_chunks, windows, weighted)
    assert len(ref) > 1000
    assert_matches(got, ref)


def test_the_speed_of_the_block_apply(problem, capsys):
    sb, windows, weighted, psi = problem
    window = OccupationWindow(windows, weighted)
    n = len(psi)
    impurity = {o for sets in sb.impurity_orbitals.values() for orbs in sets for o in orbs}
    isimp = lambda k: all(o in impurity for o, _ in k)  # noqa: E731
    isdiag = lambda k: sorted(o for o, c in k if c == "c") == sorted(o for o, c in k if c == "a")  # noqa: E731
    subsets = {
        "impurity off-diagonal": lambda k: isimp(k) and not isdiag(k),
        "impurity diagonal": lambda k: isimp(k) and isdiag(k),
        "bath density": lambda k: not isimp(k) and isdiag(k),
        "bath/hybridisation hops": lambda k: not isimp(k) and not isdiag(k),
    }
    with capsys.disabled():
        print(f"\n[apply] {n} input rows, {sb.h.num_flat_terms()} terms")
        for p in (1, 2, 4):
            print(f"[apply] p={p}: {1e6 * _timed(sb.h, _block(psi, p), window) / n:.2f} us/row (full operator)")
        blk = _block(psi, 1)
        for name, pred in subsets.items():
            sub = ManyBodyOperator({k: v for k, v in sb.h.to_dict().items() if pred(k)})
            took = 1e6 * _timed(sub, blk, OccupationWindow(windows)) / n
            print(f"[apply]   {name:26s} {sub.num_flat_terms():4d} terms: {took:.2f} us/row")


def test_the_cost_of_the_cost_budgets_form_per_row(problem, capsys):
    """What a second weighted form with many weight groups (the cost budget's) adds per input row to the excitation
    budget's form alone: below 25 %."""
    sb, windows, weighted, psi = problem
    cost_only = build_weighted_restrictions(
        sb.bath_states, cost_budget=0.3, h_op=sb.h, impurity_orbitals=sb.impurity_orbitals, slater_weight_min=1e-10
    )
    ((cost_weights, _bounds),) = cost_only
    # the bound is irrelevant to the timing; widen it so the form never rejects and the output work is equal
    cost_form = (cost_weights, (-(10**6), 10**6))
    groups = len({w for w in cost_weights.values() if w})
    n = len(psi)
    blk = _block(psi, 1)
    times = {}
    for name, forms in (("excitation form only", weighted), ("excitation + cost form", [*weighted, cost_form])):
        times[name] = _timed(sb.h, blk, OccupationWindow(windows, forms), reps=6)
    ratio = times["excitation + cost form"] / times["excitation form only"]
    with capsys.disabled():
        for name, t in times.items():
            print(f"[apply-cost] {name:24s} {1e6 * t / n:.2f} us/row")
        print(f"[apply-cost] cost form: {groups} weight groups, ratio {ratio:.3f}")
    assert ratio < 1.25
