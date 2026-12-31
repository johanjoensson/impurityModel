"""The ground-state memory model's workload inputs, measured on this calculation's own operator.

The ground-state cap (:func:`impurityModel.ed.cap_policy.suggest_gs_truncation_threshold`) prices
three things that depend on the model and on nothing a user sets: the Hamiltonian's stored elements per
determinant, and the rows a CIPSI selection round's ``H|psi_ref>`` block reaches per determinant. Both were
constants measured once, on SrMnO3 (100 and 40), and applied to every model: 2.5-10x too high on NiO
(raw connectivity 16.7, block fan-out 4.3) and, on a model with a denser interaction, just as likely too
low. :func:`measure_gs_connectivity` measures them, once per calculation.

The probe is the breadth-first closure of the nominal-occupation seed under ``H`` up to a few thousand
determinants. It never looks at an energy, so it is invariant under the chemical-potential shift
``H -> H - mu N_imp`` that a double-counting search applies: the DC search and the self-energy resolve the
same cap from the same numbers.
"""

import time

import numpy as np

from impurityModel.ed.basis_restrictions import build_excited_restrictions
from impurityModel.ed.basis_transcription import build_dense_matrix
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.ed.memory_estimate import GsConnectivity
from impurityModel.ed.mpi_root import from_root

#: Determinants the breadth-first closure grows to. The fan-out of a block *falls* with its size
#: (SrMnO3: 13.3, 10.7, 8.1 at 5k, 20k, 100k determinants), so a probe smaller than the production basis
#: reads high: the conservative side for a memory estimate.
PROBE_DETERMINANTS = 15_000

#: Determinants whose individual ``H|d>`` row count is averaged for the stored-element estimate.
_RAW_SAMPLE = 2_000


def measure_gs_connectivity(
    h_op,
    impurity_orbitals,
    bath_states,
    nominal_occ,
    comm=None,
    *,
    target=PROBE_DETERMINANTS,
    frozen_occupations=None,
    blocks=None,
):
    """Measure :class:`GsConnectivity` of ``h_op`` on the nominal-occupation sector. Collective on ``comm``.

    Rank 0 builds the seed the ground state starts from (``groundstate.build_basis_and_solver`` at ``nominal_occ``, no
    cap), closes it breadth-first under ``h_op`` to ``target`` determinants (hash-ordered, so the set does
    not depend on dictionary order), and broadcasts the numbers. The seed's sector has a fixed impurity
    occupation, so its energy order is the same at every chemical-potential shift. ``frozen_occupations`` is the
    solve's own (a ``SeedWindow`` for a bath-less shell): the cap is priced on the seed the solve will use.
    ``blocks``: the impurity orbitals of each Green's function that may follow, for the size of its seeds.
    """
    return from_root(
        comm, lambda: _probe(h_op, impurity_orbitals, bath_states, nominal_occ, target, frozen_occupations, blocks)
    )


def _probe(h_op, impurity_orbitals, bath_states, nominal_occ, target, frozen_occupations=None, blocks=None):
    start = time.perf_counter()
    # A private copy: the probe runs on rank 0 alone, and restrictions set on the shared operator would
    # survive on rank 0 only (review H-GS13). ``* 1.0`` is an exact copy, restrictions included (the C++
    # copy constructor carries both masks), so the probe measures under the caller's weighted restrictions as
    # before; it is only the caller's object that is no longer touched.
    h_op = h_op * 1.0
    unmoved = dict.fromkeys(nominal_occ, 0)
    basis = Basis(
        impurity_orbitals,
        bath_states,
        nominal_impurity_occ=nominal_occ,
        delta_impurity_occ=unmoved,
        delta_valence_occ=unmoved,
        delta_conduction_occ=unmoved,
        frozen_occupations=frozen_occupations,
        chain_restrict=True,
    )
    basis.restrictions = build_excited_restrictions(basis, h_op, psis=None, es=None, slater_weight_min=0)
    h_op.set_restrictions(basis.restrictions)
    try:
        seed = list(basis.local_basis)
        window = _lowest_level_degeneracy(h_op, basis)
        members = set(seed)
        frontier = seed
        while frontier and len(members) < target:
            image = h_op.apply_block(ManyBodyState(dict.fromkeys(frontier, 1.0)), 0.0)
            new = sorted((k for k in image.keys() if k not in members), key=lambda k: k.get_hash())
            new = new[: target - len(members)]
            members.update(new)
            frontier = new
        dets = sorted(members, key=lambda k: k.get_hash())
        sample = dets[:: max(1, len(dets) // _RAW_SAMPLE)]
        raw = np.array([len(h_op.apply_block(ManyBodyState({k: 1.0}), 0.0)) for k in sample], dtype=float)
        block = len(h_op.apply_block(ManyBodyState(dict.fromkeys(dets, 1.0)), 0.0)) / len(dets)
    finally:
        h_op.set_restrictions(None)
    # Generic amplitudes: no determinant that two of a block's operators reach drops out.
    states = ManyBodyState(dict(zip(dets, 1.0 + np.random.default_rng(1).random(len(dets)))))
    seeds = [
        len(ManyBodyOperator({((orb, kind),): 1.0 for orb in block}).apply_block(states, 0.0)) / len(dets)
        for block in blocks or []
        for kind in ("c", "a")
    ]
    return GsConnectivity(
        nnz_per_state=float(raw.mean()),
        selection_fanout=float(block),
        probe_dets=len(dets),
        seed_dets=len(seed),
        seconds=time.perf_counter() - start,
        window_states=window,
        seed_fanout=max(seeds, default=0.0),
        seed_width=max(map(len, blocks or []), default=0),
    )


#: Seeds larger than this are not diagonalized densely to count the lowest level.
_LEVEL_COUNT_MAX_SEED = 3000

#: States this close above the lowest energy are one level: a symmetry-degenerate multiplet is not
#: split by roundoff. Tight on purpose -- the seed's *excited* levels are not converged, so a thermal
#: window measured on it counts states the converged spectrum does not have (NiO: 21 against 3).
_LEVEL_DEGENERACY_TOL = 1e-6


def _lowest_level_degeneracy(h_op, basis):
    """States of ``h_op`` on the seed at its lowest energy: the multiplet the window solve must hold.

    Exact by symmetry, so a lower bound on the window's width (a thermal window may add levels above it).
    Counts 0 when the seed is too large to diagonalize densely, which prices the window phase off.
    """
    if basis.size > _LEVEL_COUNT_MAX_SEED:
        return 0
    energies = np.linalg.eigvalsh(build_dense_matrix(basis, h_op))
    return int(np.sum(energies - energies[0] <= _LEVEL_DEGENERACY_TOL))


def solver_basis_connectivity(sb, comm=None):
    """A zero-argument callable measuring ``sb``'s connectivity, for :func:`cap_policy.resolve_cap_policy`.

    Every driver builds the same :class:`~impurityModel.ed.solver_basis.SolverBasis` from the same
    inputs, so this is the one place the double-counting search, the self-energy and the susceptibility
    take their cap's inputs from.
    """
    return lambda: measure_gs_connectivity(
        sb.h,
        sb.impurity_orbitals,
        sb.bath_states,
        sb.nominal_occ,
        comm,
        frozen_occupations=sb.seed_window,
        blocks=sb.block_structure.blocks,
    )
