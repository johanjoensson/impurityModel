"""Ground states for the tests, from a plain dictionary or for a single charge sector.

:func:`calc_gs` runs the stage every calculation runs
(:func:`~impurityModel.ed.gs_stage.solve_ground_state_stage`) on a model given as a dictionary.
:func:`solve_ground_state` is the reference without an ensemble: the walk over the charge sectors, then one solve
of the winner. :func:`report_ground_state` measures all states at once, which the stage's report over one member
at a time must reproduce.
"""

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.average import energy_cut
from impurityModel.ed.groundstate import (
    GS_DE2_MIN,
    GS_E_PT2_TOL,
    _warn_frozen_leak,
    find_ground_state_sector,
    sector_key,
    solve_member,
)
from impurityModel.ed.gs_report import _evaluate, _info, _LiveSource, _present, manifold_tol, sharpen_for_report
from impurityModel.ed.gs_stage import GroundStateProblem, GroundStateSpec, OrbitalLayout, solve_ground_state_stage
from impurityModel.ed.ManyBodyUtils import ManyBodyState
from impurityModel.ed.sector_solver import GsHandoff, SectorPlanStore


@dataclass(frozen=True)
class _GivenRestrictions(GroundStateSpec):
    """A specification whose weighted restrictions are given as a list instead of built from a cost budget."""

    given: Any = None

    def weighted_restrictions(self, bath_states, h_op, impurity_orbitals):
        return self.given


_LAYOUT = ("impurity_orbitals", "bath_states", "N0", "spin_layout", "frozen_occupations")
_SPEC = tuple(f.name for f in fields(GroundStateSpec))


def ground_state_problem(h_op, setup, block_structure, rot_to_spherical, slater_weight_min=0, shell_ls=None, spec=None):
    """The model ``h_op`` with the layout and settings of the dictionary ``setup``, as the stage takes it.

    ``setup`` holds fields of :class:`OrbitalLayout`, ``comm``, and, unless ``spec`` is given, fields of
    :class:`GroundStateSpec` and ``weighted_restrictions``.
    """
    setup = dict(setup)
    comm = setup.pop("comm", None)
    layout = OrbitalLayout(
        block_structure=block_structure,
        rot_to_spherical=rot_to_spherical,
        shell_ls=shell_ls,
        **{key: setup.pop(key) for key in _LAYOUT if key in setup},
    )
    if spec is None:
        given = setup.pop("weighted_restrictions", None)
        spec = _GivenRestrictions(**{key: setup.pop(key) for key in _SPEC if key in setup}, given=given)
    assert not setup, f"unknown settings: {sorted(setup)}"
    return GroundStateProblem(h=h_op, layout=layout, spec=spec, slater_weight_min=slater_weight_min, comm=comm)


def calc_gs(
    h_op,
    setup,
    block_structure,
    rot_to_spherical,
    verbose,
    slaterWeightMin=0,
    shell_ls=None,
    spec=None,
    report_files=None,
):
    """Run the ground-state stage: ``(states, energies, basis, thermal density matrix, report data)``.

    States, energies and basis are those of the charge sector with the lowest energy, in ascending energy; the
    density matrix and the report data are the whole ensemble's.
    """
    problem = ground_state_problem(h_op, setup, block_structure, rot_to_spherical, slaterWeightMin, shell_ls, spec)
    result = solve_ground_state_stage(problem, verbose=verbose, report_files=report_files)
    lowest = result.dominant()
    states = lowest.states
    if len(result.members) > 1:
        states = [states[k] for k in np.argsort(lowest.es_ref, kind="stable")]
    return states, result.dominant_es(), lowest.basis, result.thermal_rho, result.gs_info


def solve_ground_state(
    h_op,
    impurity_orbitals,
    bath_states,
    N0,
    *,
    tau,
    slaterWeightMin,
    frozen_occupations=None,
    chain_restrict=False,
    dense_cutoff=config.GS_DENSE_CUTOFF,
    comm=None,
    verbose=False,
    truncation_threshold=None,
    weighted_restrictions=None,
    use_hf_seed=True,
    de2_min=GS_DE2_MIN,
    e_pt2_tol=GS_E_PT2_TOL,
    plan_store=None,
    shift=0.0,
    spin_layout=None,
    warn_neighbours=True,
):
    """The thermal ground state of one charge sector: the walk over the sectors, then one solve of the winner.

    What :func:`~impurityModel.ed.gs_ensemble.solve_charge_sector_ensemble` finds with ``mixed_valence`` off.
    Returns a :class:`~impurityModel.ed.groundstate.GroundState`.
    """
    config.assert_uniform(comm)
    _warn_frozen_leak(h_op, impurity_orbitals, frozen_occupations, comm)
    if plan_store is None:
        plan_store = SectorPlanStore()
    handoff = GsHandoff(energy_cut(tau))
    search = find_ground_state_sector(
        h_op,
        impurity_orbitals,
        bath_states,
        N0,
        frozen_occupations=frozen_occupations,
        chain_restrict=chain_restrict,
        dense_cutoff=dense_cutoff,
        comm=comm,
        verbose=verbose,
        truncation_threshold=truncation_threshold,
        slaterWeightMin=slaterWeightMin,
        use_hf_seed=use_hf_seed,
        weighted_restrictions=weighted_restrictions,
        de2_min=de2_min,
        e_pt2_tol=e_pt2_tol,
        plan_store=plan_store,
        shift=shift,
        spin_layout=spin_layout,
        prune_window=energy_cut(tau) if config.GS_SECTOR_PRUNE.get() else None,
        handoff=handoff,
    )
    # One sector is solved for its window here: the neighbours' certificates are not used, so they go now rather
    # than stay resident through the winner's thermal solve.
    handoff.keep_only({sector_key(search.occupation, frozen_occupations)})
    ground_state = solve_member(
        search,
        h_op,
        impurity_orbitals,
        bath_states,
        tau=tau,
        chain_restrict=chain_restrict,
        dense_cutoff=dense_cutoff,
        comm=comm,
        verbose=verbose,
        slaterWeightMin=slaterWeightMin,
        weighted_restrictions=weighted_restrictions,
        frozen_occupations=frozen_occupations,
        de2_min=de2_min,
        e_pt2_tol=e_pt2_tol,
        plan_store=plan_store,
        shift=shift,
        spin_layout=spin_layout,
        warn_neighbours=warn_neighbours,
        handoff=handoff,
    )
    handoff.clear()  # per call: nothing certified here outlives it
    return ground_state


def report_ground_state(
    Hop,
    ground_state_basis,
    es,
    psis,
    tau,
    block_structure,
    rot_to_spherical,
    verbose,
    stats_path,
    gs_truncation_report,
    gs_convergence_report,
    spin_layout=None,
    shell_ls=None,
    ensemble=None,
    slater_weight_min=None,
):
    """The observables and the report of the thermal states ``(es, psis)``, measured together.

    Collective. Returns ``(psis, es, ground_state_basis, thermal_rho, gs_info)`` with ``psis`` redistributed onto
    the basis, as a list.
    """
    psis_blk = ground_state_basis.redistribute_block(
        psis if isinstance(psis, ManyBodyState) else ManyBodyState.from_states(list(psis))
    )
    psis_blk.prune_rows(0.0)
    psis_blk, manifold_basis = sharpen_for_report(
        Hop, ground_state_basis, es, psis_blk, rot_to_spherical, spin_layout, shell_ls, slater_weight_min
    )
    psis = psis_blk.to_states()
    src = _LiveSource(
        ground_state_basis,
        es,
        psis_blk,
        tau,
        degeneracy_tol=manifold_tol(np.asarray(es), slater_weight_min),
        manifold_basis=manifold_basis,
    )
    R = _evaluate(
        src,
        Hop,
        block_structure,
        rot_to_spherical,
        gs_truncation_report,
        gs_convergence_report,
        spin_layout=spin_layout,
        shell_ls=shell_ls,
        ensemble=ensemble,
    )
    _present(
        R,
        src,
        rot_to_spherical,
        block_structure,
        verbose,
        stats_path,
        gs_convergence_report,
        shell_ls=shell_ls,
        ensemble=ensemble,
    )
    return psis, es, ground_state_basis, R.thermal_rho, _info(R, gs_truncation_report, gs_convergence_report)
