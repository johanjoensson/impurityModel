"""``calc_gs``: the single-sector view of the ground-state stage.

The stage itself (:func:`~impurityModel.ed.gs_stage.solve_ground_state_stage`) lives in
:mod:`~impurityModel.ed.gs_stage`; ``calc_gs`` normalises its historical arguments, runs it, and returns the
dominant member's thermal state the way its callers have always taken it. ``GroundStateSpec`` and the measuring
visitor are re-exported from here for those callers.
"""

import warnings
from typing import Optional

import numpy as np

from impurityModel.ed.block_structure import BlockStructure
from impurityModel.ed.gs_report import ReportFiles
from impurityModel.ed.gs_stage import (  # noqa: F401 -- re-exported: callers import them from here
    GroundStateSpec,
    _HeldBack,
    _MeasureVisitor,
    _replay_driver_output,
    _report_what_exists,
    _run_stage,
)
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator

_UNSET = object()


def calc_gs(
    Hop: ManyBodyOperator,
    basis_setup: dict,
    block_structure: BlockStructure,
    rot_to_spherical: np.ndarray,
    verbose,
    slaterWeightMin=0,
    stats_path=_UNSET,
    shell_ls=None,
    spec: Optional[GroundStateSpec] = None,
    visitor=None,
    report_files: Optional[ReportFiles] = None,
    **kwargs,
):
    """
    Calculate the ground-state wavefunction, eigen-energies, and density matrices.

    This function determines the ground-state charge sector, optimizes the
    variational many-body basis, solves the eigensystem for the low-energy
    states, and computes the thermally-averaged density matrix and expectation
    values.

    Parameters
    ----------
    Hop : ManyBodyOperator
        The Hamiltonian operator.
    basis_setup : dict
        Configuration dictionary containing parameters for the basis setup,
        such as 'impurity_orbitals', 'bath_states', 'nominal_impurity_occ', etc.
    block_structure : BlockStructure
        The block structure defining mapping and symmetry relationships.
    rot_to_spherical : ndarray
        Transformation matrix from local to spherical harmonics.
    verbose : int or bool
        Verbosity level (``impurityModel.ed.utils.V_RESULT``..``V_DEBUG``). ``V_RESULT``
        (0) prints only a terse summary; ``V_SUMMARY`` (1, ``-v``) adds the full
        ground-state observable report; ``V_DETAIL`` (2, ``-vv``) adds the full bath
        density matrices (a summary prints below that) and CIPSI-round chatter. A plain
        ``bool`` degrades gracefully (``True`` behaves like ``V_SUMMARY``, an int
        subclass in Python).
    shell_ls : tuple of int, optional
        ``l`` of each column block of an ndarray ``rot_to_spherical`` for a multi-shell impurity (reporting
        only); ``None`` is a single shell.
    report_files : ReportFiles, optional
        Where to write the full text report and the JSON data (:meth:`ReportFiles.for_label`). The default
        writes nothing.
    stats_path : str, optional
        Deprecated alias for ``ReportFiles(json=stats_path)``.
    spec : GroundStateSpec, optional
        What decides which state is found (see :class:`GroundStateSpec`). Its fields are merged into
        ``basis_setup``; a key set by both raises ``ValueError``.
    slaterWeightMin : float
        Minimum weight threshold for determinants in the basis.

    visitor : MemberVisitor, optional
        Called collectively as ``visitor.visit(member, state)`` for each charge-sector member (one under
        ``mixed_valence`` off) while its basis is alive; the returns are listed in ``gs_info["member_results"]``,
        dominant member first. ``state`` is a :class:`DrivenState`: the member's thermal ``states`` (width-1,
        redistributed onto its basis; the only live copy of them) and no raw ``psis``. What the visitor prints is
        held back and shown after the ground-state report (``WARNING`` lines also go to stderr at once).

    Returns
    -------
    psis : list of ManyBodyState or None
        The low-energy eigenstates of the dominant member; ``None`` when a ``visitor`` consumed them.
    es : ndarray
        The corresponding eigen-energies.
    ground_state_basis : Basis
        The optimized many-body basis.
    thermal_rho : ndarray
        The thermally-averaged density matrix.
    gs_info : dict
        A dictionary containing additional ground-state info (e.g. 'rhos' list).
    """

    if stats_path is not _UNSET:
        warnings.warn(
            "calc_gs(stats_path=...) is deprecated; pass report_files=ReportFiles(json=...)",
            DeprecationWarning,
            stacklevel=2,
        )
        if report_files is None:
            report_files = ReportFiles.coerce(stats_path)
    basis_setup = dict(basis_setup)
    if "impurity_orbital" in basis_setup:
        basis_setup["impurity_orbitals"] = basis_setup.pop("impurity_orbital")
    if "nominal_impurity_occ" in basis_setup:
        basis_setup["N0"] = basis_setup.pop("nominal_impurity_occ")

    result = _run_stage(
        Hop,
        basis_setup,
        block_structure,
        rot_to_spherical,
        verbose,
        slaterWeightMin,
        shell_ls,
        spec,
        visitor,
        report_files,
    )
    gs_info = result.gs_info
    dominant_member = result.members[0]
    dominant = [k for k, total in enumerate(gs_info["ensemble"]["state_sector"]) if total == dominant_member.total]
    es = np.asarray(result.union_es)[dominant]
    if visitor is not None:
        # The driver consumed every member's states; none is held for the return.
        return None, es, result.report_basis, result.thermal_rho, gs_info
    # No driver: the dominant member's states, as the single-sector contract hands them on, in ascending energy
    # (the union's order restricted to the member; one member keeps its own order). Its basis goes with them: the
    # report's lead is the first-*visited* member, which is another member whenever the thermal solves rank the
    # sectors differently from the walk.
    states, basis = dominant_member.states, dominant_member.basis
    if len(result.members) > 1:
        states = [states[k] for k in np.argsort(dominant_member.es_ref, kind="stable")]
    return states, es, basis, result.thermal_rho, gs_info
