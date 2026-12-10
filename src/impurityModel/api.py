"""Stable external surface of impurityModel.

External consumers (e.g. the RSPt wrapper impurityModel_interface) should
import from this module only. Everything under ``impurityModel.ed.*`` is
internal and may change without notice.

The supported surface is deliberately small: build the impurity problem
(:class:`ImpurityModel` plus the option groups :class:`Meshes`,
:class:`BasisOptions`, :class:`SolverOptions`), convert a one-particle
Hamiltonian matrix to the operator format (:func:`matrixToIOp`), solve for
the self-energy (:func:`calc_selfenergy`, or in two stages: the ground state with
:func:`solve_valence_ground_state`, then :func:`selfenergy_from_ground_state` on it; the
spectra likewise with :func:`solve_spectroscopy_ground_state` and
:func:`spectroscopy_from_ground_state`), measure what a basis costs the ground
state (:func:`probe_basis_cost`), determine the double counting
(:func:`fixed_peak_dc`, :func:`fixed_gap_dc`, :func:`fixed_occupation_dc`,
:func:`fll_dc`, :func:`amf_dc`, :func:`sigma_inf_dc`, :func:`nominal_dc` --
the first three raising :class:`DoubleCountingUnreachable` when the
requested target has no solution; :func:`fixed_gap_dc` is the one to reach
for on a charge-transfer insulator, where the occupation criterion has no
unique solution), diagnose the fixed-occupation criterion's DFT
reference against the continuum hybridization
(:func:`report_continuum_reference`) and write Green's functions in RSPt's
.dat format (:func:`save_Greens_function`).

Tuning knobs can also be taken from an input file rather than the environment
(:func:`find_environment_file`, :func:`load_environment`, :func:`apply_environment`), so a
run driven from outside this package -- RSPt through ``impurityModel_interface``, say -- can
still be described by one file instead of a shell's worth of exported variables.
"""

from impurityModel.ed.archive import load_selfenergy_archive, write_selfenergy_group
from impurityModel.ed.basis_cost import BasisCost, probe_basis_cost
from impurityModel.ed.dc_record import dc_levels, dc_spread
from impurityModel.ed.dc_record import emit as emit_dc_record
from impurityModel.ed.greens_function import save_Greens_function
from impurityModel.ed.gs_problem import solve_valence_ground_state
from impurityModel.ed.gs_stage import GroundStateResult, ReleasedMemberError
from impurityModel.ed.local_operators import LocalOperators, SiteFrame, site_frames
from impurityModel.ed.memory_estimate import CapLedger, parse_truncation_threshold
from impurityModel.ed.model import (
    BasisOptions,
    ImpurityModel,
    Meshes,
    NIXSOptions,
    PESOptions,
    RIXSOptions,
    SolverOptions,
    XASOptions,
    XPSOptions,
    atomic_u4,
)
from impurityModel.ed.observables import shell_index_of_orbitals
from impurityModel.ed.operator_algebra import matrixToIOp
from impurityModel.ed.options import (
    describe_options,
    options_from_attrs,
    options_to_attrs,
    parse_option_tokens,
)
from impurityModel.ed.selfenergy import (
    DoubleCountingUnreachable,
    amf_dc,
    calc_selfenergy,
    discretized_impurity_occupation,
    fixed_gap_dc,
    fixed_occupation_dc,
    fixed_peak_dc,
    fll_dc,
    nominal_dc,
    report_continuum_reference,
    selfenergy_from_ground_state,
    sigma_inf_dc,
)
from impurityModel.ed.spectroscopy import (
    calc_nixs,
    calc_pes,
    calc_rixs,
    calc_spectroscopy,
    calc_xas,
    calc_xps,
    save_spectra,
    solve_spectroscopy_ground_state,
    spectroscopy_from_ground_state,
)
from impurityModel.ed.susceptibility import calc_susceptibility_workflow, susceptibility_from_ground_state
from impurityModel.inputformat.build import load_spectroscopy_requests
from impurityModel.inputformat.reader import (
    apply_environment,
    find_environment_file,
    load_environment,
)

#: Bumped when this surface changes incompatibly; a wrapper checks it once at import and
#: tells the user to rebuild, instead of probing for individual attributes.
API_VERSION = 2

try:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("impurityModel")
    except PackageNotFoundError:
        __version__ = "unknown"
except ImportError:  # pragma: no cover
    __version__ = "unknown"

__all__ = [
    "API_VERSION",
    "BasisCost",
    "BasisOptions",
    "CapLedger",
    "DoubleCountingUnreachable",
    "GroundStateResult",
    "ImpurityModel",
    "LocalOperators",
    "Meshes",
    "NIXSOptions",
    "PESOptions",
    "RIXSOptions",
    "ReleasedMemberError",
    "SiteFrame",
    "SolverOptions",
    "XASOptions",
    "XPSOptions",
    "__version__",
    "amf_dc",
    "apply_environment",
    "atomic_u4",
    "calc_nixs",
    "calc_pes",
    "calc_rixs",
    "calc_selfenergy",
    "calc_spectroscopy",
    "calc_susceptibility_workflow",
    "calc_xas",
    "calc_xps",
    "dc_levels",
    "dc_spread",
    "describe_options",
    "discretized_impurity_occupation",
    "emit_dc_record",
    "find_environment_file",
    "fixed_gap_dc",
    "fixed_occupation_dc",
    "fixed_peak_dc",
    "fll_dc",
    "load_environment",
    "load_selfenergy_archive",
    "load_spectroscopy_requests",
    "matrixToIOp",
    "nominal_dc",
    "options_from_attrs",
    "options_to_attrs",
    "parse_option_tokens",
    "parse_truncation_threshold",
    "probe_basis_cost",
    "report_continuum_reference",
    "save_Greens_function",
    "save_spectra",
    "selfenergy_from_ground_state",
    "shell_index_of_orbitals",
    "sigma_inf_dc",
    "site_frames",
    "solve_spectroscopy_ground_state",
    "solve_valence_ground_state",
    "spectroscopy_from_ground_state",
    "susceptibility_from_ground_state",
    "write_selfenergy_group",
]
