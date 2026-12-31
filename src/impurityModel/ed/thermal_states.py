"""What every response function is calculated from: the thermal eigenstates of one Hamiltonian, and how accurately."""

from dataclasses import dataclass
from typing import Any, Optional

from impurityModel.ed.average import ThermalEnsemble


@dataclass(frozen=True)
class ThermalStates:
    """The thermal eigenstates of one ground state, with the cutoffs every response calculated from them shares.

    Attributes
    ----------
    hOp : ManyBodyOperator
        The Hamiltonian.
    psis, es : sequence
        The eigenstates (rank-local when distributed, aligned with ``basis``) and their energies.
    tau : float
        The thermal energy scale ``k_B T``.
    basis : Basis
        The basis the states live on; it carries the communicator every collective runs on.
    occ_cutoff : float
        How close to 0 or 1 the occupation of a bath orbital must be for it to count as empty or filled.
    slater_weight_min : float
        Determinants with a smaller weight in a state are dropped.
    gf_pt2_tol : float or None
        The tolerance of the second-order growth rule (``SolverOptions.gf_pt2_tol``). ``None`` or 0 keeps every
        determinant that is reached.
    verbose : int
        How much the solvers print (:class:`~impurityModel.ed.utils.Reporter`).
    """

    hOp: Any
    psis: Any
    es: Any
    tau: float
    basis: Any
    occ_cutoff: float = 1e-12
    slater_weight_min: float = 0.0
    gf_pt2_tol: Optional[float] = None
    verbose: int = 0

    @property
    def comm(self):
        return self.basis.comm

    @property
    def is_root(self):
        return self.basis.comm is None or self.basis.comm.rank == 0

    @property
    def ensemble(self):
        """The Boltzmann weights of the states."""
        return ThermalEnsemble(self.es, self.tau)
