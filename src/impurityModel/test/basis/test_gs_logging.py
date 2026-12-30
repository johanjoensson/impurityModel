"""Phase F: the ground state's eigensolve kernels print their per-iteration lines only for a ``debug`` basis.

UO2 at its production verbosity printed ~1,400 ``[BlockLanczos] it=`` lines between the class tables. The small
fixtures converge in Davidson before the kernel's first print, so what is pinned is the flag the solver hands the
kernels.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from impurityModel.ed import cipsi_solver
from impurityModel.ed.utils import V_DEBUG, V_SUMMARY
from impurityModel.test.basis.test_thermal_manifold_complete import BATHS, IMPURITY, TAU, _model
from impurityModel.test.support.ground_state import solve_ground_state


@pytest.mark.parametrize("verbose", [False, V_SUMMARY, V_DEBUG])
def test_the_kernels_are_quiet_at_every_driver_verbosity(monkeypatch, verbose):
    seen = []
    for name in ("solve_lowest", "solve_window"):
        real = getattr(cipsi_solver, name)

        def spy(*args, _real=real, **kwargs):
            seen.append(kwargs["verbose"])
            return _real(*args, **kwargs)

        monkeypatch.setattr(cipsi_solver, name, spy)
    solve_ground_state(
        _model(), IMPURITY, BATHS, {0: 1}, tau=TAU, slaterWeightMin=1e-12, dense_cutoff=1, comm=None,
        truncation_threshold=np.inf, verbose=verbose,
    )  # fmt: skip
    assert seen and not any(seen)


@pytest.mark.parametrize("verbose, debug, printed", [(True, True, True), (False, True, False), (True, False, False)])
def test_a_debug_basis_turns_them_back_on(verbose, debug, printed):
    assert cipsi_solver._kernel_verbose(SimpleNamespace(verbose=verbose, debug=debug)) is printed
