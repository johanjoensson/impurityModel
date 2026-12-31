"""Test seams for the Green's-function switches; not user knobs.

``gf_solvers._BICGSTAB_CLOSURE_FREEZE`` gates the per-frequency kernel's closure freeze (and the RIXS R1 chain's): a
test turns it off to exercise the plain path it replaces.
"""

from contextlib import contextmanager

import numpy as np


def _truthy(value):
    return str(value).strip().lower() not in ("0", "false", "no", "")


def set_gf_switches(monkeypatch, *, closure_freeze=None, full_reort_max=None, local_reort=None):
    """Set the switches for the current test (restored by ``monkeypatch``); ``None`` leaves one alone.

    ``full_reort_max`` sets ``gf_convergence.GF_FULL_REORT_MAX``: ``0`` keeps a small fixture on the
    unreorthogonalized frozen path (the exhausted stop, the restart's necessity)
    that only supports above the bound take in production. ``local_reort`` sets ``BlockLanczosCore.LOCAL_REORT``:
    ``False`` with ``full_reort_max=0`` keeps such a fixture from ending on its exact invariant subspace within a few
    blocks, which the pass lets a 10-determinant support do and a production-sized one never reaches. Without the pass
    a small support still ends there when the rounding happens to cancel, so each product gets a little noise, too."""
    from impurityModel.ed import BlockLanczosCore, gf_convergence, gf_solvers

    if local_reort is not None:
        monkeypatch.setattr(BlockLanczosCore, "LOCAL_REORT", bool(local_reort))
        if not local_reort:
            from impurityModel.ed import gf_recurrence

            step, rng = gf_recurrence.lanczos_step, np.random.default_rng(0)

            def noisy_step(apply, x, *args, **kwargs):
                def noisy(block):
                    w = np.array(apply(block), dtype=complex)
                    return w + 1e-12 * rng.standard_normal(w.shape)

                return step(noisy, x, *args, **kwargs)

            monkeypatch.setattr(gf_recurrence, "lanczos_step", noisy_step)

    if full_reort_max is not None:
        monkeypatch.setattr(gf_convergence, "GF_FULL_REORT_MAX", int(full_reort_max))
    if closure_freeze is not None:
        monkeypatch.setattr(gf_solvers, "_BICGSTAB_CLOSURE_FREEZE", _truthy(closure_freeze))


@contextmanager
def gf_switches(*, closure_freeze):
    """The same as :func:`set_gf_switches`, as a context manager (for tests without ``monkeypatch``)."""
    from impurityModel.ed import gf_solvers

    old = gf_solvers._BICGSTAB_CLOSURE_FREEZE
    try:
        gf_solvers._BICGSTAB_CLOSURE_FREEZE = _truthy(closure_freeze)
        yield
    finally:
        gf_solvers._BICGSTAB_CLOSURE_FREEZE = old


@contextmanager
def gf_tuning(*, eigenstate_group=None, per_state_restrict=None):
    """Patch the unit-shape constants (``gf_units._EIGENSTATE_GROUP``, ``greens_function._PER_STATE_RESTRICT``)
    for a block; ``None`` leaves one alone. Not user knobs."""
    from impurityModel.ed import gf_units, greens_function

    old = (gf_units._EIGENSTATE_GROUP, greens_function._PER_STATE_RESTRICT)
    try:
        if eigenstate_group is not None:
            gf_units._EIGENSTATE_GROUP = int(eigenstate_group)
        if per_state_restrict is not None:
            greens_function._PER_STATE_RESTRICT = bool(per_state_restrict)
        yield
    finally:
        gf_units._EIGENSTATE_GROUP, greens_function._PER_STATE_RESTRICT = old
