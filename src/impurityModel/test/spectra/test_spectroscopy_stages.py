"""Spectroscopy as two stages: a finished ground state, then the requested spectra on it (C8d)."""

import dataclasses

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import spectroscopy
from impurityModel.ed.gs_stage import ReleasedMemberError
from impurityModel.inputformat.build import build
from impurityModel.inputformat.reader import load_input
from impurityModel.test.inputformat.test_k_edge_end_to_end import K_EDGE_RUN, small_p_shell_h0  # noqa: F401
from impurityModel.test.spectra.test_block_model_spectra import _requests

COMM = MPI.COMM_WORLD


@pytest.fixture
def k_edge(small_p_shell_h0, tmp_path):  # noqa: F811
    path = tmp_path / "k_edge_stages.toml"
    path.write_text(K_EDGE_RUN.format(h0=small_p_shell_h0.name))
    built = build(load_input(path))
    return built.model, dataclasses.replace(built.basis, mixed_valence="off", tau=0.01)


def _same(a, b):
    """Rank 0 compares (only it holds the results); the verdict is broadcast so every rank fails alike."""
    bad = []
    if COMM.rank == 0:
        if not np.array_equal(a["E"], b["E"]):
            bad.append("E")
        if a["datasets"].keys() != b["datasets"].keys():
            bad.append("keys")
        else:
            bad += [
                k
                for k in a["datasets"]
                if not np.array_equal(np.asarray(a["datasets"][k]), np.asarray(b["datasets"][k]))
            ]
    else:
        assert a is None and b is None
    bad = COMM.bcast(bad, root=0)
    assert not bad, bad


@pytest.mark.mpi
def test_the_two_stages_are_calc_spectroscopy_bit_for_bit_and_a_held_ground_state_feeds_two(k_edge, monkeypatch):
    """Under the identity contract (a set cap, the static scheduler): without a cap the memory that is free decides how
    many groups of ranks there are, and it differs between a process's first and later calculations (roundoff in PES).
    """
    from impurityModel.ed import gf_units

    monkeypatch.setattr(gf_units, "_SCHEDULER", "static")
    model, basis = k_edge
    basis = dataclasses.replace(basis, truncation_threshold=100_000)
    kwargs = dict(comm=COMM, verbosity=0, cluster_label="stages")
    whole = spectroscopy.calc_spectroscopy(model, _requests(), basis, **kwargs)
    sgs = spectroscopy.solve_spectroscopy_ground_state(model, _requests(), basis, **kwargs)
    first = spectroscopy.spectroscopy_from_ground_state(sgs, verbosity=0)
    _same(whole, first)
    assert all(m.basis.memory_limit is None for m in sgs.gs.members)
    second = spectroscopy.spectroscopy_from_ground_state(sgs, verbosity=0, release=True)
    _same(first, second)
    with pytest.raises(ReleasedMemberError, match="spectroscopy_from_ground_state"):
        spectroscopy.spectroscopy_from_ground_state(sgs, verbosity=0)
