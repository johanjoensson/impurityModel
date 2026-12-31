"""A stopped calculation continues from its folder (``ed/restart.py``).

The calculations use the smallest SIAM whose thermal ensemble has three charge sectors (``test_selfenergy_stages``).
"""

import json
import pickle
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed import greens_function, gs_problem, restart, sigma_estimators
from impurityModel.ed.cap_policy import CapPolicy
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyState, OccupationWindow, SlaterDeterminant
from impurityModel.ed.node_memory import settle_memory_limit
from impurityModel.ed.restart import FinishedUnits, RestartFolder
from impurityModel.ed.selfenergy import selfenergy_from_ground_state
from impurityModel.test.gf import test_selfenergy_stages
from impurityModel.test.gf.test_selfenergy_end_to_end import _meshes, _siam_model
from impurityModel.test.gf.test_selfenergy_stages import _ARRAYS, _options

COMM = MPI.COMM_WORLD
damaged = test_selfenergy_stages.damaged  # a fixture


@pytest.fixture
def folder(tmp_path):
    """One path for every rank."""
    return COMM.bcast(tmp_path / "restart", root=0)


class _Stopped(RuntimeError):
    pass


@pytest.fixture
def watch(monkeypatch):
    """Counts what is computed: ``watch.solves`` ground states, and ``watch.units()`` Green's-function units (of all
    ranks). Once ``watch.stop_after`` is set, a group of ranks fails when one of them has finished that many units.
    Which rank gets which unit differs from run to run, and the ranks of a group must fail together."""
    seen = SimpleNamespace(solves=0, roots=0, done=0, stop_after=None)
    solve, kernel_for = gs_problem.solve_ground_state_stage, greens_function.lanczos_unit_kernel

    def counted_solve(*args, **kwargs):
        seen.solves += 1
        return solve(*args, **kwargs)

    def counted_kernel_for(*args, **kwargs):
        kernel = kernel_for(*args, **kwargs)

        def counted(basis, u, seeds):
            done = seen.done if basis.comm is None else basis.comm.allreduce(seen.done, op=MPI.MAX)
            if seen.stop_after is not None and done >= seen.stop_after:
                raise _Stopped("the time limit, say")
            result = kernel(basis, u, seeds)
            seen.done += 1
            seen.roots += basis.comm is None or basis.comm.rank == 0
            return result

        return counted

    monkeypatch.setattr(gs_problem, "solve_ground_state_stage", counted_solve)
    monkeypatch.setattr(greens_function, "lanczos_unit_kernel", counted_kernel_for)

    def units():
        n, seen.roots = COMM.allreduce(seen.roots), 0
        return n

    seen.units = units
    return seen


def _model(shift=0.0):
    """The SIAM with one spin's impurity level shifted, which makes the two spins inequivalent."""
    model = _siam_model()
    term = next(iter(model.h0))
    return replace(model, h0={**model.h0, term: model.h0[term] + shift}) if shift else model


def _calculate(path, comm=COMM, *, model=None, basis=(), solver=(), meshes=None):
    """The self-energy of the model with these options changed and a restart folder at ``path`` (``None``: without)."""
    basis_options, solver_options = _options()
    basis_options, solver_options = replace(basis_options, **dict(basis)), replace(solver_options, **dict(solver))
    parts = None if path is None else RestartFolder(path, comm)
    model = _model() if model is None else model
    gs = gs_problem.solve_valence_ground_state(model, basis_options, solver_options, comm=comm, restart=parts)
    return selfenergy_from_ground_state(gs, meshes or _meshes(), solver_options, release=True, restart=parts)


def _agree(a, b, tol=1e-10):
    for key in _ARRAYS:
        assert (a[key] is None) == (b[key] is None), key
        if a[key] is not None:
            np.testing.assert_allclose(a[key], b[key], atol=tol, err_msg=key)


# --- continue ---------------------------------------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("share_done", [0.1, 0.8])
def test_a_stopped_calculation_continues_and_gives_the_uninterrupted_result(share_done, folder, watch, capsys):
    """Two inequivalent spins in three charge sectors. The late stop leaves the first sector complete."""
    model = _model(0.1)
    whole = _calculate(None, model=model)
    n_units = watch.units()
    watch.solves = watch.done = 0
    watch.stop_after = max(1, int(share_done * n_units / COMM.size))  # per rank, then the run stops
    with pytest.raises(Exception, match="the time limit"):
        _calculate(folder, model=model)
    finished = watch.units()
    assert watch.solves == 1 and 0 < finished < n_units
    capsys.readouterr()

    watch.stop_after, watch.solves = None, 0
    _agree(_calculate(folder, model=model), whole)
    assert watch.solves == 0, "the ground state was solved again"
    assert watch.units() == n_units - finished, "a finished unit was computed again, or an unfinished one was not"
    said = COMM.bcast(capsys.readouterr().out, root=0)
    assert "the ground state is taken from" in said and "Green's-function calculations are taken from" in said

    _agree(_calculate(folder, model=model), whole)  # now everything is there
    assert watch.solves == 0 and watch.units() == 0


def test_two_charge_sectors_do_not_share_results(tmp_path):
    """Their units can look alike: the same operators on the same number of states."""
    parts = _with_memory(tmp_path, 100)

    def solve_for(total):
        def solve(subset, finished):
            finished(0, f"of {total} electrons", False)
            return [f"of {total} electrons"]

        return solve

    for total in (3, 4):
        assert parts.units(total, 0).complete(["a unit"], solve_for(total)) == [f"of {total} electrons"]


@pytest.mark.mpi
@pytest.mark.parametrize("n_groups", [1, 2, 3])
def test_another_number_of_ranks_can_continue(folder, watch, n_groups):
    """Written by all ranks, read by groups of other sizes, each on its own communicator."""
    whole = COMM.bcast(_calculate(folder), root=0)
    watch.units()
    watch.solves = 0
    part = COMM.Split(COMM.rank % n_groups, COMM.rank)
    result = _calculate(folder, part)
    assert watch.solves == 0 and watch.units() == 0
    if part.rank == 0:
        _agree(result, whole)
    part.Free()


@pytest.mark.mpi
@pytest.mark.parametrize("n_writing, n_reading", [(1, 1), (1, 2), (2, 1)], ids=["all to all", "to fewer", "to more"])
def test_states_and_determinants_survive_the_files_exactly(folder, n_writing, n_reading):
    """On determinants of two words. The first state lives on one of them: the other ranks have no row of it.

    ``n_writing`` and ``n_reading`` are the number of groups the ranks are divided into; one group writes."""
    writers, readers = (COMM.Split(COMM.rank % n, COMM.rank) for n in (n_writing, n_reading))
    n_orbitals, n_states = 70, 4
    orbitals = ({0: [list(range(n_orbitals))]}, ({0: [[]]}, {0: [[]]}))
    random = np.random.default_rng(1)
    dets = [SlaterDeterminant(tuple(int(x) for x in random.integers(1, 2**62, 2))) for _ in range(60)]
    basis = Basis(
        *orbitals, initial_basis=dets, comm=writers, tau=0.3, window=OccupationWindow(None, [({0: 1}, (0, 1))])
    )
    basis.excitation_bounds, basis.ground_state_occupation = "bounds", {0: 5}
    amplitudes = random.normal(size=(n_states, len(dets), 2)) @ [1, 1j]
    columns = [{dets[k]: complex(amplitudes[i, k]) for k in range(1 + 15 * i)} for i in range(n_states)]
    energies = np.arange(n_states) + 0.0
    if COMM.rank % n_writing == 0:
        states = [ManyBodyState({d: a for d, a in c.items() if basis.contains_local(d)}, width=1) for c in columns]
        fields = dict.fromkeys(restart._MEMBER_FIELDS)
        fields.update(es=energies + 0.25 * writers.rank, es_ref=energies)  # es: each rank's own last digits
        member = restart.GroundStateMember(**fields, _states=states, _basis=basis)
        saved = restart.GroundStateResult((member,), energies, np.eye(2), {"rank": writers.rank}, False)
        RestartFolder(folder, writers)._store_ground_state(saved, {"a fact": 1})
    COMM.Barrier()

    policy = CapPolicy(gs=12345, from_memory=True)
    problem = SimpleNamespace(spec=SimpleNamespace(truncation_threshold=policy))
    found = RestartFolder(folder, readers)._stored_ground_state(problem, {"a fact": 1})
    (back,) = found.members
    assert back.basis.size == 60 and readers.allreduce(len(back.basis.local_basis)) == 60
    assert readers.allreduce(sum(d in set(dets) for d in back.basis.local_basis)) == 60
    assert np.array_equal(back.es, energies) and found.gs_info == {"rank": 0}
    assert len(back.states) == n_states and all(state.width == 1 for state in back.states)
    for state, column in zip(back.states, columns):
        rows = dict(zip(state.keys(), np.asarray(state)[:, 0]))
        assert all(back.basis.contains_local(d) for d in rows), "a row is not on the rank that owns it"
        assert readers.allreduce(sum(column.get(d) == amplitude for d, amplitude in rows.items())) == len(column)
        assert readers.allreduce(len(rows)) == len(column)
    assert back.basis.weighted_restrictions == basis.weighted_restrictions and back.basis.tau == 0.3
    assert (back.basis.excitation_bounds, back.basis.ground_state_occupation) == ("bounds", {0: 5})
    assert back.basis.cap_policy is policy and back.basis.truncation_threshold == 12345, "limited by the earlier run"
    readers.Free()
    writers.Free()


# --- the same calculation, and no other -------------------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize(
    "change, name",
    [
        (lambda: dict(basis={"tau": 0.21}), "tau"),
        (lambda: dict(basis={"nominal_occ": {0: 0}}), "N0"),
        (lambda: dict(basis={"truncation_threshold": 10**6}), "truncation_threshold"),
        (lambda: dict(basis={"slater_weight_min": 1e-9}), "slater_weight_min"),
        (lambda: dict(solver={"dense_cutoff": 400}), "dense_cutoff"),
        (lambda: dict(model=_model(1e-6)), "Hamiltonian"),
    ],
)
def test_a_ground_state_of_another_calculation_is_not_used(change, name, folder, watch, capsys):
    _calculate(folder)
    n_units = watch.units()
    watch.solves = 0
    capsys.readouterr()
    _calculate(folder, **change())
    assert watch.solves == 1 and watch.units() >= n_units, "units of the old ground state were used with the new one"
    if COMM.rank == 0:
        named = capsys.readouterr().out.split("different: ")[1].split(")")[0].split(", ")
        assert named[0] == name or (name in named and "Hamiltonian" not in named), "the cause is named first"
        assert len({f.name.split("-")[1] for f in folder.glob("unit-*")}) == 1, "the old units were left behind"


@pytest.mark.mpi
def test_an_environment_setting_that_changes_the_search_starts_over(folder, watch, monkeypatch):
    _calculate(folder)
    watch.solves = 0
    monkeypatch.setenv("GS_MATVEC_EXCHANGE_BYTES", str(1 << 20))  # how, not what
    _calculate(folder)
    assert watch.solves == 0
    monkeypatch.setenv("GS_CERTIFY_WINDOW", "0.5")
    _calculate(folder)
    assert watch.solves == 1


@pytest.mark.mpi
def test_another_version_of_the_program_starts_over(folder, watch, monkeypatch):
    _calculate(folder)
    monkeypatch.setattr(restart, "program", lambda: "a newer one")
    _calculate(folder)
    assert watch.solves == 2


@pytest.mark.mpi
@pytest.mark.parametrize(
    "change",
    [
        dict(solver={"gf_tol": 1e-5}),
        dict(solver={"gf_pt2_tol": 1e-4}),
        dict(basis={"occ_cutoff": 1e-9}),
        dict(meshes=replace(_meshes(), delta=0.11)),
        dict(meshes=replace(_meshes(), w=_meshes().w + 0.01)),
    ],
    ids=["gf_tol", "gf_pt2_tol", "occ_cutoff", "delta", "mesh"],
)
def test_other_green_function_settings_keep_the_ground_state_only(change, folder, watch):
    _calculate(folder)
    n_units = watch.units()
    watch.solves = 0
    _agree(_calculate(folder, **change), _calculate(None, **change))
    assert watch.solves == 1, "the run without a folder solves its own, the other one must not"
    assert watch.units() == 2 * n_units


@pytest.mark.mpi
def test_a_run_stopped_during_the_repair_continues(folder, watch, damaged, monkeypatch, capsys):
    """The self-energy of one spin is acausal and computed a second time, with other operators. A stop in the middle of
    that keeps the finished units of both calculations."""
    model = _model(0.1)
    _calculate(None, model=model)
    n_undamaged = watch.units()
    damaged(1)
    whole = _calculate(None, model=model)
    n_units = watch.units()
    planned = sigma_estimators.ImprovedEstimator.operator_families

    def stop_after_the_next(*args):  # each group of ranks finishes one unit of the second calculation
        watch.done, watch.stop_after = 0, 1
        return planned(*args)

    with monkeypatch.context() as only_now:
        only_now.setattr(sigma_estimators.ImprovedEstimator, "operator_families", stop_after_the_next)
        with pytest.raises(Exception, match="the time limit"):
            _calculate(folder, model=model)
    finished = watch.units()
    assert finished < n_units
    watch.stop_after = None
    capsys.readouterr()
    _agree(_calculate(folder, model=model), whole)
    assert watch.units() == n_units - finished, "a finished unit was computed again, or an unfinished one was not"
    said = COMM.bcast(capsys.readouterr().out, root=0)
    assert "The improved self-energy of orbital 1 replaces" in said

    _agree(_calculate(folder, model=model), whole)  # now everything is there, also for the other way to ask for it
    assert watch.units() == 0
    improved = _calculate(folder, model=model, solver={"sigma_method": "improved"})
    assert watch.units() == n_units - n_undamaged, "only the block that was not repaired is new, as large as the other"
    _agree(improved, whole, tol=1e-9)


@pytest.mark.mpi
def test_an_acausal_result_can_be_accepted_without_computing_it_again(folder, watch, damaged, tmp_path, monkeypatch):
    """Raising the tolerance keeps ``G0^-1 - G^-1``, whose Green's functions are all there."""
    monkeypatch.chdir(tmp_path)
    damaged(0)
    repaired = _calculate(folder)
    watch.units()
    accepted = _calculate(folder, solver={"sigma_causality_tol": 1.0})
    assert watch.solves == 1 and watch.units() == 0
    if COMM.rank == 0:
        assert accepted["sigma_real"][3, 0, 0].imag > 99 and repaired["sigma_real"][3, 0, 0].imag < 0


def test_facts_agree_up_to_rounding_and_not_further():
    old = {"Hamiltonian": {"c0 a0": [1.0, 0.0], "c0 a1": [0.0, 0.5]}, "tau": 0.1, "cap": None, "n": 1}
    assert not restart._changed(old, {**old, "tau": 0.1 * (1 + 1e-14)})
    noise = {"c0 a0": [1.0 + 1e-15, 0.0], "c0 a1": [0.0, 0.5], "c1 a1": [1e-15, 0.0]}
    assert not restart._changed(old, {**old, "Hamiltonian": noise})
    assert restart._changed(old, {**old, "Hamiltonian": {**noise, "c1 a1": [1e-8, 0.0]}}) == ["Hamiltonian"]
    assert restart._changed(old, {**old, "Hamiltonian": {"c0 a0": [1.0, 0.0]}}) == ["Hamiltonian"]
    assert restart._changed(old, {**old, "tau": 0.1 * (1 + 1e-9), "cap": 5}) == ["tau", "cap"]
    del old["n"]
    assert restart._changed(old, {**old, "new": 1}) == ["new"] == restart._changed({**old, "new": 1}, old)


# --- memory -----------------------------------------------------------------------------------------------------------


def _with_memory(path, memory, from_memory=True):
    parts = RestartFolder(path, MPI.COMM_SELF)
    parts.path.mkdir(exist_ok=True)
    parts.token, parts.memory, parts.cap_from_memory = "t", memory, from_memory
    return parts


@pytest.mark.parametrize("memory, from_memory, repeated", [(110, True, []), (130, True, [1]), (130, False, [])])
def test_what_the_memory_limit_cut_short_is_repeated_when_there_is_more(
    memory, from_memory, repeated, tmp_path, capsys
):
    """Repeating it with the same memory would keep every restart at the same point; never repeating it would hold
    this run to the memory of the last one. A cap the user set is the calculation, not the memory."""
    solved = []

    def solve(subset, finished):
        subset = [0, 1, 2] if subset is None else subset
        solved[:] = subset
        for u in subset:
            finished(u, f"result {u}", u == 1)
        return [f"result {u}" for u in subset]

    units = ["first", "second", "third"]
    assert FinishedUnits(_with_memory(tmp_path, 100), 0).complete(units, solve) == ["result 0", "result 1", "result 2"]
    assert solved == [0, 1, 2]
    solved.clear()
    capsys.readouterr()
    again = FinishedUnits(_with_memory(tmp_path, memory, from_memory), 0).complete(units, solve)
    assert again == ["result 0", "result 1", "result 2"] and solved == repeated
    assert ("there is more memory now" in capsys.readouterr().out) == bool(repeated)


@pytest.mark.mpi
@pytest.mark.parametrize("cap, marked", [(np.inf, False), (2, True)])
def test_a_unit_that_stopped_at_the_cap_is_marked(cap, marked, folder):
    _calculate(folder, basis={"truncation_threshold": cap}, solver={"sigma_causality_tol": 10.0})
    if COMM.rank == 0:
        units = [pickle.loads(f.read_bytes()) for f in folder.glob("unit-*")]
        assert units and any(unit["cut short"] for unit in units) == marked


@pytest.mark.mpi
@pytest.mark.parametrize("times_the_memory, solves", [(1, 0), (2, 1)])
def test_a_ground_state_cut_short_is_solved_again_with_more_memory(
    times_the_memory, solves, folder, watch, monkeypatch
):
    monkeypatch.setattr(restart, "is_cap_bound", lambda report: True)
    _calculate(folder, basis={"truncation_threshold": None})
    free = COMM.size * settle_memory_limit(COMM).free
    if COMM.rank == 0:
        first_line, payload = (folder / "ground_state").read_bytes().split(b"\n", 1)
        head = json.loads(first_line)
        assert head["cut short"] and head["memory"] == pytest.approx(free, rel=0.3)
        head["memory"] /= times_the_memory
        (folder / "ground_state").write_bytes(json.dumps(head).encode() + b"\n" + payload)
    COMM.Barrier()
    watch.solves = 0
    _calculate(folder, basis={"truncation_threshold": None})
    assert watch.solves == solves


# --- what goes wrong with files costs a warning -----------------------------------------------------------------------


@pytest.mark.mpi
@pytest.mark.parametrize("damage", ["missing", "truncated", "swapped"])
def test_a_damaged_ground_state_is_solved_again_on_every_rank(damage, folder, watch, capsys):
    whole = _calculate(folder)
    watch.solves = 0
    capsys.readouterr()
    if COMM.rank == 0:
        path = sorted(folder.glob("states-*"))[-1]  # read by one rank only
        if damage == "missing":
            path.unlink()
        elif damage == "truncated":
            path.write_bytes(path.read_bytes()[:-20])
        else:  # complete arrays, but not the ones that belong here
            with open(path, "wb") as f:
                for _ in range(200):
                    np.save(f, np.arange(3, dtype=np.uint64))
    COMM.Barrier()
    _agree(_calculate(folder), whole)
    assert watch.solves == 1
    if COMM.rank == 0:
        assert "it is solved again" in capsys.readouterr().out


@pytest.mark.mpi
def test_an_unreadable_unit_is_computed_again(folder, watch):
    whole = _calculate(folder)
    watch.units()
    if COMM.rank == 0:
        next(iter(folder.glob("unit-*"))).write_bytes(b"half a fi")
    COMM.Barrier()
    _agree(_calculate(folder), whole)
    assert watch.units() == 1


@pytest.mark.mpi
def test_a_folder_that_cannot_be_written_costs_a_warning(folder, watch, capsys):
    if COMM.rank == 0:
        folder.write_text("a file where the folder should be")
    COMM.Barrier()
    _agree(_calculate(folder), _calculate(None))
    if COMM.rank == 0:
        said = capsys.readouterr().out
        assert said.count("cannot be saved") == 1 and "cannot be continued" in said


@pytest.mark.mpi
def test_a_disk_that_fills_up_while_units_finish_costs_a_warning(folder, monkeypatch, capsys):
    replace_file = restart.replace_file

    def full(path, *args):
        if path.name.startswith("unit-"):
            raise OSError("No space left on device")
        replace_file(path, *args)

    whole = _calculate(None)
    monkeypatch.setattr(restart, "replace_file", full)
    capsys.readouterr()
    _agree(_calculate(folder), whole)
    said = capsys.readouterr().out
    assert said.count("could not be saved") <= 1, "once per rank, not once per unit"
    assert COMM.allreduce(said.count("No space left on device")) >= 1


@pytest.mark.mpi
def test_the_folder_goes_when_the_calculation_is_complete_but_not_what_others_put_there(folder, capsys):
    _calculate(folder)
    RestartFolder(folder, COMM).finish()
    COMM.Barrier()
    assert not folder.exists()
    RestartFolder(folder, COMM).finish()  # nothing there: nothing to do

    _calculate(folder)
    if COMM.rank == 0:
        (folder / "notes.txt").write_text("the user's own")
    COMM.Barrier()
    RestartFolder(folder, COMM).finish()
    if COMM.rank == 0:
        assert [f.name for f in folder.iterdir()] == ["notes.txt"]
        assert "could not be removed" in capsys.readouterr().out
