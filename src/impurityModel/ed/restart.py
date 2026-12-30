"""Continue a calculation that was stopped before it was complete.

The command line gives a calculation a :class:`RestartFolder`, ``restart-<label>`` beside its results. Each expensive
part goes into it as soon as it is finished: the double counting, the ground state, and every single Green's-function
calculation. When the same calculation is started again, the parts in the folder are not computed again. The folder is
deleted when the calculation is complete.

A part is stored together with its *facts*: everything its result depends on, the program itself included. It is used
only while all of them are unchanged, so nothing passes from one calculation to another (the next DMFT iteration, say).
What may change is how the work is done: the number of MPI ranks and the memory they have. A part that was cut short by
the memory limit is computed again when there is clearly more memory now (:data:`MORE_MEMORY`).

A part that cannot be written or read costs a warning, never the calculation. The files belong to the version of the
program that wrote them; they are no exchange format.
"""

import dataclasses
import hashlib
import json
import numbers
import os
import pickle
import secrets
import time
from pathlib import Path

import numpy as np

from impurityModel.ed import config
from impurityModel.ed.gs_stage import GroundStateMember, GroundStateResult
from impurityModel.ed.manybody_basis import Basis
from impurityModel.ed.ManyBodyUtils import ManyBodyOperator, ManyBodyState
from impurityModel.ed.mpi_root import on_every_rank
from impurityModel.ed.truncation_flags import is_cap_bound

#: A part that stopped at the memory limit is computed again when the free memory of the whole job is this many times
#: what it was. Below that it is used as it is: a restart on the same nodes must get further, not start over.
MORE_MEMORY = 1.25

#: The environment settings that can change which ground state or double counting is found. The others only change
#: speed and memory use.
_KNOBS = (
    config.GS_MAX_BLOCK_WIDTH,
    config.GS_CERTIFY_MAX_SEED,
    config.GS_RANKING_CAP,
    config.GS_SECTOR_PRUNE,
    config.GS_CERTIFY_WINDOW,
    config.GS_CERTIFY_WINDOW_FACTOR,
    config.DC_GAP_LEVER_MIN,
)

#: The ground-state member's fields that are saved as they are; its states and basis are written by every rank.
_MEMBER_FIELDS = tuple(f.name for f in dataclasses.fields(GroundStateMember) if not f.name.startswith("_"))


def plain(x):
    """``x`` in JSON's types, the same for equal values: what facts are stored as and unit names are made from."""
    if isinstance(x, ManyBodyOperator):
        x = x.to_dict()
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, numbers.Integral):
        return int(x)
    if isinstance(x, numbers.Real):
        return float(x)
    if isinstance(x, numbers.Complex):
        return [float(x.real), float(x.imag)]
    if isinstance(x, np.ndarray):
        return [list(x.shape), [plain(v) for v in x.ravel().tolist()]]
    if dataclasses.is_dataclass(x):
        return {f.name: plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return dict(sorted((k if isinstance(k, str) else json.dumps(plain(k)), plain(v)) for k, v in x.items()))
    if isinstance(x, (set, frozenset)):
        return sorted((plain(v) for v in x), key=json.dumps)
    if isinstance(x, (list, tuple, range)):
        return [plain(v) for v in x]
    raise TypeError(f"a {type(x).__name__} cannot be compared with a stored one")


def _same(a, b):
    """Whether two :func:`plain` values agree: numbers to 1e-10 of their size, everything else exactly."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(value, b[key]) for key, value in a.items())
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return a == b or abs(a - b) <= 1e-10 * max(abs(a), abs(b))
    return a == b


def _same_operator(a, b):
    """Whether two operators ``{term: [re, im]}`` agree to 1e-10 of the largest amplitude (a missing term is a zero)."""
    size = max((abs(complex(*value)) for value in a.values()), default=0.0)
    zero = [0.0, 0.0]
    return all(
        abs(complex(*a.get(term, zero)) - complex(*b.get(term, zero))) <= 1e-10 * size for term in a.keys() | b.keys()
    )


def program():
    """A digest of the solver's own files: another version of the program may give another result."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in (".py", ".so"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def facts_of(*options, **others):
    """The facts of a part that depends on the dataclasses ``options`` and on ``others``: their fields by name, with
    the program and the environment settings of :data:`_KNOBS`."""
    facts = {"program": program(), "Hamiltonian": None}  # named first when they differ: most others follow from them
    facts.update({knob.name: plain(knob.get()) for knob in _KNOBS})
    for option in options:
        facts.update({f.name: plain(getattr(option, f.name)) for f in dataclasses.fields(option)})
    facts.update({name: plain(value) for name, value in others.items()})
    return facts


def ground_state_facts(problem, cap):
    """What the ground state of ``problem`` depends on. ``cap`` is the determinant cap as the user gave it: a cap that
    follows from the free memory is a matter of how, not what."""
    layout = problem.layout.spin_layout
    facts = facts_of(
        dataclasses.replace(problem.layout, spin_layout=None),
        dataclasses.replace(problem.spec, truncation_threshold=cap),
        slater_weight_min=problem.slater_weight_min,
        # The pairing itself; the reasons it gives in words quote rounding errors.
        spin_layout=None if layout is None else [layout.imp_pairs, layout.bath_pairs, layout.grade],
    )
    facts["Hamiltonian"] = {term: [v.real, v.imag] for term, v in _terms(problem.h).items()}
    return facts


def _terms(operator):
    """``operator`` as ``{term in words: complex}``, e.g. ``"c0 a3"``."""
    return {
        " ".join(f"{kind}{orbital}" for orbital, kind in term): complex(v) for term, v in operator.to_dict().items()
    }


def _changed(old, new):
    """The names of the facts that differ, in the order of ``new``."""
    return [
        name
        for name in dict.fromkeys([*new, *old])
        if name not in old
        or name not in new
        or not (_same_operator if name == "Hamiltonian" else _same)(old[name], new[name])
    ]


class _Unreadable(Exception):
    """A stored part is missing, incomplete or damaged. Raised on every rank together."""


class RestartFolder:
    """The finished parts of one calculation, in the folder ``path`` (see the module docstring).

    Every rank of ``comm`` must see the folder. All public methods are collective on ``comm``.
    """

    def __init__(self, path, comm):
        self.path = Path(path)
        self.comm = comm
        self.rank = 0 if comm is None else comm.rank
        self.size = 1 if comm is None else comm.size
        self.token = None  # stamps the ground state in use and everything computed from it
        self.memory = None  # bytes that were free for the whole job when it started
        self.cap_from_memory = True
        self.writable = True  # until something could not be saved; the same on every rank
        self._announced = False
        self.units_writable = True  # the same for the units this rank saves: its own experience

    @classmethod
    def beside(cls, directory, calculation, label, comm):
        """The folder of the ``calculation`` (``"selfenergy"``, ...) ``label`` whose results go to ``directory``."""
        return cls(Path(directory, f"restart-{calculation}-{label}"), comm)

    # --- the three kinds of parts ---------------------------------------------------------------------------------

    def double_counting(self, facts, search):
        """The stored result of ``search()`` for the same ``facts``, else ``search()``, whose result is then stored.

        ``facts`` is a function (evaluated on rank 0) and the result something small that every rank has.
        """
        facts = self._facts(facts)
        head, result = self._read("double_counting", facts, "the double counting")
        if head is not None:
            self._say(f"the double counting is taken from {self.path} (found {head['saved']}).")
            return result
        result = search()
        self._write("double_counting", facts, {}, result)
        return result

    def ground_state(self, problem, cap, solve):
        """The stored ground state of ``problem``, else ``solve()``, which is then stored.

        ``cap`` is the determinant cap as the user gave it (:func:`ground_state_facts`).
        """
        policy = problem.spec.truncation_threshold
        self.cap_from_memory = policy.from_memory
        self.memory = 0.0 if policy.budget is None else policy.budget.available * self.size
        facts = self._facts(lambda: ground_state_facts(problem, cap))
        result = self._stored_ground_state(problem, facts)
        if result is None:
            result = solve()
            self._store_ground_state(result, facts)
        return result

    def units(self, total, settings):
        """The :class:`FinishedUnits` of the charge sector with ``total`` electrons, computed with ``settings``.

        ``settings`` is everything besides the ground state that the units' results may depend on.
        """
        return FinishedUnits(self, [total, plain(settings)])

    def finish(self):
        """Delete the folder: the calculation is complete and its results are saved."""
        if self.rank == 0 and self.path.is_dir():
            try:
                self._delete("double_counting", "ground_state", "states-*", "unit-*", "*.part")
                self.path.rmdir()
            except OSError as error:
                print(f"warning: {self.path} could not be removed: {error}", flush=True)

    # --- ground state ---------------------------------------------------------------------------------------------

    def _store_ground_state(self, gs, facts):
        """Every rank writes its determinants and amplitudes to a file of its own, then rank 0 the part itself."""
        self.token = self._from_root(lambda: secrets.token_hex(8))
        if not self.writable or not self._from_root(lambda: facts is not None):
            return

        def write():
            self.path.mkdir(parents=True, exist_ok=True)
            with open(self._rank_file(self.token, self.rank), "wb") as f:
                for member in gs.members:
                    words = member.basis.chunks_per_state
                    np.save(f, member.basis.packed_keys())
                    for state in member.states:
                        np.save(f, state.packed_keys(words))
                        np.save(f, np.asarray(state))

        try:
            on_every_rank(self.comm, write)
        except Exception as error:  # the same decision everywhere: on_every_rank raises on all ranks or on none
            self._give_up(error)
            return
        if self.rank == 0:  # what is left of another calculation
            self._delete("ground_state")
            self._delete("states-*", "unit-*", keep=self.token)
        saved = {name: getattr(gs, name) for name in ("union_es", "thermal_rho", "gs_info", "mixed_valence")}
        saved["members"] = [
            {
                "fields": {name: getattr(m, name) for name in _MEMBER_FIELDS},
                "basis": m.basis.settings(),
                "ground_state_occupation": getattr(m.basis, "ground_state_occupation", None),
                "excitation_bounds": getattr(m.basis, "excitation_bounds", None),
                "size": int(m.basis.size),
            }
            for m in gs.members
        ]
        head = {
            "token": self.token,
            "ranks": self.size,
            "memory": self.memory,
            "cut short": any(is_cap_bound(m.truncation) for m in gs.members),
        }
        self._write("ground_state", facts, head, saved)

    def _stored_ground_state(self, problem, facts):
        """The stored ground state on this run's ranks, or ``None`` when there is none that can be used."""
        head, saved = self._read("ground_state", facts, "the ground state")
        if head is None:
            return None
        if self._outgrown(head["cut short"], head["memory"]):
            self._say(
                f"the ground state in {self.path} had reached the memory limit, and there is more memory now: it is "
                "solved again."
            )
            return None
        files = []

        def open_files():
            for r in range(self.rank, head["ranks"], self.size):  # one per rank that wrote it, shared out
                files.append(open(self._rank_file(head["token"], r), "rb"))  # noqa: SIM115 -- closed below

        try:
            self._readable(open_files)
            members = [self._stored_member(m, problem, files) for m in saved["members"]]
        except _Unreadable as error:
            self._say(f"the ground state in {self.path} is incomplete ({error}): it is solved again.")
            return None
        finally:
            for f in files:
                f.close()
        self.token = head["token"]
        self._say(f"the ground state is taken from {self.path} (found {head['saved']}); it is not solved again.")
        return GroundStateResult(
            members=tuple(members),
            union_es=saved["union_es"],
            thermal_rho=saved["thermal_rho"],
            gs_info=saved["gs_info"],
            mixed_valence=saved["mixed_valence"],
            problem=problem,
        )

    def _stored_member(self, saved, problem, files):
        """One member: its determinants and states read from ``files`` and sent to the ranks that own them."""
        policy = problem.spec.truncation_threshold
        settings = {**saved["basis"], "truncation_threshold": policy.gs}  # what fits now, not what fitted then
        empty = Basis(initial_basis=[], comm=self.comm, **settings)
        words = empty.chunks_per_state

        def next_array(dtype):  # of each file, one after the other
            parts = [np.load(f, allow_pickle=False).ravel() for f in files]
            return np.concatenate([np.empty(0, dtype=dtype), *parts]).astype(dtype, casting="no")

        def rows(packed, amplitudes):
            block, position = ManyBodyState.from_packed_keys(packed, words)
            in_order = np.empty((len(position), 1), dtype=complex)
            in_order[position, 0] = amplitudes
            return ManyBodyState.from_keys_and_amps(block, in_order)

        def determinants():
            packed = next_array(np.uint64)
            return rows(packed, np.ones(len(packed) // words))

        def state():
            return rows(next_array(np.uint64), next_array(complex))

        owned = empty.redistribute_block(self._readable(determinants)).packed_keys(words)
        basis = empty.clone_from_keys(ManyBodyState.from_packed_keys(owned, words)[0])
        if basis.size != saved["size"]:
            raise _Unreadable(f"{basis.size} determinants instead of {saved['size']}")
        basis.cap_policy = policy
        basis.ground_state_occupation = saved["ground_state_occupation"]
        basis.excitation_bounds = saved["excitation_bounds"]
        states = [empty.redistribute_block(self._readable(state)) for _ in saved["fields"]["es"]]
        # A rank that owns no row of a state gets a block without a width.
        states = [state if state.width == 1 else ManyBodyState(width=1) for state in states]
        return GroundStateMember(**saved["fields"], _states=states, _basis=basis)

    def _readable(self, read):
        """``read()`` on every rank, or :class:`_Unreadable` on every rank when it fails on one. Collective."""
        try:
            return on_every_rank(self.comm, read)
        except Exception as error:
            raise _Unreadable(str(error)) from error

    # --- files ----------------------------------------------------------------------------------------------------

    def _rank_file(self, token, rank):
        return self.path / f"states-{token}-{rank}.npy"

    def unit_file(self, name):
        """The file of the unit called ``name``, computed from the ground state in use."""
        return self.path / f"unit-{self.token}-{name}.pkl"

    def _facts(self, collect):
        """``collect()`` on rank 0, ``None`` elsewhere and when it fails: then nothing is stored. Collective."""
        facts = failure = None
        if self.rank == 0:
            try:
                facts = collect()
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
        failure = self._from_root(lambda: failure)
        if failure is not None:
            self._give_up(failure)
        return facts

    def _read(self, name, facts, what):
        """The part ``name`` as ``(head, payload)`` on every rank, or ``(None, None)`` unless its facts are ``facts``.

        The file is one line of JSON, which can be read whatever version of the program wrote it, and then the
        pickled payload. ``what`` names the part when it cannot be used.
        """
        found = None, None
        if self.rank == 0 and facts is not None:
            try:
                with open(self.path / name, "rb") as f:
                    head = json.loads(f.readline())
                    changed = _changed(head["facts"], facts)
                    if changed:
                        shown = ", ".join(changed[:5]) + (", ..." if len(changed) > 5 else "")
                        self._say(f"{what} in {self.path} is another calculation's (different: {shown}); not used.")
                    else:
                        found = {k: v for k, v in head.items() if k != "facts"}, pickle.load(f)
            except FileNotFoundError:
                pass
            except Exception as error:
                self._say(f"{what} in {self.path} cannot be read ({type(error).__name__}: {error}); not used.")
        return self._from_root(lambda: found)

    def _write(self, name, facts, head, payload):
        """Store the part ``name``: rank 0 writes it, and it appears under its name only when complete. Collective."""
        if not self.writable or not self._from_root(lambda: facts is not None):
            return
        failure = None
        if self.rank == 0:
            head = {**head, "saved": time.strftime("%Y-%m-%d %H:%M"), "facts": facts}
            try:
                self.path.mkdir(parents=True, exist_ok=True)
                replace_file(self.path / name, json.dumps(head).encode() + b"\n", payload)
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
        failure = self._from_root(lambda: failure)
        if failure is not None:
            self._give_up(failure)
        elif not self._announced:
            self._announced = True
            self._say(f"finished parts are kept in {self.path}. If this run is stopped, the same command continues it.")

    def _delete(self, *patterns, keep=None):
        """Rank 0: delete the files of ``patterns``, except those stamped ``keep``."""
        for pattern in patterns:
            for path in self.path.glob(pattern):
                if keep is None or keep not in path.name:
                    path.unlink(missing_ok=True)

    # --- small helpers --------------------------------------------------------------------------------------------

    def _from_root(self, compute):
        """``compute()`` of rank 0 on every rank. It must not fail."""
        value = compute() if self.rank == 0 else None
        return value if self.comm is None else self.comm.bcast(value, root=0)

    def _outgrown(self, cut_short, memory_then):
        """Whether a part that stopped at the memory limit should be computed again with the memory there is now."""
        return bool(cut_short and self.cap_from_memory and self.memory > MORE_MEMORY * memory_then)

    def _give_up(self, reason):
        """Every rank: store nothing more. The calculation itself goes on."""
        if self.writable and self.rank == 0:
            print(
                f"warning: the finished parts of this calculation cannot be saved to {self.path} ({reason}). It goes "
                "on, but it cannot be continued if it is stopped.",
                flush=True,
            )
        self.writable = False

    def _say(self, text):
        if self.rank == 0:
            print(f"Restart: {text}", flush=True)


def replace_file(path, first_line, payload):
    """Write ``first_line`` and the pickled ``payload`` to ``path``, which holds the old or the complete new content."""
    unfinished = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        with open(unfinished, "wb") as f:
            f.write(first_line)
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)


class FinishedUnits:
    """The Green's-function calculations of one charge sector that are finished, each in a file of its own."""

    def __init__(self, folder, settings):
        self.folder = folder
        self.settings = _digest(settings)

    def complete(self, units, solve):
        """The results of all ``units`` on rank 0 (``None`` elsewhere): the stored ones, and ``solve`` for the rest.

        ``units`` describe the calculations: whatever tells one from the others under the same settings.
        ``solve(subset, finished)`` runs those at the positions ``subset`` (``None``: all), returns their results in
        that order on rank 0, and calls ``finished(position, result, cut_short)`` on one rank as soon as each is done;
        ``cut_short`` says that it stopped at the memory limit. Collective.
        """
        folder = self.folder
        try:
            names = [_digest([self.settings, plain(unit)]) for unit in units]
        except TypeError as error:  # every rank describes the units alike
            folder._give_up(error)
            return solve(None, None)
        found = {}
        outgrown = cut_short = 0
        if folder.rank == 0:
            for position, name in enumerate(names):
                stored = self._load(name)
                if stored is None:
                    continue
                if folder._outgrown(stored["cut short"], stored["memory"]):
                    outgrown += 1
                    continue
                cut_short += bool(stored["cut short"] and folder.cap_from_memory)
                found[position] = stored["result"]
        if found or outgrown:
            text = f"{len(found)} of {len(units)} Green's-function calculations are taken from {folder.path}."
            if cut_short:
                text += (
                    f" {cut_short} of them had stopped at the memory limit, and there is not much more memory now "
                    "(delete the folder to repeat everything)."
                )
            if outgrown:
                text += f" {outgrown} had stopped at the memory limit and are repeated: there is more memory now."
            folder._say(text)
        missing = folder._from_root(lambda: [k for k in range(len(units)) if k not in found])
        if missing:

            def finished(position, result, cut_short):
                self._store(names[position], result, cut_short)

            results = solve(None if len(missing) == len(units) else missing, finished)
            if folder.rank == 0:
                found.update(zip(missing, results))
        return [found[k] for k in range(len(units))] if folder.rank == 0 else None

    def _load(self, name):
        """What is stored of the unit ``name``, or ``None``: a file that cannot be read counts as missing."""
        try:
            with open(self.folder.unit_file(name), "rb") as f:
                return pickle.load(f)
        except Exception:
            return None

    def _store(self, name, result, cut_short):
        """Called on one rank, while others compute: it neither raises nor communicates."""
        folder = self.folder
        if not (folder.writable and folder.units_writable):
            return
        try:
            stored = {"result": result, "cut short": bool(cut_short), "memory": folder.memory}
            replace_file(folder.unit_file(name), b"", stored)
        except Exception as error:
            folder.units_writable = False
            print(
                f"warning: a finished Green's-function calculation could not be saved to {folder.path} "
                f"({type(error).__name__}: {error}). The run goes on.",
                flush=True,
            )


def _digest(x):
    """A name for the plain value ``x``: equal for equal values, on every rank and in every run."""
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:32]
