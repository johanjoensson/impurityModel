# impurityModel — project guide

Exact-diagonalization solver for Anderson impurity models (Python + Cython/C++ + MPI).
Architecture: see `doc/architecture_overview.md` (module map, layer diagram, execution flow).

## Build

```bash
pip install --no-build-isolation -e .                      # release (default)
IMPURITYMODEL_BUILD=debug pip install --no-build-isolation -e .   # Cython checks on
```

`--no-build-isolation` requires the build prerequisites in the environment first:
`pip install numpy scipy cython "setuptools>=77.0.3" setuptools-scm`.
The C++ layer needs Boost headers (env var `BOOST_ROOT` for custom locations) and C++17+
(`CXX`/`CXXFLAGS` respected). Threaded apply: `IMPURITYMODEL_PARALLEL=1` at install time.

**Build modes** (`IMPURITYMODEL_BUILD`, all directives centralized in `setup.py`'s
`_DIRECTIVES` — a `# cython:` header in a `.pyx` would override them and silently defeat
the mode, which is why there are none):

| mode | what it is for |
|---|---|
| `release` (default) | `-O3 -march=native` and the reassociation part of `-ffast-math`, without `-ffinite-math-only`, so NaN/Inf guards stay. Fastest. Not portable off this CPU. |
| `debug` | `boundscheck`/`initializedcheck` on at `-O1 -g`. **The only build that catches an out-of-bounds kernel access** — otherwise such a read just returns whatever is there (measured: `1.4e-309`, a subnormal that looks like a plausible number). |
| `safe` | `-O3` only. For heterogeneous clusters, and to reproduce pre-2026-09 numerics. |

`release` deliberately trades the bitwise-identical-across-ranks property that
`cipsi_solver.py` relies on; use `safe` when building per node on a cluster.

Switching mode re-cythonizes: cythonize decides staleness from timestamps and does *not*
notice a directive change, so `setup.py` records the mode in `src/cython/.build-mode` and
forces regeneration when it differs. Without that, switching modes silently keeps the old one.

Editing anything under `src/cython/` requires re-running the pip install to recompile.
Extras: `.[dev]` (pytest, pytest-mpi, black, ruff, mypy), `.[doc]` (Sphinx).

## Test gate

Run both after every change; each commit should be green on both:

```bash
mpiexec -n 1 python -m pytest --with-mpi
mpiexec -n 2 python -m pytest --with-mpi
```

`--with-mpi` runs unmarked tests too, so `-n 1` is a strict superset of a plain
`python -m pytest` (which skips the `mpi`-marked tests); the plain run is a quick smoke check,
not a gate step. CI runs `-n 1`, `-n 2`, and `-n 3` (and a bare `pytest` under ASan).
Coverage counts library code only (`[tool.coverage.run] omit` excludes `test/`), so adding an
opt-in test cannot lower it. `-n 1` is in the gate because it is a CI leg and
it is the one rank count a multi-rank precondition cannot satisfy: a `@pytest.mark.mpi` test
that needs `comm.size > 1` goes green at `-n 2`/`-n 3` and is born red in CI. That is how
`test_the_ranks_per_node_count_is_attached_to_the_communicator_not_to_its_handle` shipped —
`available_bytes_per_rank` returns from its `comm.size == 1` early return before it reaches
the cache the test asserts on. Such a test needs
`@pytest.mark.skipif(MPI.COMM_WORLD.size == 1, reason=...)`, not a version that runs at one
rank on only the assertions that happen to hold. `-n 1` is also the *first* MPI step in CI,
so a failure there takes the `-n 2`, `-n 3`, coverage and rank-invariance steps down with it
and you learn nothing about them.

Benchmarks are opt-in: `pytest -m benchmark`. The data they need is stored in the repository, real workloads in
`src/impurityModel/test/workloads/` (made with `python -m impurityModel.test.support.real_workload`); a benchmark
never reads from a folder outside it.
MPI tests are marked `@pytest.mark.mpi`; non-root rank output goes to `.pytest_mpi_rank*.out`.
An empty rank (owns zero local determinants under `routing_hash() % comm.size`) only
appears at `-n 3`+ for small hash-distributed test fixtures — `-n 2` never exercises it.
Run `-n 3` locally when touching `basis_split.py` / `run_units_distributed` (splitting
only activates multi-rank) or the Cython Lanczos kernels / anything gating an MPI
collective (a rank-local truthiness/early-return check that should be rank-invariant
deadlocked the locked-reort Allreduce in `_lanczos_step.pxi` exactly this way).

Docs build: `make -s -C doc/sphinx html` (needs `.[doc]`).

**Diagnostic CI jobs** (`continue-on-error` — they report, they do not gate):

| job | what it covers |
|---|---|
| `test` leg `build: debug` | the checked Cython build — bounds and initialized-memoryview checks. The only configuration that catches an out-of-bounds kernel access; elsewhere such a read silently returns a plausible-looking subnormal. ~0% overhead. |
| `test-asan` | ASan + UBSan over one serial suite run |
| `test-tsan` | ThreadSanitizer with `IMPURITYMODEL_PARALLEL=1`, scoped to `operators`/`lanczos`/`basis` — the only places `ManyBodyOperator::apply`'s three `#if defined(PARALLEL)` blocks run, and the only threaded code in the repo. Also the sole CI coverage of the threaded build. |

Every one of these asserts it is actually active before its clean result counts — a
deliberate out-of-bounds/UB/race must be trapped first. That is not ceremony: ASan ran 68
instrumented times against a real crash while silently misconfigured, and a build-mode
switch was once a no-op because cythonize ignores directive changes. A sanitizer that is
not running and one that finds nothing produce identical output.

**Read sanitizer logs with line-anchored patterns.** `grep "data race"` matches the step's
own script text where it greps for that string; anchor to the report body
(`^.*WARNING: ThreadSanitizer`) or you will report findings that do not exist. This
misfired twice in one session.

## Layering rule

Modules only import downward (see the layer diagram in `doc/architecture_overview.md`):
physics/operator-algebra (`operator_algebra`, `atomic_physics`) never imports solvers;
the basis layer (`manybody_basis` + `basis_generation`/`basis_restrictions`/
`basis_transcription`/`basis_split`) sits below the solvers (`groundstate`,
`greens_function`, `spectra`, `selfenergy`); the CLIs (`impurityModel run`, `selfenergy`)
sit strictly on top. Dead-code greps must include `.pyx`/`.pxi`: the Cython kernels
import Python modules at runtime.

## MPI rules (violations have caused real deadlocks)

- No `MPI.COMM_WORLD` below an entry point. Only the roots choose a communicator: the CLIs in
  `scripts/`, `memory_estimate._main`, impmod_interface's entry and the tests. Everything else
  takes `comm` as an argument (or reads `basis.comm`) and runs every collective on it.
  `comm=None` means serial, never "world", so a function whose collectives need a communicator
  takes `comm` with no default. `test/gf/test_dc_comm_is_honoured.py` shows how to test this:
  swap `MPI.COMM_WORLD` for a sentinel that raises on any use.
- Never gate an MPI collective on rank-local state (e.g. a `verbose` flag that is 0 on
  non-master ranks). If needed, broadcast the decision first.
- No collective call in a plain `finally` or `except` (freeing a communicator is one): a rank that failed alone waits
  there for the others, who never come, and its error is never printed. Use `mpi_root.collective_finally`.
- No full state-vector gathers. Determinants are hash-distributed (`routing_hash() % size`; `IMPURITYMODEL_ROUTING_HASH=nibble|orbital`, process-wide and uniform across ranks — `nibble` is skewed 2.6x at 240 ranks on LMO-shaped bases, `orbital` is balanced),
  one owner per determinant); observables go apply-local → `redistribute_psis` →
  local inner product → `Allreduce`.
- `MPI_Comm_free` is collective: free communicators at synchronized points, never from
  the garbage collector (see `basis_split.py`).
- **Never pass `MPI.IN_PLACE` to `Reduce` with a non-zero root.** MPICH 4.0 (what
  ubuntu-24.04, and so CI, ships) segfaults inside `MPI_Reduce` when the sendbuf is
  `MPI_IN_PLACE`, the root is not rank 0, and the message crosses the 2048-byte eager
  threshold — measured on a bare mpi4py grid: root 0 passes at every size, root 1 passes
  to 2048 B and dies from 2064 B up, and the non-`IN_PLACE` form passes everywhere.
  MPICH 4.2.2 passes every cell, so this reproduces on CI and on no local machine.
  Reduce into the destination buffer instead — it is both safe and one copy cheaper
  (`DistributedSparseMatrix.apply`, `_block_ops.pxi`'s `block_apply`).
- Env knobs are re-read on each rank, so a knob that differs between ranks steers ranks into different
  collectives. Every public entry calls `config.assert_uniform(comm)` on the comm its collectives run on
  (it raises on every rank, naming the knob); a new entry must too, and a knob that may legitimately differ
  per rank is declared `uniform=False`. Never let a rank-local knob or probe decide whether a rank joins a
  collective (`expand_memory_budget` broadcasts its fraction; memory probes take a comm).
- Empty-rank edge cases (a rank owning zero determinants) have bitten before — keep
  collective calls unconditional and buffer dtypes fixed.

## Conventions

- Formatting: black (line length 120, target py311) via pre-commit;
  ruff/mypy via `make check` (configs in `pyproject.toml`/`setup.cfg`).
- **Never write `x[-1]` in `src/cython/`.** `setup.py` compiles every kernel there with
  `wraparound=False`, which applies to plain `def` functions too:
  on an inferred ndarray, `x[-1]` reaches numpy as `-1 - len(x)` and raises `IndexError`
  (or, on a slice, silently addresses the wrong rows). Spell it `x[len(x) - 1]` /
  `x[x.shape[0] - 1]` — the idiom the kernels already use. This has landed twice.
- Docstrings: numpy style (Sphinx napoleon).
- Commits: small, single-concern steps (see the R-numbered history on this branch);
  refactors move code verbatim and keep every commit green on the test gate.
- Temp/debug outputs (`h0.txt`, `debug/`, `*-realaxis-bench.dat`, …) are gitignored;
  don't commit calculation droppings.
