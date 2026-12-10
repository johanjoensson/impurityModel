r"""Measure a self-energy run per ensemble member: the probe of the ground-state stage split.

The stage split (``doc/plans/gs_stage_split.md``) moves every Green's-function solve out of the
ground-state ensemble loop. This script records what that changes, one run per process, against an
``impurityModel_data.h5`` archive, so the same command can be run on the base tree and on the branch
and the two JSON files compared:

* per Green's-function call (one per member, plus any settle retry): its peak RSS
  (:func:`memory_estimate.measured_phase`, reset on entry, so it is the call's own peak and not the
  ground state's ``VmHWM``), ``anon`` resident before and after, and its units -- how many hit the cap,
  froze on memory, the largest retained support;
* the matvec mode every unit chose (:func:`gf_recurrence.choose_matrix_mode`);
* the layout lines the run printed (``GF split``, ``determinant cap: GF``, colour cuts, memory guard,
  refusals);
* the ensemble (members, weights) and the self-energy arrays (``.npz`` next to the JSON), so a
  ``max|dSigma|`` between two runs is one ``np.load`` away.

It uses only interfaces that exist before the split (``calc_selfenergy``, the module-level
``selfenergy.get_Greens_function`` lookup, ``gf_units._SCHEDULER``), so it runs unchanged on both trees.

Run (one leg; see the plan for the full matrix)::

    timeout 3h systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
      env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GS_MEMORY_BUDGET_SAFETY=0 \
      mpiexec -n 2 python -m impurityModel.test.support.gs_stage_probe ARCHIVE.h5 \
        --cluster "Ni 1" --iteration 4 --cap 20000 --static --json out/leg.json

``--cap`` sets a user determinant cap (the bitwise legs); without it the run uses the archive's
recorded options (normally the auto cap). ``--static`` pins the colour scheduler, whose queue mode
otherwise makes unit placement timing-dependent. It is a script, not a test module: pytest never
collects ``support/``.
"""

import argparse
import dataclasses
import io
import json
import os
import sys
import time

import numpy as np
from mpi4py import MPI

_LAYOUT_MARKERS = (
    "GF split",
    "determinant cap: GF",
    "memory cut this from",
    "memory guard",
    "refus",
    "Ranks per color",
    "mixed_valence",
)


class _Tee(io.TextIOBase):
    """Write-through copy of a text stream that also keeps every line it saw."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer_text = io.StringIO()

    def write(self, text):
        self.buffer_text.write(text)
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()

    def isatty(self):
        return False

    def lines(self):
        return self.buffer_text.getvalue().splitlines()


def _jsonable(value):
    """Best-effort conversion to JSON: numpy scalars/arrays to Python, everything else to ``str``."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist()) if value.size <= 4096 else f"<array {value.shape}>"
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, complex):
        return [value.real, value.imag]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _units_summary(report):
    """Rank-0 summary of a Green's-function report's unit records (empty when the report carries none)."""
    units = getattr(report, "units", None) or []
    retained = [u.retained for u in units if u.retained is not None]
    return {
        "n_units": len(units),
        "cap_hit": sum(1 for u in units if u.cap_hit),
        "memory_frozen": sum(1 for u in units if u.memory_frozen),
        "closed": sum(1 for u in units if u.closed),
        "max_retained": max(retained) if retained else None,
        "retained": retained,
    }


def install_probes(record, comm):
    """Wrap the per-member Green's-function call and the matvec-mode choice; return an undo function."""
    from impurityModel.ed import gf_recurrence, memory_estimate, selfenergy

    original_gf = selfenergy.get_Greens_function
    original_mode = gf_recurrence.choose_matrix_mode

    def probed_gf(*args, **kwargs):
        basis = kwargs.get("basis")
        gf_comm = basis.comm if basis is not None and basis.comm is not None else comm
        anon_before = memory_estimate.rss_breakdown()["anon"]
        t0 = time.perf_counter()
        with memory_estimate.measured_phase("gs_stage_probe_gf", gf_comm) as phase:
            out = original_gf(*args, **kwargs)
        seconds = time.perf_counter() - t0
        anon_after = memory_estimate.rss_breakdown()["anon"]
        anon_before = gf_comm.allreduce(int(anon_before), op=MPI.MAX)
        anon_after = gf_comm.allreduce(int(anon_after), op=MPI.MAX)
        if gf_comm.rank == 0:
            record["gf_calls"].append(
                {
                    "n_states": len(kwargs.get("es", ())),
                    "blocks": len(kwargs.get("blocks", ()) or ()),
                    "seconds": seconds,
                    "peak_bytes": phase.peak,
                    "resident_bytes": phase.resident,
                    "own_peak": phase.own_peak,
                    "anon_before": anon_before,
                    "anon_after": anon_after,
                    "units": _units_summary(out[2] if isinstance(out, tuple) and len(out) > 2 else None),
                }
            )
        return out

    def probed_mode(*args, **kwargs):
        mode = original_mode(*args, **kwargs)
        if comm.rank == 0:
            record["matrix_modes"].append(mode)
        return mode

    selfenergy.get_Greens_function = probed_gf
    gf_recurrence.choose_matrix_mode = probed_mode

    def undo():
        selfenergy.get_Greens_function = original_gf
        gf_recurrence.choose_matrix_mode = original_mode

    return undo


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("archive")
    parser.add_argument("--cluster", default=None)
    parser.add_argument("--iteration", type=int, default=None)
    parser.add_argument("--json", required=True, help="output JSON path (rank 0); arrays go to <stem>.npz")
    parser.add_argument("--cap", type=int, default=None, help="user determinant cap (the bitwise legs)")
    parser.add_argument("--static", action="store_true", help="pin the colour scheduler to 'static'")
    parser.add_argument("--verbosity", type=int, default=1)
    args = parser.parse_args(argv)

    comm = MPI.COMM_WORLD
    from impurityModel.ed import gf_units, memory_estimate
    from impurityModel.ed.archive import load_selfenergy_archive
    from impurityModel.ed.selfenergy import calc_selfenergy

    if args.static:
        gf_units._SCHEDULER = "static"
    model, meshes, basis, solver, label = load_selfenergy_archive(args.archive, args.cluster, args.iteration)
    if args.cap is not None:
        basis = dataclasses.replace(basis, truncation_threshold=int(args.cap))

    record = {
        "argv": sys.argv,
        "ranks": comm.size,
        "label": label,
        "cap": args.cap,
        "scheduler": gf_units._SCHEDULER,
        "env": {k: os.environ.get(k) for k in ("GS_MEMORY_BUDGET_SAFETY", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
        "gf_calls": [],
        "matrix_modes": [],
    }
    tee = _Tee(sys.stdout) if comm.rank == 0 else None
    if tee is not None:
        sys.stdout = tee
    undo = install_probes(record, comm)
    t0 = time.perf_counter()
    try:
        results = calc_selfenergy(
            model, meshes, basis, solver, comm=comm, verbosity=args.verbosity, cluster_label=label
        )
    finally:
        undo()
        if tee is not None:
            sys.stdout = tee.stream
    record["seconds"] = time.perf_counter() - t0
    record["peak_rss_bytes"] = comm.allreduce(int(memory_estimate.peak_rss_bytes()), op=MPI.MAX)
    record["anon_end"] = comm.allreduce(int(memory_estimate.rss_breakdown()["anon"]), op=MPI.MAX)

    if comm.rank == 0:
        record["layout_lines"] = [line for line in tee.lines() if any(m in line for m in _LAYOUT_MARKERS)]
        record["gs_ensemble"] = _jsonable(results.get("gs_ensemble"))
        record["gs_energies"] = _jsonable(results.get("gs_energies"))
        stem, _ = os.path.splitext(args.json)
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        arrays = {
            k: np.asarray(results[k]) for k in ("sigma", "sigma_real", "sigma_static") if results.get(k) is not None
        }
        np.savez(stem + ".npz", **arrays)
        record["arrays"] = stem + ".npz"
        with open(args.json, "w") as f:
            json.dump(_jsonable(record), f, indent=1)
        print(f"gs_stage_probe: wrote {args.json} and {stem}.npz", flush=True)


if __name__ == "__main__":
    main()
