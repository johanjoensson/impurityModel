"""``impurityModel susceptibility`` -- dynamical impurity susceptibilities chi(w) / chi(i nu).

Builds an :class:`impurityModel.ed.model.ImpurityModel` from a non-interacting ``h0`` file and runs the
calculation in its two stages (:func:`solve_and_save`): the ground state
(:func:`impurityModel.ed.gs_problem.solve_valence_ground_state`), then the susceptibilities on it
(:func:`impurityModel.ed.susceptibility.susceptibility_from_ground_state`). Rank 0 writes a ``chi.h5`` file
(one group per operator) and prints the static / screening-scale summary.
"""

import os
import sys
from dataclasses import replace

import numpy as np
from mpi4py import MPI

from impurityModel.ed.archive import load_selfenergy_archive
from impurityModel.ed.model import BasisOptions, Meshes, SolverOptions, load_model
from impurityModel.ed.restart import RestartFolder
from impurityModel.scripts._cap import CAP_NOT_GIVEN, add_cap_argument, requested_cap
from impurityModel.scripts._program import run_program
from impurityModel.scripts._units import convert_energy_args
from impurityModel.scripts._verbosity import add_verbosity_argument, resolve_verbosity

#: CLI attributes converted by --unit; kept in one place so add_arguments and run agree on scope.
_ENERGY_FIELDS = ("Fdd", "xi", "hField", "tau", "w_min", "w_max", "delta")


def solve_and_save(model, meshes, basis, solver, *, comm, verbosity, cluster_label, n_matsubara, output, restart=None):
    """The two stages, then the file: ground state, susceptibilities on it, and (rank 0) ``output`` + summary.

    Collective on ``comm``. The ground state is the self-energy's (same builder, same options), solved and reported
    (``ground_state-<label>.{txt,json}`` next to ``output``) before any response function starts; each member
    is released once its response is done. ``output=None`` skips the file. ``restart`` (a
    :class:`~impurityModel.ed.restart.RestartFolder`) keeps the ground state in case the run is stopped.
    """
    # Looked up on the modules at call time, so a test can stand in for either stage.
    from impurityModel.ed import gs_problem, susceptibility

    ground_state = gs_problem.solve_valence_ground_state(
        model,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        report_dir=(os.path.dirname(output) if output else None) or None,
        log="derived",
        cap_label="",
        restart=restart,
    )
    result = susceptibility.susceptibility_from_ground_state(
        ground_state, meshes, verbosity=verbosity, n_matsubara=n_matsubara, release=True
    )
    del ground_state
    if (comm is None or comm.rank == 0) and result is not None:
        susceptibility.print_susceptibility_summary(result)
        if output is not None:
            susceptibility.save_susceptibility(result, output)
            print(f"\nSusceptibilities written to {output} (cluster '{cluster_label}').")
    return result


def add_arguments(parser):
    """Register the ``susceptibility`` sub-command arguments on ``parser``."""
    parser.add_argument(
        "h0_filename",
        type=str,
        nargs="?",
        default=None,
        help="Filename of non-interacting Hamiltonian (omit when using --from-archive).",
    )
    parser.add_argument(
        "--from-archive",
        type=str,
        default=None,
        metavar="PATH",
        help="Take the impurity model (and nominal occupation/tau) from an impurityModel_data.h5 archive.",
    )
    parser.add_argument("--cluster", type=str, default=None, help="Archive cluster label (with --from-archive).")
    parser.add_argument(
        "--iteration", type=int, default=None, help="Archive DMFT iteration (with --from-archive; default: last)."
    )
    parser.add_argument("--clustername", type=str, default="cluster", help="Label of the cluster.")
    parser.add_argument("--ls", type=int, default=2, help="Angular momentum of the correlated orbitals.")
    parser.add_argument("--nBaths", type=int, default=10, help="Total number of bath states.")
    parser.add_argument("--n0imps", type=int, default=8, help="Nominal impurity occupation.")
    parser.add_argument(
        "--unit",
        type=str,
        choices=["eV", "Ry"],
        default="eV",
        help=(
            "Energy unit for every energy-valued parameter below (Fdd, xi, hField, tau, "
            "w_min, w_max, delta). Converted to eV immediately after parsing."
        ),
    )
    parser.add_argument(
        "--Fdd", type=float, nargs="+", default=[7.5, 0, 9.9, 0, 6.6], help="Slater-Condon parameters Fdd."
    )
    parser.add_argument("--xi", type=float, default=0, help="SOC value for the correlated orbitals.")
    parser.add_argument(
        "--hField",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Magnetic field (x, y, z). Default: a (0, 0, 0.0001) symmetry-breaking nudge for the "
            "labelled h0 formats, and no field for the flat .h0 format, which does not yet pin "
            "down the spin ordering a field would need."
        ),
    )
    add_cap_argument(parser)
    parser.add_argument("--tau", type=float, default=0.002, help="Fundamental temperature (kb*T).")
    parser.add_argument(
        "--mixed_valence",
        choices=("auto", "on", "off"),
        default="on",
        help="Charge-sector ensemble: on = every sector inside the thermal window, weighted by exp(-dE/tau) "
        "(auto is the same); off = the ground-state sector only (default: on).",
    )
    parser.add_argument("--w_min", type=float, default=-5.0, help="Lower edge of the real frequency mesh (eV).")
    parser.add_argument("--w_max", type=float, default=5.0, help="Upper edge of the real frequency mesh (eV).")
    parser.add_argument("--w_n", type=int, default=501, help="Number of real mesh points.")
    parser.add_argument("--delta", type=float, default=0.01, help="Broadening above the real axis (eV).")
    parser.add_argument("--n_matsubara", type=int, default=64, help="Number of bosonic Matsubara points (0 disables).")
    parser.add_argument("--output", type=str, default="chi.h5", help="Output HDF5 filename.")
    parser.add_argument(
        "--emit-toml",
        dest="emit_toml",
        action="store_true",
        help=(
            "Print the TOML input file equivalent to this command line and exit. A migration "
            "bridge: the input file can express things no flag can, so the output is a "
            "starting point rather than a complete translation."
        ),
    )
    add_verbosity_argument(parser)


def run(args):
    """Build the model and option groups from ``args`` and run the susceptibility workflow."""
    # w_min/w_max/delta are always read from the CLI below (even with --from-archive); Fdd/xi/
    # hField/tau are only read on the non-archive path. Converting all of them unconditionally
    # here is harmless on the archive path since the unused ones are simply never read.
    if getattr(args, "emit_toml", False):
        # Before convert_energy_args: the emitted file declares the unit that was typed and
        # keeps the numbers as typed, rather than silently rewriting them all into eV.
        from impurityModel.scripts.run_cmd import emit_toml

        print(emit_toml("susceptibility", args))
        return 0

    convert_energy_args(args, _ENERGY_FIELDS, args.unit)
    comm = MPI.COMM_WORLD
    verbosity = resolve_verbosity(args)

    if args.from_archive:
        # The archive supplies the model plus its nominal occupation / mixed valence / tau; the
        # susceptibility-specific real mesh and Matsubara count still come from the CLI flags.
        model, _meshes, basis, _solver, cluster_label = load_selfenergy_archive(
            args.from_archive, cluster=args.cluster, iteration=args.iteration
        )
        if args.truncation_threshold is not CAP_NOT_GIVEN:
            basis = replace(basis, truncation_threshold=args.truncation_threshold)
    else:
        if not args.h0_filename:
            raise SystemExit("Provide an h0 file (positional) or --from-archive PATH.")
        assert 0 <= args.n0imps <= 2 * (2 * args.ls + 1)
        assert args.hField is None or len(args.hField) == 3
        ls = args.ls
        model = load_model(
            args.h0_filename,
            l=ls,
            n_baths=args.nBaths,
            slater=args.Fdd,
            xi=args.xi,
            h_field=None if args.hField is None else tuple(args.hField),
            rank=comm.rank,
            verbose=verbosity > 0,
        )
        basis = BasisOptions(
            nominal_occ={ls: args.n0imps},
            mixed_valence=args.mixed_valence,
            tau=args.tau,
            truncation_threshold=requested_cap(args),
        )
        cluster_label = args.clustername

    meshes = Meshes(w=np.linspace(args.w_min, args.w_max, args.w_n), delta=args.delta)
    solver = SolverOptions()

    restart = RestartFolder.beside(os.path.dirname(args.output), "susceptibility", cluster_label, comm)
    solve_and_save(
        model,
        meshes,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        n_matsubara=args.n_matsubara,
        output=args.output,
        restart=restart,
    )
    restart.finish()


def main():
    """Stand-alone entry point (``python -m impurityModel.scripts.susceptibility``)."""
    import argparse

    parser = argparse.ArgumentParser(description="Calculate dynamical impurity susceptibilities chi(w) / chi(i nu).")
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(run_program(main, MPI.COMM_WORLD))
