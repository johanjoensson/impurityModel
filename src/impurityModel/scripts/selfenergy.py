"""``impurityModel selfenergy`` -- impurity self-energy Sigma(w) / Sigma(i nu) and G_imp.

Builds an :class:`impurityModel.ed.model.ImpurityModel` from a non-interacting ``h0`` file and runs the
calculation in its two stages (:func:`solve_and_save`): the ground state
(:func:`impurityModel.ed.gs_problem.solve_valence_ground_state`, which prints its report and writes
``ground_state-<label>.{txt,json}`` when it returns), then the self-energy on it
(:func:`impurityModel.ed.selfenergy.selfenergy_from_ground_state`). On rank 0 the results are written to
disk: the frequency-dependent self-energy and impurity Green's function in RSPt ``.dat`` format
(:func:`impurityModel.ed.greens_function.save_Greens_function`), the static self-energy to a
``.dat`` file, and everything into a per-cluster HDF5 archive.
"""

import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
from mpi4py import MPI

from impurityModel.ed.archive import load_selfenergy_archive
from impurityModel.ed.model import (
    BasisOptions,
    Meshes,
    SolverOptions,
    load_model,
)
from impurityModel.ed.options import OPTION_SPECS
from impurityModel.scripts._cap import CAP_NOT_GIVEN, add_cap_argument, requested_cap
from impurityModel.scripts._program import run_program
from impurityModel.scripts._units import convert_energy_args
from impurityModel.scripts._verbosity import add_verbosity_argument, resolve_verbosity

#: CLI attributes converted by --unit; kept in one place so add_arguments and run agree on scope.
_ENERGY_FIELDS = ("Fdd", "xi", "hField", "tau", "w_min", "w_max", "delta")


def add_arguments(parser):
    """Register the ``selfenergy`` sub-command arguments on ``parser``."""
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
        help="Reconstruct the whole run (model, meshes, options) from an impurityModel_data.h5 archive.",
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
    parser.add_argument("--tau", type=float, default=0.002, help="Fundamental temperature (kb*T).")
    parser.add_argument(
        "--mixed_valence",
        choices=("auto", "on", "off"),
        default="on",
        help="Charge-sector ensemble: on = every sector inside the thermal window, weighted by exp(-dE/tau) "
        "(auto is the same); off = the ground-state sector only (default: on).",
    )

    # Real-frequency mesh.
    parser.add_argument("--w_min", type=float, default=-10.0, help="Lower edge of the real frequency mesh (eV).")
    parser.add_argument("--w_max", type=float, default=10.0, help="Upper edge of the real frequency mesh (eV).")
    parser.add_argument("--w_n", type=int, default=2001, help="Number of real mesh points.")
    parser.add_argument("--delta", type=float, default=0.1, help="Broadening above the real axis (eV).")
    parser.add_argument("--no-realaxis", dest="realaxis", action="store_false", help="Skip the real-frequency output.")
    # Matsubara mesh (fermionic; i*nu_n with nu_n = (2n+1)*pi*tau).
    parser.add_argument(
        "--n_matsubara", type=int, default=0, help="Number of fermionic Matsubara points (0 disables Matsubara)."
    )

    # Basis / solver knobs: one argument per registry row that has a flag (ed/options.py).
    add_cap_argument(parser)
    for spec in _FLAG_SPECS:
        if spec.kind == "bool":
            parser.add_argument(spec.cli, dest=spec.name, action="store_false", help=spec.help)
        elif spec.kind == "onoff":
            parser.add_argument(spec.cli, choices=("on", "off"), default=None, help=spec.help)
        elif spec.kind == "enum":
            parser.add_argument(spec.cli, type=str, default=None, choices=list(spec.choices), help=spec.help)
        else:
            parser.add_argument(spec.cli, type={"int": int, "float": float}[spec.kind], default=None, help=spec.help)
    parser.add_argument(
        "--output", type=str, default=None, help="Per-cluster HDF5 output (default: selfenergy-<cluster>.h5)."
    )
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
    parser.set_defaults(realaxis=True, chain_restrict=True, sparse_green=True)


def _fermionic_matsubara(tau, n_points):
    """Complex fermionic Matsubara mesh ``i*nu_n``, ``nu_n = (2n+1)*pi*tau``, ``n = 0..n_points-1``."""
    return 1j * (2 * np.arange(n_points) + 1) * np.pi * tau


def _save_static(sigma_static, cluster_label, directory=None):
    """Write the static (Hartree-Fock) self-energy matrix to ``sigma_static-<cluster>.dat`` (real, imag)."""
    filename = os.path.join("." if directory is None else directory, f"sigma_static-{cluster_label}.dat")
    flat = np.asarray(sigma_static).reshape(-1)
    np.savetxt(
        filename,
        np.column_stack([np.real(flat), np.imag(flat)]),
        header=f"Static self-energy ({sigma_static.shape[0]}x{sigma_static.shape[1]}), row-major: Re Im",
    )
    print(f"Wrote static self-energy to {filename}")


def solve_and_save(model, meshes, basis, solver, *, comm, verbosity, cluster_label, output, report_dir=None):
    """The two stages, then the files: ground state, self-energy on it, and (rank 0) :func:`_save_results`.

    Collective on ``comm``. The ground state is solved and reported before any Green's function starts, so its
    report files exist even when the self-energy fails; each member is released once its self-energy is done.
    ``report_dir`` is where the ground-state report and the ``.dat`` files go (``None``: the current directory).
    """
    # Looked up on the modules at call time, so a test can stand in for either stage.
    from impurityModel.ed import gs_problem
    from impurityModel.ed import selfenergy as selfenergy_module

    ground_state = gs_problem.solve_valence_ground_state(
        model,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        report_dir=report_dir,
    )
    summary = ground_state.summary()
    result = selfenergy_module.selfenergy_from_ground_state(
        ground_state, meshes, solver, verbosity=verbosity, release=True
    )
    del ground_state
    if (comm is None or comm.rank == 0) and result is not None:
        _save_results(result, meshes, cluster_label, output, directory=report_dir, ground_state=summary)
    return result


def _save_results(result, meshes, cluster_label, output, directory=None, ground_state=None):
    """Rank-0 saving: RSPt ``.dat`` files for Sigma/G, static Sigma, and a per-cluster HDF5 archive.

    The ``.dat`` files go to ``directory`` (default: the current directory, where RSPt reads
    them); ``output`` is the archive's own path. ``ground_state`` (a
    :meth:`~impurityModel.ed.gs_stage.GroundStateResult.summary`) is stored as the cluster group's
    ``"ground state"`` attribute (JSON).
    """
    import h5py

    from impurityModel.ed.greens_function import save_Greens_function

    if meshes.iw is not None and result["sigma"] is not None:
        save_Greens_function(result["sigma"], meshes.iw, "Sigma", cluster_label, directory=directory)
        save_Greens_function(result["gs_matsubara"], meshes.iw, "Gimp", cluster_label, directory=directory)
    if meshes.w is not None and result["sigma_real"] is not None:
        save_Greens_function(result["sigma_real"], meshes.w, "Sigma", cluster_label, directory=directory)
        save_Greens_function(result["gs_realaxis"], meshes.w, "Gimp", cluster_label, directory=directory)
    _save_static(result["sigma_static"], cluster_label, directory=directory)

    output = output or f"selfenergy-{cluster_label}.h5"
    with h5py.File(output, "w") as f:
        g = f.create_group(cluster_label)
        if ground_state is not None:
            g.attrs["ground state"] = json.dumps(ground_state)
        g.create_dataset("Sigma Static", data=result["sigma_static"])
        # High-frequency self-energy moments: Sigma(z) = Sigma_Static + Moment1/z + Moment2/z^2 + ...
        g.create_dataset("Sigma Moment 1", data=result["sigma_moment_1"])
        g.create_dataset("Sigma Moment 2", data=result["sigma_moment_2"])
        g.create_dataset("thermal_rho", data=result["thermal_rho"])
        g.create_dataset("gs_energies", data=result["gs_energies"])
        if meshes.iw is not None and result["sigma"] is not None:
            g.create_dataset("iw", data=meshes.iw)
            g.create_dataset("Sigma Matsubara", data=result["sigma"])
            g.create_dataset("Gimp Matsubara", data=result["gs_matsubara"])
        if meshes.w is not None and result["sigma_real"] is not None:
            g.create_dataset("w", data=meshes.w)
            g.create_dataset("Sigma real", data=result["sigma_real"])
            g.create_dataset("Gimp real", data=result["gs_realaxis"])
    print(f"Wrote self-energy archive to {output} (cluster '{cluster_label}').")


#: The registry rows that are command-line flags.
_FLAG_SPECS = tuple(spec for spec in OPTION_SPECS if spec.cli)


def given_options(args, group):
    """The ``group`` ("basis" or "solver") option flags that were passed, as dataclass keywords.

    A flag left at its ``None`` default is absent, so the dataclass default (or an archive's
    recorded value) stands. The store-false switches are not overrides: they always have a value.
    """
    out = {}
    for spec in _FLAG_SPECS:
        value = getattr(args, spec.name, None)
        if spec.group != group or spec.kind == "bool" or value is None:
            continue
        out[spec.name] = value == "on" if spec.kind == "onoff" else value
    return out


def apply_solver_overrides(solver, args):
    """``solver`` (an archive's recorded options) with the Green's-function flags that were passed.

    A flag left at its ``None`` default keeps the recorded value. The result is validated as a
    whole, so a flag that contradicts the record is refused rather than half applied.
    """
    overrides = given_options(args, "solver")
    return replace(solver, **overrides) if overrides else solver


def run(args):
    """Build the model and option groups from ``args``, solve, and save the results on rank 0."""
    # A no-op on --from-archive: the archive supplies its own model/meshes, none of these CLI
    # attributes are read on that path, so converting them unconditionally is harmless.
    if getattr(args, "emit_toml", False):
        # Before convert_energy_args: the emitted file declares the unit that was typed and
        # keeps the numbers as typed, rather than silently rewriting them all into eV.
        from impurityModel.scripts.run_cmd import emit_toml

        print(emit_toml("selfenergy", args))
        return 0

    convert_energy_args(args, _ENERGY_FIELDS, args.unit)
    comm = MPI.COMM_WORLD
    verbosity = resolve_verbosity(args)

    if args.from_archive:
        # The archive carries the model, both meshes and every recorded basis/solver option,
        # the Green's-function kernel and its admission policy included. A flag that is passed
        # overrides the recorded value; one that is not leaves it alone -- so replaying a run
        # reproduces it, instead of silently falling back to the CLI's default kernel.
        model, meshes, basis, solver, cluster_label = load_selfenergy_archive(
            args.from_archive, cluster=args.cluster, iteration=args.iteration
        )
        solver = apply_solver_overrides(solver, args)
        basis = replace(basis, **given_options(args, "basis"))
        if args.truncation_threshold is not CAP_NOT_GIVEN:
            # Likewise an explicit cap, including an explicit `auto`, overrides the archived one.
            basis = replace(basis, truncation_threshold=args.truncation_threshold)
    else:
        if not args.h0_filename:
            raise SystemExit("Provide an h0 file (positional) or --from-archive PATH.")
        assert 0 <= args.n0imps <= 2 * (2 * args.ls + 1)
        assert args.hField is None or len(args.hField) == 3
        if not args.realaxis and args.n_matsubara <= 0:
            raise SystemExit("Nothing to compute: enable the real axis or request Matsubara points (--n_matsubara).")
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
        w = np.linspace(args.w_min, args.w_max, args.w_n) if args.realaxis else None
        iw = _fermionic_matsubara(args.tau, args.n_matsubara) if args.n_matsubara > 0 else None
        meshes = Meshes(iw=iw, w=w, delta=args.delta)
        basis = BasisOptions(
            nominal_occ={ls: args.n0imps},
            mixed_valence=args.mixed_valence,
            truncation_threshold=requested_cap(args),
            chain_restrict=args.chain_restrict,
            tau=args.tau,
            **given_options(args, "basis"),
        )
        solver = SolverOptions(sparse_green=args.sparse_green, **given_options(args, "solver"))
        cluster_label = args.clustername

    solve_and_save(
        model,
        meshes,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=cluster_label,
        output=args.output,
    )


def main():
    """Stand-alone entry point (``python -m impurityModel.scripts.selfenergy``)."""
    parser = argparse.ArgumentParser(description="Calculate the impurity self-energy Sigma(w) / Sigma(i nu).")
    add_arguments(parser)
    run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(run_program(main, MPI.COMM_WORLD))
