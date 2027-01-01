"""``impurityModel selfenergy`` / ``impurityModel susceptibility``: their command lines, written out as input files.

The two commands no longer calculate: ``impurityModel run`` does, from an input file, which can say everything these
command lines could and more. What they still do is print the input file for the command line they are given.
"""

import argparse
import sys
from functools import partial

from impurityModel.ed.cap_policy import parse_truncation_threshold
from impurityModel.ed.h0_format import RY_TO_EV
from impurityModel.ed.options import OPTION_SPECS
from impurityModel.inputformat import schema
from impurityModel.scripts._verbosity import add_verbosity_argument, resolve_verbosity
from impurityModel.scripts.run_cmd import toml_value

#: What the commands used when a mesh option was left out: ``w_min, w_max, w_n, delta, n_matsubara``.
_MESH_DEFAULTS = {"selfenergy": (-10.0, 10.0, 2001, 0.1, 0), "susceptibility": (-5.0, 5.0, 501, 0.01, 64)}
#: The field (eV) the commands applied by themselves to a file that is not in the .h0 format.
_FIELD_WITHOUT_H0_FORMAT = 1e-4


def _cap(text):
    try:
        cap = parse_truncation_threshold(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    if cap is None:
        return "auto"
    return "unlimited" if cap == float("inf") else int(cap)


def add_arguments(command, parser):
    """Register the command line ``impurityModel <command>`` used to have on ``parser``."""
    w_min, w_max, w_n, delta, n_matsubara = _MESH_DEFAULTS[command]
    add = parser.add_argument
    add("h0_filename", nargs="?", help="File with the non-interacting Hamiltonian (not with --from-archive).")
    add("--from-archive", metavar="PATH", help="Start from an impurityModel_data.h5 archive.")
    add("--cluster", help="Cluster label in the archive.")
    add("--iteration", type=int, help="DMFT iteration in the archive (default: the last).")
    add("--clustername", default="cluster", help="Label of the cluster.")
    add("--ls", type=int, default=2, help="Angular momentum of the correlated orbitals.")
    add("--nBaths", type=int, default=10, help="Number of bath states (a .h0 file says it itself).")
    add("--n0imps", type=int, default=8, help="Nominal impurity occupation.")
    add("--unit", choices=("eV", "Ry"), default="eV", help="Unit of every energy on the command line.")
    add("--Fdd", type=float, nargs="+", default=[7.5, 0, 9.9, 0, 6.6], help="Slater-Condon parameters.")
    add("--xi", type=float, default=0, help="Spin-orbit coupling of the correlated orbitals.")
    add("--hField", type=float, nargs=3, help="Magnetic field (x, y, z).")
    add("--tau", type=float, default=0.002, help="Temperature, kb*T.")
    add("--w_min", type=float, default=w_min, help="Lowest real frequency.")
    add("--w_max", type=float, default=w_max, help="Highest real frequency.")
    add("--w_n", type=int, default=w_n, help="Number of real frequencies.")
    add("--delta", type=float, default=delta, help="Distance above the real axis.")
    add("--no-realaxis", dest="realaxis", action="store_false", help="No real frequencies.")
    add("--n_matsubara", type=int, default=n_matsubara, help="Number of Matsubara frequencies.")
    add("--output", help="Output file.")
    for spec in OPTION_SPECS:
        if not spec.in_input:
            continue
        described = spec.help.replace("%", "%%")  # argparse formats it
        dashed = spec.name.replace("_", "-")
        if spec.name == "mixed_valence":
            add("--mixed-valence", "--mixed_valence", choices=("auto", "on", "off"), help=described)
            continue
        if spec.kind == "bool":
            add(f"--no-{dashed}", f"--no_{spec.name}", dest=spec.name, action="store_false", default=None)
            continue
        read = {"int": int, "float": float, "cap": _cap}.get(spec.kind)
        add(*dict.fromkeys((f"--{dashed}", f"--{spec.name}")), dest=spec.name, type=read, help=described,
            choices=spec.choices or None)  # fmt: skip
    add("--emit-toml", action="store_true", help="Print the input file and nothing else.")
    add_verbosity_argument(parser)


def _table(name, **values):
    """One TOML table; a value of ``None`` was not given and is left out. Empty when nothing was given."""
    lines = [f"{key} = {toml_value(value)}" for key, value in values.items() if value is not None]
    return ["", f"[{name}]", *lines] if lines else []


def as_input_file(command, args):
    """The input file that calculates what the command line ``args`` of ``command`` did, as text.

    It declares the unit the user typed in and keeps the numbers as typed. The commands read their defaults in that
    unit, too.
    """
    out = [
        f"# From the command line of `impurityModel {command}`.",
        "# `impurityModel schema` lists everything an input file can say.",
        "",
        "[format]",
        f"version = {toml_value(list(schema.SPEC_VERSION))}",
        "",
        "[units]",
        f'energy = "{args.unit}"',
    ]
    if args.from_archive:
        out += _table("hamiltonian.archive", path=args.from_archive, cluster=args.cluster, iteration=args.iteration)
    else:
        out += _table("hamiltonian.file", path=args.h0_filename)
        is_h0 = args.h0_filename.endswith(".h0")
        field = args.hField
        if field is None and not is_h0:
            field = [0.0, 0.0, _FIELD_WITHOUT_H0_FORMAT / (RY_TO_EV if args.unit == "Ry" else 1.0)]
        out += _table(
            "[shell]",
            l=args.ls,
            role="valence",
            nominal_occupation=args.n0imps,
            soc=float(args.xi),
            n_bath=None if is_h0 else args.nBaths,
            zeeman_splitting=None if field is None else [float(b) for b in field],
        )
        if not is_h0:
            out.append("# n_valence_bath =    # FILL IN: how many of the bath states are below the Fermi level")
        out += _table("interaction.slater", F_vv=[float(f) for f in args.Fdd])
        out += _table("temperature", tau=args.tau)
    for group, name in (("basis", "many_body_basis"), ("solver", "solver")):
        given = {spec.name: getattr(args, spec.name) for spec in OPTION_SPECS if spec.group == group and spec.in_input}
        out += _table(name, **given)
    # The table of the calculation selects it, so it is there even when it is empty.
    label = None if args.from_archive else args.clustername
    out += _table(command, cluster=label, output=args.output) or ["", f"[{command}]"]
    if command == "susceptibility" or not args.from_archive:  # else the archive has the meshes
        mesh = {"min": args.w_min, "max": args.w_max, "n": args.w_n}
        out += _table(f"{command}.real_axis", enabled=args.realaxis, mesh=mesh, broadening=args.delta)
        out += _table(f"{command}.matsubara", enabled=args.n_matsubara > 0, n_points=args.n_matsubara)
    out += _table("run", verbosity=resolve_verbosity(args) or None)
    return "\n".join(out)


def run(command, args):
    """Print the input file (rank 0). The exit status is 2 unless ``--emit-toml`` asked for just that."""
    from mpi4py import MPI

    if not (args.h0_filename or args.from_archive):
        raise SystemExit("Provide an h0 file (positional) or --from-archive PATH.")
    if MPI.COMM_WORLD.rank == 0:
        print(as_input_file(command, args))
        if not args.emit_toml:
            print(
                f"\nNothing was calculated: `impurityModel {command}` only prints the input file for its command line "
                "(above).\nSave it, for example as input.toml, and start the calculation with "
                "`impurityModel run input.toml`.",
                file=sys.stderr,
            )
    return 0 if args.emit_toml else 2


def subcommand(command):
    """``(add_arguments, run, one-line help)`` of ``command``, as :mod:`impurityModel.scripts.cli` lists them."""
    return (
        partial(add_arguments, command),
        partial(run, command),
        f"Print the input file for a command line of the former `{command}` command.",
    )
