"""The benchmarks' workloads, and the ``calc_selfenergy`` call each of them stands for.

A workload is the solver problem of one iteration of a real RSPt calculation: the one-particle Hamiltonian of
impurity and fitted bath, the Coulomb tensor, the frequency meshes, the orbital split and the solver options. It
has the format of an ``impurityModel_data.h5`` archive, without the results. The workloads are stored in this
repository, in ``test/workloads/``, and named after the material and the number of baths (:data:`WORKLOADS`)::

    wl = load_workload("nio_5")
    result = run_selfenergy(wl, n_iw=64, n_w=0, comm=comm)

A new one is cut out of a run's archive with :func:`store_workload`, from the command line::

    python -m impurityModel.test.support.real_workload .../impurityModel_data.h5 nio_5 --iteration 1 \\
        --source "NiO, 5 baths per orbital, linked chain"

:func:`load_workload` also takes the path of an archive, for replaying a run that is not stored here.
"""

import argparse
from pathlib import Path

import numpy as np

from impurityModel.ed.selfenergy import calc_selfenergy

WORKLOAD_DIR = Path(__file__).resolve().parents[1] / "workloads"
#: The stored workloads: name -> file.
WORKLOADS = {path.stem: str(path) for path in sorted(WORKLOAD_DIR.glob("*.h5"))}


def _attr(attrs, key, default=None):
    """Group attribute with the interface's ``None``-as-string convention undone."""
    value = attrs.get(key, default)
    if isinstance(value, (str, bytes)) and str(value) == "None":
        return None
    return value


#: Archive attributes this module reads and passes to the solver. Anything the archive records that is in
#: neither this set nor ``_BATH_FIT_ONLY`` is reported as ``ignored_attrs``: a replay that silently drops an
#: option solves a different problem (the excitation budget, 8 in the archive and 4 by library default, once
#: restricted a whole replay's ground state to 169k instead of 277k determinants).
_CONSUMED_ATTRS = frozenset(
    {
        "nominal occupation",
        "mv",
        "tau",
        "delta",
        "dense_cutoff",
        "chain_restrict",
        "occ_cutoff",
        "DC ground state cap",
        "truncation_threshold",
        "slater_min",
        "dN",
        "sparse_green",
        "gf_tol",
        "gf_real_tol",
        "gf_prune_tol",
        "gf_first_shell_tol",
        "gf_pt2_tol",
        "gf_refine_rounds",
        "gf_refine_tol",
        "gf_refine_swap",
        "gf_min_weight",
        "cost_budget",
        "e_pt2_tol",
        "de2_min",
        "interaction_merges_blocks",
    }
)
#: Attributes that describe the bath fit that produced ``H solver`` (or the run's provenance), not the solver
#: call: the fitted result is the dataset, so a replay does not need them.
#: Attributes old runs recorded that no longer steer anything. They are reported as ``retired_attrs`` (not
#: ``ignored_attrs``, which means "a replay would silently solve a different problem"): the replay derives its
#: excitation bounds from its own ground state, so it can differ from the archived run's basis.
_RETIRED_ATTRS = frozenset(
    {
        "excitation_budget",
        "reort",
        "spin_flip_dj",
        "u_densify",
        "gf_prune_rule",
        "gf_growth_tol",
        "gf_growth_quiet",
        "gf_method",
        "gf_admission",
        "gf_admit_tol",
        "gf_settle",
        "gf_settle_ratio",
        "gf_settle_retry",
    }
)
_BATH_FIT_ONLY = frozenset(
    {
        "bath_geometry",
        "collapse_chains",
        "fit_unocc",
        "freeze_bath_energies",
        "gamma",
        "n_baths",
        "weight",
        "weight_function",
        "weight_w0",
        "solver line",
        "warm_start",
        "warm_tol",
        "symm_prec",
        # Which shells count as hybridizing: the interface decides it before the solver call, and the archive's
        # datasets already carry the result.
        "hyb_tol",
        # The orbital basis the interface chose for the solver; the datasets are in it.
        "alloc_tol",
        "bath_alloc",
        "ed_basis",
        "ed_probe_dets",
        "ed_switch_margin",
        "u_ceiling",
        "ground state",
        "DC damping alpha",
        "DC ground state sector",
        "DC guess fingerprint",
        "impurityModel version",
        "archive version",
        "impurityModel_interface version",
        "rspt2spectra version",
    }
)


def _optional_bool(value):
    """``None`` stays ``None``; a string ``"True"``/``"False"`` or a number becomes a bool."""
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        text = value.decode() if isinstance(value, bytes) else value
        return text.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _optional(attrs, key, cast):
    """``attrs[key]`` cast, or ``None`` when absent or recorded as the string ``"None"``."""
    value = _attr(attrs, key)
    return None if value is None else cast(value)


#: What a replay reads besides the attributes; everything else in an archive is a result or describes the bath fit.
_PROBLEM_DATASETS = (
    "H solver",
    "U",
    "DC",
    "Matsubara frequency mesh",
    "Real frequency mesh",
    "Rot to spherical",
    "Impurity orbitals",
    "Valence orbitals",
    "Conduction orbitals",
    "Spherical shell l",
    "nominal occupation per shell",
)


def store_workload(archive, name, cluster=None, iteration=None, source="", directory=WORKLOAD_DIR):
    """Cut the solver problem of one iteration out of ``archive`` and store it as the workload ``name``.

    The determinant cap the run's double counting settled on is left out: it belongs to the memory of the machine it
    ran on. Options an older version recorded as the text ``None`` are left out too, which is how the current format
    says "not set". Returns the path of the file.
    """
    import h5py

    from impurityModel.ed.archive import ARCHIVE_VERSION

    target = Path(directory) / f"{name}.h5"
    with h5py.File(archive, "r") as f, h5py.File(target, "w") as out:
        iteration = int(f.attrs.get("last iteration", 1)) if iteration is None else iteration
        cluster = sorted(f)[0].rsplit(" ", 1)[0] if cluster is None else cluster
        old = f[f"{cluster} {iteration}"]
        new = out.create_group(f"{cluster} {iteration}")
        out.attrs["last iteration"] = iteration
        out.attrs["source"] = source
        for key in sorted(_CONSUMED_ATTRS - {"DC ground state cap"}):
            if _attr(old.attrs, key) is not None:
                new.attrs[key] = old.attrs[key]
        new.attrs["archive version"] = ARCHIVE_VERSION

        def put(group, key, data):
            packed = dict(compression="gzip", compression_opts=9, shuffle=True) if data.size > 100 else {}
            group.create_dataset(key, data=data, **packed)

        for key in _PROBLEM_DATASETS:
            if key in old:
                put(new, key, old[key][()])
        if "Operators" in old:
            operators = new.create_group("Operators")
            operators.attrs.update(old["Operators"].attrs)
            for key, data in old["Operators"].items():
                put(operators, key, data[()])
    return target


def load_workload(name, cluster=None, iteration=None):
    """Load a stored workload, or one (cluster, iteration) group of an ``impurityModel_data.h5`` archive.

    Parameters
    ----------
    name : str or Path
        A name in :data:`WORKLOADS`, or the path of an archive.
    cluster : str, optional
        Cluster label (e.g. ``"Ni"``); defaults to the label of the first group.
    iteration : int, optional
        DMFT iteration; defaults to the archive's ``last iteration`` attribute.

    Returns
    -------
    dict
        Keyword arguments for :func:`run_selfenergy` /
        :func:`impurityModel.ed.selfenergy.calc_selfenergy`: the solver Hamiltonian as an
        operator dict (``h0``), ``u4``, the raw meshes (``iw_mesh`` real-valued as stored,
        ``w_mesh``), ``rot_to_spherical``, ``impurity_orbitals``, and every solver option
        the interface recorded (``tau``, ``delta``, ``nominal_occ``, ``dN``,
        ``chain_restrict``, ...). ``label`` names the group it came from.
    """
    import h5py

    h5_path = WORKLOADS.get(str(name), name)
    if not Path(h5_path).exists():
        raise FileNotFoundError(f"{name} is neither a stored workload ({', '.join(WORKLOADS)}) nor an archive")
    with h5py.File(h5_path, "r") as f:
        last_iteration = int(f.attrs.get("last iteration", 1))
        if cluster is None or iteration is None:
            labels = sorted(f.keys())
            if not labels:
                raise ValueError(f"{h5_path}: archive holds no cluster groups")
        if iteration is None:
            iteration = last_iteration
        if cluster is None:
            cluster = labels[0].rsplit(" ", 1)[0]
        label = f"{cluster} {iteration}"
        if label not in f:
            raise ValueError(f"{h5_path}: no group {label!r}; available: {sorted(f.keys())}")
        g = f[label]
        attrs = dict(g.attrs)

        h_solver = np.asarray(g["H solver"])
        # "DC" is a newer archive dataset (mirrors model.py's _read_archive_group for the same
        # impurityModel_data.h5 schema); older archives lack it and dc stays None (no behavior
        # change). Assumes "H solver" does NOT already have the DC subtracted -- unverified
        # against a real interface-written archive, since none is available in this repo.
        dc = np.asarray(g["DC"]) if "DC" in g else None
        u4 = np.asarray(g["U"])
        iw_mesh = np.asarray(g["Matsubara frequency mesh"])
        w_mesh = np.asarray(g["Real frequency mesh"])
        rot_to_spherical = np.asarray(g["Rot to spherical"])
        impurity_indices = [int(i) for i in np.asarray(g["Impurity orbitals"])]
        # The bath split the interface classified on its star levels; the live run solved with it, so the
        # replay must too (the on-site-energy sign rule disagrees for a conduction chain end). Older archives
        # carry neither dataset, and an empty one is stored as float: both leave the split to the solver.
        bath_split = None
        if "Valence orbitals" in g and "Conduction orbitals" in g:
            valence = [int(i) for i in np.asarray(g["Valence orbitals"]).ravel()]
            conduction = [int(i) for i in np.asarray(g["Conduction orbitals"]).ravel()]
            if valence or conduction:
                bath_split = ({0: valence}, {0: conduction})

    # The interface hands calc_selfenergy the Hamiltonian as a second-quantized operator.
    h0 = {}
    for i, j in zip(*np.nonzero(h_solver)):
        h0[((int(i), "c"), (int(j), "a"))] = complex(h_solver[i, j])

    truncation_threshold = _attr(attrs, "truncation_threshold")
    if truncation_threshold is not None:
        truncation_threshold = float(truncation_threshold)
    dN = _attr(attrs, "dN")
    if dN is not None:
        dN = int(dN)
    gf_tol = _attr(attrs, "gf_tol")
    gf_real_tol = _attr(attrs, "gf_real_tol")
    dc_cap = _optional(attrs, "DC ground state cap", int)
    # Said aloud: a replay of an archive with several iterations used to take the last one without a word.
    from mpi4py import MPI

    if MPI.COMM_WORLD.rank == 0:
        print(
            f"load_workload: replaying {label!r} (archive's last iteration is {last_iteration}; "
            "pass iteration= for another)",
            flush=True,
        )

    return {
        "iteration": iteration,
        "last_iteration": last_iteration,
        # The auto cap the double-counting search of this iteration resolved: it can only lower an auto cap
        # of the replay (impmod_interface.lib._double_counting_cap), never one the archive pinned.
        "dc_cap": dc_cap,
        # What the archive recorded and this module does not consume (see _CONSUMED_ATTRS): empty for a
        # faithful replay. Callers that must not solve a different problem should refuse a non-empty list.
        "ignored_attrs": sorted(set(attrs) - _CONSUMED_ATTRS - _BATH_FIT_ONLY - _RETIRED_ATTRS),
        "retired_attrs": sorted(set(attrs) & _RETIRED_ATTRS),
        "cost_budget": _optional(attrs, "cost_budget", float),
        "e_pt2_tol": _optional(attrs, "e_pt2_tol", float),
        "de2_min": _optional(attrs, "de2_min", float),
        "interaction_merges_blocks": _optional_bool(_attr(attrs, "interaction_merges_blocks")),
        "gf_prune_tol": _optional(attrs, "gf_prune_tol", float),
        "gf_first_shell_tol": _optional(attrs, "gf_first_shell_tol", float),
        "gf_pt2_tol": _optional(attrs, "gf_pt2_tol", float),
        "gf_refine_rounds": _optional(attrs, "gf_refine_rounds", int),
        "gf_refine_tol": _optional(attrs, "gf_refine_tol", float),
        "gf_refine_swap": _optional(attrs, "gf_refine_swap", float),
        "gf_min_weight": _optional(attrs, "gf_min_weight", float),
        "label": label,
        "h0": h0,
        "dc": dc,
        "u4": u4,
        "iw_mesh": iw_mesh,
        "w_mesh": w_mesh,
        "rot_to_spherical": rot_to_spherical,
        "impurity_orbitals": {0: impurity_indices},
        "bath_split": bath_split,
        "nominal_occ": {0: int(attrs["nominal occupation"])},
        "mixed_valence": _attr(attrs, "mv"),
        "tau": float(attrs["tau"]),
        "delta": float(attrs["delta"]),
        "dense_cutoff": int(_attr(attrs, "dense_cutoff", 1000)),
        "chain_restrict": bool(_attr(attrs, "chain_restrict", False)),
        "occ_cutoff": float(_attr(attrs, "occ_cutoff", 1e-6)),
        "truncation_threshold": truncation_threshold,
        "slaterWeightMin": float(_attr(attrs, "slater_min", 0.0)),
        "dN": dN,
        "sparse_green": bool(_attr(attrs, "sparse_green", True)),
        "gf_tol": None if gf_tol is None else float(gf_tol),
        "gf_real_tol": None if gf_real_tol is None else float(gf_real_tol),
    }


def _subsample(mesh, n):
    """``n`` evenly spaced points of ``mesh`` (``0`` -> None/axis off, ``None`` -> full mesh)."""
    if n == 0:
        return None
    if n is None or n >= len(mesh):
        return mesh
    return mesh[np.linspace(0, len(mesh) - 1, n).astype(int)]


def build_options(
    workload,
    truncation_threshold="archive",
    dN="archive",
    n_iw=None,
    n_w=None,
    gf_min_weight=None,
    gf_tol=None,
    gf_real_tol=None,
    gf_prune_tol=None,
    gf_first_shell_tol=None,
    cost_budget=None,
    gf_refine_rounds=None,
    gf_refine_tol=None,
    gf_refine_swap=None,
):
    """The ``(model, meshes, basis_options, solver_options)`` a replay of ``workload`` hands to ``calc_selfenergy``.

    Split out of :func:`run_selfenergy` so a driver can print exactly what it is about to solve before it
    starts (and diff that against the production run's option table). Every solver-relevant attribute the
    archive recorded is passed on (a recorded excitation budget is retired and reported as ``retired_attrs``);
    an attribute the archive does not record is left to the library default. Arguments as in
    :func:`run_selfenergy`; ``gf_min_weight=None`` takes the
    archive's value (``None`` when unrecorded).
    """
    from impurityModel.ed import atomic_physics
    from impurityModel.ed.lie_algebra import tensors_to_operator
    from impurityModel.ed.model import BasisOptions, ImpurityModel, Meshes, SolverOptions

    iw = _subsample(workload["iw_mesh"], n_iw)
    w = _subsample(workload["w_mesh"], n_w)
    dc = workload["dc"]
    model = ImpurityModel(
        h0=workload["h0"],
        dc=tensors_to_operator(np.asarray(dc, dtype=complex)).to_dict() if dc is not None else None,
        u4=atomic_physics.getUop_from_rspt_u4(workload["u4"]),
        impurity_orbitals=workload["impurity_orbitals"],
        rot_to_spherical=workload["rot_to_spherical"],
        bath_states=workload.get("bath_split"),
    )
    meshes = Meshes(iw=1j * iw if iw is not None else None, w=w, delta=workload["delta"])
    basis_kwargs = dict(
        nominal_occ=workload["nominal_occ"],
        mixed_valence=workload["mixed_valence"],
        dN=workload["dN"] if dN == "archive" else dN,
        truncation_threshold=(
            workload["truncation_threshold"] if truncation_threshold == "archive" else truncation_threshold
        ),
        chain_restrict=workload["chain_restrict"],
        occ_cutoff=workload["occ_cutoff"],
        slater_weight_min=workload["slaterWeightMin"],
        tau=workload["tau"],
    )
    # Only what the archive recorded: BasisOptions' own defaults (residual-PT2 tolerance) apply to a field it does
    # not carry, exactly as for a run that never set it.
    for key in ("e_pt2_tol", "de2_min", "interaction_merges_blocks"):
        if workload.get(key) is not None:
            basis_kwargs[key] = workload[key]
    if cost_budget is None:
        cost_budget = workload.get("cost_budget")  # the archive's, unless the caller names one
    if cost_budget is not None:
        basis_kwargs["cost_budget"] = cost_budget
    basis = BasisOptions(**basis_kwargs)
    solver_kwargs = dict(
        dense_cutoff=workload["dense_cutoff"],
        sparse_green=workload["sparse_green"],
        gf_min_weight=workload.get("gf_min_weight") if gf_min_weight is None else gf_min_weight,
        gf_tol=workload["gf_tol"] if gf_tol == "archive" else gf_tol,
        gf_real_tol=workload["gf_real_tol"] if gf_real_tol == "archive" else gf_real_tol,
    )
    for key in (
        "gf_prune_tol",
        "gf_first_shell_tol",
        "gf_pt2_tol",
        "gf_refine_rounds",
        "gf_refine_tol",
        "gf_refine_swap",
    ):
        if workload.get(key) is not None:
            solver_kwargs[key] = workload[key]
    # An explicit argument beats the archive's record (the freeze-replay rig sweeps these).
    if gf_prune_tol is not None:
        solver_kwargs["gf_prune_tol"] = gf_prune_tol
    if gf_first_shell_tol is not None:
        solver_kwargs["gf_first_shell_tol"] = gf_first_shell_tol
    for key, value in (
        ("gf_refine_rounds", gf_refine_rounds),
        ("gf_refine_tol", gf_refine_tol),
        ("gf_refine_swap", gf_refine_swap),
    ):
        if value is not None:
            solver_kwargs[key] = value
    return model, meshes, basis, SolverOptions(**solver_kwargs)


def run_selfenergy(
    workload,
    comm=None,
    truncation_threshold="archive",
    dN="archive",
    n_iw=None,
    n_w=None,
    verbosity=0,
    gf_min_weight=None,
    gf_tol=None,
    gf_real_tol=None,
    gf_prune_tol=None,
    gf_first_shell_tol=None,
    cost_budget=None,
    gf_refine_rounds=None,
    gf_refine_tol=None,
    gf_refine_swap=None,
):
    """Re-run ``calc_selfenergy`` on a loaded workload, with benchmark-friendly overrides.

    Parameters
    ----------
    workload : dict
        From :func:`load_workload`.
    truncation_threshold, dN
        ``"archive"`` keeps the recorded production setting; anything else overrides it
        (``dN`` bounds the excited-sector occupation window -- FCC Ni production runs
        record ``dN=None``, i.e. no window at all).
    n_iw, n_w : int, optional
        Subsample the Matsubara / real mesh to this many points (``0`` drops the axis
        entirely, ``None`` keeps the full mesh). Point counts scale the per-frequency
        method's wall time ~linearly, so benchmarks usually subsample; the per-point
        *memory* is mesh-size independent.
    gf_min_weight : float, optional
        ``SolverOptions.gf_min_weight``: drop thermal manifolds below this Boltzmann weight.
        ``None`` takes the archive's recorded value (``None``, keep every state, when unrecorded).
    gf_tol, gf_real_tol : float or ``"archive"``, optional
        The Lanczos convergence tolerances (``SolverOptions.gf_tol`` / ``gf_real_tol``). ``None``
        (default) leaves them to the knobs and defaults, as every earlier caller got;
        ``"archive"`` takes the recorded production value (the real-axis tolerance sets the Lanczos
        depth of a production run, so a faithful replay needs it).

    Returns
    -------
    dict
        The ``calc_selfenergy`` result dict (rank 0; empty-ish on other ranks).

    Notes
    -----
    The residual-PT2 tolerances and GF options the archive recorded are passed
    on (see :func:`build_options`); an archived excitation budget is retired and not replayed (the bounds are
    derived from the replay's own ground state), so a replay of an old archive can differ from the archived run.
    """
    model, meshes, basis, solver = build_options(
        workload,
        truncation_threshold=truncation_threshold,
        dN=dN,
        n_iw=n_iw,
        n_w=n_w,
        gf_min_weight=gf_min_weight,
        gf_tol=gf_tol,
        gf_real_tol=gf_real_tol,
        gf_prune_tol=gf_prune_tol,
        gf_first_shell_tol=gf_first_shell_tol,
        cost_budget=cost_budget,
        gf_refine_rounds=gf_refine_rounds,
        gf_refine_tol=gf_refine_tol,
        gf_refine_swap=gf_refine_swap,
    )
    from impurityModel.ed.memory_estimate import CapLedger

    return calc_selfenergy(
        model,
        meshes,
        basis,
        solver,
        comm=comm,
        verbosity=verbosity,
        cluster_label=workload["label"],
        cap_ledger=CapLedger(ceiling=workload.get("dc_cap")),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Store one iteration of a run as a benchmark workload.")
    parser.add_argument("archive", help="the run's impurityModel_data.h5")
    parser.add_argument("name", help="name of the workload: material and number of baths, for example nio_5")
    parser.add_argument("--cluster", help="cluster label (default: the first)")
    parser.add_argument("--iteration", type=int, help="iteration (default: the last)")
    parser.add_argument("--source", default="", help="one line that says which calculation this is")
    args = parser.parse_args(argv)
    path = store_workload(args.archive, args.name, args.cluster, args.iteration, args.source)
    print(f"{path}: {path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
