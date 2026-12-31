"""Turn a resolved input file into the arguments each driver actually takes.

This is the only module of the package that sits above the solver: it imports
:mod:`impurityModel.ed.model` and the calculation drivers, so everything else stays
importable from outside (notably from ``impurityModel_interface``).

It builds nothing itself. Every model is constructed through the existing single dispatch
point, :func:`impurityModel.ed.model.load_model`, or one of ``ImpurityModel``'s classmethods,
so the TOML front-end cannot drift from the argparse one in what it produces -- only in how
it is spelled.

The drivers do **not** take a uniform argument tuple, and pretending otherwise loses things:
``run_spectra`` takes no ``Meshes`` and no ``SolverOptions``, and
``calc_susceptibility_workflow`` takes its Matsubara count and eigenstate count as separate
scalars. So this returns a per-calculation bundle shaped like the driver it feeds.
"""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from impurityModel.ed import h0_format
from impurityModel.ed.atomic_physics import (
    direct_array_length,
    exchange_array_length,
    octahedral_level_structure,
)
from impurityModel.ed.cap_policy import parse_truncation_threshold
from impurityModel.ed.hamiltonian_io import cf_bath_blocks, cf_parameter_names
from impurityModel.ed.sector_ensemble import resolve_mixed_valence
from impurityModel.inputformat.reader import InputError, shell_name

__all__ = ["NO_ZEEMAN", "Built", "build", "deduce_bath_counts", "read_h0_header"]

#: What an omitted ``zeeman_splitting`` means: no field. Deliberately not the ``(0, 0, 1e-4)``
#: symmetry-breaking nudge the spectra command line has always applied, and not ``None``
#: either -- ``None`` selects each format's own default, which differs between the flat and
#: labelled readers, so an omitted key would apply a field on some inputs and not others. A
#: field is applied here only when the file asks for one.
NO_ZEEMAN = (0.0, 0.0, 0.0)


@dataclass
class Built:
    """Everything a driver needs, plus what had to be deduced to get there.

    Attributes
    ----------
    model : impurityModel.ed.model.ImpurityModel
        The impurity problem.
    basis : impurityModel.ed.model.BasisOptions
    solver : impurityModel.ed.model.SolverOptions
    spectra : list or None
        The spectrum requests (:class:`PESOptions`, :class:`XPSOptions`, :class:`NIXSOptions`,
        :class:`XASOptions`, :class:`RIXSOptions`, one per enabled technique) of a spectroscopy run.
    meshes : impurityModel.ed.model.Meshes or None
        Only for a self-energy or susceptibility run.
    extra : dict
        Driver-specific scalars that are not part of any option group (cluster label, output
        filename, Matsubara counts, eigenstate count).
    notes : list of str
        What was deduced rather than stated, and where from. Reported on rank 0, and written
        into the provenance record, so no deduction is silent.
    """

    model: Any
    basis: Any
    solver: Any
    spectra: Optional[Any] = None
    meshes: Optional[Any] = None
    extra: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def read_h0_header(resolved):
    """Parse the ``.h0`` header when the Hamiltonian is one, else return ``None``.

    Only the self-describing flat format carries a header. A legacy ``.pickle``/``.json``/
    ``.dat`` records no layout at all, which is why every count it needs must be written out
    by hand.
    """
    if resolved.hamiltonian_source != "file":
        return None
    path = resolved.tables["hamiltonian.file"]["path"]
    if not h0_format.is_h0_format(path):
        return None
    return h0_format.read_h0_file(path)


def _bath_indices(header):
    """Bath spin-orbital indices: everything the header does not call an impurity orbital."""
    impurity = {index for orbitals in header.impurity_orbitals.values() for index in orbitals}
    return [index for index in range(header.n_orb) if index not in impurity]


def _valence_from_onsite_energies(header, bath):
    """Classify bath orbitals by the sign of their on-site energy.

    Mirrors the rule :func:`impurityModel.ed.solver_basis.classify_bath_occupation` applies --
    below the Fermi level (``h[o, o] < 0``) is valence, i.e. initially occupied. Read straight
    off the operator's diagonal rather than by densifying, since only a count is wanted here;
    the self-energy path re-derives the authoritative split for itself regardless.
    """
    return [index for index in bath if np.real(header.h0.get(((index, "c"), (index, "a")), 0.0)) < 0.0]


def deduce_bath_counts(resolved, header, notes):
    """Fill in each shell's ``n_bath`` / ``n_valence_bath``, reporting how.

    The ladder, in order:

    1. The header names *which* shell it describes (``impurity_l``). That shell owns the
       stored bath; **every other shell gets zero**, because a shell the file does not
       describe has no fitted bath. For a core shell that is essentially always right -- every
       shipped run script passes ``--nBaths 0 <n>`` -- and it stays settable for the
       exceptional case where core bath states really are wanted.
    2. The valence/conduction split comes from the header's ``valence_bath`` /
       ``conduction_bath`` lists when present. A real hybridization fit is not necessarily a
       contiguous prefix, so the lists beat any positional assumption.
    3. When they are absent -- producers omit them for a non-star geometry, where each site is
       a Lanczos combination of star modes and the labels would mislead -- fall back to the
       on-site energy sign, and *say so*.

    An explicitly written count that disagrees with the deduction is an error, not an
    override: silently preferring one would make the file and the model disagree about the
    same number.
    """
    shells = resolved.shells
    valence_shell = next(shell for shell in shells if shell["role"] == "valence")

    if header is None:
        # No header to deduce from. The correlated shell's counts have to be written out --
        # a legacy labelled file, a crystal-field parametrisation and a bare matrix all record
        # no bath layout. Every OTHER shell still defaults to zero: a shell whose Hamiltonian
        # was never read has no fitted bath, which for a core shell is the normal case (every
        # shipped run script passes `--nBaths 0 <n>`). Writing a non-zero count stays possible
        # for the exceptional case where core bath states really are wanted.
        for shell in shells:
            if shell is valence_shell:
                for key in ("n_bath", "n_valence_bath"):
                    if shell.get(key) is None:
                        raise InputError(
                            f"[[shell]] {shell_name(shell)}: {key} is required here. "
                            f"[hamiltonian.{resolved.hamiltonian_source}] records no bath "
                            "layout, so there is nothing to deduce it from; only a "
                            "self-describing .h0 carries one."
                        )
                continue
            for key in ("n_bath", "n_valence_bath"):
                if shell.get(key) is None:
                    shell[key] = 0
            if shell["n_bath"] == 0:
                notes.append(
                    f'{shell_name(shell)} (role {shell["role"]}): no bath states -- no Hamiltonian '
                    "was read for this shell."
                )
        return

    bath = _bath_indices(header)
    # A spin-degenerate file lists spatial orbitals; the model has both spin copies of each.
    spin_copies = 2 if resolved.tables.get("hamiltonian.file", {}).get("spin") == "degenerate" else 1
    described = header.impurity_l if header.impurity_l is not None else valence_shell["l"]
    if header.impurity_l is None:
        notes.append(
            f"The .h0 header does not record impurity_l; assuming its {len(bath)} bath "
            f"orbitals belong to the valence shell ({shell_name(valence_shell)})."
        )

    if header.valence_bath is not None:
        valence = list(header.valence_bath)
        source = "the header's valence_bath list"
    else:
        valence = _valence_from_onsite_energies(header, bath)
        geometry = header.bath_geometry or "unrecorded"
        source = (
            f"the sign of the bath on-site energies (the header records no valence_bath, "
            f"which producers omit for a non-star geometry; this file records {geometry})"
        )

    for shell in shells:
        described_here = shell["l"] == described
        deduced = {
            "n_bath": spin_copies * len(bath) if described_here else 0,
            "n_valence_bath": spin_copies * len(valence) if described_here else 0,
        }
        for key, value in deduced.items():
            written = shell.get(key)
            if written is None:
                shell[key] = value
            elif written != value:
                raise InputError(
                    f"[[shell]] {shell_name(shell)}: {key} = {written}, but the .h0 file gives "
                    f"{value}. A written count that disagrees with the file is an error, not "
                    "an override -- remove it, or use a Hamiltonian that matches."
                )
        if described_here:
            notes.append(
                f"{shell_name(shell)}: {shell['n_bath']} bath orbitals from the .h0 header, "
                f"{shell['n_valence_bath']} of them valence, from {source}."
            )
        elif deduced["n_bath"] == 0 and shell.get("n_bath") == 0:
            notes.append(f"{shell_name(shell)}: no bath states (the .h0 file does not describe this shell).")


def check_header_agreement(resolved, header, notes):
    """Cross-check what the file *says* against what the header *guarantees*.

    A disagreement is an error, never an override. The alternative -- letting the written
    value win -- leaves the input file and the Hamiltonian describing different models while
    both look right, which is precisely the class of mistake a self-describing header exists
    to make impossible. This extends to every header key the three cross-checks already inside
    ``from_shells`` cover only a subset of.
    """
    table = resolved.tables.get("hamiltonian.file", {})

    if table.get("unit") is not None and header is None:
        raise InputError(
            "[hamiltonian.file].unit is only meaningful for a self-describing .h0, and nothing "
            "in the reader scales a legacy pickle/.dat/.json amplitude. Convert the file to "
            ".h0 (which records its own unit) rather than declaring one here."
        )
    if header is None:
        return

    declared_unit = table.get("unit")
    if declared_unit is not None and declared_unit != header.header.get("unit"):
        raise InputError(
            f"[hamiltonian.file].unit says {declared_unit!r} but the .h0 header says "
            f"{header.header.get('unit')!r}. The header wins and the disagreement is an error, "
            "never a silent override."
        )

    declared_soc = table.get("contains_soc")
    if declared_soc is not None and header.contains_soc is not None and declared_soc != header.contains_soc:
        raise InputError(
            f"[hamiltonian.file].contains_soc says {declared_soc} but the .h0 header says " f"{header.contains_soc}."
        )

    declared_reference = table.get("energy_reference")
    if declared_reference is not None and declared_reference != header.energy_reference:
        raise InputError(
            f"[hamiltonian.file].energy_reference says {declared_reference!r} but the header "
            f"says {header.energy_reference!r}."
        )
    if header.energy_reference != "fermi" and (
        resolved.dc_scheme not in ("none", "mlft") or resolved.calculation != "spectroscopy"
    ):
        raise InputError(
            f"The .h0 header records energy_reference = {header.energy_reference!r}, but this "
            "run needs a Fermi-referenced Hamiltonian: the bath valence/conduction split is "
            "taken from the sign of the on-site energies and the reference filling from "
            "mu_chem = 0, so an offset zero silently re-partitions the bath into a different "
            "model rather than shifting the same one."
        )

    valence_shell = next(shell for shell in resolved.shells if shell["role"] == "valence")
    if header.impurity_l is not None and header.impurity_l != valence_shell["l"]:
        raise InputError(
            f"The .h0 header describes an l={header.impurity_l} shell, but the [[shell]] with "
            f'role = "valence" is l={valence_shell["l"]}.'
        )
    if header.fermi_energy is not None:
        notes.append(f"Hamiltonian is referenced to a Fermi level of {header.fermi_energy:.6g} eV.")
    if header.producer:
        notes.append(f"Hamiltonian written by {header.producer}.")


def _mesh_array(mesh):
    """Materialise a normalised mesh declaration as a numpy array."""
    if mesh["kind"] == "uniform":
        return np.linspace(mesh["min"], mesh["max"], mesh["n"])
    if mesh["kind"] == "values":
        return np.asarray(mesh["values"], dtype=float)
    return np.loadtxt(mesh["file"]).reshape(-1)


def _matrix_array(spec, size=None):
    """Materialise a normalised matrix declaration as a complex numpy array."""
    kind = spec["kind"]
    if kind == "dense":
        real = np.asarray(spec["real"], dtype=float)
        imag = np.zeros_like(real) if spec["imag"] is None else np.asarray(spec["imag"], dtype=float)
        return real + 1j * imag
    if kind == "identity":
        if size is None:
            raise InputError("identity = true needs a size, which this position does not imply")
        return np.eye(size, dtype=complex)
    if kind == "diagonal":
        return np.diag(np.asarray(spec["diagonal"], dtype=complex))
    if kind == "scalar":
        if size is None:
            raise InputError("scalar needs a size, which this position does not imply")
        return spec["scalar"] * np.eye(size, dtype=complex)
    path = spec["path"]
    if str(path).endswith(".npy"):
        return np.asarray(np.load(path), dtype=complex)
    raw = np.loadtxt(path)
    if spec.get("columns") == "re im" and raw.ndim == 2 and raw.shape[1] == 2:
        flat = raw[:, 0] + 1j * raw[:, 1]
        side = round(np.sqrt(flat.size))
        return flat.reshape(side, side)
    return np.asarray(raw, dtype=complex)


def _slater_arrays(resolved, core_l, valence_l):
    """Slater-Condon arrays, with the lengths their angular momenta imply.

    The expected lengths are ``slater_condon_Uop``'s own contract (``2*l+1`` for a same-shell
    F; :func:`atomic_physics.direct_array_length` and
    :func:`atomic_physics.exchange_array_length` for the core-valence pair), derived here from
    the declared shells rather than restated in the file -- so a mismatch is caught with a
    message naming both numbers instead of surfacing as an assertion deep inside the Coulomb
    assembly. The exchange length is ``l_v + l_c + 1``, which equals the historical
    ``2*l_c + 2`` at every dipole-allowed edge and is larger only for a pair the roles allow
    but a transition operator would not.
    """
    if resolved.interaction_kind == "slater":
        table = resolved.tables["interaction.slater"]
    elif "interaction.core" in resolved.tables:
        # A model valence interaction with Slater-Condon core integrals: same lengths, no F_vv.
        table = dict(resolved.tables["interaction.core"], F_vv=None)
    else:
        return None
    expected = {"F_vv": 2 * valence_l + 1}
    if core_l is not None:
        expected.update(
            {
                "F_cc": 2 * core_l + 1,
                "F_cv": direct_array_length(valence_l, core_l),
                "G_cv": exchange_array_length(valence_l, core_l),
            }
        )
    for name, length in expected.items():
        value = table.get(name)
        if value is None:
            continue
        if len(value) != length:
            raise InputError(
                f"[interaction.slater].{name} has {len(value)} entries, but an "
                f"l_core={core_l} / l_valence={valence_l} pair needs {length}."
            )
    return table


def _interaction_u4(resolved, valence):
    """The valence shell's Coulomb tensor, compiled from whichever ``[interaction.*]`` is declared.

    Every interaction form ends up as the one dense RSPt-convention tensor over the valence
    shell's ``2 * n_orbitals`` spin-orbitals (spin-major, down first) that
    :meth:`ImpurityModel.from_solver_matrix` takes -- there is no second route into the
    operator. ``None`` for ``[interaction.none]``. The tensor is checked for Hermiticity here,
    because a non-Hermitian one makes every eigen-solve meaningless without failing anywhere.
    """
    from impurityModel.ed import interaction_models as im
    from impurityModel.ed.model import atomic_u4

    kind = resolved.interaction_kind
    if kind == "none":
        return None
    n = valence["n_orbitals"]
    if kind == "slater":
        return atomic_u4(valence["l"], resolved.tables["interaction.slater"]["F_vv"])
    table = resolved.tables[f"interaction.{kind}"]
    try:
        if kind == "kanamori":
            u4 = im.kanamori_u4(n, table["U"], J=table["J"], U_prime=table["U_prime"], J_pair=table["J_pair"])
        elif kind == "density_density":
            u_opp = np.asarray(table["U_opposite_spin"])
            if u_opp.shape != (n, n):
                raise ValueError(
                    f"U_opposite_spin must be {n}x{n} for {n} orbitals, got {u_opp.shape[0]}x{u_opp.shape[0]}."
                )
            u4 = im.density_density_u4(u_opp, table["U_same_spin"])
        elif kind == "terms":
            u4 = im.terms_u4(
                n,
                spatial=table["spatial"] or (),
                spin_orbital=table["spin_orbital"] or (),
                complete_symmetries=table["complete_symmetries"],
            )
        else:  # u4_file
            factor = h0_format.ENERGY_UNITS[resolved.tables["units"]["energy"]]
            raw = np.asarray(np.load(table["path"]), dtype=complex) * factor
            if table["index_space"] == "spatial":
                if raw.shape != (n,) * 4:
                    raise ValueError(f"a spatial tensor for {n} orbitals has shape {(n,) * 4}, got {raw.shape}.")
                u4 = im.spatial_to_spin_u4(raw)
            else:
                u4 = raw
        if table.get("orbital_basis") == "real_cubic":
            u4 = im.cubic_to_spherical_u4(u4, valence["l"])
        return im.validate_u4(u4, 2 * n)
    except ValueError as exc:
        raise InputError(f"[interaction.{kind}]: {exc}") from None


#: Interaction kinds built from spatial matrix elements, whose spin expansion places spin down
#: first in each half of the impurity block.
_SPATIAL_FORMS = ("kanamori", "density_density", "terms")


def _check_spin_layout(resolved, header):
    """A spatial interaction on an explicit-spin Hamiltonian assumes the file's spin layout.

    The expansion puts spin-orbital ``s*n + p`` at spatial orbital ``p``, spin ``s`` (down first),
    which is the file's own layout only when its header guarantees ``spin_ordering: down_first``
    and a single impurity group. Same guard as the xi / h_field dressing, for the same reason:
    guessing wrong silently builds a different interaction.
    """
    kind = resolved.interaction_kind
    table = resolved.tables.get(f"interaction.{kind}", {})
    spatial = kind in _SPATIAL_FORMS or (kind == "u4_file" and table.get("index_space") == "spatial")
    if not spatial or header is None:
        return
    if resolved.tables["hamiltonian.file"]["spin"] == "degenerate":
        return
    if header.spin_ordering != "down_first" or len(header.impurity_orbitals) != 1:
        raise InputError(
            f"[interaction.{kind}] is written in spatial orbitals and expanded over spin as "
            "[all orbitals spin down, all orbitals spin up], but the .h0 header "
            + (
                f"declares spin_ordering = {header.spin_ordering!r}"
                if header.spin_ordering != "down_first"
                else "declares more than one impurity group"
            )
            + ", so that is not guaranteed to be the file's layout. Use the spin_orbital form, "
            "or a file with spin_ordering = 'down_first' and one impurity group."
        )


def _opt_tuple(values):
    """``tuple(values)``, but keep ``None`` as ``None`` rather than inventing a length."""
    return None if values is None else tuple(values)


def _model_from_matrix_source(resolved, source, valence, core):
    """``[hamiltonian.blocks]`` / ``[hamiltonian.matrix]``: the one-particle matrix as written,
    plus the declared interaction.

    The Slater interaction is the single-shell atomic tensor, on the same (l, s, m) impurity
    layout the ``.h0`` path assumes with an identity ``rot_to_spherical``. It used to be
    computed by the caller and then never passed, so an ``[interaction.slater]`` table built a
    non-interacting model without a word. SOC and a Zeeman field are one-body terms on that
    basis too, but a bare matrix does not state its basis, so a non-zero value is refused rather
    than applied to orbitals it might not describe -- or, as before, silently dropped.
    """
    from impurityModel.ed.model import ImpurityModel

    if core is not None:
        raise InputError(
            f"A {resolved.calculation} run builds a single correlated shell, but a "
            f'[[shell]] with role = "core" is declared.'
        )
    for key in ("soc", "zeeman_splitting"):
        value = valence.get(key)
        if value is not None and np.any(np.asarray(value, dtype=float) != 0):
            raise InputError(
                f"[[shell]] {shell_name(valence)}: `{key}` is a one-body term on the (l, s, m) basis, and "
                f"[hamiltonian.{source}] does not say what basis its matrix is in, so it cannot be "
                "placed. It is not dropped either: fold it into the matrix instead."
            )

    if source == "blocks":
        table = resolved.tables["hamiltonian.blocks"]
        h_imp = _matrix_array(table["h_imp"])
        n_imp = h_imp.shape[0]
    else:
        table = resolved.tables["hamiltonian.matrix"]
        n_imp = table["n_impurity_orbitals"]
    expected = 2 * valence["n_orbitals"]
    if n_imp != expected:
        raise InputError(
            f"[hamiltonian.{source}]'s impurity block is {n_imp}x{n_imp}, but the "
            f"{shell_name(valence)} valence shell has {expected} impurity spin-orbitals."
        )

    u4 = _interaction_u4(resolved, valence)
    rot = np.eye(n_imp, dtype=complex)
    if source == "blocks":
        return ImpurityModel.from_blocks(
            h_imp, _matrix_array(table["v"]), _matrix_array(table["h_bath"]), u4=u4, rot_to_spherical=rot
        )
    return ImpurityModel.from_solver_matrix(_matrix_array(table["h"]), n_imp, u4=u4, rot_to_spherical=rot)


def _build_model(resolved, header, notes, rank, verbose):
    """Construct the ImpurityModel through the existing dispatch points, never around them."""
    from impurityModel.ed.archive import load_selfenergy_archive
    from impurityModel.ed.model import load_model
    from impurityModel.ed.spectroscopy import build_spectra_model

    source = resolved.hamiltonian_source
    if source == "archive":
        table = resolved.tables["hamiltonian.archive"]
        model, meshes, basis, solver, cluster = load_selfenergy_archive(
            table["path"], cluster=table["cluster"], iteration=table["iteration"]
        )
        notes.append(f"Model, meshes and recorded options taken from the archive (cluster {cluster!r}).")
        return model, {"archive": (meshes, basis, solver, cluster)}

    shells = resolved.shells
    valence = next(shell for shell in shells if shell["role"] == "valence")
    core = next((shell for shell in shells if shell["role"] == "core"), None)
    slater = _slater_arrays(resolved, None if core is None else core["l"], valence["l"])

    if resolved.calculation == "spectroscopy" and source not in ("file", "crystal_field"):
        # Ahead of the blocks/matrix branch below, which returns early: behind it, this guard
        # was unreachable for exactly the two sources it names.
        raise InputError(
            f"[hamiltonian.{source}] cannot drive a spectroscopy run: the multi-shell "
            "interacting assembly reads a file or a crystal-field parametrisation."
        )

    if source in ("blocks", "matrix"):
        return _model_from_matrix_source(resolved, source, valence, core), {}

    if resolved.calculation == "spectroscopy":
        if source == "crystal_field":
            # The octahedral parametrisation follows the valence shell's own O_h level
            # structure, so which keys are required is decided here, where l and the bath
            # counts are known, rather than by the schema. l >= 4 has no such structure (from
            # l = 5 an irrep repeats and the point group no longer fixes the basis), and a
            # partially-filled bath block is refused rather than silently halved --
            # `cf_bath_blocks` says so in both cases.
            #
            # A bath block that is absent drops its keys instead of demanding values nothing
            # reads: with no bath at all this is the Hubbard-I approximation, which needs only
            # the impurity level and its splittings.
            try:
                blocks = cf_bath_blocks(
                    {valence["l"]: valence["n_bath"]}, {valence["l"]: valence["n_valence_bath"]}, valence["l"]
                )
                required = set(cf_parameter_names(valence["l"], blocks))
            except ValueError as exc:
                raise InputError(f"[hamiltonian.crystal_field]: {exc}") from None
            # Handed over as a mapping rather than written to a .json, so every parameter
            # comes from the input file. The .json reader fills an absent d-shell key from a
            # hard-coded Ni-in-NiO value, which is how the shipped CoO/FeO/MnO files -- which
            # set six of ten -- silently ran with Ni's conduction bath. Since the schema has
            # to declare the union over every shell, that guarantee is re-established here.
            table = {
                name: value for name, value in resolved.tables["hamiltonian.crystal_field"].items() if value is not None
            }
            basis_choice = table.pop("bath_state_basis")
            # Three cases, and they are not the same kind of wrong. A missing required key is
            # an error. A key belonging to a bath block this model does not have is inert --
            # the shipped NiO/CoO/FeO/MnO files all set `*_con_*` while asking for no
            # conduction bath, and those values have never done anything -- so it is reported
            # rather than refused. A key that is not this shell's at all (`e_delta6_imp` on a
            # d shell, `e_val_eg` on an f shell) is a description of a different shell.
            for_this_shell = set(cf_parameter_names(valence["l"]))
            missing = sorted(required - set(table))
            inert = sorted((set(table) & for_this_shell) - required)
            wrong = sorted(set(table) - for_this_shell)
            if missing or wrong:
                raise InputError(
                    f"[hamiltonian.crystal_field] describes the l={valence['l']} valence shell, "
                    f"whose octahedral levels are "
                    f"{', '.join(irrep for irrep, _, _ in octahedral_level_structure(valence['l']))}. "
                    + (f"Missing: {', '.join(missing)}. " if missing else "")
                    + (f"Not a key for this shell: {', '.join(wrong)}. " if wrong else "")
                    + f"Required: {', '.join(cf_parameter_names(valence['l'], blocks))}."
                )
            if inert:
                absent = " and ".join(name for name, present in zip(("valence", "conduction"), blocks) if not present)
                notes.append(
                    f"Ignored, because this model has no {absent} bath: {', '.join(inert)}. "
                    f"n_bath = {valence['n_bath']} and n_valence_bath = {valence['n_valence_bath']} "
                    f"leave the {absent} block empty."
                )
            h0_source = table
            notes.append(
                f"Crystal-field Hamiltonian built from all {len(required)} parameters in this "
                f"file (bath states in the {basis_choice} basis)."
            )
        else:
            h0_source = resolved.tables["hamiltonian.file"]["path"]
        # Core first, then valence -- the c2i index layout get_hamiltonian_operator assumes,
        # and the order the equivalent command line spells as `--ls 1 2`. Which shell plays
        # which role travels separately, as core_l/valence_l, so this ordering can never
        # decide the physics.
        ordered = [shell for shell in (core, valence) if shell is not None]
        if resolved.interaction_kind == "none":
            raise InputError(
                "A spectroscopy run needs an interaction: [interaction.none] would leave the core "
                "hole without its Coulomb attraction. Give [interaction.slater] or a model form."
            )
        valence_u4 = None
        if resolved.interaction_kind != "slater":
            valence_u4 = _interaction_u4(resolved, valence)
            if slater is None:
                slater = {"F_vv": None, "F_cc": None, "F_cv": None, "G_cv": None}
        # An omitted core-valence array stays None. A zero-filled placeholder would have to
        # pick a length, and every length is an l_core assertion -- (0, 0, 0) says l_core = 1,
        # which is a silent lie for any edge but L2,3.
        return (
            build_spectra_model(
                h0_source,
                tuple(shell["l"] for shell in ordered),
                tuple(shell["n_bath"] for shell in ordered),
                tuple(shell["n_valence_bath"] for shell in ordered),
                tuple(shell["nominal_occupation"] for shell in ordered),
                _opt_tuple(slater["F_vv"]),
                _opt_tuple(slater["F_cc"]),
                _opt_tuple(slater["F_cv"]),
                _opt_tuple(slater["G_cv"]),
                core["soc"] if core is not None else 0.0,
                valence["soc"],
                resolved.tables.get("double_counting.mlft", {}).get("c", 0.0),
                tuple(valence["zeeman_splitting"] or NO_ZEEMAN),
                rank=rank,
                verbose=verbose,
                valence_l=valence["l"],
                core_l=None if core is None else core["l"],
                valence_u4=valence_u4,
            ),
            {},
        )

    if core is not None:
        raise InputError(
            f"A {resolved.calculation} run builds a single correlated shell, but a "
            f'[[shell]] with role = "core" is declared.'
        )
    zeeman = valence["zeeman_splitting"]
    file_table = resolved.tables["hamiltonian.file"]
    spin_degenerate = file_table["spin"] == "degenerate"
    if spin_degenerate and not h0_format.is_h0_format(file_table["path"]):
        raise InputError(
            '[hamiltonian.file].spin = "degenerate" needs a self-describing .h0 file: only its '
            "header says which orbitals are the impurity, and doubling a file whose layout is "
            "guessed would build a different model."
        )
    if not spin_degenerate and header is not None and header.n_imp % 2:
        raise InputError(
            f"The .h0 impurity block holds {header.n_imp} orbitals, an odd number, so they cannot be "
            "spin-orbitals in pairs. If the file is a spinless model Hamiltonian, set "
            '[hamiltonian.file].spin = "degenerate" to copy each orbital to both spins.'
        )
    _check_spin_layout(resolved, header)
    model_interaction = resolved.interaction_kind not in ("slater", "none")
    return (
        load_model(
            file_table["path"],
            l=valence["l"],
            n_baths=valence["n_bath"],
            slater=None if slater is None else slater["F_vv"],
            u4=_interaction_u4(resolved, valence) if model_interaction else None,
            spin_degenerate=spin_degenerate,
            xi=valence["soc"],
            # An explicit zero, never None. None would select each format's own hidden
            # default, which for the labelled formats is a symmetry-breaking nudge -- so
            # omitting the key would silently apply a field on some formats and not others.
            # In this format, omitting it means no field, on every path.
            h_field=tuple(zeeman or NO_ZEEMAN),
            n_val_baths=valence["n_valence_bath"],
            allow_noninteracting=resolved.interaction_kind == "none",
            rank=rank,
            verbose=verbose,
        ),
        {},
    )


def _build_basis(resolved):
    from impurityModel.ed.model import BasisOptions

    table = resolved.tables["many_body_basis"]
    shells = resolved.shells
    valence = next(shell for shell in shells if shell["role"] == "valence")

    if resolved.calculation == "spectroscopy":
        nominal = OrderedDict((shell["l"], shell["nominal_occupation"]) for shell in shells)
    else:
        # The key only labels the one correlated shell (the solver redistributes the total over
        # its own groups); a model shell has no l, so it is labelled 0.
        key = valence["l"] if valence["l"] is not None else 0
        nominal = {key: valence["nominal_occupation"]}

    mixed = table["mixed_valence"]
    # Every driver forms the ensemble now; a malformed value is an input error here, on every rank, before any solve.
    resolve_mixed_valence(mixed, driver_default="on")

    if table["cost_budget"] is not None and not table["cost_budget"] > 0:
        raise InputError(f"[many_body_basis] cost_budget: must be > 0, got {table['cost_budget']}")
    return BasisOptions(
        nominal_occ=nominal, tau=resolved.tables["temperature"]["tau"], **_option_values(table, "basis")
    )


def _option_values(table, group, only=None):
    """The registered options of ``group`` ("basis" or "solver") in ``table``, as keywords of the option class;
    ``only``: a collection of names to restrict it to."""
    from impurityModel.ed.options import OPTION_SPECS

    values = {}
    for spec in OPTION_SPECS:
        if spec.group != group or not spec.in_input or (only is not None and spec.name not in only):
            continue
        value = table[spec.name]
        if spec.kind == "cap":
            # One vocabulary with the RSPt solver line: "auto" -> None (sized where the memory is known),
            # "unlimited"/"inf"/"none" -> infinity, a count -> itself (final).
            value = parse_truncation_threshold(value)
        elif spec.name == "e_pt2_tol":
            value = _positive_e_pt2_tol(value, "many_body_basis")
        values[spec.name] = value
    return values


def _recorded_with_overrides(resolved, basis, solver, meshes):
    """What an archive recorded, with what the file writes itself in its place."""
    written = resolved.provided
    try:
        basis = replace(
            basis, **_option_values(resolved.tables["many_body_basis"], "basis", written.get("many_body_basis", ()))
        )
        solver = replace(solver, **_option_values(resolved.tables["solver"], "solver", written.get("solver", ())))
    except ValueError as error:
        raise InputError(f"[many_body_basis] / [solver] together with the archive's options: {error}") from error
    if resolved.calculation == "susceptibility":
        # Its own meshes, always: the archive's Matsubara mesh is fermionic.
        return basis, solver, _build_meshes(resolved)
    real_axis = resolved.tables["selfenergy.real_axis"]
    wrote = written.get("selfenergy.real_axis", ())
    if "mesh" in wrote:
        meshes = replace(meshes, w=_mesh_array(real_axis["mesh"]))
    if not real_axis["enabled"]:
        meshes = replace(meshes, w=None)
    if "broadening" in wrote:
        meshes = replace(meshes, delta=real_axis["broadening"])
    if written.get("selfenergy.matsubara"):
        table = resolved.tables["selfenergy.matsubara"]
        n_points = table["n_points"] if table["enabled"] else 0
        meshes = replace(meshes, iw=_fermionic_matsubara(basis.tau, n_points) if n_points else None)
    if meshes.w is None and meshes.iw is None:
        raise InputError("[selfenergy]: neither the archive nor this file asks for a frequency mesh.")
    return basis, solver, meshes


def _positive_e_pt2_tol(value, where):
    """A zero tolerance would admit every reachable determinant -- not a tight setting but an
    unbounded expansion -- so the schema's ``minimum=0`` is not enough here."""
    if value is not None and value == 0:
        raise InputError(f"[{where}].e_pt2_tol: must be positive, got 0")
    return value


def _build_solver(resolved):
    from impurityModel.ed.model import SolverOptions

    try:
        return SolverOptions(**_option_values(resolved.tables["solver"], "solver"))
    except ValueError as error:
        # A combination the options refuse (a threshold without the policy it belongs to) is a mistake in
        # the file: say where, not a traceback.
        raise InputError(f"[solver]: {error}") from error


def _build_spectra_requests(resolved):
    """The per-technique option objects a ``[spectroscopy]`` input asks for, in execution order.

    One object per enabled technique (PES, XPS, NIXS, XAS, RIXS), each carrying its own mesh and
    broadening; the same objects :func:`impurityModel.ed.spectroscopy.calc_spectroscopy` takes.
    Reads only the ``spectroscopy*`` tables and the valence shell, so
    :func:`load_spectroscopy_requests` can call it without a Hamiltonian.
    """
    from impurityModel.ed.options import NIXSOptions, PESOptions, RIXSOptions, XASOptions, XPSOptions

    table = resolved.tables["spectroscopy"]
    rixs = resolved.tables["spectroscopy.rixs"]
    nixs = resolved.tables["spectroscopy.nixs"]
    valence = next(shell for shell in resolved.shells if shell["role"] == "valence")
    w = _mesh_array(table["w"])
    delta = table["core_hole_broadening"]

    requests = []
    if resolved.tables["spectroscopy.pes"]["enabled"]:
        requests.append(PESOptions(w=w, delta=delta))
    if resolved.tables["spectroscopy.xps"]["enabled"]:
        requests.append(XPSOptions(w=w, delta=delta))
    if nixs["enabled"]:
        mesh, values = np.loadtxt(nixs["radial_file"]).T
        requests.append(
            NIXSOptions(
                w_loss=_mesh_array(table["w_loss"]),
                delta=nixs["broadening"],
                qs=None if not nixs["q"] else [np.asarray(q, dtype=float) for q in nixs["q"]],
                # NIXS is a valence probe: absent, both angular momenta are the valence shell's.
                l_final=valence["l"] if nixs["l_final"] is None else nixs["l_final"],
                l_initial=valence["l"] if nixs["l_initial"] is None else nixs["l_initial"],
                radial=(mesh, values, np.copy(values)),
            )
        )
    if resolved.tables["spectroscopy.xas"]["enabled"]:
        requests.append(XASOptions(w=w, delta=delta))
    if rixs["enabled"]:
        requests.append(
            RIXSOptions(
                w_in=_mesh_array(rixs["w_in"]),
                w_loss=_mesh_array(table["w_loss"]),
                delta_intermediate=delta,
                delta_final=rixs["final_state_broadening"],
                adaptive_tol=rixs["adaptive_tol"],
            )
        )
    return requests


def load_spectroscopy_requests(path, comm=None):
    """The spectrum requests of an ``impurityModel.toml`` with a ``[spectroscopy]`` calculation.

    For a caller that supplies the model itself (the RSPt interface) and wants only the technique
    settings -- meshes, broadenings, which spectra -- from the file. The file is validated as a
    whole, exactly as ``impurityModel run`` does, but no Hamiltonian is assembled and no
    ground state is solved.

    Parameters
    ----------
    path : str or pathlib.Path
    comm : MPI communicator, optional
        Rank 0 parses and broadcasts; an error is raised on every rank.

    Returns
    -------
    list
        One option object per enabled technique, ready for
        :func:`impurityModel.ed.spectroscopy.calc_spectroscopy`.
    """
    from impurityModel.inputformat.reader import InputError, load_input

    resolved = load_input(path, comm)
    if resolved.calculation != "spectroscopy":
        raise InputError(f"{path}: calculation is {resolved.calculation!r}, not 'spectroscopy'")
    return _build_spectra_requests(resolved)


def _fermionic_matsubara(tau, n_points):
    """``i*nu_n`` with ``nu_n = (2n+1)*pi*tau`` -- already multiplied by i, as Meshes.iw wants."""
    return 1j * (2 * np.arange(n_points) + 1) * np.pi * tau


def _build_meshes(resolved):
    """Meshes for the self-energy path.

    The susceptibility path deliberately does not go through here: its Matsubara mesh is
    bosonic, real-valued, includes ``nu = 0`` (the Van Vleck term) and is not carried in
    ``Meshes`` at all, so folding both into one object would quietly drop that point.
    """
    from impurityModel.ed.model import Meshes

    prefix = resolved.calculation
    real_axis = resolved.tables[f"{prefix}.real_axis"]
    w = _mesh_array(real_axis["mesh"]) if real_axis["enabled"] else None

    iw = None
    if prefix == "selfenergy":
        matsubara = resolved.tables["selfenergy.matsubara"]
        if matsubara["enabled"] and matsubara["n_points"] > 0:
            iw = _fermionic_matsubara(resolved.tables["temperature"]["tau"], matsubara["n_points"])
    if w is None and iw is None:
        raise InputError(
            f"[{prefix}]: both the real axis and the Matsubara output are disabled, so there " "is nothing to compute."
        )
    return Meshes(iw=iw, w=w, delta=real_axis["broadening"])


def apply_double_counting(resolved, model, basis, solver, notes, comm, verbosity, restart=None):
    """Compute the double counting and attach it to the model.

    A ``restart`` (:class:`impurityModel.ed.restart.RestartFolder`) supplies the result of a search an earlier,
    stopped run of the same calculation finished.

    ``mlft`` never reaches here: it is a scalar folded into ``h0`` by the spectroscopy model
    builder with a ``+`` sign, not a matrix that gets subtracted, and the reader refuses it on
    any other calculation.

    The searching schemes cost one full collective ground-state solve per trial shift -- a
    dozen or more -- and every one of their collectives runs on ``comm``. So this is entered
    unconditionally on every rank of ``comm``: never behind a rank-local test, and any decision
    about the outcome comes from a broadcast value.
    """
    from impurityModel.ed import dc_static
    from impurityModel.ed.lie_algebra import tensors_to_operator
    from impurityModel.ed.restart import facts_of

    # `build` takes comm=None for a run without MPI: the static schemes then print as rank 0.
    rank = 0 if comm is None else comm.rank
    scheme = resolved.dc_scheme
    if scheme in ("none", "mlft"):
        return model

    table = resolved.tables[f"double_counting.{scheme}"]
    tau = resolved.tables["temperature"]["tau"]

    if scheme in ("fll", "amf", "nominal", "sigma_inf"):
        if scheme == "fll":
            matrix = dc_static.fll_dc(model, rank=rank, tau=tau, u=table["u"], j=table["j"])
        elif scheme == "amf":
            matrix = dc_static.amf_dc(model, rank=rank, tau=tau)
        elif scheme == "sigma_inf":
            matrix = dc_static.sigma_inf_dc(model, rank=rank, tau=tau)
        else:
            nominal = sum(shell["nominal_occupation"] for shell in resolved.shells if shell["role"] == "valence")
            matrix = dc_static.nominal_dc(model, nominal, rank=rank, u=table["u"], j=table["j"])
        notes.append(f"Double counting from the {scheme} scheme (no ground-state solve).")
        return replace(model, dc=tensors_to_operator(np.asarray(matrix, dtype=complex)).to_dict())

    def search():
        return _search_double_counting(scheme, table, model, basis, solver, comm, verbosity)

    def facts():
        return facts_of(model, basis, dense_cutoff=solver.dense_cutoff, scheme=scheme, **{"double counting": table})

    dc, found = search() if restart is None else restart.double_counting(facts, search)
    notes.extend(found)
    return replace(model, dc=dc)


def _search_double_counting(scheme, table, model, basis, solver, comm, verbosity):
    """The searching schemes: ``(dc, notes)``, the double counting as ``model.dc`` holds it and what to tell the user.

    Collective on ``comm`` (see :func:`apply_double_counting`)."""
    from impurityModel.ed import dc_gap, dc_occupation, dc_peak
    from impurityModel.ed.dc_search import DoubleCountingUnreachable
    from impurityModel.ed.lie_algebra import tensors_to_operator

    search = {
        "fixed_occupation": dc_occupation.fixed_occupation_dc,
        "fixed_peak": dc_peak.fixed_peak_dc,
        "fixed_gap": dc_gap.fixed_gap_dc,
    }[scheme]
    target = {
        "fixed_occupation": {"occupation": table.get("occupation")},
        "fixed_peak": {"peak_position": table.get("peak_position")},
        "fixed_gap": {"offset": table.get("offset")},
    }[scheme]
    target["allow_memory_bound"] = table["allow_memory_bound"]
    if scheme == "fixed_occupation":
        target.update(occ_tol=table["occ_tol"], initial_step=table["initial_step"], max_shift=table["max_shift"])
    else:
        # fixed_gap and fixed_peak only: their residual is a difference of sector energies, each
        # `min(es)`, solved for the lowest state alone.
        #
        # e_pt2_tol / de2_min: how the sector solves converge. `fixed_occupation` takes
        # [many_body_basis]'s values through `basis` and no override (it solves on the production
        # ground-state path), matching the RSPt double-counting line. None inherits.
        target.update(
            e_pt2_tol=_positive_e_pt2_tol(table["e_pt2_tol"], f"double_counting.{scheme}"),
            de2_min=table["de2_min"],
        )

    guess = table["guess"]
    seeded = model if guess == 0.0 else replace(model, dc=_uniform_dc(model, guess))
    from mpi4py import MPI

    search_comm = MPI.COMM_SELF if comm is None else comm  # what "no communicator" means one layer down
    try:
        matrix = search(seeded, basis, solver, comm=search_comm, verbosity=verbosity, **target)
    except DoubleCountingUnreachable:
        if table["on_unreachable"] != "keep_guess":
            raise
        note = (
            f"The {scheme} target has no solution (a plateau, or a target the observable steps "
            "across at a charge-sector boundary -- the expected outcome for a charge-transfer "
            'insulator). Keeping the guess, as on_unreachable = "keep_guess" asked.'
        )
        return seeded.dc, [note]
    notes = []

    damping = table["damping"]
    if damping != 1.0:
        previous = np.asarray(_dense_dc(seeded, matrix.shape[0]), dtype=complex)
        matrix = previous + damping * (np.asarray(matrix) - previous)
        notes.append(f"Double counting damped by {damping} against the guess.")
    notes.append(f"Double counting from the {scheme} search.")
    return tensors_to_operator(np.asarray(matrix, dtype=complex)).to_dict(), notes


def _uniform_dc(model, value):
    """``value * identity`` on the impurity block, in the operator form ``model.dc`` holds."""
    from impurityModel.ed.lie_algebra import tensors_to_operator

    n_imp = len(model.impurity_indices)
    return tensors_to_operator(value * np.eye(n_imp, dtype=complex)).to_dict()


def _dense_dc(model, n_imp):
    """Dense impurity-block view of ``model.dc`` (zeros when there is none)."""
    dense = np.zeros((n_imp, n_imp), dtype=complex)
    for (created, annihilated), value in (model.dc or {}).items():
        i, j = created[0], annihilated[0]
        if i < n_imp and j < n_imp:
            dense[i, j] = value
    return dense


def build(resolved, comm=None, verbosity=0, restart=None):
    """Turn a resolved input file into everything its driver needs.

    Parameters
    ----------
    resolved : impurityModel.inputformat.reader.ResolvedInput
    comm : MPI communicator, optional
    verbosity : int, optional
    restart : impurityModel.ed.restart.RestartFolder, optional
        Keeps the result of a double-counting search in case the run is stopped.

    Returns
    -------
    Built
    """
    rank = 0 if comm is None else comm.rank
    notes = list(resolved.warnings)

    header = read_h0_header(resolved)
    if resolved.hamiltonian_source != "archive":
        check_header_agreement(resolved, header, notes)
        deduce_bath_counts(resolved, header, notes)

    model, archived = _build_model(resolved, header, notes, rank, verbosity > 0)

    if archived:
        meshes, basis, solver, cluster = archived["archive"]
        basis, solver, meshes = _recorded_with_overrides(resolved, basis, solver, meshes)
        extra = {} if "cluster" in resolved.provided[resolved.calculation] else {"cluster_label": cluster}
    else:
        basis = _build_basis(resolved)
        solver = _build_solver(resolved)
        meshes = None
        extra = {}

    spectra_requests = None
    if resolved.calculation == "spectroscopy":
        spectra_requests = _build_spectra_requests(resolved)
        extra["auto_block_structure"] = resolved.tables["solver"]["auto_block_structure"]
        extra.setdefault("cluster_label", resolved.tables["spectroscopy"]["cluster"])
        extra["output"] = resolved.tables["spectroscopy"]["output"]
    else:
        if meshes is None:
            meshes = _build_meshes(resolved)
        extra.setdefault("cluster_label", resolved.tables[resolved.calculation]["cluster"])
        extra["output"] = resolved.tables[resolved.calculation]["output"]
        if resolved.calculation == "susceptibility":
            matsubara = resolved.tables["susceptibility.matsubara"]
            extra["n_matsubara"] = matsubara["n_points"] if matsubara["enabled"] else 0

    model = apply_double_counting(resolved, model, basis, solver, notes, comm, verbosity, restart)

    return Built(
        model=model,
        basis=basis,
        solver=solver,
        spectra=spectra_requests,
        meshes=meshes,
        extra=extra,
        notes=notes,
    )
