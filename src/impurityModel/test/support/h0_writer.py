"""Write ``.h0`` files for the tests (``rspt2spectra`` is the producer of real ones)."""

import json
from pathlib import Path

import numpy as np

from impurityModel.ed.h0_format import DEFAULT_DROP_TOLERANCE, SPEC_VERSION, H0FormatError
from impurityModel.ed.local_operators import _MATRIX_KEYS


def _encode(m):
    m = np.asarray(m, dtype=complex)
    return np.stack([m.real, m.imag], axis=-1).tolist()


def operators_to_header(ops):
    """JSON-ready ``operators`` header block of a :class:`LocalOperators` (matrices as ``[re, im]`` nests)."""
    block = {k: _encode(getattr(ops, k)) for k in _MATRIX_KEYS if getattr(ops, k) is not None}
    if ops.dipole is not None:
        block["dipole"] = _encode(ops.dipole)
    if ops.symmetry_ops:
        block["symmetry_ops"] = [{"matrix": _encode(u), "antiunitary": bool(a)} for u, a in ops.symmetry_ops]
    block["source"] = ops.source
    block["frame"] = ops.frame
    return block


def write_h0_file(
    path,
    h_matrix,
    *,
    impurity_orbitals,
    unit="eV",
    energy_reference="fermi",
    spin_ordering=None,
    **header_extra,
):
    """Write a dense Hamiltonian as a ``.h0`` file.

    Symmetrizes (``(H + H^dagger)/2``, bitwise Hermitian in float64), forces the diagonal
    real, drops negligible element *pairs*, and writes round-trip-exact floats. The exact
    inverse of :func:`read_h0_file` for a file already in eV.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file.
    h_matrix : numpy.ndarray
        Dense ``(n, n)`` Hamiltonian, impurity block first.
    impurity_orbitals : dict
        ``{group: indices}``.
    unit : str, optional
        Energy unit of ``h_matrix``. Recorded verbatim; no conversion is performed here.
    energy_reference : str, optional
        ``"fermi"`` or ``"absolute"``.
    spin_ordering : str, optional
        ``"down_first"`` or ``"up_first"``. Added to ``required_features`` when given, so a
        reader that does not understand it must refuse rather than silently guess.
    **header_extra
        Any further header keys (``basis``, ``rot_to_spherical``, ``interaction``, ...). ``operators`` may be
        a :class:`~impurityModel.ed.local_operators.LocalOperators`, written as the header's ``operators`` block.

    Raises
    ------
    H0FormatError
        If ``h_matrix`` holds a non-finite value.
    """
    h = np.asarray(h_matrix, dtype=complex)
    if not np.isfinite(h).all():
        raise H0FormatError("h_matrix holds non-finite values, which the .h0 format forbids")
    h = 0.5 * (h + h.conj().T)
    np.fill_diagonal(h, h.diagonal().real)

    n_orb = h.shape[0]
    drop_tolerance = float(header_extra.pop("drop_tolerance", DEFAULT_DROP_TOLERANCE))
    scale = np.abs(h).max() if h.size else 0.0
    cutoff = drop_tolerance * scale

    header = {
        "version": SPEC_VERSION,
        "required_features": ["unit", "energy_reference", "index_convention", "storage"],
        "unit": unit,
        "energy_reference": energy_reference,
        "n_orb": int(n_orb),
        "index_convention": "impurity-block-first",
        "storage": "full",
        "impurity_orbitals": {str(k): [int(o) for o in orbs] for k, orbs in impurity_orbitals.items()},
        "drop_tolerance": drop_tolerance,
    }
    rot = header_extra.pop("rot_to_spherical", None)
    if rot is not None:
        rot = np.asarray(rot, dtype=complex)
        header["rot_to_spherical"] = [[[float(v.real), float(v.imag)] for v in row] for row in rot]
    operators = header_extra.pop("operators", None)
    if operators is not None:
        header["operators"] = operators_to_header(operators)
    if spin_ordering is not None:
        header["required_features"].append("spin_ordering")
        header["spin_ordering"] = spin_ordering
    header.update(header_extra)

    lines = [f"# impurityModel-h0 v{SPEC_VERSION}", json.dumps(header, allow_nan=False), "--"]
    for i in range(n_orb):
        for j in range(n_orb):
            # Pairwise, so the two triangles can never end up with different key sets.
            if max(abs(h[i, j]), abs(h[j, i])) <= cutoff:
                continue
            # complex() first: repr of a numpy scalar is "np.float64(...)", which is not a
            # number as far as any reader of this format is concerned.
            value = complex(h[i, j])
            lines.append(f"{i} {j} {value.real!r} {value.imag!r}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
