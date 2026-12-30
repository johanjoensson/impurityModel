"""Whether a Green's function or a self-energy is causal and, where it is not, a description for the user.

Numpy on finished functions, on the one rank that holds them. Nothing here communicates; the driver
(:mod:`selfenergy`) acts on the verdict, on every rank.
"""

from dataclasses import dataclass, field

import numpy as np

#: A positive part below this fraction of the largest number it was computed from is a rounding error, not a violation.
_ROUNDING = 1e-10
#: An orbital with a smaller share of the violating combination is not named.
_SHARE_WORTH_NAMING = 0.05
#: Of more frequency ranges than this only the first and the last are printed.
_MAX_RANGES = 4


class UnphysicalGreensFunctionError(Exception):
    """A Green's function or a self-energy whose imaginary part is positive at some frequencies.

    ``saved_to`` names the file with everything that was computed, or is ``None``.
    """

    def __init__(self, message="", saved_to=None):
        super().__init__(message)
        self.saved_to = saved_to


@dataclass(frozen=True, eq=False)
class Violation:
    """Where a function on a frequency mesh violates causality, and by how much (:func:`find_violation`)."""

    #: The first and last mesh index of every run of mesh points where it does.
    ranges: tuple
    n_mesh: int
    #: The relative size at the worst mesh point ``index``: what a tolerance is compared with.
    ratio: float
    index: int
    #: The positive part there in the unit of the function, the normalized combination of orbitals that has it, and
    #: how much each orbital contributes to it when all are measured in their own size.
    value: float
    combination: np.ndarray
    shares: np.ndarray
    #: The largest ratio of any diagonal element, anywhere. Not positive: only a combination of orbitals shows it.
    diagonal_ratio: float
    #: The numbers whose difference is the function there, by name.
    terms: dict = field(default_factory=dict)

    def describe(self, mesh, orbitals):
        """In words, for a block of ``orbitals`` on ``mesh``."""
        ranges = [mesh_text(mesh[a]) + ("" if a == b else f" to {mesh_text(mesh[b])}") for a, b in self.ranges]
        if len(ranges) > _MAX_RANGES:
            ranges = [ranges[0], f"... ({len(ranges) - 2} more) ...", ranges[-1]]
        n_points = sum(b - a + 1 for a, b in self.ranges)
        where = f"at {n_points} of {self.n_mesh} frequencies ({', '.join(ranges)})"
        if not np.isfinite(self.ratio):
            return f"not a finite number {where}"
        named = [i for i in np.argsort(-self.shares, kind="stable") if self.shares[i] >= _SHARE_WORTH_NAMING]
        if len(named) == 1:
            who = f"orbital {orbitals[named[0]]}"
        else:
            who = "its orbitals " + ", ".join(f"{orbitals[i]} ({self.shares[i]:.0%})" for i in named)
        text = (
            f"positive imaginary part {where}\n"
            f"  worst at w = {mesh_text(mesh[self.index])}: {self.value:.3g}, "
            f"{self.ratio:.1e} of the largest imaginary part of {who}"
        )
        if self.diagonal_ratio <= 0.0:
            text += "\n  only between orbitals: the imaginary part of every diagonal element is negative"
        if self.terms:
            text += "\n  it is the difference of " + " and ".join(
                f"Im({name}) = {value.imag:.8g}" for name, value in self.terms.items()
            )
        return text


def mesh_text(z):
    """``0.25`` for a point of the real axis, ``0.25i`` for a Matsubara frequency."""
    z = complex(z)
    if z.imag != 0:
        return f"{z.imag:.4g}i"
    return f"{z.real:.4g}" if abs(z.real) > 1e-12 else "0"  # the zero of a mesh is often a rounding error


def _index_ranges(flags):
    """``((first, last), ...)``: the runs of true values."""
    ends = np.flatnonzero(np.diff(np.concatenate([[False], flags, [False]]).astype(np.int8)))
    return tuple((int(a), int(b) - 1) for a, b in ends.reshape(-1, 2))


def find_violation(F, terms=None):
    r"""The :class:`Violation` of causality in ``F``, or ``None`` if there is none.

    ``F`` is an impurity Green's function or a self-energy, ``(n_mesh, n, n)``, on the real axis or at positive
    Matsubara frequencies. Its anti-Hermitian part :math:`A = (F - F^\dagger) / 2i` is minus a spectral weight, which
    no combination of orbitals may turn negative: every eigenvalue of ``A`` must be ``<= 0``. The diagonal elements
    alone do not show a violation between orbitals.

    A violation is measured against the orbitals it occurs in: its ratio is the largest eigenvalue of
    :math:`D^{-1/2} A D^{-1/2}`, where ``D`` holds each orbital's largest ``|Im F_ii|`` on the mesh. For a single
    orbital that is ``max(Im F) / max|Im F|``. One common size for the whole block would let an orbital with a large
    weight hide a violation on a nearly empty one.

    ``terms``, the functions whose difference ``F`` is, by name (``G0^-1`` and ``G^-1`` of a self-energy), set the
    size of its rounding errors. A number that is not finite is a violation of infinite size.
    """
    F = np.asarray(F)
    broken = ~np.all(np.isfinite(F), axis=(1, 2))
    if np.any(broken):
        k = int(np.argmax(broken))
        orbital = np.zeros(F.shape[1])
        orbital[np.argwhere(~np.isfinite(F[k]))[0, 0]] = 1.0
        return Violation(_index_ranges(broken), len(F), np.inf, k, np.nan, orbital, orbital, np.inf)
    A = (F - F.conj().swapaxes(1, 2)) / 2j
    rounding = _ROUNDING * max(np.abs(term).max(initial=0.0) for term in (terms.values() if terms else (F,)))
    diagonal = np.diagonal(A, axis1=1, axis2=2).real
    size = np.maximum(np.abs(diagonal).max(axis=0, initial=0.0), rounding)
    size[size == 0.0] = 1.0  # F is zero
    scale = 1.0 / np.sqrt(size)
    scaled = (A - rounding * np.eye(len(size))) * np.outer(scale, scale)
    ratios = np.linalg.eigvalsh(scaled)[:, -1]
    violated = ratios > 0.0
    if not np.any(violated):
        return None
    k = int(np.argmax(ratios))
    direction = np.linalg.eigh(scaled[k])[1][:, -1]
    combination = scale * direction
    combination /= np.linalg.norm(combination)

    def there(matrix):
        return complex(combination.conj() @ matrix[k] @ combination)

    return Violation(
        ranges=_index_ranges(violated),
        n_mesh=len(F),
        ratio=float(ratios[k]),
        index=k,
        value=there(A).real,
        combination=combination,
        shares=np.abs(direction) ** 2,
        diagonal_ratio=float(np.max((diagonal - rounding) / size)),
        terms={name: there(term) for name, term in (terms or {}).items()},
    )


def orbitals_text(orbitals):
    """``orbital 3`` or ``orbitals 0, 1, 2``."""
    return f"orbital{'s' if len(orbitals) > 1 else ''} {', '.join(str(i) for i in orbitals)}"
