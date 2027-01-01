"""
Enumeration of the initial Slater-determinant basis from occupation windows,
and spin-flip completion of determinant sets. Pure, rank-deterministic code:
no MPI communication happens here.
"""

import itertools
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

from impurityModel.ed import product_state_representation as psr
from impurityModel.ed.ManyBodyUtils import SlaterDeterminant
from impurityModel.ed.utils import V_DEBUG, Reporter


def _window_str(lo: int, hi: int) -> str:
    """``"3"`` for a pinned occupation, ``"2-4"`` for a window."""
    return f"{lo}" if lo == hi else f"{lo}-{hi}"


#: Half-width, in electrons, of the seed window of a bath-less shell beside a correlated one
#: (:class:`SeedWindow`). One is the least that lets the seed hold a core hole (``p5 d+1``), so the
#: expansion is never handed a basis that already excludes it.
DEEP_SEED_WIDTH = 1


class SeedWindow(set):
    """Impurity groups (a bath-less shell) whose **seed** occupation is a window, not a pin.

    Passed where ``frozen_occupations`` goes, so the walk, the sector key and the plan store treat the
    groups as fixed (they never take part in a charge move). The differences from a freeze:

    * :func:`generate_initial_basis` lets each group range freely and keeps only the seed determinants
      whose **total** occupation over the window's groups lies within ``width`` electrons of the nominal
      total. The deep shell is held by its energy, not by a constraint, and the expansion can leave the
      window altogether (review J1: nothing is frozen on the self-energy or double-counting path).
    * Hartree-Fock does not pin them (it finds their filling by energy).

    ``width`` is the half-width; ``0`` would be a seed-only pin of the shell *total*.
    """

    def __init__(self, groups=(), width=DEEP_SEED_WIDTH):
        super().__init__(groups)
        self.width = int(width)


@dataclass(frozen=True)
class SpinOrbitals:
    """Which spin orbitals are the impurity's and which the bath's, by orbital group.

    ``impurity`` is ``{group: blocks}`` and ``bath`` the pair ``(valence, conduction)`` of such dictionaries, a block
    being a list of spin-orbital indices. The index lists are in the order of the groups, not sorted.
    """

    impurity: dict
    bath: tuple

    @cached_property
    def total(self) -> int:
        """The number of spin orbitals."""
        valence, conduction = self.bath
        return sum(
            len(block) for i in valence for blocks in (self.impurity[i], valence[i], conduction[i]) for block in blocks
        )

    @property
    def n_bytes(self) -> int:
        """The bytes of one determinant."""
        return (self.total + 7) // 8

    @property
    def impurity_indices(self) -> list:
        return _flat(self.impurity)

    @property
    def valence_indices(self) -> list:
        return _flat(self.bath[0])

    @property
    def conduction_indices(self) -> list:
        return _flat(self.bath[1])


def _flat(groups):
    return [orbital for blocks in groups.values() for block in blocks for orbital in block]


def generate_initial_basis(
    orbitals: SpinOrbitals,
    nominal_impurity_occ: dict[int, int],
    *,
    frozen_occupations: Optional[set] = None,
    say: Optional[Reporter] = None,
) -> list[SlaterDeterminant]:
    """Every way to put the nominal number of electrons on the impurity, with full valence and empty conduction baths.

    All determinants hold the same number of electrons. ``H`` conserves it, so an energy found in this basis belongs
    to this occupation; over several charge sectors it would be the lowest of any of them.

    Parameters
    ----------
    orbitals : SpinOrbitals
        The impurity and bath orbitals by group.
    nominal_impurity_occ : dict
        Electrons per impurity group. With two or more groups that are not frozen only their sum counts: they are
        parts of one correlated shell and share its electrons freely. Holding each at its own number instead would
        leave a single frozen configuration (the lost covalency and magnetic moment of NiO).
    frozen_occupations : set, optional
        Groups that keep exactly their nominal occupation (e.g. a bath-less core shell). Without this a core shell
        would drain into a lower valence shell (2p4 3d10 on the NiO L-edge), a sector that ``H`` does not connect
        to the physical one. A :class:`SeedWindow` lets its groups trade electrons with the others within its width.
    say : Reporter
        Prints the size and the occupations.
    """
    valence_baths = orbitals.bath[0]
    window = frozen_occupations if isinstance(frozen_occupations, SeedWindow) else None
    window_groups = set() if window is None else set(window)
    pinned_groups = set(frozen_occupations or ()) - window_groups
    total = sum(int(nominal_impurity_occ[i]) for i in valence_baths)
    # A seed window trades electrons with the other groups (p5 d+1 for p6 d), so then even a single remaining group
    # leaves its nominal occupation.
    n_free = len([i for i in orbitals.impurity if i not in pinned_groups | window_groups])
    free_groups_share = n_free > (0 if window_groups else 1)

    # Per group its configurations, as (impurity occupation, occupied orbitals).
    group_configurations = {}
    for i in valence_baths:
        impurity = [o for block in orbitals.impurity[i] for o in block]
        filled = tuple(o for block in valence_baths[i] for o in block)
        if i in window_groups or (free_groups_share and i not in pinned_groups):
            occupations = range(len(impurity) + 1)
        else:
            occupations = [n for n in (nominal_impurity_occ[i],) if 0 <= n <= len(impurity)]
        group_configurations[i] = [(n, c + filled) for n in occupations for c in itertools.combinations(impurity, n)]

    # Combine the groups one after the other and drop a partial choice as soon as the groups left cannot bring it to
    # the total any more: the full product has about 2^n_imp members, nearly all of them at another total.
    group_lists = list(group_configurations.values())
    n_groups = len(group_lists)
    in_window = [i in window_groups for i in group_configurations]
    least, most = _attainable(group_lists, [True] * n_groups)
    # A seed window bounds the occupation of its groups together, in the same way.
    window_least, window_most = _attainable(group_lists, in_window)
    window_nominal = sum(int(nominal_impurity_occ[i]) for i in window_groups)
    width = 0 if window is None else window.width
    window_low, window_high = max(0, window_nominal - width), window_nominal + width

    basis = []
    # Depth first; an entry is (group, impurity occupation so far, that of the window's groups, occupied orbitals).
    stack: list[tuple[int, int, int, tuple[int, ...]]] = [(0, 0, 0, ())]
    while stack:
        g, occupation, window_occupation, occupied = stack.pop()
        if g == n_groups:
            basis.append(SlaterDeterminant.from_bytes(psr.tuple2bytes(occupied, 8 * orbitals.n_bytes)))
            continue
        for n, orbs in group_lists[g]:
            now = occupation + n
            if not now + least[g + 1] <= total <= now + most[g + 1]:
                continue
            window_now = window_occupation + (n if in_window[g] else 0)
            if window_now + window_least[g + 1] > window_high or window_now + window_most[g + 1] < window_low:
                continue
            stack.append((g + 1, now, window_now, occupied + orbs))

    if say is not None and say.enabled(V_DEBUG):
        # One line whatever the number of configurations, and indented: this is the detail behind one row of the
        # occupation search, which generates a basis for every trial.
        n_electrons = total + len(orbitals.valence_indices)
        say(
            f"    seed basis: {len(basis)} determinants, {n_electrons} electrons, impurity occupation {total}",
            level=V_DEBUG,
        )
        groups = []
        for i, configurations in sorted(group_configurations.items()):
            if configurations:
                occupations = [n for n, _orbs in configurations]
                filled = sum(len(block) for block in valence_baths[i])
                groups.append(f"{i}: imp {_window_str(min(occupations), max(occupations))}, val {filled}, con 0")
        if groups:
            say(f"      per group -- {'; '.join(groups)}", level=V_DEBUG)

    return basis


def _attainable(group_lists, counted):
    """``(least, most)``: ``least[g]`` and ``most[g]`` bound the occupation that the groups from ``g`` on can add,
    over those that are ``counted``."""
    least, most = [0], [0]
    for configurations, counts in zip(reversed(group_lists), reversed(counted)):
        occupations = [n for n, _orbs in configurations] if counts and configurations else [0]
        least.insert(0, least[0] + min(occupations))
        most.insert(0, most[0] + max(occupations))
    return least, most
