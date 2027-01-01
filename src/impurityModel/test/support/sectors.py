"""One-line sector solves for the tests: the model and the accuracy as keywords, collected into a ``SectorModel``.

Every function runs its library namesake, which takes a :class:`~impurityModel.ed.groundstate.SectorModel`. The
library functions are looked up at the call, so a test may replace them. :func:`solve_every_sector` is the oracle for
the search: it solves each charge sector there is.
"""

from dataclasses import fields

from impurityModel.ed import groundstate, gs_ensemble, sector_search

_MODEL = {f.name for f in fields(groundstate.SectorModel)}


def sector_model(h_op, impurity_orbitals, bath_states, **settings):
    """``(model, the settings that are not the model's)``."""
    if "slaterWeightMin" in settings:
        settings["slater_weight_min"] = settings.pop("slaterWeightMin")
    of_model = {name: settings.pop(name) for name in _MODEL & set(settings)}
    return groundstate.SectorModel(h_op, impurity_orbitals, bath_states, **of_model), settings


def build_basis_and_solver(h_op, impurity_orbitals, bath_states, N0, *, manifold, **settings):
    model, rest = sector_model(h_op, impurity_orbitals, bath_states, **settings)
    return groundstate.build_basis_and_solver(model, N0, manifold, **rest)


def solve_sector(h_op, impurity_orbitals, bath_states, N0, *, manifold, **settings):
    model, rest = sector_model(h_op, impurity_orbitals, bath_states, **settings)
    return groundstate.solve_sector(model, N0, manifold, **rest)


def calc_energy(h_op, impurity_orbitals, bath_states, N0, **settings):
    model, rest = sector_model(h_op, impurity_orbitals, bath_states, **settings)
    return groundstate.calc_energy(model, N0, **rest)


def find_ground_state_sector(h_op, impurity_orbitals, bath_states, N0, **settings):
    model, rest = sector_model(h_op, impurity_orbitals, bath_states, **settings)
    return sector_search.find_ground_state_sector(model, N0, **rest)


def solve_charge_sector_ensemble(h_op, impurity_orbitals, bath_states, N0, **settings):
    model, rest = sector_model(h_op, impurity_orbitals, bath_states, **settings)
    return gs_ensemble.solve_charge_sector_ensemble(model, N0, **rest)


def solve_every_sector(h_op, impurity_orbitals, bath_states, N0, *, verbose=0, **settings):
    """What :func:`find_ground_state_sector` must find, from a solve of every electron count the impurity can hold."""
    model, rest = sector_model(h_op, impurity_orbitals, bath_states, **settings)
    search = sector_search._Search(sector_search._with_resolved_cap(model, N0, verbose), N0, verbose, **rest)
    for total in range(sum(model.group_sizes.values()) + 1):
        if model.attainable_total(total, N0):
            trial = dict(N0)
            for group in search._moving[:1]:
                trial[group] += total - sum(N0.values())
            search.energy(search._valid_split(trial))
    return search.result(min(search.records.values(), key=lambda record: record.energy).trial_N0)
