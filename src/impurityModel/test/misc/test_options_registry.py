"""The option registry: every field is registered once, and the derived grammar reads and shows it."""

import dataclasses

import pytest

from impurityModel.ed.options import (
    OPTION_SPECS,
    BasisOptions,
    SolverOptions,
    describe_options,
    options_from_attrs,
    options_to_attrs,
    parse_option_tokens,
)

#: Fields the caller supplies; they are not options a user types.
_NOT_OPTIONS = {"nominal_occ", "tau"}


def test_every_option_field_is_registered_once():
    registered = [(s.group, s.name) for s in OPTION_SPECS]
    assert len(registered) == len(set(registered))
    for group, cls in (("basis", BasisOptions), ("solver", SolverOptions)):
        fields = {f.name for f in dataclasses.fields(cls)} - _NOT_OPTIONS
        assert fields == {name for g, name in registered if g == group}


def test_the_estimator_is_chosen_by_name():
    assert SolverOptions().sigma_method == "dyson"
    assert parse_option_tokens(["sigma_method", "Improved"])[1] == {"sigma_method": "improved"}
    with pytest.raises(ValueError, match="sigma_method must be one of"):
        SolverOptions(**parse_option_tokens(["sigma_method", "dysn"])[1])


def test_words_are_unique():
    words = [w for s in OPTION_SPECS for w in (*s.words, *s.flags)]
    assert len(words) == len(set(words))


def test_parse_values_flags_and_leftovers():
    basis, solver, unused = parse_option_tokens(
        ["Slater_Min", "1d-8", "dn", "3", "no_mv", "gf_pt2_tol", "0"] + ["truncation_threshold", "2e6", "gamma", "0.1"]
    )
    assert basis == {"slater_weight_min": 1e-8, "dN": 3, "mixed_valence": False, "truncation_threshold": 2_000_000}
    assert solver == {"gf_pt2_tol": 0.0}
    assert unused == ["gamma", "0.1"]


def test_aliases_and_missing_value():
    assert parse_option_tokens(["e_pt2_tol", "1e-9"])[0] == {"e_pt2_tol": 1e-9}
    with pytest.raises(ValueError, match="needs a value"):
        parse_option_tokens(["gf_tol"])
    with pytest.raises(ValueError, match="positive"):
        parse_option_tokens(["e_pt2", "0"])


def test_parsed_kwargs_build_the_dataclasses():
    basis, solver, _ = parse_option_tokens(["gf_pt2_tol", "0", "gf_refine_rounds", "2", "cost_budget", "3"])
    assert SolverOptions(**solver).gf_refine_rounds == 2
    assert BasisOptions(nominal_occ={0: 8}, **basis).cost_budget == 3.0


def test_attrs_round_trip():
    basis = BasisOptions(nominal_occ={0: 8}, dN=2, slater_weight_min=1e-7, e_pt2_tol=1e-9, chain_restrict=False)
    solver = SolverOptions(gf_tol=1e-8, gf_pt2_tol=0.0)
    attrs = options_to_attrs(basis, solver)
    assert attrs["slater_min"] == 1e-7
    basis_kwargs, solver_kwargs = options_from_attrs(attrs)
    assert BasisOptions(nominal_occ={0: 8}, **basis_kwargs) == basis
    assert SolverOptions(**solver_kwargs) == solver


def test_describe_uses_the_words_of_the_grammar():
    rows = dict(describe_options(BasisOptions(nominal_occ={0: 8}), SolverOptions()))
    assert rows["GF second-order growth tolerance"] == "default (1e-3)"
    assert rows["Determinant cap (truncation_threshold)"] == "auto"
    rows = dict(
        describe_options(
            BasisOptions(nominal_occ={0: 8}, truncation_threshold=float("inf")),
            SolverOptions(gf_refine_rounds=0, gf_pt2_tol=0.0),
        )
    )
    assert rows["Determinant cap (truncation_threshold)"] == "unlimited"
    assert rows["GF swap refinement rounds"] == rows["GF second-order growth tolerance"] == "off"


def test_an_input_file_has_exactly_the_registered_options():
    """The two tables come from the registry: same names, same descriptions, and the defaults of the dataclasses."""
    from impurityModel.inputformat.schema import TABLES

    for table, group, cls in (("many_body_basis", "basis", BasisOptions), ("solver", "solver", SolverOptions)):
        keys = {key.name: key for key in TABLES[table].keys}
        specs = {s.name: s for s in OPTION_SPECS if s.group == group and s.in_input}
        assert set(keys) - {"auto_block_structure"} == set(specs)
        for name, spec in specs.items():
            assert keys[name].doc == spec.help != ""
            assert f"``{name}``: {spec.help}" in cls.__doc__
            if spec.kind != "cap":  # None there, the word "auto" in a file
                assert keys[name].default == getattr(cls, name)


@pytest.mark.parametrize("word", ["dense_cutoff", "dn", "gf_refine_rounds"])
@pytest.mark.parametrize("text", ["inf", "nan", "1.5"])
def test_an_integer_option_refuses_a_non_integer_with_a_value_error(word, text):
    with pytest.raises(ValueError):
        parse_option_tokens([word, text])


def test_a_mixed_valence_dict_is_refused_by_the_archive_record():
    with pytest.raises(ValueError, match="mixed_valence"):
        options_to_attrs(BasisOptions(nominal_occ={2: 8}, mixed_valence={2: 1}), SolverOptions())


def test_gf_pt2_tol_is_a_registered_solver_option_read_from_tokens_and_attrs():
    _, solver, _ = parse_option_tokens(["gf_pt2_tol", "1e-3"])
    assert solver == {"gf_pt2_tol": 1e-3}
    opts = SolverOptions(**solver)
    assert opts.gf_pt2_tol == 1e-3 and SolverOptions().gf_pt2_tol is None
    _, solver_kwargs = options_from_attrs(options_to_attrs(BasisOptions(nominal_occ={0: 8}), opts))
    assert SolverOptions(**solver_kwargs) == opts


@pytest.mark.parametrize("value", [1.0, -1e-3, float("nan"), float("inf")])
def test_gf_pt2_tol_refuses_what_is_no_fraction(value):
    with pytest.raises(ValueError, match=r"must lie in \(0, 1\)"):
        SolverOptions(gf_pt2_tol=value)


def test_an_unset_growth_tolerance_is_the_default_and_zero_is_off():
    from impurityModel.ed.options import DEFAULT_GF_PT2_TOL

    assert SolverOptions().resolved_gf_pt2_tol == DEFAULT_GF_PT2_TOL == 1e-3
    assert SolverOptions(gf_pt2_tol=5e-4).resolved_gf_pt2_tol == 5e-4
    off = SolverOptions(gf_pt2_tol=0.0)
    assert off.resolved_gf_pt2_tol is None
    _, solver_kwargs = options_from_attrs(options_to_attrs(BasisOptions(nominal_occ={0: 8}), off))
    assert SolverOptions(**solver_kwargs).resolved_gf_pt2_tol is None, "an explicit off survives the archive"


def test_an_archive_with_options_that_are_gone_is_read():
    """Archives written before the amplitude rule was removed."""
    attrs = options_to_attrs(BasisOptions(nominal_occ={0: 8}), SolverOptions(gf_tol=1e-8))
    _, solver_kwargs = options_from_attrs({**attrs, "gf_prune_tol": 1e-4, "gf_first_shell_tol": 1e-6})
    assert SolverOptions(**solver_kwargs) == SolverOptions(gf_tol=1e-8)
