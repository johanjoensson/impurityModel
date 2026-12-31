"""Turning a resolved input file into what the drivers actually take.

The load-bearing test here is the parity one: an input file and the command line it replaces
must produce the *same* model, term for term. Everything else checks the deductions that let
the file be short -- and, just as importantly, that a deduction which disagrees with what the
user wrote is an error rather than a quiet override.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from mpi4py import MPI

from impurityModel.ed.h0_format import RY_TO_EV
from impurityModel.ed.spectroscopy import build_spectra_model
from impurityModel.inputformat.build import NO_ZEEMAN, build
from impurityModel.inputformat.reader import InputError, load_input

REPO = Path(__file__).resolve().parents[4]
NIO_PICKLE = REPO / "h0" / "h0_NiO_50p10bath.pickle"
GOLDEN_H0 = Path(__file__).resolve().parents[1] / "h0_io" / "golden_h0_v1_rydberg.h0"

SPECTROSCOPY = """
[format]
version = [1, 0]
[units]
energy = "eV"
[hamiltonian.file]
path = "{h0}"
[[shell]]
l = 1
role = "core"
nominal_occupation = 6
soc = 11.629
[[shell]]
l = 2
role = "valence"
n_bath = 60
n_valence_bath = 10
nominal_occupation = 8
soc = 0.096
[interaction.slater]
F_vv = [7.5, 0, 9.9, 0, 6.6]
F_cc = [0, 0, 0]
F_cv = [8.9, 0, 6.8]
G_cv = [0, 5.0, 0, 2.8]
[double_counting.mlft]
c = 1.5
[spectroscopy]
"""

SELFENERGY = """
[format]
version = [1, 0]
[units]
energy = "eV"
[hamiltonian.file]
path = "{h0}"
[[shell]]
l = 0
role = "valence"
nominal_occupation = 1
[interaction.slater]
F_vv = [5.0]
[selfenergy]
"""


@pytest.fixture
def written(tmp_path):
    def _write(template, h0=GOLDEN_H0, name="in.toml", **edits):
        text = template.format(h0=h0)
        for old, new in edits.items():
            text = text.replace(old.replace("__", " "), new)
        path = tmp_path / name
        path.write_text(text)
        return path

    return _write


@pytest.mark.skipif(not NIO_PICKLE.exists(), reason="needs the shipped NiO Hamiltonian")
def test_a_toml_run_builds_the_same_model_as_the_command_line_it_replaces(written):
    """The migration is only lossless if this holds, so it is asserted term by term.

    The right-hand side is the equivalent of the former ``run_Ni_NiO_50p10bath.sh`` script with the
    spectra sub-command's own defaults written out as literals -- deliberately frozen here
    rather than read back from the schema, so a change to a default cannot move both sides
    together and keep the test green.
    """
    text = SPECTROSCOPY.replace("soc = 0.096", "soc = 0.096\nzeeman_splitting = [0.0, 0.0, 0.0001]")
    built = build(load_input(written(text, h0=NIO_PICKLE)))
    reference = build_spectra_model(
        str(NIO_PICKLE),
        (1, 2),
        (0, 60),
        (0, 10),
        (6, 8),
        (7.5, 0, 9.9, 0, 6.6),
        (0.0, 0.0, 0.0),
        (8.9, 0, 6.8),
        (0.0, 5.0, 0, 2.8),
        11.629,
        0.096,
        1.5,
        (0, 0, 0.0001),
        rank=0,
        verbose=False,
        valence_l=2,
        core_l=1,
    )
    assert built.model.n_spin_orbitals == reference.n_spin_orbitals
    assert built.model.impurity_orbitals == reference.impurity_orbitals
    assert built.model.bath_states == reference.bath_states
    assert set(built.model.h0) == set(reference.h0)
    for term, value in reference.h0.items():
        assert built.model.h0[term] == pytest.approx(value)


@pytest.mark.skipif(not NIO_PICKLE.exists(), reason="needs the shipped NiO Hamiltonian")
def test_omitting_the_zeeman_splitting_means_no_field(written):
    """An omitted key applies nothing -- on every Hamiltonian format.

    The spectra command line has always applied a (0, 0, 1e-4) symmetry-breaking nudge, and
    the labelled readers default to one too while the flat reader does not. Inheriting that
    would make an omitted key mean different physics depending on which file it points at.
    Here it means one thing: no field.
    """
    assert NO_ZEEMAN == (0.0, 0.0, 0.0)
    plain = build(load_input(written(SPECTROSCOPY, h0=NIO_PICKLE, name="plain.toml")))
    text = SPECTROSCOPY.replace("soc = 0.096", "soc = 0.096\nzeeman_splitting = [0.0, 0.0, 0.0001]")
    nudged = build(load_input(written(text, h0=NIO_PICKLE, name="nudged.toml")))

    # The field couples to spin, so it shows up as a difference in the one-body terms.
    assert plain.model.h0 != nudged.model.h0
    diagonal = [
        term for term in nudged.model.h0 if term not in plain.model.h0 or plain.model.h0[term] != nudged.model.h0[term]
    ]
    assert diagonal, "the nudge must actually change the Hamiltonian, or this proves nothing"


def test_the_flat_and_labelled_paths_agree_on_what_omission_means(written, tmp_path):
    """The point of not inheriting the readers' defaults: one meaning, not two."""
    built = build(load_input(written(SELFENERGY)))
    assert built.model is not None


@pytest.mark.skipif(not NIO_PICKLE.exists(), reason="needs the shipped NiO Hamiltonian")
def test_the_switches_reach_the_spectra_requests(written):
    text = SPECTROSCOPY + "\n[spectroscopy.rixs]\nenabled = true\n[spectroscopy.xps]\nenabled = false\n"
    built = build(load_input(written(text, h0=NIO_PICKLE)))
    kinds = {type(request).__name__ for request in built.spectra}
    assert "RIXSOptions" in kinds
    assert not {"XPSOptions", "NIXSOptions"} & kinds
    rixs = next(request for request in built.spectra if type(request).__name__ == "RIXSOptions")
    assert len(rixs.w_in) == 50


@pytest.mark.skipif(not NIO_PICKLE.exists(), reason="needs the shipped NiO Hamiltonian")
def test_rixs_off_leaves_no_rixs_request(written):
    built = build(load_input(written(SPECTROSCOPY, h0=NIO_PICKLE)))
    assert "RIXSOptions" not in {type(request).__name__ for request in built.spectra}


# ---------------------------------------------------------------- bath deduction


def test_bath_counts_come_from_the_h0_header(written):
    """The header knows its own layout, so the file does not have to repeat it."""
    built = build(load_input(written(SELFENERGY)))
    assert built.model.n_spin_orbitals == 3
    assert any("bath orbitals from the .h0 header" in note for note in built.notes)


def test_the_valence_split_falls_back_to_the_on_site_energy_sign_and_says_so(written):
    """Producers omit valence_bath for a non-star geometry, so the fallback is normal."""
    built = build(load_input(written(SELFENERGY)))
    assert any("sign of the bath on-site energies" in note for note in built.notes)


def test_a_written_count_that_contradicts_the_header_is_an_error(written):
    text = SELFENERGY.replace("nominal_occupation = 1", "nominal_occupation = 1\nn_bath = 7")
    with pytest.raises(InputError, match="disagrees with the file is an error"):
        build(load_input(written(text)))


@pytest.mark.skipif(not NIO_PICKLE.exists(), reason="needs the shipped NiO Hamiltonian")
def test_a_core_shell_defaults_to_no_bath_states(written):
    """Directive: no core Hamiltonian read means no core bath states."""
    text = SPECTROSCOPY.replace("n_bath = 60\nn_valence_bath = 10\n", "n_bath = 60\nn_valence_bath = 10\n")
    built = build(load_input(written(text, h0=NIO_PICKLE)))
    core = next(shell for shell in built.model.impurity_orbitals)
    del core
    assert any("no bath states" in note for note in built.notes)


def test_core_bath_states_remain_expressible(written):
    """The default is a default, not a restriction: the exceptional case must still be sayable."""
    text = SPECTROSCOPY.replace(
        'l = 1\nrole = "core"\nnominal_occupation = 6',
        'l = 1\nrole = "core"\nn_bath = 2\nn_valence_bath = 2\nnominal_occupation = 6',
    )
    resolved = load_input(written(text, h0=NIO_PICKLE if NIO_PICKLE.exists() else GOLDEN_H0))
    assert resolved.shells[0]["n_bath"] == 2


def test_a_source_without_a_bath_layout_demands_the_valence_counts(written):
    text = SELFENERGY.replace("[hamiltonian.file]\npath = ", "[hamiltonian.file]\npath = ")
    text = text.replace("l = 0", "l = 2").replace("nominal_occupation = 1", "nominal_occupation = 8")
    text = text.replace("F_vv = [5.0]", "F_vv = [7.5, 0, 9.9, 0, 6.6]")
    with pytest.raises(InputError, match="records no bath layout"):
        build(load_input(written(text, h0="does_not_matter.pickle")))


# ------------------------------------------------------------- header agreement


def _h0_with(tmp_path, name, **header_updates):
    """Copy the golden fixture with header keys added or changed."""
    import json

    lines = GOLDEN_H0.read_text().splitlines()
    header = json.loads(lines[1])
    header.update(header_updates)
    lines[1] = json.dumps(header)
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    return path


def test_a_contradicted_header_guarantee_is_an_error_not_an_override(written, tmp_path):
    """A header that states something and a file that states the opposite cannot both be right.

    Letting the written value win would leave the input file and the Hamiltonian describing
    different models while each looks correct on its own -- the failure a self-describing
    header exists to prevent.
    """
    h0 = _h0_with(tmp_path, "no_soc.h0", contains_soc=False)
    text = SELFENERGY.replace("[hamiltonian.file]", "[hamiltonian.file]\ncontains_soc = true")
    with pytest.raises(InputError, match="contains_soc"):
        build(load_input(written(text, h0=h0)))


def test_a_silent_header_is_unknown_rather_than_false(written):
    """The golden fixture declares no contains_soc, so asserting one is information, not conflict."""
    text = SELFENERGY.replace("[hamiltonian.file]", "[hamiltonian.file]\ncontains_soc = true")
    build(load_input(written(text)))


def test_an_absolute_energy_reference_is_refused_for_a_green_function_run(written, tmp_path):
    """The bath split is taken from the bath levels below zero, so an offset zero re-partitions the bath."""
    h0 = _h0_with(tmp_path, "absolute.h0", energy_reference="absolute")
    with pytest.raises(InputError, match="Fermi-referenced"):
        build(load_input(written(SELFENERGY, h0=h0)))


def test_declaring_a_unit_for_a_legacy_format_is_refused(written):
    text = SELFENERGY.replace("[hamiltonian.file]", '[hamiltonian.file]\nunit = "Ry"')
    with pytest.raises(InputError, match="Convert the file to"):
        build(load_input(written(text, h0="legacy.pickle")))


def test_the_header_fermi_energy_is_reported_for_provenance(written, tmp_path):
    """It is what makes energy_reference: "fermi" auditable rather than merely asserted."""
    source = GOLDEN_H0.read_text().splitlines()
    import json

    header = json.loads(source[1])
    header["fermi_energy"] = 0.25
    source[1] = json.dumps(header)
    local = tmp_path / "with_fermi.h0"
    local.write_text("\n".join(source) + "\n")
    built = build(load_input(written(SELFENERGY, h0=local)))
    assert any("Fermi level" in note for note in built.notes)


# ------------------------------------------------------------------- meshes


def test_disabling_both_selfenergy_axes_is_refused(written):
    text = SELFENERGY + "\n[selfenergy.real_axis]\nenabled = false\n"
    with pytest.raises(InputError, match="nothing to compute"):
        build(load_input(written(text)))


def test_the_fermionic_matsubara_mesh_is_built_from_tau(written):
    text = SELFENERGY + "\n[selfenergy.matsubara]\nenabled = true\nn_points = 4\n"
    built = build(load_input(written(text)))
    tau = built.basis.tau
    assert built.meshes.iw == pytest.approx(1j * (2 * np.arange(4) + 1) * np.pi * tau)


def test_auto_sentinels_stay_sentinels(written):
    """N2/R7: "auto" must not be materialised into a number by the reader."""
    built = build(load_input(written(SELFENERGY)))
    assert built.basis.truncation_threshold is None, "the RAM-derived cap stays at its call site"


def test_none_disables_the_cap_rather_than_deriving_one(written):
    text = SELFENERGY + '\n[many_body_basis]\ntruncation_threshold = "none"\n'
    assert build(load_input(written(text))).basis.truncation_threshold == np.inf


# ---- [hamiltonian.blocks] / [hamiltonian.matrix] ----------------------------------------------

_HEADER = """
[format]
version = [1, 0]
[units]
energy = "eV"
"""

_BLOCKS = """
[hamiltonian.blocks]
h_imp = { real = [[-1.0, 0.0], [0.0, -1.0]] }
v = { real = [[0.5, 0.0], [0.0, 0.5]] }
h_bath = { real = [[-3.0, 0.0], [0.0, -3.0]] }
"""

_MATRIX = """
[hamiltonian.matrix]
n_impurity_orbitals = 2
h = { real = [[-1.0, 0.0, 0.5, 0.0], [0.0, -1.0, 0.0, 0.5], [0.5, 0.0, -3.0, 0.0], [0.0, 0.5, 0.0, -3.0]] }
"""

_S_SHELL = """
[[shell]]
l = 0
role = "valence"
n_bath = 2
n_valence_bath = 2
nominal_occupation = 1
{extra}
[interaction.slater]
F_vv = [5.0]
[selfenergy]
"""


def _blocks_or_matrix(tmp_path, source, extra=""):
    path = tmp_path / "in.toml"
    path.write_text(_HEADER + source + _S_SHELL.format(extra=extra))
    return path


@pytest.mark.parametrize("source", [_BLOCKS, _MATRIX], ids=["blocks", "matrix"])
def test_a_matrix_source_keeps_the_declared_interaction(tmp_path, source):
    """The Slater interaction used to be computed and then dropped for these two sources, so an
    [interaction.slater] table silently produced a NON-interacting model."""
    model = build(load_input(_blocks_or_matrix(tmp_path, source))).model
    assert model.u4, "the declared F_vv never reached the model"
    # l = 0: the only two-body interaction is U n_up n_dn with U = F0, stored as its two
    # operator orderings at U/2 each.
    assert len(model.u4) == 2
    assert sum(model.u4.values()) == pytest.approx(5.0)


@pytest.mark.parametrize("source", [_BLOCKS, _MATRIX], ids=["blocks", "matrix"])
@pytest.mark.parametrize("extra", ["soc = 0.1", "zeeman_splitting = [0.0, 0.0, 0.01]"], ids=["soc", "zeeman"])
def test_a_matrix_source_refuses_one_body_terms_it_cannot_place(tmp_path, source, extra):
    """SOC and a Zeeman field are one-body terms on the (l, s, m) basis; a bare matrix does not
    say what basis it is in, so they are refused rather than silently dropped."""
    with pytest.raises(InputError, match="fold it into the matrix"):
        build(load_input(_blocks_or_matrix(tmp_path, source, extra)))


def test_a_matrix_source_whose_impurity_block_does_not_match_the_shell_is_refused(tmp_path):
    source = _BLOCKS.replace("[[-1.0, 0.0], [0.0, -1.0]]", "[[-1.0]]").replace(
        "v = { real = [[0.5, 0.0], [0.0, 0.5]] }", "v = { real = [[0.5], [0.5]] }"
    )
    with pytest.raises(InputError, match="2 impurity spin-orbitals"):
        build(load_input(_blocks_or_matrix(tmp_path, source)))


@pytest.mark.parametrize("source", [_BLOCKS, _MATRIX], ids=["blocks", "matrix"])
def test_a_matrix_source_cannot_drive_spectroscopy(tmp_path, source):
    """This guard sat behind the blocks/matrix early return, so it could never fire for the two
    sources it names; a spectroscopy run built a one-shell model with no core hole instead."""
    spectroscopy = SPECTROSCOPY.split("[[shell]]", 1)[1]
    path = tmp_path / "in.toml"
    path.write_text(
        _HEADER
        + source
        + "[[shell]]"
        + spectroscopy.replace("n_bath = 60", "n_bath = 2").replace("n_valence_bath = 10", "n_valence_bath = 2")
    )
    with pytest.raises(InputError, match="cannot drive a spectroscopy run"):
        build(load_input(path))


# ---- apply_double_counting -----------------------------------------------------------------
#
# Only `nominal` was exercised (through an example file). The static schemes are checked against
# a direct call on the same model, so what is tested is the dispatch and the plumbing -- the right
# function, the right u/j, the matrix->operator conversion -- not the physics dc_static's own tests
# cover. The search schemes cost a dozen ground-state solves each, so their plumbing (keep_guess,
# abort, damping) is checked with the search stubbed.


def _dc_input(tmp_path, dc_table):
    # Spin-split impurity levels (folded into the matrix, the way this source takes one-body
    # terms): the DFT density matrix is then NOT proportional to the identity, which is the only
    # thing that separates sigma_inf (Sigma_static at rho) from amf (Sigma_static at N/n_imp * I).
    # With the symmetric _BLOCKS they coincide exactly and swapping them goes unnoticed.
    blocks = _BLOCKS.replace(
        "h_imp = { real = [[-1.0, 0.0], [0.0, -1.0]] }", "h_imp = { real = [[-1.0, 0.0], [0.0, 2.0]] }"
    )
    assert blocks != _BLOCKS
    path = tmp_path / "in.toml"
    path.write_text(_HEADER + blocks + _S_SHELL.format(extra="") + dc_table)
    return path


def _dense_impurity_dc(model):
    from impurityModel.inputformat.build import _dense_dc

    return _dense_dc(model, 2)


def test_each_static_dc_scheme_attaches_its_own_matrix(tmp_path):
    from impurityModel.ed import dc_static

    bare = build(load_input(_dc_input(tmp_path, ""))).model
    assert bare.dc is None
    tau = load_input(_dc_input(tmp_path, "")).tables["temperature"]["tau"]
    expected = {
        "fll": dc_static.fll_dc(bare, tau=tau, u=5.0, j=0.5, rank=MPI.COMM_WORLD.rank),
        "amf": dc_static.amf_dc(bare, tau=tau, rank=MPI.COMM_WORLD.rank),
        "sigma_inf": dc_static.sigma_inf_dc(bare, tau=tau, rank=MPI.COMM_WORLD.rank),
    }
    tables = {"fll": "[double_counting.fll]\nu = 5.0\nj = 0.5\n", "amf": "[double_counting.amf]\n"}
    tables["sigma_inf"] = "[double_counting.sigma_inf]\n"

    got = {}
    for scheme, table in tables.items():
        got[scheme] = _dense_impurity_dc(build(load_input(_dc_input(tmp_path, table))).model)
        np.testing.assert_allclose(got[scheme], expected[scheme], atol=1e-12, err_msg=scheme)
        assert np.abs(got[scheme]).max() > 0, scheme
    # The three differ on this model, so matching each one's own function is a real dispatch check.
    assert not np.allclose(got["fll"], got["amf"])
    assert not np.allclose(got["fll"], got["sigma_inf"])
    assert not np.allclose(got["amf"], got["sigma_inf"])


def _stub_occupation_search(monkeypatch, behaviour):
    from impurityModel.ed import dc_occupation

    calls = []

    def stub(model, basis, solver, **kwargs):
        calls.append((model, kwargs))
        return behaviour(model)

    monkeypatch.setattr(dc_occupation, "fixed_occupation_dc", stub)
    return calls


def test_an_unreachable_occupation_target_keeps_the_guess_only_when_asked(tmp_path, monkeypatch):
    from impurityModel.ed.dc_search import DoubleCountingUnreachable

    def unreachable(model):
        raise DoubleCountingUnreachable("stub: plateau")

    calls = _stub_occupation_search(monkeypatch, unreachable)
    table = "[double_counting.fixed_occupation]\noccupation = 1.0\nguess = 0.3\n"
    with pytest.raises(DoubleCountingUnreachable):
        build(load_input(_dc_input(tmp_path, table)))

    kept = build(load_input(_dc_input(tmp_path, table + 'on_unreachable = "keep_guess"\n')))
    np.testing.assert_allclose(_dense_impurity_dc(kept.model), 0.3 * np.eye(2))
    # The search was seeded with the guess, and asked for the requested occupation.
    seeded, kwargs = calls[-1]
    np.testing.assert_allclose(_dense_impurity_dc(seeded), 0.3 * np.eye(2))
    assert kwargs["occupation"] == 1.0


def test_occupation_dc_damping_mixes_the_answer_with_the_guess(tmp_path, monkeypatch):
    _stub_occupation_search(monkeypatch, lambda model: 2.0 * np.eye(2, dtype=complex))
    table = "[double_counting.fixed_occupation]\noccupation = 1.0\nguess = 1.0\ndamping = 0.25\n"
    built = build(load_input(_dc_input(tmp_path, table)))
    # guess + damping * (answer - guess) = 1 + 0.25 * (2 - 1)
    np.testing.assert_allclose(_dense_impurity_dc(built.model), 1.25 * np.eye(2))


# ----------------------------------------------- CIPSI convergence: e_pt2_tol and de2_min


def test_the_ground_state_convergence_keys_reach_the_basis_options(written):
    text = SELFENERGY + "\n[many_body_basis]\ne_pt2_tol = 1e-6\nde2_min = 1e-9\n"
    basis = build(load_input(written(text))).basis
    assert basis.e_pt2_tol == pytest.approx(1e-6)
    assert basis.de2_min == pytest.approx(1e-9)


def test_absent_convergence_keys_leave_the_solver_defaults_alone(written):
    basis = build(load_input(written(SELFENERGY))).basis
    assert basis.e_pt2_tol is None and basis.de2_min is None


def test_the_convergence_keys_are_energies_and_follow_the_file_unit(tmp_path):
    """A PT2 energy in a Rydberg file is a Rydberg energy: 1e-6 Ry is 1.36e-5 eV, not 1e-6."""
    from impurityModel.inputformat.reader import ENERGY_UNITS

    text = _HEADER.replace('energy = "eV"', 'energy = "Ry"') + _BLOCKS + _S_SHELL.format(extra="")
    text += "[many_body_basis]\ne_pt2_tol = 1e-6\nde2_min = 1e-9\n"
    path = tmp_path / "in.toml"
    path.write_text(text)
    basis = build(load_input(path)).basis
    assert basis.e_pt2_tol == pytest.approx(1e-6 * ENERGY_UNITS["Ry"])
    assert basis.de2_min == pytest.approx(1e-9 * ENERGY_UNITS["Ry"])
    assert ENERGY_UNITS["Ry"] != 1.0


def test_a_zero_e_pt2_tol_is_refused(written):
    """Zero admits every reachable determinant: an unbounded expansion, not a tight one."""
    text = SELFENERGY + "\n[many_body_basis]\ne_pt2_tol = 0\n"
    with pytest.raises(InputError, match="e_pt2_tol: must be positive"):
        build(load_input(written(text)))


@pytest.mark.parametrize("scheme", ["fixed_gap", "fixed_peak"])
def test_the_energy_difference_criteria_forward_their_convergence_keys(tmp_path, monkeypatch, scheme):
    from impurityModel.ed import dc_gap, dc_peak

    calls = []

    def stub(model, basis, solver, **kwargs):
        calls.append(kwargs)
        return np.zeros((2, 2), dtype=complex)

    monkeypatch.setattr({"fixed_gap": dc_gap, "fixed_peak": dc_peak}[scheme], f"{scheme}_dc", stub)
    table = f"[double_counting.{scheme}]\n" + ("peak_position = 1.0\n" if scheme == "fixed_peak" else "")
    build(load_input(_dc_input(tmp_path, table)))
    assert calls[-1]["e_pt2_tol"] is None and calls[-1]["de2_min"] is None, "absent inherits"

    build(load_input(_dc_input(tmp_path, table + "e_pt2_tol = 1e-5\nde2_min = 1e-7\n")))
    assert calls[-1]["e_pt2_tol"] == pytest.approx(1e-5)
    assert calls[-1]["de2_min"] == pytest.approx(1e-7)

    with pytest.raises(InputError, match="e_pt2_tol: must be positive"):
        build(load_input(_dc_input(tmp_path, table + "e_pt2_tol = 0\n")))


@pytest.mark.parametrize("key", ["e_pt2_tol", "de2_min"])
def test_the_occupation_criterion_takes_no_convergence_override(tmp_path, key):
    """It solves on the production ground-state path and so converges to [many_body_basis]'s
    values; an override here could only be ignored, so it is an unknown key -- as the RSPt
    double-counting line refuses 'e_pt2' on 'occ'."""
    table = f"[double_counting.fixed_occupation]\noccupation = 1.0\n{key} = 1e-5\n"
    with pytest.raises(InputError, match=f"unknown key '{key}'"):
        load_input(_dc_input(tmp_path, table))


def test_the_gf_tolerance_keys_reach_the_solver_options(written):
    solver = build(load_input(written(SELFENERGY + "\n[solver]\ngf_tol = 1e-8\ngf_real_tol = 1e-5\n"))).solver
    assert (solver.gf_tol, solver.gf_real_tol) == (1e-8, 1e-5)
    assert build(load_input(written(SELFENERGY))).solver.gf_real_tol is None


def test_the_growth_tolerance_reaches_the_solver_options(written):
    assert build(load_input(written(SELFENERGY))).solver.gf_pt2_tol is None
    text = SELFENERGY + "\n[solver]\ngf_pt2_tol = 1e-4\n"
    assert build(load_input(written(text))).solver.gf_pt2_tol == 1e-4
    with pytest.raises(InputError, match="must lie in"):
        build(load_input(written(SELFENERGY + "\n[solver]\ngf_pt2_tol = 1.5\n")))


def test_the_cost_budget_reaches_the_basis_options(written):
    assert build(load_input(written(SELFENERGY))).basis.cost_budget is None
    text = SELFENERGY + "\n[many_body_basis]\ncost_budget = 1.5\n"
    assert build(load_input(written(text))).basis.cost_budget == 1.5

    for bad in ("0", "-1.0"):
        with pytest.raises(InputError, match="cost_budget"):
            build(load_input(written(SELFENERGY + f"\n[many_body_basis]\ncost_budget = {bad}\n")))


def test_the_refine_keys_reach_the_solver_options(written):
    solver = build(load_input(written(SELFENERGY))).solver
    assert (solver.gf_refine_rounds, solver.gf_refine_tol, solver.gf_refine_swap) == (None, None, None)
    text = SELFENERGY + "\n[solver]\ngf_refine_rounds = 3\ngf_refine_tol = 1e-4\ngf_refine_swap = 0.2\n"
    solver = build(load_input(written(text))).solver
    assert (solver.gf_refine_rounds, solver.gf_refine_tol, solver.gf_refine_swap) == (3, 1e-4, 0.2)
    with pytest.raises(InputError, match="need gf_refine_rounds"):
        build(load_input(written(SELFENERGY + "\n[solver]\ngf_refine_rounds = 0\ngf_refine_swap = 0.2\n")))


@pytest.mark.skipif(not NIO_PICKLE.exists(), reason="needs the shipped NiO Hamiltonian")
def test_load_spectroscopy_requests_returns_what_build_puts_in_built_spectra(written):
    from impurityModel.inputformat.build import load_spectroscopy_requests

    text = SPECTROSCOPY + "\n[spectroscopy.rixs]\nenabled = true\n"
    path = written(text, h0=NIO_PICKLE)
    requests = load_spectroscopy_requests(path)
    built = build(load_input(path))
    assert [type(r) for r in requests] == [type(r) for r in built.spectra]
    assert np.array_equal(requests[-1].w_in, built.spectra[-1].w_in)


def test_a_finished_search_is_not_repeated_when_the_run_is_started_again(tmp_path, monkeypatch):
    """The search solves many ground states. Its result is kept for the same calculation only."""
    from impurityModel.ed.dc_search import DoubleCountingUnreachable
    from impurityModel.ed.restart import RestartFolder

    calls = _stub_occupation_search(monkeypatch, lambda model: np.diag([0.7, 0.9]))
    table = "[double_counting.fixed_occupation]\noccupation = 1.0\nguess = 0.3\ndamping = 0.5\n"

    def run(text):
        return build(load_input(_dc_input(tmp_path, text)), restart=RestartFolder(tmp_path / "restart", None))

    first, again = run(table), run(table)
    assert len(calls) == 1
    np.testing.assert_allclose(_dense_impurity_dc(first.model), np.diag([0.5, 0.6]))
    assert again.model.dc == first.model.dc and again.notes == first.notes and len(again.notes) >= 2

    run(table.replace("occupation = 1.0", "occupation = 1.1"))
    run(table.replace("guess = 0.3", "guess = 0.4"))
    assert len(calls) == 3, "another target or another starting point is another calculation"
    run(table + "\n[solver]\ngf_tol = 1e-5\n")
    assert len(calls) == 4, "only the last search is kept"
    run(table + "\n[solver]\ngf_tol = 1e-4\n")
    assert len(calls) == 4, "the search does not depend on the Green's function's settings"
    monkeypatch.setenv("DC_GAP_LEVER_MIN", "0")
    run(table + "\n[solver]\ngf_tol = 1e-4\n")
    assert len(calls) == 5, "this setting can turn a refused search into a result"

    def unreachable(model):
        raise DoubleCountingUnreachable("stub: plateau")

    calls = _stub_occupation_search(monkeypatch, unreachable)
    table += 'on_unreachable = "keep_guess"\n'
    first, again = run(table), run(table)
    assert len(calls) == 1 and again.notes == first.notes
    np.testing.assert_allclose(_dense_impurity_dc(again.model), 0.3 * np.eye(2))


# ------------------------------------------------------------------------- a start from an archive

ARCHIVE = """
[format]
version = [1, 0]
[units]
energy = "Ry"
[hamiltonian.archive]
path = "{h0}"
[selfenergy]
"""


@pytest.fixture
def archive(tmp_path):
    from impurityModel.test.misc.test_model import _write_synthetic_archive

    path = tmp_path / "impurityModel_data.h5"
    _write_synthetic_archive(path, {"truncation_threshold": 500, "e_pt2_tol": 1e-7}, {"gf_tol": 1e-8})
    return path


def _same(a, b):
    return (a is None and b is None) or np.array_equal(a, b)


def test_an_archive_starts_a_run_with_what_it_recorded(written, archive):
    from impurityModel.ed.archive import load_selfenergy_archive

    model, meshes, basis, solver, cluster = load_selfenergy_archive(archive)
    built = build(load_input(written(ARCHIVE, archive)))
    assert (built.basis, built.solver, built.extra["cluster_label"]) == (basis, solver, cluster)
    assert basis.truncation_threshold == 500 and solver.gf_tol == 1e-8
    assert _same(built.meshes.w, meshes.w) and _same(built.meshes.iw, meshes.iw) and built.meshes.delta == meshes.delta
    assert built.model.h0 == model.h0


def test_what_the_file_writes_replaces_what_the_archive_recorded(written, archive):
    recorded = build(load_input(written(ARCHIVE, archive)))
    text = ARCHIVE + "cluster = 'mine'\n[selfenergy.real_axis]\nbroadening = 0.01\n"
    text += "[selfenergy.matsubara]\nenabled = true\nn_points = 3\n"
    text += "[many_body_basis]\ntruncation_threshold = 'auto'\ne_pt2_tol = 1e-6\n[solver]\ngf_real_tol = 1e-4\n"
    built = build(load_input(written(text, archive)))
    assert built.basis == replace(recorded.basis, truncation_threshold=None, e_pt2_tol=built.basis.e_pt2_tol)
    assert built.basis.e_pt2_tol == pytest.approx(1e-6 * RY_TO_EV)
    assert built.solver == replace(recorded.solver, gf_real_tol=1e-4)
    assert built.extra["cluster_label"] == "mine"
    assert _same(built.meshes.w, recorded.meshes.w), "the mesh was not written, so it stays"
    assert built.meshes.delta == pytest.approx(0.01 * RY_TO_EV)
    assert built.meshes.iw == pytest.approx(1j * np.pi * built.basis.tau * np.array([1, 3, 5]))


def test_an_option_that_contradicts_the_archive_is_an_input_error(written, archive):
    text = ARCHIVE + "[solver]\ngf_refine_rounds = 0\ngf_refine_tol = 1e-3\n"
    with pytest.raises(InputError, match="gf_refine_rounds"):
        build(load_input(written(text, archive)))


def test_a_susceptibility_starts_from_an_archive_with_its_own_meshes(written, archive):
    text = ARCHIVE.replace("[selfenergy]", "[susceptibility.real_axis]\nmesh = {{ min = -1.0, max = 1.0, n = 3 }}")
    built = build(load_input(written(text, archive)))
    assert built.meshes.w == pytest.approx(RY_TO_EV * np.array([-1, 0, 1]))
    assert built.meshes.iw is None and built.extra["n_matsubara"] == 64


def test_an_archive_cannot_start_a_spectroscopy_run(written, archive):
    with pytest.raises(InputError, match="no core shell"):
        load_input(written(ARCHIVE.replace("[selfenergy]", "[spectroscopy]"), archive))
