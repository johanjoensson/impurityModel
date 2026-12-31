"""Parse / dispatch tests for the umbrella CLI (:mod:`impurityModel.scripts.cli`).

Except for the last test no solver is invoked: argument parsing and sub-command dispatch, so a
``--help``/flag regression is cheap to catch.
"""

import sys
from pathlib import Path

import pytest
from mpi4py import MPI

from impurityModel.ed.h0_format import RY_TO_EV
from impurityModel.inputformat.reader import load_input
from impurityModel.scripts import cli


def _converted(command, argv, tmp_path, capsys):
    """The resolved input file that the former ``command`` prints for ``argv``."""
    assert cli.main([command, *argv, "--emit-toml"]) == 0
    text = MPI.COMM_WORLD.bcast(capsys.readouterr().out)  # rank 0 prints it
    path = tmp_path / "in.toml"
    path.write_text(text)
    return load_input(path), text


@pytest.mark.parametrize("command, mesh_max, n_points", [("selfenergy", 10.0, 0), ("susceptibility", 5.0, 64)])
@pytest.mark.parametrize("unit, in_eV", [("eV", 1.0), ("Ry", RY_TO_EV)])
def test_a_former_command_line_becomes_an_input_file(command, mesh_max, n_points, unit, in_eV, tmp_path, capsys):
    argv = ["h0.h0", "--unit", unit, "--xi", "0.05", "--tau", "0.001", "--ls", "1", "--n0imps", "3", "--hField", "0"]
    argv += ["0", "0.5", "--Fdd", "1", "0", "2", "--clustername", "Ni", "-v"]
    resolved, _ = _converted(command, argv, tmp_path, capsys)
    assert resolved.calculation == command
    assert resolved.tables["temperature"]["tau"] == pytest.approx(0.001 * in_eV)
    (shell,) = resolved.shells
    assert (shell["l"], shell["nominal_occupation"], shell.get("n_bath")) == (1, 3, None)  # the .h0 file has the bath
    assert shell["soc"] == pytest.approx(0.05 * in_eV)
    assert shell["zeeman_splitting"] == pytest.approx([0, 0, 0.5 * in_eV])
    assert resolved.tables["interaction.slater"]["F_vv"] == pytest.approx([in_eV, 0, 2 * in_eV])
    real_axis, matsubara = resolved.tables[f"{command}.real_axis"], resolved.tables[f"{command}.matsubara"]
    assert real_axis["mesh"]["max"] == pytest.approx(mesh_max * in_eV), "the commands read their defaults in --unit"
    assert (matsubara["enabled"], matsubara["n_points"]) == (n_points > 0, n_points)
    assert (resolved.tables[command]["cluster"], resolved.tables["run"]["verbosity"]) == ("Ni", 1)


def test_the_options_of_a_former_command_line_reach_the_input_file(tmp_path, capsys):
    argv = ["--from-archive", "a.h5", "--cluster", "Ni", "--iteration", "3", "--no-chain-restrict", "--dN", "2"]
    argv += [
        "--truncation_threshold",
        "2e3",
        "--mixed_valence",
        "off",
        "--gf-tol",
        "1e-8",
        "--sigma-method",
        "improved",
    ]
    resolved, text = _converted("selfenergy", argv, tmp_path, capsys)
    archive = resolved.tables["hamiltonian.archive"]
    assert (archive["path"].endswith("a.h5"), archive["cluster"], archive["iteration"]) == (True, "Ni", 3)
    basis, solver = resolved.tables["many_body_basis"], resolved.tables["solver"]
    assert resolved.provided["many_body_basis"] == {"chain_restrict", "dN", "truncation_threshold", "mixed_valence"}
    assert (basis["chain_restrict"], basis["dN"], basis["truncation_threshold"]) == (False, 2, 2000)
    assert resolved.provided["solver"] == {"gf_tol", "sigma_method"}
    assert (solver["gf_tol"], solver["sigma_method"]) == (1e-8, "improved")
    assert "real_axis" not in text, "the archive has the meshes"


def test_what_a_file_without_a_bath_layout_needs_is_pointed_out(tmp_path, capsys):
    resolved, text = _converted("selfenergy", ["h0.pickle"], tmp_path, capsys)
    assert "# n_valence_bath =    # FILL IN" in text
    # The command applied a small field to such a file by itself.
    assert resolved.shells[0]["zeeman_splitting"] == [0.0, 0.0, 1e-4]


@pytest.mark.parametrize("command", ["selfenergy", "susceptibility"])
def test_a_former_command_says_that_it_calculated_nothing(command, capsys):
    assert cli.main([command, "h0.h0"]) == 2, "a job script must notice"
    out, err = MPI.COMM_WORLD.bcast(tuple(capsys.readouterr()))  # rank 0 prints them
    assert "Nothing was calculated" in err and "impurityModel run" in err and f"[{command}]" in out
    with pytest.raises(SystemExit, match="h0 file"):
        cli.main([command])


def test_cli_dispatches_to_subcommand(monkeypatch):
    recorded = {}

    def fake_add(parser):
        parser.add_argument("h0_filename")

    def fake_run(args):
        recorded["h0"] = args.h0_filename

    monkeypatch.setitem(cli._SUBCOMMANDS, "selfenergy", (fake_add, fake_run, "help"))
    cli.main(["selfenergy", "my_h0.pickle"])
    assert recorded["h0"] == "my_h0.pickle"


def test_cli_delegates_plot_subcommand(monkeypatch):
    called = {}
    monkeypatch.setattr(
        cli,
        "_plot_delegates",
        lambda: {"plot-spectra": lambda: called.setdefault("plot", True), "plot-rixs": lambda: None},
    )
    saved_argv = list(sys.argv)
    try:
        cli.main(["plot-spectra", "--filename", "spectra.h5"])
    finally:
        sys.argv = saved_argv
    assert called.get("plot") is True


def test_cli_requires_a_subcommand():
    with pytest.raises(SystemExit):
        cli.main([])


def test_cli_rejects_unknown_subcommand():
    with pytest.raises(SystemExit):
        cli.main(["does-not-exist"])


@pytest.mark.mpi
def test_each_verbosity_prints_what_the_one_below_does_and_more(tmp_path, monkeypatch, capfd):
    """The level reaches every layer unchanged: two that print the same mean that a layer made it a yes or no."""
    monkeypatch.chdir(MPI.COMM_WORLD.bcast(str(tmp_path)))
    h0 = Path(__file__).parents[1] / "h0_io" / "golden_h0_v1_rydberg.h0"
    text = f"""
[format]
version = [1, 0]
[units]
energy = "Ry"
[hamiltonian.file]
path = "{h0}"
[[shell]]
l = 0
role = "valence"
nominal_occupation = 1
[interaction.slater]
F_vv = [0.3]
[temperature]
tau = 0.002
[selfenergy]
cluster = "Q"
[selfenergy.real_axis]
enabled = false
[selfenergy.matsubara]
enabled = true
n_points = 5
"""
    if MPI.COMM_WORLD.rank == 0:
        Path("in.toml").write_text(text)
    MPI.COMM_WORLD.Barrier()
    said = []
    for flags in ([], ["-v"], ["-vv"], ["-vvv"]):
        cli.main(["run", "in.toml", *flags])
        said.append(capfd.readouterr().out)
    if MPI.COMM_WORLD.rank != 0:
        assert not any("Ground state" in out for out in said)
        return
    # What is new at each level, by the first level it is printed at.
    first = {
        "E0 = ": 0,
        "Maximum excited basis": 0,
        "Impurity occupation search:": 1,
        "Excited restrictions:": 1,
        "[pass 1]": 2,
        "  cycle 0:": 3,
    }
    for level, out in enumerate(said):
        for line, at in first.items():
            assert (line in out) == (level >= at), (line, level)
