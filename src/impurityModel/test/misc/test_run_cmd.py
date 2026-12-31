"""The ``run`` / ``init`` / ``schema`` verbs.

``init`` and ``schema`` exist because a rigorous format that takes forty lines and a dozen
unguessable keys to replace one shell line is a worse tool, not a better one. Both are
generated from the schema declarations, so the test that matters most is that what ``init``
writes actually validates -- a template that does not parse is worse than no template.
"""

import argparse
import json
import tomllib

import h5py
import pytest

from impurityModel.inputformat import schema
from impurityModel.inputformat.reader import load_input
from impurityModel.scripts import cli, run_cmd


def _args(**overrides):
    defaults = dict(input=None, check=False, show_resolved=False, verbose=0)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


# ------------------------------------------------------------------------ init


@pytest.mark.parametrize("calculation", schema.CALCULATIONS)
def test_the_generated_template_is_valid_toml(calculation):
    """Python's ``repr`` writes ``None``, ``True`` and 'single quotes'; TOML accepts none."""
    tomllib.loads(run_cmd.render_template(calculation))


@pytest.mark.parametrize("calculation", schema.CALCULATIONS)
def test_the_generated_template_validates(calculation, tmp_path):
    """The stronger claim: it is not merely parseable, it is a usable starting point."""
    path = tmp_path / "in.toml"
    path.write_text(run_cmd.render_template(calculation))
    resolved = load_input(path)
    assert resolved.calculation == calculation


def test_the_template_states_the_switches_it_would_otherwise_hide():
    """Which spectra run is the thing a user most needs to see, so it is written live."""
    text = run_cmd.render_template("spectroscopy")
    for technique in ("pes", "xps", "xas", "rixs", "nixs"):
        assert f"[spectroscopy.{technique}]" in text
    assert "enabled = true" in text and "enabled = false" in text


def test_the_template_says_the_energy_unit_is_required():
    assert "REQUIRED" in run_cmd.render_template("selfenergy")


# ------------------------------------------------------------------ toml_value


@pytest.mark.parametrize(
    "value,expected",
    [
        (True, "true"),
        (False, "false"),
        (1.5, "1.5"),
        (3, "3"),
        ("cluster", '"cluster"'),
        ([1, 2.5], "[1, 2.5]"),
        ({"min": -1.0, "n": 3}, "{ min = -1.0, n = 3 }"),
    ],
)
def test_toml_value_renders_toml_not_python(value, expected):
    assert run_cmd.toml_value(value) == expected


def test_toml_value_refuses_what_toml_cannot_say():
    """TOML has no null, so an unset default must become a comment, not the text 'None'."""
    assert run_cmd.toml_value(None) is None
    assert run_cmd.toml_value([1, None]) is None
    assert run_cmd.toml_value({"a": None}) is None


def test_toml_value_escapes_a_quoted_string():
    assert run_cmd.toml_value('say "hi"') == '"say \\"hi\\""'


# ---------------------------------------------------------------------- schema


def test_schema_prints_one_table_or_all(capsys):
    run_cmd.show_schema(argparse.Namespace(table=None))
    assert "[spectroscopy.rixs]" in capsys.readouterr().out

    run_cmd.show_schema(argparse.Namespace(table="spectroscopy.rixs"))
    out = capsys.readouterr().out
    # Key lines are indented two spaces and followed by their kind in parentheses; the prose
    # legitimately mentions keys of other tables (the RIXS broadening documents its
    # relationship to the shared core-hole one), so match the key line, not the word.
    assert "\n  final_state_broadening  (" in out
    assert "\n  w_loss  (" not in out, "only the requested table's keys are listed"


def test_an_unknown_table_suggests_the_closest_one():
    with pytest.raises(SystemExit, match=r"spectroscopy\.rixs"):
        run_cmd.show_schema(argparse.Namespace(table="spectroscopy.rix"))


# ------------------------------------------------------------------ provenance


def test_the_provenance_record_carries_the_file_and_its_resolved_meaning(tmp_path):
    """A published input file should determine its result; this is what makes that auditable."""
    source = tmp_path / "in.toml"
    source.write_text(run_cmd.render_template("selfenergy"))
    resolved = load_input(source)

    built = type("Built", (), {"notes": ["deduced something"]})()
    target = tmp_path / "out.h5"
    with h5py.File(target, "w") as handle:
        handle.create_dataset("cluster/x", data=[1.0])
    run_cmd._write_provenance(target, resolved, built)

    with h5py.File(target, "r") as handle:
        record = json.loads(handle["provenance"]["resolved"][()])
        assert handle["provenance"]["input_toml"][()].decode() == resolved.raw_text
    assert record["calculation"] == "selfenergy"
    assert record["declared_energy_unit"] == "eV"
    assert record["deduced"] == ["deduced something"]
    assert record["knobs"], "the tuning knobs are part of what determines the result"
    assert "auto" in record["notes_on_completeness"], "say what the record cannot know"


def test_writing_provenance_to_a_missing_file_is_a_no_op(tmp_path):
    """A driver that wrote nothing (a non-root rank, a failed save) must not become a crash."""
    resolved = load_input(tmp_path / "in.toml") if False else None
    run_cmd._write_provenance(tmp_path / "absent.h5", resolved, None)


# ---------------------------------------------------------------------- wiring


@pytest.mark.parametrize("name", ["run", "init", "schema"])
def test_the_verbs_are_registered_on_the_umbrella_cli(name):
    assert name in cli._SUBCOMMANDS
    add_arguments, _run, help_text = cli._SUBCOMMANDS[name]
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    assert help_text


def test_run_parses_its_flags():
    parser = argparse.ArgumentParser()
    run_cmd.add_arguments(parser)
    args = parser.parse_args(["in.toml", "--check"])
    assert args.input == "in.toml" and args.check is True
    assert parser.parse_args(["in.toml", "--show-resolved"]).show_resolved is True


def test_show_resolved_names_where_each_value_came_from(tmp_path, capsys):
    """Told plainly, because "why is this 1e-6?" is otherwise a source-reading exercise."""
    source = tmp_path / "in.toml"
    source.write_text(run_cmd.render_template("spectroscopy"))
    resolved = load_input(source)
    run_cmd._print_resolved(resolved)
    out = capsys.readouterr().out
    assert "energies below are in eV" in out
    assert "default for [spectroscopy]" in out, "the per-calculation defaults must be attributed"
    assert "[environment]" in out and "GF_GMRES_RESTART" in out
    # The distinction that makes this verb worth having: a value the file set must not be
    # reported as a default. Every key here has a default, so without tracking what the file
    # actually wrote, everything would be labelled "default" -- including what the user typed.
    assert "from the file" in out


def test_a_written_value_is_not_reported_as_a_default(tmp_path, capsys):
    from .test_run_cmd import _args  # noqa: F401  (keeps the helper referenced)

    source = tmp_path / "in.toml"
    source.write_text(run_cmd.render_template("selfenergy").replace('energy = "eV"', 'energy = "Ry"'))
    resolved = load_input(source)
    assert "energy" in resolved.provided["units"]
    run_cmd._print_resolved(resolved)
    lines = [line for line in capsys.readouterr().out.splitlines() if "energy =" in line]
    assert lines and all("from the file" in line for line in lines)


# ------------------------------------------------------------------- emit-toml


@pytest.mark.parametrize("command", ["selfenergy", "susceptibility"])
def test_emit_toml_covers_the_other_sub_commands(command, tmp_path):
    from impurityModel.scripts import selfenergy as selfenergy_cmd
    from impurityModel.scripts import susceptibility as susceptibility_cmd

    module = {"selfenergy": selfenergy_cmd, "susceptibility": susceptibility_cmd}[command]
    parser = argparse.ArgumentParser()
    module.add_arguments(parser)
    args = parser.parse_args(["h0.h0"])

    path = tmp_path / f"{command}.toml"
    path.write_text(run_cmd.emit_toml(command, args))
    resolved = load_input(path)
    assert resolved.calculation == command
    # The two Matsubara meshes differ in statistics and convention, so each sub-command must
    # emit its own table rather than a shared key.
    assert f"{command}.matsubara" in resolved.tables


@pytest.mark.parametrize("module_name", ["selfenergy", "susceptibility"])
def test_every_sub_command_offers_the_flag(module_name):
    import importlib

    module = importlib.import_module(f"impurityModel.scripts.{module_name}")
    parser = argparse.ArgumentParser()
    module.add_arguments(parser)
    assert parser.parse_args(["h0.h0", "--emit-toml"]).emit_toml is True
    assert parser.parse_args(["h0.h0"]).emit_toml is False


# ------------------------------------------------------------------------ outdir


def test_a_selfenergy_run_writes_every_output_under_outdir(tmp_path, monkeypatch):
    """``[run].outdir`` used to route only the ``.h5`` archive; the RSPt ``.dat`` files for Sigma
    and G and the static self-energy went to the current directory. The solve is stubbed --
    this is about where ``_dispatch`` puts files, not what is in them."""
    from types import SimpleNamespace

    import numpy as np

    import impurityModel.ed.selfenergy as selfenergy_module
    from impurityModel.ed import gs_problem

    n_orb, iw, w = 2, 1j * np.linspace(0.5, 3.0, 4), np.linspace(-1.0, 1.0, 5)
    g_iw, g_w = np.ones((4, n_orb, n_orb), complex), np.ones((5, n_orb, n_orb), complex)
    result = {
        "sigma": g_iw,
        "gs_matsubara": g_iw,
        "sigma_real": g_w,
        "gs_realaxis": g_w,
        "sigma_static": np.eye(n_orb, dtype=complex),
        "sigma_moment_1": np.eye(n_orb, dtype=complex),
        "sigma_moment_2": np.eye(n_orb, dtype=complex),
        "thermal_rho": np.eye(n_orb),
        "gs_energies": np.zeros(1),
        "improved_blocks": [[1]],
    }
    monkeypatch.setattr(gs_problem, "solve_valence_ground_state", lambda *args, **kwargs: _FakeGroundState())
    monkeypatch.setattr(selfenergy_module, "selfenergy_from_ground_state", lambda *args, **kwargs: result)

    outdir, elsewhere = tmp_path / "out", tmp_path / "cwd"
    outdir.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    built = SimpleNamespace(
        model=None, meshes=SimpleNamespace(iw=iw, w=w), basis=None, solver=None, extra={"cluster_label": "c"}
    )
    target = run_cmd._dispatch(SimpleNamespace(calculation="selfenergy"), built, None, 0, str(outdir))

    assert target == str(outdir / "selfenergy-c.h5")
    assert sorted(p.name for p in elsewhere.iterdir()) == [], "outputs leaked into the working directory"
    written = sorted(p.name for p in outdir.iterdir())
    assert "selfenergy-c.h5" in written
    with h5py.File(outdir / "selfenergy-c.h5", "r") as f:
        assert json.loads(f["c"].attrs["ground state"]) == _FakeGroundState().summary()
        assert json.loads(f["c"].attrs["improved estimator"]) == [[1]]
    assert "sigma_static-c.dat" in written
    for label in ("Sigma", "Gimp"):
        for axis in ("", "-realaxis"):
            assert f"real-{label}{axis}-c.dat" in written and f"imag-{label}{axis}-c.dat" in written


class _FakeGroundState:
    def summary(self):
        return {"e0": 0.0, "members": [{"n_imp": 1, "weight": 1.0, "e0": 0.0, "n_states": 1}]}


def _stub_stages(monkeypatch, gs_module, gs_name, consumer_module, consumer_name, result):
    """Replace one ground-state entry and its consumer; returns the ordered record of what ran."""
    calls = []
    ground_state = _FakeGroundState()

    def solve(*args, restart, **kwargs):
        calls.append(("ground state", restart))
        return ground_state

    def consume(gs, *args, release=False, **kwargs):
        assert gs is ground_state, "the consumer must get the ground state the first stage returned"
        calls.append(("consumer", release))
        return result

    monkeypatch.setattr(gs_module, gs_name, solve)
    monkeypatch.setattr(consumer_module, consumer_name, consume)
    return calls


@pytest.mark.parametrize("calculation", ["spectroscopy", "selfenergy", "susceptibility"])
def test_run_calls_the_ground_state_stage_then_the_calculation_on_it(calculation, tmp_path, monkeypatch):
    """`run` drives the two stages itself: the ground state, then the calculation on it, releasing as it goes."""
    from types import SimpleNamespace

    import numpy as np

    from impurityModel.ed import gs_problem, selfenergy, spectroscopy, susceptibility

    saved = []
    if calculation == "spectroscopy":
        calls = _stub_stages(
            monkeypatch,
            spectroscopy,
            "solve_spectroscopy_ground_state",
            spectroscopy,
            "spectroscopy_from_ground_state",
            {"E": 0.0},
        )
        monkeypatch.setattr(spectroscopy, "save_spectra", lambda result, name: saved.append(name))
    elif calculation == "selfenergy":
        calls = _stub_stages(
            monkeypatch, gs_problem, "solve_valence_ground_state", selfenergy, "selfenergy_from_ground_state", {}
        )
        import impurityModel.scripts.selfenergy as cli

        monkeypatch.setattr(cli, "_save_results", lambda *a, **k: saved.append(k["ground_state"]))
    else:
        calls = _stub_stages(
            monkeypatch,
            gs_problem,
            "solve_valence_ground_state",
            susceptibility,
            "susceptibility_from_ground_state",
            {},
        )
        monkeypatch.setattr(susceptibility, "print_susceptibility_summary", lambda result: None)
        monkeypatch.setattr(susceptibility, "save_susceptibility", lambda result, name: saved.append(name))
    built = SimpleNamespace(
        model=None,
        meshes=SimpleNamespace(iw=None, w=np.zeros(1)),
        basis=None,
        solver=None,
        spectra=[],
        extra={"cluster_label": "c", "auto_block_structure": True},
    )
    target = run_cmd._dispatch(SimpleNamespace(calculation=calculation), built, None, 0, str(tmp_path), "a folder")
    assert calls == [("ground state", "a folder"), ("consumer", True)]
    if calculation == "selfenergy":
        assert saved == [_FakeGroundState().summary()]  # the archive records the ground state
    else:
        assert saved == [target]


def _hubbard_i_input(tmp_path):
    from impurityModel.test.inputformat.test_hubbard_i_and_shell_roles import HUBBARD_I

    path = tmp_path / "in.toml"
    path.write_text(HUBBARD_I + '\n[run]\noutdir = "out"\n')
    return path


def test_run_executes_an_input_file_end_to_end(tmp_path, monkeypatch):
    """`impurityModel run` had only ever been exercised as far as --check: build, dispatch and the
    provenance record never ran. The Hubbard-I PES input is the cheapest complete calculation.
    Under mpiexec every rank takes part in the solve; rank 0 writes (and owns) the archive."""
    from mpi4py import MPI

    monkeypatch.chdir(tmp_path)
    path = _hubbard_i_input(tmp_path)
    assert cli.main(["run", str(path)]) == 0
    if MPI.COMM_WORLD.rank != 0:
        return
    with h5py.File(tmp_path / "out" / "spectra.h5", "r") as f:
        assert "PS" in f
        record = f["provenance/input_toml"][()]
        assert (record.decode() if isinstance(record, bytes) else record) == path.read_text()
        assert json.loads(f["provenance/resolved"][()])


_ONE_ORBITAL = """
[format]
version = [1, 0]
[units]
energy = "eV"
[hamiltonian.blocks]
h_imp = { real = [[-1.0, 0.0], [0.0, -1.0]] }
v = { real = [[0.5, 0.0], [0.0, 0.5]] }
h_bath = { real = [[-0.3, 0.0], [0.0, -0.3]] }
[[shell]]
l = 0
role = "valence"
n_bath = 2
n_valence_bath = 2
nominal_occupation = 1
[interaction.slater]
F_vv = [5.0]
[run]
outdir = "out"
"""
_SELFENERGY = """
[double_counting.fixed_occupation]
occupation = 1.05
[selfenergy.real_axis]
mesh = {min = -5.0, max = 5.0, n = 41}
broadening = 0.3
"""


@pytest.mark.mpi
@pytest.mark.parametrize("calculation", ["selfenergy", "susceptibility", "spectroscopy"])
def test_a_stopped_run_continues_where_it_was(calculation, tmp_path, monkeypatch):
    """The double counting and the ground state are finished when the run stops, and the self-energy has a unit too.
    The second run does none of it again, and leaves no folder behind."""
    from mpi4py import MPI

    from impurityModel.ed import greens_function, susceptibility

    comm = MPI.COMM_WORLD
    tmp_path = comm.bcast(tmp_path, root=0)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "in.toml"
    if comm.rank == 0 and calculation == "spectroscopy":
        _hubbard_i_input(tmp_path)
    elif comm.rank == 0:
        path.write_text(_ONE_ORBITAL + (_SELFENERGY if calculation == "selfenergy" else "[susceptibility]\n"))
    comm.Barrier()

    def stopped(*_args, **_kwargs):
        raise TimeoutError("the time limit, say")

    with monkeypatch.context() as patch:
        if calculation == "selfenergy":
            kernel_for = greens_function.lanczos_unit_kernel
            done = []

            def first_only(*args, **kwargs):
                kernel = kernel_for(*args, **kwargs)
                return lambda *unit: stopped() if done else done.append(kernel(*unit)) or done[0]

            patch.setattr(greens_function, "lanczos_unit_kernel", first_only)
        elif calculation == "susceptibility":
            patch.setattr(susceptibility, "susceptibility_from_ground_state", stopped)
        else:
            patch.setattr("impurityModel.ed.spectroscopy.spectroscopy_from_ground_state", stopped)
        with pytest.raises(Exception, match="the time limit"):
            cli.main(["run", str(path)])
    folder = tmp_path / "out" / f"restart-{calculation}-cluster"
    kept = {name.name.split("-")[0] for name in folder.iterdir()}
    assert kept == {"ground_state", "states"} | ({"double_counting", "unit"} if calculation == "selfenergy" else set())
    comm.Barrier()

    monkeypatch.setattr("impurityModel.ed.sector_search.find_ground_state_sector", stopped)
    monkeypatch.setattr("impurityModel.ed.gs_ensemble.find_ground_state_sector", stopped)
    assert cli.main(["run", str(path)]) == 0
    comm.Barrier()
    assert not folder.exists()
    assert [f for f in (tmp_path / "out").iterdir() if f.suffix == ".h5"]


@pytest.mark.parametrize("flag, expected", [("--check", "OK (spectroscopy"), ("--show-resolved", "spectroscopy")])
def test_run_can_stop_before_solving(tmp_path, monkeypatch, capsys, flag, expected):
    from mpi4py import MPI

    monkeypatch.chdir(tmp_path)
    assert cli.main(["run", str(_hubbard_i_input(tmp_path)), flag]) == 0
    assert not (tmp_path / "out").exists(), f"{flag} must not create outputs"
    if MPI.COMM_WORLD.rank == 0:
        assert expected in capsys.readouterr().out


# ------------------------------------------------------------------- verbosity


def test_the_run_table_verbosity_is_honoured_and_the_command_line_overrides_it():
    from types import SimpleNamespace

    resolved = SimpleNamespace(tables={"run": {"verbosity": 2}})
    assert run_cmd.effective_verbosity(_args(verbose=0), resolved) == 2
    assert run_cmd.effective_verbosity(_args(verbose=1), resolved) == 1
    assert run_cmd.effective_verbosity(_args(verbose=7), resolved) == 3
    resolved = SimpleNamespace(tables={"run": {"verbosity": 9}})
    assert run_cmd.effective_verbosity(_args(verbose=0), resolved) == 3
