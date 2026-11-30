"""The command line and the Python entry points (roadmap 2.2 step 9):
``python -m meg_qc`` runs the calculation's command line, the calculation
says where its results really are, a settings file that cannot be read stops
the run before anything is written and says why, the calculation is an entry
point of its own (the UTF-8 Windows console), and importing MEEGqc leaves
``sys.path`` alone. No test data: datasets without recordings."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from meg_qc.calculation import meg_qc_pipeline as pipe

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"
INTERNAL = REPO / "meg_qc" / "settings" / "settings_internal.ini"


def _dataset(path: Path) -> Path:
    """A dataset with a subject folder and no recording: a calculation runs
    through it in a second."""
    (path / "sub-01").mkdir(parents=True)
    (path / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    return path


def _env() -> dict:
    return dict(os.environ, PYTHONPATH=str(REPO), QT_QPA_PLATFORM="offscreen")


# --------------------------------------------------------------------------- #
# python -m meg_qc
# --------------------------------------------------------------------------- #
def test_python_m_meg_qc_runs_the_calculations_command_line(tmp_path):
    """It imported a package that never existed (meg_qc.calculating)."""
    out = subprocess.run([sys.executable, "-m", "meg_qc", "--help"], capture_output=True, text=True,
                         timeout=300, env=_env(), cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("usage: run-meegqc ") and "--inputdata" in out.stdout
    assert "run-meegqc-plotting --all" in out.stdout      # --run-all names its partner
    missing = subprocess.run([sys.executable, "-m", "meg_qc"], capture_output=True, text=True,
                             timeout=300, env=_env(), cwd=str(tmp_path))
    assert missing.returncode == 2 and "--inputdata" in missing.stderr


# --------------------------------------------------------------------------- #
# Where the results are
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("extra, where", [
    ([], "ds/derivatives/MEEGqc"),
    (["--analysis_mode", "new-profile", "--analysis_id", "p1"], "ds/derivatives/MEEGqc/profiles/p1"),
    (["--derivatives_output", "{out}", "--output_layout", "literal"], "out/MEEGqc"),
    (["--derivatives_output", "{out}"], "out/ds/derivatives/MEEGqc"),
], ids=["in the dataset", "a profile", "literal", "external"])
def test_the_calculation_says_where_its_results_are(tmp_path, monkeypatch, capsys, extra, where):
    """run_megqc printed <dataset>/derivatives/MEEGqc whatever the profile."""
    import meg_qc.test as cli
    ds = _dataset(tmp_path / "ds")
    argv = ["run-meegqc", "--inputdata", str(ds), "--config", str(SETTINGS), "--mem-reserve-gb", "0"]
    monkeypatch.setattr(sys, "argv", argv + [a.replace("{out}", str(tmp_path / "out")) for a in extra])
    cli.run_megqc()
    lines = [line for line in capsys.readouterr().out.splitlines()
             if line.startswith("Results are available under: ")]
    assert lines == [f"Results are available under: {tmp_path / where}"]
    assert (tmp_path / where).is_dir()


def test_a_new_profile_without_an_id_says_which_profile(tmp_path, monkeypatch, capsys):
    import meg_qc.test as cli
    ds = _dataset(tmp_path / "ds")
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", str(ds), "--config", str(SETTINGS),
                                      "--analysis_mode", "new-profile", "--mem-reserve-gb", "0"])
    cli.run_megqc()
    (line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("Results are")]
    (profile,) = (ds / "derivatives" / "MEEGqc" / "profiles").iterdir()
    assert line == f"Results are available under: {profile}"


def test_the_calculation_returns_the_analyses_it_wrote_into(tmp_path):
    first, second = _dataset(tmp_path / "a"), _dataset(tmp_path / "b")
    analyses = pipe.make_derivative_meg_qc(str(SETTINGS), str(INTERNAL), [str(first), str(second)],
                                           analysis_mode="new-profile", analysis_id="p2", mem_reserve_gb=0)
    assert [a.root for a in analyses] == [first / "derivatives" / "MEEGqc" / "profiles" / "p2",
                                          second / "derivatives" / "MEEGqc" / "profiles" / "p2"]


# --------------------------------------------------------------------------- #
# A settings file that cannot be read
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("content, why", [
    (None, "there is no such file"),
    ("[GENERAL]\nch_types = fnirs\n",
     "[GENERAL] ch_types = fnirs: it names none of the channel types MEEGqc analyzes (eeg, grad, mag)."),
    ("[GENERAL]\nch_types = mag\n", "[GENERAL] data_crop_tmin is missing."),
], ids=["missing", "no channel type", "a setting missing"])
def test_a_settings_file_that_cannot_be_read_stops_before_any_dataset(tmp_path, content, why):
    """It returned from the loop over datasets: the first dataset had its
    folders and description written, every other dataset was skipped, and
    nothing said why."""
    settings = tmp_path / "my settings.ini"
    if content is not None:
        settings.write_text(content)
    first, second = _dataset(tmp_path / "a"), _dataset(tmp_path / "b")
    with pytest.raises(ValueError) as caught:
        pipe.make_derivative_meg_qc(str(settings), str(INTERNAL), [str(first), str(second)], mem_reserve_gb=0)
    assert str(caught.value).startswith(f"The settings file {settings} could not be read: {why}")
    assert not (first / "derivatives").exists() and not (second / "derivatives").exists()


@pytest.mark.parametrize("section, key, sentence", [
    ("Filtering", "l_freq", "[Filtering] l_freq = abc: it must be a number of hertz (0, for example), or empty for "
                            "no high-pass filter."),
    ("Filtering", "h_freq", "[Filtering] h_freq = abc: it must be a number of hertz (140, for example), or empty for "
                            "no low-pass filter."),
    ("Epoching", "epoching_strategy", "[Epoching] epoching_strategy = abc: it must be one of auto, events, fixed."),
])
def test_an_invalid_filter_edge_or_strategy_stops_before_any_dataset(tmp_path, section, key, sentence):
    """M3.0c (a): these were read silently as no filter and as auto, and
    the calculation ran with them."""
    import configparser
    cp = configparser.ConfigParser()
    cp.read(SETTINGS)
    cp.set(section, key, "abc")
    settings = tmp_path / "s.ini"
    with open(settings, "w") as fh:
        cp.write(fh)
    first = _dataset(tmp_path / "a")
    with pytest.raises(ValueError) as caught:
        pipe.make_derivative_meg_qc(str(settings), str(INTERNAL), [str(first)], mem_reserve_gb=0)
    assert str(caught.value) == f"The settings file {settings} could not be read: {sentence}"
    assert not (first / "derivatives").exists()


def test_an_invalid_value_is_named_with_its_section_key_and_why(tmp_path):
    """M3.0b item 6: any invalid value was reported as a ch_types problem
    (``get_all_config_params`` returned None for every bad value)."""
    import configparser
    cp = configparser.ConfigParser()
    cp.read(SETTINGS)
    cp.set("Filtering", "downsample_to_hz", "abc")
    settings = tmp_path / "s.ini"
    with open(settings, "w") as fh:
        cp.write(fh)
    with pytest.raises(ValueError) as caught:
        pipe.make_derivative_meg_qc(str(settings), str(INTERNAL), [str(_dataset(tmp_path / "a"))], mem_reserve_gb=0)
    assert str(caught.value) == (
        f"The settings file {settings} could not be read: [Filtering] downsample_to_hz = abc: it must be a "
        "whole number of hertz (1000, for example), or False to skip resampling.")


def test_the_command_line_stops_on_unreadable_settings_too(tmp_path, monkeypatch):
    import meg_qc.test as cli
    settings = tmp_path / "broken.ini"
    settings.write_text("[GENERAL]\nch_types = none\n")
    first, second = _dataset(tmp_path / "a"), _dataset(tmp_path / "b")
    monkeypatch.setattr(sys, "argv", ["run-meegqc", "--inputdata", str(first), str(second),
                                      "--config", str(settings)])
    with pytest.raises(ValueError, match="broken.ini could not be read"):
        cli.run_megqc()
    assert not (first / "derivatives").exists() and not (second / "derivatives").exists()


@pytest.mark.parametrize("content, why", [
    (None, "there is no such file"),
    ("[GENERAL]\nch_types = fnirs\n",
     "[GENERAL] ch_types = fnirs: it names none of the channel types MEEGqc analyzes (eeg, grad, mag)."),
    ("[GENERAL]\nch_types = mag\n", "[GENERAL] data_crop_tmin is missing."),
], ids=["missing", "no channel type", "a setting missing"])
def test_the_gqi_stops_on_unreadable_settings_before_anything_is_made(tmp_path, monkeypatch, content, why):
    """``globalqualityindex`` with such a file stopped with ``KeyError:
    'ch_types'`` (or, for a file naming no channel type, silently) after it
    had made the first dataset's MEEGqc folder and a log."""
    import meg_qc.test as cli
    settings = tmp_path / "gqi settings.ini"
    if content is not None:
        settings.write_text(content)
    first, second = _dataset(tmp_path / "a"), _dataset(tmp_path / "b")
    monkeypatch.setattr(sys, "argv", ["globalqualityindex", "--inputdata", str(first), str(second),
                                      "--config", str(settings)])
    with pytest.raises(ValueError) as caught:
        cli.run_gqi()
    assert str(caught.value).startswith(f"The settings file {settings} could not be read: {why}")
    assert not (first / "derivatives").exists() and not (second / "derivatives").exists()


def test_the_gqi_reads_settings_as_the_calculation_does(tmp_path):
    """Called directly, the GQI says why it cannot read its settings and
    writes nothing (it returned silently for a file naming no channel type)."""
    from meg_qc.calculation.metrics.summary_report_GQI import generate_gqi_summary
    from meg_qc.outputs import analysis_for
    settings = tmp_path / "s.ini"
    settings.write_text("[GENERAL]\nch_types = fnirs\n")
    dataset = _dataset(tmp_path / "a")
    analysis = analysis_for(dataset, create=True)
    before = sorted(p for p in analysis.root.rglob("*"))
    with pytest.raises(ValueError, match="ch_types = fnirs: it names none of the channel types"):
        generate_gqi_summary(analysis, str(settings))
    assert sorted(p for p in analysis.root.rglob("*")) == before


# --------------------------------------------------------------------------- #
# The calculation is an entry point; importing changes nothing
# --------------------------------------------------------------------------- #
class _Console:
    def __init__(self):
        self.reconfigured = []

    def reconfigure(self, **kwargs):
        self.reconfigured.append(kwargs)

    def write(self, text):
        return len(text)

    def flush(self):
        pass


def test_the_calculation_makes_a_windows_console_utf8(tmp_path, monkeypatch):
    """A script that calls make_derivative_meg_qc itself (no console script
    in between) gets the console the console scripts get."""
    out, err = _Console(), _Console()
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    with pytest.raises(ValueError):    # stops at the settings: none is given
        pipe.make_derivative_meg_qc(str(tmp_path / "none.ini"), str(INTERNAL), str(tmp_path))
    utf8 = {"encoding": "utf-8", "errors": "replace", "line_buffering": True}
    assert utf8 in out.reconfigured and utf8 in err.reconfigured
    assert os.environ.get("PYTHONIOENCODING") == "utf-8"


@pytest.mark.parametrize("module", [
    "meg_qc.calculation.meg_qc_pipeline", "meg_qc.plotting.meg_qc_plots",
    "meg_qc.plotting.universal_html_report", "meg_qc.__main__", "meg_qc.test",
])
def test_importing_leaves_sys_path_alone(module, tmp_path):
    """The calculation added '.', './meg_qc/calculation' and four '../'
    folders for a documentation build that no longer exists, and the subject
    report the parent folders of the current one: whatever the user's
    current folder held became importable."""
    script = ("import sys\n"
              "before = list(sys.path)\n"
              f"import {module}\n"
              "print([p for p in sys.path if p not in before])\n")
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300,
                         env=_env(), cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_a_profile_id_is_made_in_one_place():
    import meg_qc.test as cli
    from meg_qc.outputs import location
    assert cli.timestamp_analysis_id is location.timestamp_analysis_id
    tree = ast.parse((REPO / "meg_qc" / "test.py").read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and "analysis_id" in n.name]


def test_prompt_toolkit_is_neither_imported_nor_required():
    """Its only use was the subject report's interactive selector, never
    called since the report draws everything; the dependency went with it."""
    imports = []
    for path in sorted((REPO / "meg_qc").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            imports += [(path.name, n) for n in names if n.split(".")[0] == "prompt_toolkit"]
    assert imports == []
    assert "prompt_toolkit" not in (REPO / "pyproject.toml").read_text(encoding="utf-8")


def test_the_example_calculation_script_calls_the_api_as_it_is(monkeypatch, tmp_path):
    """meg_qc/miscellaneous/examples/run_calculation_module.py, with the
    function it calls standing in: its arguments bind to the real signature,
    the defaults it leaves are valid, and the dataset, output folder and
    settings are the ones given on its command line (it held one machine's
    paths)."""
    import inspect
    import runpy
    from meg_qc.outputs.location import ANALYSIS_MODES
    real = inspect.signature(pipe.make_derivative_meg_qc)
    bound = []
    monkeypatch.setattr(pipe, "make_derivative_meg_qc",
                        lambda *a, **k: bound.append(real.bind(*a, **k)))
    script = REPO / "meg_qc" / "miscellaneous" / "examples" / "run_calculation_module.py"
    for argv in ([str(tmp_path / "ds")],
                 [str(tmp_path / "ds"), "--output", str(tmp_path / "out"), "--subjects", "009", "012",
                  "--jobs", "2", "--config", str(tmp_path / "mine.ini")]):
        monkeypatch.setattr(sys, "argv", [script.name, *argv])
        runpy.run_path(str(script), run_name="__main__")
    plain, given = bound
    for call in bound:
        call.apply_defaults()
        assert call.arguments["analysis_mode"] in ANALYSIS_MODES
        assert call.arguments["ds_paths"] == str(tmp_path / "ds")
    assert Path(plain.arguments["default_config_file_path"]) == SETTINGS
    assert Path(plain.arguments["internal_config_file_path"]) == INTERNAL
    assert (plain.arguments["sub_list"], plain.arguments["n_jobs"], plain.arguments["derivatives_base"]) == \
        ("all", 1, None)
    assert (given.arguments["default_config_file_path"], given.arguments["sub_list"], given.arguments["n_jobs"],
            given.arguments["derivatives_base"]) == (str(tmp_path / "mine.ini"), ["009", "012"], 2,
                                                      str(tmp_path / "out"))
