"""What MEEGqc's entry points do before anything else, and what importing a
module no longer does.

The UTF-8 Windows console used to be set up by importing the calculation
module, and the GUI and the report modules imported that module (mne, every
metric) only to get it, with ancpbids' fix for empty JSON files. Each entry
point now calls ``meg_qc.logs.utf8_console()`` itself, and the fix is applied
by the one raw dataset load (meg_qc.raw_dataset).
"""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _console_scripts():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    return sorted(set(re.findall(r'^[\w-]+ = "([\w.]+:\w+)"', section, re.M)))


#: Every console script, and the process the GUI starts for each run.
ENTRY_POINTS = _console_scripts() + ["meg_qc.miscellaneous.GUI.worker_entry:main"]


def test_the_console_scripts_are_the_ones_this_test_knows():
    assert set(ENTRY_POINTS) == {
        "meg_qc.miscellaneous.GUI.megqcGUI:run_megqc_gui", "meg_qc.test:run_megqc",
        "meg_qc.test:get_plots", "meg_qc.test:get_config", "meg_qc.test:run_gqi",
        "meg_qc.plugins.cli:main", "meg_qc.test:run_summarize", "meg_qc.test:run_convert_layout",
        "meg_qc.miscellaneous.GUI.worker_entry:main"}


class _Console:
    """A console stream that records how it was reconfigured."""

    def __init__(self):
        self.reconfigured = []
        self.text = []

    def reconfigure(self, **kwargs):
        self.reconfigured.append(kwargs)

    def write(self, text):
        self.text.append(text)
        return len(text)

    def flush(self):
        pass


class _Stopped(Exception):
    pass


@pytest.mark.parametrize("target", ENTRY_POINTS)
def test_every_entry_point_makes_a_windows_console_utf8(target, monkeypatch):
    module_name, name = target.split(":")
    if "GUI" in module_name:
        pytest.importorskip("PyQt6")
    module = importlib.import_module(module_name)
    if name == "run_megqc_gui":
        def stop():
            raise _Stopped
        monkeypatch.setattr(module, "_ensure_xcb_cursor", stop)
    out, err = _Console(), _Console()
    monkeypatch.setenv("PYTHONIOENCODING", "set by the test")
    monkeypatch.delenv("PYTHONIOENCODING")
    monkeypatch.setattr(sys, "argv", [name, "--help"])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    with pytest.raises((SystemExit, _Stopped)):
        getattr(module, name)()
    utf8 = {"encoding": "utf-8", "errors": "replace", "line_buffering": True}
    assert utf8 in out.reconfigured and utf8 in err.reconfigured, target
    assert os.environ.get("PYTHONIOENCODING") == "utf-8"


#: The console scripts with a command line, each with the names it is
#: installed under (pyproject's [project.scripts]).
_COMMAND_LINES = {
    "meg_qc.test:run_megqc": ("run-megqc", "run-meegqc"),
    "meg_qc.test:get_plots": ("run-megqc-plotting", "run-meegqc-plotting"),
    "meg_qc.test:get_config": ("get-megqc-config", "get-meegqc-config"),
    "meg_qc.test:run_gqi": ("globalqualityindex",),
    "meg_qc.test:run_summarize": ("meegqc-summarize",),
    "meg_qc.test:run_convert_layout": ("meegqc-convert-layout",),
    "meg_qc.plugins.cli:main": ("meegqc-plugins",),
}


def test_every_command_line_is_known_with_the_names_it_is_installed_under():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    installed = {}
    for name, target in re.findall(r'^([\w-]+) = "([\w.]+:\w+)"', section, re.M):
        installed.setdefault(target, []).append(name)
    assert {t: tuple(n) for t, n in installed.items() if "GUI" not in t} == _COMMAND_LINES


@pytest.mark.parametrize("target, name", [(t, n) for t, names in _COMMAND_LINES.items() for n in names],
                         ids=[n for names in _COMMAND_LINES.values() for n in names])
def test_every_command_line_names_itself_as_typed(target, name, monkeypatch, capsys):
    """Python 3.14's argparse names a program run with ``-m`` after the module
    (``python -m meg_qc``) instead of ``sys.argv[0]``, which the help of
    ``python -m meg_qc`` showed: every parser is given its name. Here every
    parser made without one gets what 3.14 would give, on any Python."""
    import argparse

    made = argparse.ArgumentParser.__init__

    def as_python_3_14(self, *args, **kwargs):
        if kwargs.get("prog") is None and not args:
            kwargs["prog"] = "python -m meg_qc"
        made(self, *args, **kwargs)

    module_name, function = target.split(":")
    module = importlib.import_module(module_name)
    monkeypatch.setattr(argparse.ArgumentParser, "__init__", as_python_3_14)
    monkeypatch.setattr(sys, "argv", [f"/env/bin/{name}", "--help"])
    with pytest.raises(SystemExit) as stopped:
        getattr(module, function)()
    assert stopped.value.code == 0
    assert capsys.readouterr().out.startswith(f"usage: {name} "), name


@pytest.mark.parametrize("module", [
    "meg_qc.plotting.meg_qc_plots", "meg_qc.plotting.meg_qc_dataset_plots",
    "meg_qc.plotting.meg_qc_dataset_qc_plots", "meg_qc.plotting.meg_qc_multi_dataset_plots",
    "meg_qc.miscellaneous.GUI.megqcGUI", "meg_qc.test",
])
def test_importing_a_report_module_or_the_gui_does_not_import_the_calculation(module):
    """A fresh interpreter: what an import pulls in is decided there."""
    if "GUI" in module:
        pytest.importorskip("PyQt6")
    script = (f"import sys, {module}\n"
              "print('meg_qc.calculation.meg_qc_pipeline' in sys.modules)")
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         timeout=300, env=env, cwd=str(REPO))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False", f"importing {module} imports the calculation"


def test_importing_the_calculation_changes_no_console():
    """Importing meg_qc_pipeline used to make the console UTF-8 (on Windows)."""
    script = ("import meg_qc.logs as logs\n"
              "calls = []\n"
              "logs.utf8_console = lambda *a, **k: calls.append(1)\n"
              "import meg_qc.calculation.meg_qc_pipeline\n"
              "print(calls)\n")
    env = dict(os.environ, PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         timeout=300, env=env, cwd=str(REPO))
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"
