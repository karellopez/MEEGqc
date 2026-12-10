"""scripts/ci_coverage.py: what CI's environment lacks of this one, hidden from the test processes,
and the commands CI's quality job runs (step T)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cc = _script("ci_coverage")


def _dist(*requires, top=None, files=()):
    return SimpleNamespace(requires=list(requires), read_text=lambda name: top,
                           files=[SimpleNamespace(parts=tuple(f.split("/"))) for f in files])


def test_the_closure_follows_requirements_extras_and_markers():
    installed = {
        "app-dep": _dist("Child_Lib>=1", "only-windows; sys_platform == 'win32'", "never; python_version < '3'"),
        "tool": _dist("helper", "fast-thing; extra == 'speed'"),
        "child-lib": _dist(), "helper": _dist(), "fast-thing": _dist(),
        "unrelated": _dist(),
    }
    found, missing = cc.closure(["app-dep", "tool[speed]>=2", "absent-one"], installed)
    assert set(found) == {"app-dep", "child-lib", "tool", "helper", "fast-thing", "absent-one"}
    assert found["tool"] == {"speed"} and missing == {"absent-one"}
    found, _ = cc.closure(["tool"], installed)
    assert "fast-thing" not in found                       # its extra was not asked for


def test_the_modules_of_a_distribution_come_from_top_level_or_its_files():
    assert cc.top_level_modules(_dist(top="sklearn\n\n")) == {"sklearn"}
    files = ("torch/__init__.py", "functorch/x.py", "six.py", "torch-2.dist-info/RECORD", "../../bin/torchrun",
             "__pycache__/six.pyc", "x.pth", "24eba0d76380778f559b__mypyc.so")
    assert cc.top_level_modules(_dist(files=files)) == {"torch", "functorch", "six"}


def test_what_ci_lacks_is_what_the_dev_extra_does_not_bring(monkeypatch, tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "meg_qc"\ndependencies = ["numpy"]\n'
                                             '[project.optional-dependencies]\ndev = ["pytest"]\n'
                                             'megnet = ["megnet-neuro"]\n')
    installed = {"numpy": _dist(top="numpy"), "pytest": _dist("pluggy", top="pytest\n_pytest"),
                 "pluggy": _dist(top="pluggy"), "megnet-neuro": _dist("torch", top="MEGnet"),
                 "torch": _dist(top="torch"), "pip": _dist(top="pip"), "meg-qc": _dist(top="meg_qc")}
    monkeypatch.setattr(cc, "installed_distributions", lambda: installed)
    assert cc.hidden(tmp_path) == {"distributions": ["megnet-neuro", "torch"], "modules": ["MEGnet", "torch"],
                                   "missing": []}


def test_the_dev_extra_of_this_repository_is_what_ci_installs():
    requirements = cc.dev_requirements(REPO)
    assert any(r.startswith("mne") for r in requirements) and any(r.startswith("pytest-xdist") for r in requirements)
    assert not any(r.startswith("megnet") for r in requirements)


def test_a_hidden_package_cannot_be_imported_nor_found_in_a_test_process(tmp_path):
    """pytest stands in for MEGnet: it is installed wherever this test runs."""
    site = cc.write_site(tmp_path / "site", {"distributions": ["pytest"], "modules": ["pytest", "_pytest"],
                                             "missing": []})
    env = cc.process_environment(tmp_path, site)
    code = ("import importlib.metadata as md, importlib.util as u\n"
            "try:\n    import pytest\nexcept ModuleNotFoundError:\n    print('import refused')\n"
            "print(u.find_spec('pytest'), u.find_spec('json') is not None)\n"
            "try:\n    md.version('pytest')\nexcept md.PackageNotFoundError:\n    print('no metadata')\n"
            "print('pytest' in {d.metadata['Name'] for d in md.distributions()})\n")
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.stdout.split("\n")[:4] == ["import refused", "None True", "no metadata", "False"], done.stderr
    assert env["QT_QPA_PLATFORM"] == "offscreen" and "MEEGQC_TEST_DATA" not in env
    assert env["PATH"].split(os.pathsep)[0] == sysconfig.get_path("scripts")   # MEEGqc's commands, as installed


def test_the_commands_are_ci_s_the_unit_tests_then_each_gui_file(tmp_path):
    commands = cc.commands(["unit", "gui"], tmp_path, 4)
    labels = [label for label, _ in commands]
    assert labels[0] == "unit" and labels[1:] == sorted(f"gui/{p.stem}" for p in (REPO / "tests" / "gui").glob("test_*.py"))
    unit = commands[0][1]
    assert unit[unit.index("--ignore=tests/gui") - 1] == "tests" and "--ignore=tests/realdata" in unit
    assert unit[unit.index("-n") + 1] == "4" and "--cov-append" not in unit
    assert all("--cov-append" in argv and "-n" not in argv for _, argv in commands[1:])
    serial = cc.commands(["unit"], tmp_path, 1)
    assert len(serial) == 1 and "-n" not in serial[0][1]
    gui_only = cc.commands(["gui"], tmp_path, 1)
    assert "--cov-append" not in gui_only[0][1] and "--cov-append" in gui_only[1][1]


def test_print_hidden_runs_nothing(capsys, monkeypatch):
    monkeypatch.setattr(cc, "hidden", lambda root=None: {"distributions": ["x"], "modules": ["x"], "missing": []})
    assert cc.main(["--print-hidden"]) == 0
    assert json.loads(capsys.readouterr().out)["distributions"] == ["x"]
