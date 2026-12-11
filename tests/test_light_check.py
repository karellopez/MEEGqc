"""scripts/light_check.py without its long parts: the parts chosen, the verdicts and the sentences
that say what failed, the summary (step T). The whole check is run by each step of the round."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    return module


lc = _script("light_check")


@pytest.mark.parametrize("parts, skip, chosen", [
    ("all", "", list(lc.ORDER)),
    ("code", "", ["ruff", "codespell", "unit", "gui", "quality"]),
    ("all", "light", ["ruff", "codespell", "unit", "gui", "quality", "golden", "megnet"]),
    ("all", "runs", ["ruff", "codespell", "unit", "gui", "quality"]),
    ("quality,ruff", "", ["ruff", "quality"]),
])
def test_the_parts_are_chosen_by_name_or_preset_and_kept_in_their_order(parts, skip, chosen):
    assert lc.chosen_parts(parts, skip) == chosen


def test_an_unknown_part_is_refused_with_the_parts():
    with pytest.raises(SystemExit, match="no part 'lint'; the parts are ruff, codespell"):
        lc.chosen_parts("lint", "")


JUNIT = """<testsuites><testsuite>
<testcase classname="tests.test_a" name="test_ok"/>
<testcase classname="tests.test_a" name="test_bad"><failure message="x"/></testcase>
<testcase classname="tests.test_b" name="test_skip"><skipped message="MEGnet is not installed"/></testcase>
<testcase classname="tests.test_b" name="test_err"><error message="y"/></testcase>
</testsuite></testsuites>"""


def test_failed_tests_are_named_from_the_junit_files(tmp_path):
    (tmp_path / "unit.xml").write_text(JUNIT)
    cases = lc.junit_cases([tmp_path / "unit.xml", tmp_path / "absent.xml"])
    assert cases == {"failed": ["tests.test_a::test_bad", "tests.test_b::test_err"],
                     "skipped": [("tests.test_b::test_skip", "MEGnet is not installed")], "run": 4}
    assert lc.failed_sentence("unit", cases, tmp_path / "log") == \
        "unit: 2 test(s) failed: tests.test_a::test_bad, tests.test_b::test_err"


def _check(tmp_path, **options) -> object:
    args = argparse.Namespace(work=tmp_path, base="HEAD", chosen=list(lc.ORDER), workers=1, data=None, corpus=[],
                              datasets="", **options)
    return lc.Check(args)


def test_a_test_part_fails_on_an_exit_code_and_names_the_tests_or_the_process(tmp_path):
    check = _check(tmp_path)
    (tmp_path / "unit.xml").write_text(JUNIT)
    procs = [{"label": "unit", "exit": 1, "seconds": 3.0}]
    res = check._verdict("unit", procs, [tmp_path / "unit.xml"])
    assert (res.verdict, res.seconds) == ("fail", 3.0) and "tests.test_a::test_bad" in res.sentence
    (tmp_path / "coverage" / "logs").mkdir(parents=True)
    (tmp_path / "coverage" / "logs" / "gui-test_gui.log").write_text("Fatal Python error: Segmentation fault\n")
    crashed = check._verdict("gui", [{"label": "gui/test_gui", "exit": 139, "seconds": 9.0}], [])
    assert crashed.sentence == "gui: gui/test_gui exited with 139: Fatal Python error: Segmentation fault"
    assert check._verdict("gui", [], []).verdict == "skip"
    assert check._verdict("unit", [{"label": "unit", "exit": 0, "seconds": 1.0}], []).verdict == "pass"


def test_the_quality_part_quotes_the_first_regression(tmp_path, monkeypatch):
    check = _check(tmp_path)

    def fake_run(argv, log, env=None, cwd=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Wrote x.\nNote: a note\nRegression: meg_qc/a.py: f has complexity 12, at most 10.\n"
                       "Regression: second\n2 regression(s) against the baseline.\n")
        return 1
    monkeypatch.setattr(lc, "run", fake_run)
    res = check.quality()
    assert res.verdict == "fail"
    assert res.sentence == "quality: 2 regression(s): meg_qc/a.py: f has complexity 12, at most 10."
    assert res.details["regressions"][1] == "second"


def test_parts_that_need_data_are_skipped_and_say_what_to_give(tmp_path):
    check = _check(tmp_path)
    assert check.golden().sentence == "golden: no fixture bundle (--data or MEEGQC_TEST_DATA)"
    assert check.light().sentence == "light: no corpus (--corpus or MEEGQC_CORPUS)"


def test_megnet_is_skipped_where_it_is_not_installed_and_judged_from_its_runs(tmp_path, monkeypatch):
    check = _check(tmp_path)
    monkeypatch.setattr(lc.importlib.util, "find_spec", lambda name: None)
    res = check.megnet()
    assert res.verdict == "skip" and "MEGnet is not installed" in res.sentence
    seen = {"files": 4, "report_names_its_reference": True}
    monkeypatch.setattr(lc.importlib.util, "find_spec", lambda name: object())
    assert check.megnet().sentence == "megnet: no fixture bundle (--data or MEEGQC_TEST_DATA)"
    check.results["golden"] = lc.Result("golden", details={"megnet_G2": seen})
    check.results["light"] = lc.Result("light", details={"runs": {"megnet": {"verdict": "equal", "megnet": seen}}})
    assert check._megnet_runs() == []
    check.results["light"].details["runs"]["megnet"] = {"verdict": "equal", "megnet": {"files": 0}}
    check.results["golden"].details["megnet_G2"] = {"files": 0, "report_names_its_reference": False}
    problems = check._megnet_runs()
    assert problems[0].startswith("the golden G2 run shows no MEGnet reference")
    assert problems[1] == "the light MEGnet run: equal, {'files': 0}"


def test_the_summary_gives_each_part_its_verdict_time_and_sentence():
    summary = {"base": "157c3336", "wall_seconds": 900.0, "parts": [
        {"part": "ruff", "verdict": "pass", "seconds": 2.0, "sentence": ""},
        {"part": "unit", "verdict": "fail", "seconds": 150.0, "sentence": "unit: 1 test(s) failed: t::x"}]}
    lines = lc.summary_lines(summary)
    assert lines[0] == "Light check against 157c3336: wall time 900 s"
    assert "| unit | fail | 150 | unit: 1 test(s) failed: t::x |" in lines
    assert lines[-1] == "Verdict: FAILED (unit)."


def test_a_check_of_the_chosen_parts_writes_its_summary(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lc.Check, "ruff", lambda self: lc.Result("ruff"))
    monkeypatch.setattr(lc.Check, "codespell", lambda self: lc.Result("codespell", "fail", sentence="codespell: x"))
    assert lc.main(["--parts", "ruff,codespell", "--work", str(tmp_path)]) == 1
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert [(p["part"], p["verdict"]) for p in summary["parts"]] == [("ruff", "pass"), ("codespell", "fail")]
    assert "Verdict: FAILED (codespell)." in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert lc.main(["--parts", "ruff", "--work", str(tmp_path)]) == 0


def test_the_light_part_names_each_run_not_equal_with_its_first_difference():
    runs = [{"run": "ds_a", "verdict": "equal", "lines": []},
            {"run": "ds_b", "verdict": "differs", "lines": ["values moved: 1 group(s), 3 item(s)",
                                                            "  values moved: desc-STDs_meg.tsv STD all: 3 value(s)"]},
            {"run": "ds_c", "verdict": "failed", "detail": "calculation exit 1: ValueError: x"}]
    assert lc.light_sentence(runs) == ("light: 2 run(s) not equal to the base: ds_b differs (values moved: "
                                       "desc-STDs_meg.tsv STD all: 3 value(s)); ds_c failed (calculation exit 1: "
                                       "ValueError: x)")


# ── MEGnet's tests, found in the tests' own code (C5.4) ───────────────────────

_SKIPPING = '''import pytest
from x import find

if find("megnet") is None:
    pytest.skip("the MEGnet plugin is not installed", allow_module_level=True)


def test_a():
    pass
'''

_INSIDE = '''import pytest


def test_needs_it():
    if not plugins():
        pytest.skip("MEGnet's libraries are not installed here")


@pytest.mark.skipif(no_megnet(), reason="the editor shows [MEGNET] only with it")
def test_marked():
    pass


def test_other_reason():
    pytest.skip("this meg_qc was installed before the megnet extra existed")


class TestGroup:
    def test_method(self):
        pytest.importorskip("MEGnet")

    def helper(self):
        pytest.skip("MEGnet")


def test_fixture_of_the_module(needs_megnet_here):
    pass


def test_fixture_of_a_conftest(megnet_dataset):
    pass


def test_plain(tmp_path):
    pass


@pytest.fixture
def needs_megnet_here():
    pytest.skip("MEGnet is not installed")


def helper():
    pytest.skip("MEGnet is not installed")
'''

_CONFTEST = '''import pytest


@pytest.fixture
def megnet_dataset():
    pytest.skip("no MEGnet here")


def megnet_helper():
    pytest.skip("MEGnet")
'''


def _tests_tree(root: Path) -> None:
    (root / "tests" / "gui").mkdir(parents=True)
    (root / "tests" / "conftest.py").write_text(_CONFTEST)
    (root / "tests" / "test_inside.py").write_text(_INSIDE)
    (root / "tests" / "gui" / "test_skipping.py").write_text(_SKIPPING)
    (root / "tests" / "test_megnet_named.py").write_text("def test_x():\n    pass\n")
    (root / "tests" / "helpers.py").write_text(_INSIDE)          # not a test file


def test_megnet_s_tests_are_found_by_their_own_skips_not_a_list(tmp_path):
    """A test that skips where MEGnet is missing says so in its skip: found in the test, at its module's top,
    in a skipif mark, an importorskip or a fixture it asks for (its module's or a conftest's); a skip for
    another reason (the megnet extra, in lower case) is not one of them."""
    _tests_tree(tmp_path)
    found = lc.megnet_tests(tmp_path)
    assert found == {"named": ["tests/test_megnet_named.py"], "skipping": [
        "tests/gui/test_skipping.py",
        "tests/test_inside.py::test_needs_it", "tests/test_inside.py::test_marked",
        "tests/test_inside.py::TestGroup::test_method", "tests/test_inside.py::test_fixture_of_the_module",
        "tests/test_inside.py::test_fixture_of_a_conftest"]}


def test_megnet_s_tests_of_this_repository_include_those_a_hand_kept_list_missed():
    """Up to C5 the part ran three files named in the script; the provenance test of
    tests/test_ecg_eog_reference.py, which needs MEGnet, failed unseen (3.3c4 to C4)."""
    found = lc.megnet_tests()
    assert {"tests/test_head_and_megnet_reports.py", "tests/test_megnet_plugin_code.py",
            "tests/realdata/test_megnet_plugin.py"} <= set(found["named"])
    assert "tests/test_ecg_eog_reference.py::test_the_provenance_reads_the_primary_reference_not_a_plugins" in \
        found["skipping"]
    assert "tests/gui/test_gui.py::test_megnet_combine_settings_follow_their_switch" in found["skipping"]
    assert not any(nid.startswith("tests/test_update_helper.py") for nid in found["skipping"])


def test_each_gui_file_runs_in_a_process_of_its_own():
    assert lc.processes_for(["tests/test_a.py", "tests/gui/test_g.py::t1", "tests/b.py::x",
                              "tests/gui/test_g.py::t2", "tests/gui/test_f.py"]) == [
        ("tests", ["tests/test_a.py", "tests/b.py::x"]), ("gui-test_f", ["tests/gui/test_f.py"]),
        ("gui-test_g", ["tests/gui/test_g.py::t1", "tests/gui/test_g.py::t2"])]
    assert lc.processes_for(["tests/gui/test_g.py"]) == [("gui-test_g", ["tests/gui/test_g.py"])]


def test_megnet_s_tests_run_each_process_and_say_what_failed_or_still_skipped(tmp_path, monkeypatch):
    check = _check(tmp_path)
    check.args.data = tmp_path
    monkeypatch.setattr(lc, "megnet_tests", lambda: {"named": ["tests/test_megnet_a.py"],
                                                     "skipping": ["tests/gui/test_g.py::t"]})
    calls = []

    def fake_run(argv, log, env=None, cwd=None):
        calls.append((argv[3:argv.index("-q")], log.name, env["MEEGQC_TEST_DATA"]))
        junit = Path(next(a for a in argv if a.startswith("--junitxml="))[len("--junitxml="):])
        junit.parent.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("crashed\n")
        if "gui" in junit.name:
            junit.write_text('<testsuite><testcase classname="tests.gui.test_g" name="t"><skipped message="MEGnet is '
                             'not installed"/></testcase></testsuite>')
            return 0
        junit.write_text(JUNIT)
        return 1
    monkeypatch.setattr(lc, "run", fake_run)
    problems = check._megnet_tests()
    assert calls == [(["tests/test_megnet_a.py"], "megnet_tests.log", str(tmp_path)),
                     (["tests/gui/test_g.py::t"], "megnet_gui-test_g.log", str(tmp_path))]
    assert problems == ["MEGnet's tests: 2 test(s) failed: tests.test_a::test_bad, tests.test_b::test_err",
                        "2 of MEGnet's tests skipped: tests.test_b::test_skip"]
    assert check.megnet_found == {"named": ["tests/test_megnet_a.py"], "skipping": ["tests/gui/test_g.py::t"],
                                  "tests_run": 5}


def test_a_crash_without_a_failed_test_is_said_from_its_log(tmp_path, monkeypatch):
    check = _check(tmp_path)
    check.args.data = tmp_path
    monkeypatch.setattr(lc, "megnet_tests", lambda: {"named": ["tests/gui/test_g.py"], "skipping": []})

    def fake_run(argv, log, env=None, cwd=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("Fatal Python error: Segmentation fault\n")
        return 139
    monkeypatch.setattr(lc, "run", fake_run)
    assert check._megnet_tests() == ["MEGnet's tests did not pass: Fatal Python error: Segmentation fault"]


def test_the_megnet_part_says_how_many_tests_ran_with_it(tmp_path, monkeypatch):
    check = _check(tmp_path)
    check.args.data = tmp_path
    monkeypatch.setattr(lc.importlib.util, "find_spec", lambda name: object())
    check.megnet_problems, check.megnet_seconds = [], 12.0
    check.megnet_found = {"named": ["a", "b", "c"], "skipping": ["d", "e"], "tests_run": 60}
    res = check.megnet()
    assert (res.verdict, res.seconds) == ("pass", 12.0)
    assert res.sentence == ("megnet: 60 test(s) run with MEGnet: the files named for it (3) and what skips "
                            "without it (2 test(s) or file(s))")
    check.megnet_problems = ["MEGnet's tests: 1 test(s) failed: t::x"]
    assert check.megnet().sentence.startswith("megnet: MEGnet's tests: 1 test(s) failed: t::x; 60 test(s) run")
