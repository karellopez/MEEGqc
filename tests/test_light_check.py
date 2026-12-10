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
