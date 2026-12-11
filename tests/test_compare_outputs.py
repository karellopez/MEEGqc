"""scripts/compare_outputs.py and scripts/golden_runs.py, on synthetic trees
(the golden runs themselves are tests/realdata/test_golden_outputs.py)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _script("compare_outputs")
golden = _script("golden_runs")


def _tree(base: Path, files: dict) -> Path:
    for rel, text in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return base


STDS = "Name\tType\tSTD all\nMEG0111\tmag\t1.0\nMEG0121\tmag\t2.0\n"
STDS_REORDERED = "Name\tType\tSTD all\nMEG0121\tmag\t2.0\nMEG0111\tmag\t1.0\n"


def _run(a, b, *flags):
    return compare.main([str(a), str(b), *flags])


def test_equal_trees_compare_equal_in_both_modes(tmp_path):
    files = {"calculation/x_desc-STDs_meg.tsv": STDS, "profile_manifest.json": '{"a": 1}'}
    a, b = _tree(tmp_path / "a", files), _tree(tmp_path / "b", files)
    assert _run(a, b) == 0
    assert _run(a, b, "--strict-order") == 0


def test_rows_in_another_order_pass_only_without_strict_order(tmp_path):
    a = _tree(tmp_path / "a", {"t_desc-STDs_meg.tsv": STDS})
    b = _tree(tmp_path / "b", {"t_desc-STDs_meg.tsv": STDS_REORDERED})
    assert _run(a, b) == 0                       # aligned on Name: equal-aligned
    assert _run(a, b, "--strict-order") == 1     # order is content


_LEVELS = ("level\tname\tparts\tstarted\tended\telapsed_seconds\telapsed\tsummed_seconds\tsummed\n"
           "dataset\tds\t2 recordings\t{t}\t{t}\t{s}\t{s} s\t{s}\t{s} s\n"
           "subject\tsub-01\t1 recording\t{t}\t{t}\t{s}\t{s} s\t{s}\t{s} s\n")
_STAGES = ("level\tname\tstage\tstage_id\tstarted\tended\telapsed_seconds\telapsed\tprocess\n"
           "dataset\tds\tSettings and the list of recordings\tsetup\t{t}\t{t}\t{s}\t{s} s\t{p}\n"
           "recording\tsub-01_task-x_meg\tSTD\tSTD\t{t}\t{t}\t{s}\t{s} s\t{p}\n")
_OLD_TIMINGS = ("subject\trecording\tstage\tstarted\tseconds\tprocess\tlevel\tended\tsummed_seconds\tparts\n"
                "sub-01\tsub-01_task-x_meg\tSTD\t{t}\t{s}\t{p}\tstage\t{t}\tn/a\tn/a\n")


@pytest.mark.parametrize("name, text", [("_timings.tsv", _LEVELS), ("_stages.tsv", _STAGES),
                                        ("_timings.tsv", _OLD_TIMINGS)], ids=["levels", "stages", "until step A"])
def test_timings_files_are_compared_by_the_rows_they_name(tmp_path, name, text):
    rel = f"logs/2026-11-29_101010_calculation{name}"
    a = _tree(tmp_path / "a", {rel: text.format(t="2026-11-29T10:10:10.000", s="1.5", p="7")})
    b = _tree(tmp_path / "b", {rel: text.format(t="2026-11-29T11:11:11.111", s="2.6", p="8")})
    # Clocks, durations and process ids differ from run to run.
    assert _run(a, b) == 0 and _run(a, b, "--strict-order") == 0
    c = _tree(tmp_path / "c", {rel: text.format(t="2026-11-29T10:10:10.000", s="1.5", p="7")
                               .replace("sub-01", "sub-02")})
    assert _run(a, c) == 1 and _run(a, c, "--strict-order") == 1


def test_timings_files_of_another_shape_differ_and_say_so(tmp_path):
    rel = "logs/2026-11-29_101010_calculation_timings.tsv"
    a = _tree(tmp_path / "a", {rel: _OLD_TIMINGS.format(t="x", s="1", p="1")})
    b = _tree(tmp_path / "b", {rel: _LEVELS.format(t="x", s="1", p="1")})
    report = tmp_path / "report.json"
    assert _run(a, b, "--json-out", str(report)) == 1
    (entry,) = json.loads(report.read_text())["files"]
    assert entry["status"] == "diff"
    assert entry["note"] == "timings named by ['subject', 'recording', 'stage'] vs ['level', 'name']"


def test_numbers_within_the_tolerance_are_equal_and_counted(tmp_path, capsys):
    a = _tree(tmp_path / "a", {"t.tsv": "Name\tv\nA\t1.0\n"})
    b = _tree(tmp_path / "b", {"t.tsv": "Name\tv\nA\t1.0000000000001\n"})
    c = _tree(tmp_path / "c", {"t.tsv": "Name\tv\nA\t1.001\n"})
    assert _run(a, b, "--strict-order") == 0
    assert "within RTOL=1e-09 1 " in capsys.readouterr().out
    assert _run(a, c, "--strict-order") == 1


def test_a_file_on_one_side_only_is_a_difference(tmp_path):
    a = _tree(tmp_path / "a", {"x.json": "{}", "y.json": "{}"})
    b = _tree(tmp_path / "b", {"x.json": "{}"})
    assert _run(a, b) == 1


def test_run_stamps_and_times_are_masked(tmp_path):
    a = _tree(tmp_path / "a", {"logs/2026-11-25_193347_calculation.log": "anything",
                               "config/desc-UsedSettingsDate20261125Time193347_settings.ini": "[x]\n",
                               "profile_manifest.json": json.dumps({"timestamp": "2026-11-25T19:33:47",
                                                                    "meg_qc_version": "1.2.0", "mode": "x"})})
    b = _tree(tmp_path / "b", {"logs/2026-11-26_080000_calculation.log": "other text",
                               "config/desc-UsedSettingsDate20261126Time080000_settings.ini": "[x]\n",
                               "profile_manifest.json": json.dumps({"timestamp": "2026-11-26T08:00:00",
                                                                    "meg_qc_version": "1.3.0", "mode": "x"})})
    assert _run(a, b, "--strict-order") == 0
    (b / "profile_manifest.json").write_text(json.dumps({"timestamp": "t", "mode": "y"}), encoding="utf-8")
    assert _run(a, b, "--strict-order") == 1


def test_lists_in_another_order_pass_only_without_strict_order(tmp_path):
    a = _tree(tmp_path / "a", {"m.json": json.dumps({"metrics": [{"m": "STD"}, {"m": "PSD"}]})})
    b = _tree(tmp_path / "b", {"m.json": json.dumps({"metrics": [{"m": "PSD"}, {"m": "STD"}]})})
    assert _run(a, b) == 0
    assert _run(a, b, "--strict-order") == 1


def test_the_paths_of_two_runs_copies_of_the_data_are_masked(tmp_path):
    """Each tree's work folder is found above its out_<tag> folder: a path into
    a run's copy of the data, wherever the run was made, compares equal."""
    one = tmp_path / "work1" / "out_a" / "G1"
    two = tmp_path / "elsewhere" / "work2" / "out_b" / "G1"
    _tree(one, {"r.json": json.dumps({"source": str(tmp_path / "work1" / "data" / "a" / "G1" / "ds" / "x.fif")})})
    _tree(two, {"r.json": json.dumps({"source": str(tmp_path / "elsewhere" / "work2" / "data" / "b" / "G1"
                                                    / "ds" / "x.fif")})})
    assert _run(one, two, "--strict-order") == 0
    three = tmp_path / "work3" / "out_c" / "G1"
    _tree(three, {"r.json": json.dumps({"source": str(tmp_path / "work3" / "data" / "c" / "G1" / "other.fif")})})
    assert _run(one, three, "--strict-order") == 1


def test_a_headerless_one_byte_table_is_compared_as_bytes(tmp_path):
    a = _tree(tmp_path / "a", {"x_desc-stimulus_eeg.tsv": "\n"})
    b = _tree(tmp_path / "b", {"x_desc-stimulus_eeg.tsv": "\n"})
    c = _tree(tmp_path / "c", {"x_desc-stimulus_eeg.tsv": "x"})
    assert _run(a, b, "--strict-order") == 0
    assert _run(a, c, "--strict-order") == 1


# --------------------------------------------------------------------------- #
# The runner records the tree's version
# --------------------------------------------------------------------------- #
def test_a_run_records_the_version_of_the_tree_it_runs(tmp_path):
    """Not the version installed in this Python (PROGRESS 1.14, observation f)."""
    tree = tmp_path / "tree"
    (tree / "meg_qc").mkdir(parents=True)
    shutil.copy(REPO / "meg_qc" / "__init__.py", tree / "meg_qc" / "__init__.py")
    (tree / "pyproject.toml").write_text('[project]\nname = "meg_qc"\nversion = "9.8.7"\n', encoding="utf-8")
    stale = tree / "meg_qc.egg-info"  # left in a checkout by an old build
    stale.mkdir()
    (stale / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: meg_qc\nVersion: 0.0.1\n", encoding="utf-8")
    env = golden.child_environment(tree, tmp_path / "work", "t")
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    done = subprocess.run([sys.executable, "-c", "import meg_qc, sys; print(meg_qc.__version__, meg_qc.__file__)"],
                          cwd=elsewhere, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    version, where = done.stdout.split()
    assert version == "9.8.7"
    assert Path(where).parent == tree / "meg_qc"


def test_the_runner_refuses_a_run_without_the_bundle(tmp_path, monkeypatch):
    monkeypatch.delenv("MEEGQC_TEST_DATA", raising=False)
    with pytest.raises(SystemExit, match="no fixture bundle"):
        golden.main(["--tree", str(REPO), "--tag", "x", "--work", str(tmp_path)])
    with pytest.raises(SystemExit, match="no variant G9"):
        golden.main(["--tree", str(REPO), "--tag", "x", "--work", str(tmp_path), "--data", str(tmp_path),
                     "--only", "G9"])


# --------------------------------------------------------------------------- #
# A report page's payloads in the form before 3.1d and in today's
# --------------------------------------------------------------------------- #
def _page(scripts: str) -> str:
    return f"<html><body><div data-payload-id='lazy-payload-1'></div>\n{scripts}\n<p>text</p></body></html>\n"


def _figures():
    import plotly.graph_objects as go
    return [go.Figure(go.Scatter(x=[0.0, 1.5, 3.0], y=[1, 2, 3], name="a"), layout={"template": "plotly_white"}),
            go.Figure(go.Heatmap(z=[[1.0, 2.0], [3.0, 4.0]]), layout={"template": "plotly_white"}),
            go.Figure(go.Bar(x=["a", "b"], y=[1.5, None]))]


def _old_form() -> str:
    """The payloads as a page held them before 3.1d: each figure with its
    own template and its numbers as lists (plotly's copy, plotly's encoder)."""
    import plotly.graph_objects as go
    from plotly.utils import PlotlyJSONEncoder
    scripts = "".join(
        f"<script id='lazy-payload-{n}' type='application/json'>"
        + json.dumps({"figure": go.Figure(fig).to_plotly_json(), "config": {"responsive": True, "displaylogo": False},
                      "controls": [], "kind": "Other"}, cls=PlotlyJSONEncoder, separators=(",", ":"))
        + "</script>" for n, fig in enumerate(_figures(), 1))
    return _page(scripts)


#: Report pages of the forms of 3.1d and 3.1e, as the dataset-level reports wrote them until 3.3c3 deleted their code:
#: made by tests/test_compare_outputs.py of 08a93377 (its _new_form and _values_once_form), kept so that
#: compare_outputs still reads pages a run of an earlier commit wrote.
OLD_PAGES = Path(__file__).resolve().parent / "fixtures" / "old_pages"


def _new_form() -> str:
    """The figures of :func:`_figures` as a page held them since 3.1d (each plot template once, binary arrays)."""
    return (OLD_PAGES / "templates_once.html").read_text(encoding="utf-8")


def test_a_page_of_either_form_compares_with_the_other_value_by_value(tmp_path):
    """Since 3.1d a page holds each plot template once and a payload names it,
    and a payload's numbers are plotly's binary arrays: read as the page draws
    them, the payloads of a page of either form equal the other's, number by
    number, and the template elements are not page text."""
    new = _new_form()
    assert "class='plot-template'" in new and new.count("plot-template") == 2  # plotly_white and the default
    if '"bdata"' in new:  # plotly 6 and later
        assert '"x":[0.0,1.5,3.0]' in _old_form()
    rel = "reports/desc-datasetQaReport_meg.html"
    a, b = _tree(tmp_path / "a", {rel: _old_form()}), _tree(tmp_path / "b", {rel: new})
    assert _run(a, b, "--strict-order") == 0
    assert _run(b, a, "--strict-order") == 0
    assert _run(a, b) == 0
    drawn = compare.payloads_as_drawn(new)
    assert drawn[0]["figure"]["layout"]["template"]["layout"]["paper_bgcolor"] == "white"


@pytest.mark.parametrize("change", ["a number", "a template's value", "a template not in the page",
                                    "a payload naming another template"])
def test_a_page_whose_payloads_differ_as_drawn_differs(tmp_path, change):
    import base64

    import numpy as np
    new = _new_form()
    if change == "a number":
        if '"bdata"' in new:
            old_bdata = base64.b64encode(np.array([0.0, 1.5, 3.0]).tobytes()).decode()
            new = new.replace(old_bdata, base64.b64encode(np.array([0.0, 1.5, 3.5]).tobytes()).decode(), 1)
        else:
            new = new.replace('"x":[0.0,1.5,3.0]', '"x":[0.0,1.5,3.5]', 1)
    elif change == "a template's value":
        new = new.replace('"paper_bgcolor":"white"', '"paper_bgcolor":"black"', 1)
    elif change == "a template not in the page":
        import re
        new = re.sub(r"<script id='lazy-template-1' class='plot-template'[^>]*>.*?</script>", "", new, flags=re.S)
        assert "lazy-template-1'" not in new and '"template":"lazy-template-1"' in new
    else:
        new = new.replace('"template":"lazy-template-1"', '"template":"lazy-template-2"', 1)
    rel = "reports/desc-datasetQaReport_meg.html"
    a, b = _tree(tmp_path / "a", {rel: _old_form()}), _tree(tmp_path / "b", {rel: new})
    assert _run(a, b, "--strict-order") == 1


# --------------------------------------------------------------------------- #
# A page whose payloads store shared arrays once (the report option, M3.1e)
# --------------------------------------------------------------------------- #
def _shared_figure():
    import numpy as np
    import plotly.graph_objects as go
    values = np.linspace(0.0, 1.0, 50) ** 2
    return go.Figure([go.Violin(y=values, name="all"), go.Box(y=values, name="box"),
                      go.Scatter(x=np.zeros(50), y=values, mode="markers")])


def _values_once_form(values_once: bool = True) -> str:
    """:func:`_shared_figure` in a page with its shared arrays stored once (the report option of 3.1e, removed in
    3.3c3 with the code that wrote such pages) or without."""
    return (OLD_PAGES / ("values_once.html" if values_once else "values_plain.html")).read_text(encoding="utf-8")


def test_a_page_with_arrays_stored_once_compares_with_the_page_without_value_by_value(tmp_path):
    once, plain = _values_once_form(), _values_once_form(False)
    assert '"sharedArrays"' in once and '"sharedArray":0' in once and '"sharedArrays"' not in plain
    rel = "reports/desc-datasetQaReport_meg.html"
    a, b = _tree(tmp_path / "a", {rel: plain}), _tree(tmp_path / "b", {rel: once})
    assert _run(a, b, "--strict-order") == 0 and _run(b, a, "--strict-order") == 0
    drawn = compare.payloads_as_drawn(once)
    assert "sharedArrays" not in drawn[0] and drawn == compare.payloads_as_drawn(plain)


@pytest.mark.parametrize("change", ["a stored value", "a name of another array", "a name the page lacks"])
def test_a_page_whose_stored_arrays_differ_differs(tmp_path, change):
    once = _values_once_form()
    if change == "a stored value":
        start = once.index('"sharedArrays":[') + len('"sharedArrays":[')
        if '"bdata"' in once[start:]:  # plotly 6 and later: the stored array's last number, another
            import base64

            import numpy as np
            at = once.index('"bdata":"', start) + len('"bdata":"')
            end = once.index('"', at)
            numbers = np.frombuffer(base64.b64decode(once[at:end]), dtype="f8").copy()
            numbers[-1] = 0.5
            once = once[:at] + base64.b64encode(numbers.tobytes()).decode() + once[end:]
        else:
            once = once[:start] + once[start:].replace("1.0]", "0.5]", 1)  # its last number
    elif change == "a name of another array":
        once = once.replace('{"sharedArray":0}', '{"sharedArray":1}', 1)
        assert '"sharedArray":1' in once
    else:
        once = once.replace('{"sharedArray":0}', '{"sharedArray":9}', 1)
    rel = "reports/desc-datasetQaReport_meg.html"
    a, b = _tree(tmp_path / "a", {rel: _values_once_form(False)}), _tree(tmp_path / "b", {rel: once})
    assert _run(a, b, "--strict-order") == 1


# --------------------------------------------------------------------------- #
# Runs of an exported commit against runs of a working tree (step T)
# --------------------------------------------------------------------------- #
def test_the_source_tree_a_traceback_names_is_masked(tmp_path):
    """A recorded error names the module that raised it: in the exported commit's folder for one run,
    in the working tree for the other. Equal once both trees are given, different without."""
    record = '{{"traceback": "File \\"{tree}/meg_qc/calculation/x.py\\", line 3"}}'
    a = _tree(tmp_path / "a", {"errors.json": record.format(tree=tmp_path / "work" / "tree_ref-1")})
    b = _tree(tmp_path / "b", {"errors.json": record.format(tree=REPO)})
    assert _run(a, b) == 1
    assert _run(a, b, "--source", str(tmp_path / "work" / "tree_ref-1"), "--source", str(REPO)) == 0
    c = _tree(tmp_path / "c", {"errors.json": record.format(tree=REPO).replace("line 3", "line 4")})
    assert _run(a, c, "--source", str(tmp_path / "work" / "tree_ref-1"), "--source", str(REPO)) == 1


def test_a_progress_records_errors_are_compared_without_their_times(tmp_path):
    line = '{{"recording": "r", "errors": [{{"metric": "ECG", "timestamp": "{t}"}}], "t": "{t}"}}\n'
    a = _tree(tmp_path / "a", {".progress/sub-1.jsonl": line.format(t="2026-12-10T11:08:56Z")})
    b = _tree(tmp_path / "b", {".progress/sub-1.jsonl": line.format(t="2026-12-10T11:09:21Z")})
    assert _run(a, b) == 0
    c = _tree(tmp_path / "c", {".progress/sub-1.jsonl": line.format(t="x").replace("ECG", "EOG")})
    assert _run(a, c) == 1


@pytest.mark.parametrize("offered, asked, given", [
    ({"--qa-subject", "--qa-dataset", "--qc-dataset", "--all"}, ("--qa-subject", "--qa-dataset", "--qc-dataset"),
     ["--qa-subject", "--qa-dataset", "--qc-dataset"]),
    # decision 16's flags: the old ones are the same report, once
    ({"--subject-report", "--dataset-report", "--all-reports"}, ("--qa-subject", "--qa-dataset", "--qc-dataset"),
     ["--subject-report", "--dataset-report"]),
    ({"--subject-report", "--dataset-report", "--all-reports", "--qa-subject"}, ("--all",), ["--all-reports"]),
    # a new name asked of a commit made before the rename: every flag of its group that commit offers
    ({"--qa-subject", "--qa-dataset", "--qc-dataset"}, ("--subject-report", "--dataset-report"),
     ["--qa-subject", "--qa-dataset", "--qc-dataset"]),
    ({"--qa-multi-dataset", "--qc-multi-dataset", "--all"}, ("--multi-dataset-report", "--all-reports"),
     ["--qa-multi-dataset", "--qc-multi-dataset", "--all"]),
    ({"--qa-subject"}, ("--njobs",), ["--njobs"]),
])
def test_a_run_gets_the_report_flags_its_trees_command_offers(monkeypatch, offered, asked, given):
    monkeypatch.setattr(golden, "offered_flags", lambda tree, env: offered)
    assert golden.plot_flags(REPO, {}, asked) == given


def test_the_flags_offered_are_read_from_the_trees_own_help(tmp_path):
    env = golden.child_environment(REPO, tmp_path, "t")
    offered = golden.offered_flags(REPO, env)
    assert {"--inputdata", "--njobs"} <= offered and offered & {"--qa-subject", "--subject-report"}


def test_a_table_of_twenty_thousand_columns_that_gains_one_is_compared_in_seconds(tmp_path):
    """C3: the columns' sets are built once (built again for every column, 20,000 columns took minutes)."""
    head = "\t".join(f"c{i}" for i in range(20_000))
    (tmp_path / "a.tsv").write_text(head + "\n" + "\t".join("1" * 20_000) + "\n", encoding="utf-8")
    (tmp_path / "b.tsv").write_text(head + "\textra\n" + "\t".join("1" * 20_001) + "\n", encoding="utf-8")
    result = []
    worker = threading.Thread(daemon=True, target=lambda: result.append(
        compare.compare_tsv(tmp_path / "a.tsv", tmp_path / "b.tsv", "a.tsv", compare.Tally())))
    worker.start()
    worker.join(30)
    assert result == [("diff", "columns only in A [] (0), only in B ['extra'] (1); the common columns are equal")]
