"""The file layout of the outputs is a setting (MEEGQC_NEXT_ROUND_PLAN 2.5):
``output_format = meegqc | bids`` in ``[GENERAL]`` of settings.ini, the
calculation's ``--output_format`` over it (the GUI's "File layout" is in
tests/gui/test_gui.py). MEEGqc tells the two layouts apart by the files only
one of them writes, never writes one into a folder holding the other, and
every step after the calculation reads and adds to an analysis in its own
layout. No test data: synthetic datasets and analysis folders."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

import meg_qc
from meg_qc.derivative_description import write_description
from meg_qc.outputs import (
    LAYOUTS, Analysis, MixedLayouts, analyses_in, analyses_near, analysis_for, beside, detect, held,
    recording_from_raw, scan, select, write,
)
from meg_qc.outputs import formats
from meg_qc.outputs import kinds as K
from meg_qc.calculation import settings_reading as calc_settings_reading

REPO = Path(__file__).resolve().parents[1]
SETTINGS = Path(meg_qc.__file__).parent / "settings"
REC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif")
EEG = recording_from_raw("sub-01_task-rest_eeg.set")
#: The sentence's end, in both directions.
CONVERT = "`meegqc-convert-layout`"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load("compare_outputs", REPO / "scripts" / "compare_outputs.py")


def _dataset(root: Path, name: str = "ds", recording: bytes = None) -> Path:
    ds = root / name
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "dataset_description.json").write_text(json.dumps({"Name": name, "BIDSVersion": "1.9.0"}))
    if recording is not None:
        (ds / "sub-01" / "meg" / "sub-01_task-rest_meg.fif").write_bytes(recording)
    return ds


def _calculated(ds: Path, layout: str, **where) -> Analysis:
    """An analysis of ``ds`` calculated in ``layout``, as a calculation
    begins it: its descriptions (the BIDS layout's README and .bidsignore)
    and one recording's results, a file both layouts write alike."""
    analysis = analysis_for(ds, output_format=layout, create=True, calculation=True, **where)
    write_description(analysis, "calculation", calculation=True)
    write(analysis, "simple_metrics", {"STD": {}}, recording=REC)
    return analysis


def _tree(folder: Path):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*"))


def _settings(tmp_path: Path, line) -> Path:
    """The package's settings with its output_format line replaced by
    ``line`` (None: removed, as in files of 1.2.0 and earlier)."""
    text = (SETTINGS / "settings.ini").read_text(encoding="utf-8")
    assert text.count("\noutput_format = meegqc\n") == 1
    path = tmp_path / "settings.ini"
    path.write_text(text.replace("\noutput_format = meegqc\n", "\n" if line is None else f"\n{line}\n"),
                    encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# The setting
# --------------------------------------------------------------------------- #
def test_the_package_settings_choose_the_meegqc_layout_in_general():
    import configparser
    text = (SETTINGS / "settings.ini").read_text(encoding="utf-8")
    config = configparser.ConfigParser()
    config.read_string(text)
    assert config["GENERAL"]["output_format"] == "meegqc" == formats.DEFAULT_OUTPUT_FORMAT
    assert calc_settings_reading.get_all_config_params(str(SETTINGS / "settings.ini"))["default"]["output_format"] == "meegqc"
    # Its comment says both values, the command line's flag over it and
    # what it is not (output_layout).
    comment = text.split("[GENERAL]", 1)[1].split("output_format = meegqc", 1)[0].rsplit("data_crop_tmax", 1)[1]
    for words in ("meegqc", "bids", "--output_format", "--output_layout", "never writes both layouts"):
        assert words in comment, words


@pytest.mark.parametrize("line, layout", [(None, "meegqc"), ("output_format = bids", "bids"),
                                          ("output_format =  BIDS ", "bids"), ("output_format = meegqc", "meegqc"),
                                          ("output_format =", "meegqc")],
                         ids=["absent", "bids", "case and spaces", "meegqc", "blank"])
def test_a_settings_file_chooses_either_layout_or_the_default(tmp_path, line, layout):
    path = _settings(tmp_path, line)
    assert calc_settings_reading.get_all_config_params(str(path))["default"]["output_format"] == layout
    assert calc_settings_reading.output_format_in(path) == layout


def test_an_older_settings_file_keeps_it_in_its_default_section(tmp_path):
    path = tmp_path / "old.ini"
    path.write_text("[DEFAULT]\nch_types = mag\noutput_format = bids\n", encoding="utf-8")
    assert calc_settings_reading.output_format_in(path) == "bids"


def test_a_value_that_names_no_layout_stops_the_run_with_the_accepted_ones(tmp_path):
    from meg_qc.calculation.settings_reading import _read_settings
    from meg_qc.calculation.meg_qc_pipeline import make_derivative_meg_qc
    path = _settings(tmp_path, "output_format = nifti")
    accepted = ("is not a file layout: the accepted ones are meegqc (the MEEGqc layout, the default) and bids "
                "(the BIDS layout).")
    with pytest.raises(ValueError) as exc:
        _read_settings(str(path))
    assert f"'nifti' (output_format in {path}) {accepted}" in str(exc.value)
    ds = _dataset(tmp_path)
    with pytest.raises(ValueError, match="is not a file layout"):
        make_derivative_meg_qc(str(path), str(SETTINGS / "settings_internal.ini"), str(ds))
    assert not (ds / "derivatives").exists(), "refused before anything is written"
    with pytest.raises(ValueError, match="'nifti' \\(output_format chosen for this run\\) is not a file layout"):
        calc_settings_reading.output_format_of_run("nifti", {}, "provided", (str(ds),))


# --------------------------------------------------------------------------- #
# The command line and the dispatchers
# --------------------------------------------------------------------------- #
def _cli(monkeypatch, entry, argv):
    import meg_qc.test as cli
    monkeypatch.setattr(sys, "argv", [entry, *argv])
    return getattr(cli, {"run-meegqc": "run_megqc", "globalqualityindex": "run_gqi",
                         "run-meegqc-plotting": "get_plots"}[entry])()


@pytest.mark.parametrize("flag, chosen", [([], None), (["--output_format", "bids"], "bids"),
                                          (["--output_format", "meegqc"], "meegqc")],
                         ids=["the settings'", "bids", "meegqc"])
@pytest.mark.parametrize("run_all", [False, True], ids=["calculation", "run all"])
def test_the_calculation_s_command_line_chooses_the_layout_over_the_settings(monkeypatch, tmp_path, flag,
                                                                             chosen, run_all):
    import meg_qc.test as cli
    sent = []
    target = "run_all_dispatch" if run_all else "run_calculation_dispatch"
    monkeypatch.setattr(cli, target, lambda **kw: sent.append(kw) or [])
    _cli(monkeypatch, "run-meegqc", ["--inputdata", str(tmp_path), *flag] + (["--run-all"] if run_all else []))
    assert [kw["output_format"] for kw in sent] == [chosen]


def test_a_layout_the_command_line_does_not_know_is_refused(monkeypatch, tmp_path, capsys):
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, "run-meegqc", ["--inputdata", str(tmp_path), "--output_format", "nifti"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "argument --output_format: invalid choice: 'nifti'" in err and "meegqc" in err and "bids" in err
    assert set(LAYOUTS) == {"meegqc", "bids"}


def test_the_dispatchers_hand_the_layout_to_every_dataset_s_calculation(monkeypatch, tmp_path):
    import meg_qc.calculation.meg_qc_pipeline as pipe
    from meg_qc import test as cli
    sent = []
    monkeypatch.setattr(pipe, "make_derivative_meg_qc", lambda **kw: sent.append(kw["output_format"]) or [])
    monkeypatch.setattr(cli, "run_plotting_dispatch", lambda **kw: {})
    datasets = [str(_dataset(tmp_path, "a")), str(_dataset(tmp_path, "b"))]
    common = dict(config_file_path=str(SETTINGS / "settings.ini"),
                  internal_config_file_path=str(SETTINGS / "settings_internal.ini"), logger=lambda _: None)
    cli.run_calculation_dispatch(datasets, output_format="bids", **common)
    cli.run_all_dispatch(datasets, output_format="bids", **common)
    cli.run_calculation_dispatch(datasets, **common)
    assert sent == ["bids"] * 4 + [None] * 2


# --------------------------------------------------------------------------- #
# The layout a calculation writes, its snapshot and its manifest
# --------------------------------------------------------------------------- #
def test_the_run_s_choice_wins_then_the_latest_snapshot_then_the_given_file(tmp_path):
    from meg_qc.calculation.meg_qc_pipeline import _write_settings_snapshot
    ds = _dataset(tmp_path)
    given = {"default": {"output_format": "meegqc"}}
    assert calc_settings_reading.output_format_of_run("BIDS", given, "provided", (ds,)) == "bids"
    assert calc_settings_reading.output_format_of_run(None, given, "provided", (ds,)) == "meegqc"
    assert calc_settings_reading.output_format_of_run(None, {"default": {}}, "provided", (ds,)) == "meegqc"
    # latest_saved runs with the analysis's newest snapshot: its layout.
    assert calc_settings_reading.output_format_of_run(None, given, "latest_saved", (ds,)) == "meegqc", "no analysis yet"
    analysis = _calculated(ds, "bids")
    _write_settings_snapshot(analysis, calc_settings_reading.settings_snapshot(SETTINGS / "settings.ini", "bids"), [])
    assert calc_settings_reading.output_format_of_run(None, given, "latest_saved", (ds,)) == "bids"
    assert calc_settings_reading.output_format_of_run(None, given, "provided", (ds,)) == "meegqc"


@pytest.mark.parametrize("chosen", [None, "bids"], ids=["the settings'", "chosen"])
def test_a_calculation_writes_the_chosen_layout_and_its_snapshot_and_manifest_say_so(tmp_path, chosen):
    from meg_qc.calculation.settings_reading import settings_snapshot
    from meg_qc.test import run_calculation_dispatch
    ds = _dataset(tmp_path, recording=b"not a FIF file" * 100)
    given = SETTINGS / "settings.ini"
    (analysis,) = run_calculation_dispatch([str(ds)], str(given), str(SETTINGS / "settings_internal.ini"),
                                           logger=lambda _: None, output_format=chosen)
    layout = chosen or "meegqc"
    assert analysis.layout == layout and held(analysis.root).layouts == {layout}
    assert detect(ds) == {(layout, LAYOUTS[layout].VARIANT)}
    inventory = scan(analysis_for(ds))
    (snapshot,) = select(inventory, "used_settings")
    written = Path(snapshot.path).read_bytes()
    assert f"\noutput_format = {layout}\n".encode() in written
    # Byte for byte the given file when it says that layout already.
    assert (written == settings_snapshot(given)) is (layout == "meegqc")
    (manifest,) = select(inventory, "profile_manifest")
    assert json.loads(Path(manifest.path).read_text())["output_format"] == layout
    (log,) = select(inventory, "run_log")
    assert f"  File layout: {layout}\n" in Path(log.path).read_text(encoding="utf-8")


@pytest.mark.parametrize("text, layout, expected", [
    ("[GENERAL]\nch_types = mag\noutput_format = meegqc\n\n[Filtering]\nx = 1\n", "bids",
     "[GENERAL]\nch_types = mag\noutput_format = bids\n\n[Filtering]\nx = 1\n"),
    ("[GENERAL]\nch_types = mag\n# a comment\n\n[Filtering]\noutput_format = meegqc\n", "bids",
     "[GENERAL]\nch_types = mag\noutput_format = bids\n# a comment\n\n[Filtering]\noutput_format = meegqc\n"),
    ("[DEFAULT]\nch_types = mag\n", "bids", "[DEFAULT]\nch_types = mag\noutput_format = bids\n"),
    ("[GENERAL]\r\nch_types = mag\r\noutput_format = meegqc\r\n", "bids",
     "[GENERAL]\r\nch_types = mag\r\noutput_format = bids\r\n"),
    ("[GENERAL]\r\nch_types = mag\r\n", "bids", "[GENERAL]\r\nch_types = mag\r\noutput_format = bids\r\n"),
    ("[GENERAL]\nch_types = mag", "bids", "[GENERAL]\nch_types = mag\noutput_format = bids\n"),
    ("[GENERAL]\nOutput_Format : BIDS\n", "bids", "[GENERAL]\nOutput_Format : BIDS\n"),
    ("[GENERAL]\noutput_format = meegqc\n", "meegqc", "[GENERAL]\noutput_format = meegqc\n"),
    ("ch_types = mag\n", "bids", "ch_types = mag\n"),
], ids=["replaced", "added to GENERAL only", "older DEFAULT", "CRLF", "CRLF added", "no final newline",
        "said already", "the same", "no section"])
def test_the_settings_snapshot_says_the_layout_the_run_wrote(tmp_path, text, layout, expected):
    assert formats.recorded(text, layout) == expected
    given = tmp_path / "given.ini"
    given.write_bytes(text.encode("utf-8"))
    snapshot = calc_settings_reading.settings_snapshot(given, layout)
    if expected == text:
        # Unchanged: only the installed plugins' sections it lacks added.
        assert snapshot == calc_settings_reading.settings_snapshot(given)
    if "[" in text:
        parsed = tmp_path / "parsed.ini"
        parsed.write_bytes(snapshot)
        assert calc_settings_reading.output_format_in(parsed) == layout


# --------------------------------------------------------------------------- #
# Telling the layouts apart
# --------------------------------------------------------------------------- #
def test_an_eeg_subject_s_metric_log_is_named_alike_in_both_layouts_and_decides_neither(tmp_path):
    """Both layouts name a subject's metric logs by the modality (the MEEGqc layout said _meg up to 3.3c5): a
    folder whose only other file is shared is the MEEGqc layout's, as every shared file's."""
    root = tmp_path / "ds" / "derivatives" / "MEEGqc"
    written = {layout: write(Analysis(root=root, source=root, dataset=tmp_path / "ds", layout=layout), "metric_log",
                             {"x": 1}, subject="01", modality="eeg") for layout in ("meegqc", "bids")}
    assert written["meegqc"] == written["bids"] == root / "reports" / "sub-01" / "eeg" / "sub-01_desc-MetricLog_eeg.json"
    assert held(root).deciding == frozenset() and held(root).layouts == {"meegqc"}


def test_a_folder_is_judged_by_the_files_only_one_layout_writes(tmp_path):
    bids = _calculated(_dataset(tmp_path, "b"), "bids")
    meegqc = _calculated(_dataset(tmp_path, "m"), "meegqc")
    assert held(bids.root).deciding == {"bids"} and held(bids.root).layouts == {"bids"}
    # Every file the MEEGqc layout writes here the BIDS layout writes too:
    # nothing decides, and shared files are the MEEGqc layout's.
    assert held(meegqc.root).deciding == frozenset() and held(meegqc.root).layouts == {"meegqc"}
    assert detect(tmp_path / "b") == {("bids", "unreleased")}
    assert detect(tmp_path / "m") == {("meegqc", K.CURRENT)}
    # A MEEGqc folder holding only its own description is no layout's analysis.
    holder = tmp_path / "h" / "MEEGqc"
    write(Analysis(root=holder, source=holder, dataset=tmp_path, layout="meegqc"), "description", {"Name": "x"})
    assert held(holder).layouts == frozenset()


def _with(analysis: Analysis, kind: str, recording=None, **params) -> Analysis:
    content = {"table": pd.DataFrame({"name": ["MEG0111"]}),
               "headerless": pd.DataFrame({"latency": [0.0]})}.get(K.kind(kind).form, {"Name": "x"})
    if K.kind(kind).form in ("text", "html"):
        content = "x\n"
    write(analysis, kind, content, recording=recording, **params)
    return analysis


@pytest.mark.parametrize("kind, recording, params", [
    ("readme", None, {}), ("bidsignore", None, {}), ("description", None, {}), ("holder_readme", None, {}),
    ("holder_bidsignore", None, {}), ("bids_channels", REC, {}), ("bids_events", REC, {}),
    ("bids_motion", REC, {}), ("bids_physio_sidecar", REC, {"source": "megnet"})],
    ids=lambda v: v if isinstance(v, str) else None)
def test_each_file_only_the_bids_layout_writes_makes_a_folder_the_bids_layout_s(tmp_path, kind, recording, params):
    root = tmp_path / "ds" / "derivatives" / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path / "ds", layout="bids")
    write(analysis, "simple_metrics", {"STD": {}}, recording=REC)
    assert held(root).layouts == {"meegqc"}, "shared files alone"
    _with(analysis, kind, recording, **params)
    assert held(root).deciding == {"bids"} and held(root).layouts == {"bids"}


def test_each_file_only_the_meegqc_layout_writes_makes_a_folder_the_meegqc_layout_s(tmp_path):
    def bids_analysis(root, **kw):
        return Analysis(root=root, source=root, dataset=tmp_path, layout="bids", **kw)
    # A profile's own description (the BIDS layout's is in calculation/).
    holder = tmp_path / "p" / "MEEGqc"
    profile = holder / "profiles" / "p1"
    write(Analysis(root=profile, source=profile, dataset=tmp_path, holder=holder, profile="p1"), "description",
          {"Name": "x"})
    # An EEG subject's metric log named _meg, as the MEEGqc layout named it up to 3.3c5 (the BIDS layout never did).
    eeg = tmp_path / "e" / "MEEGqc"
    (eeg / "reports" / "sub-01" / "eeg").mkdir(parents=True)
    (eeg / "reports" / "sub-01" / "eeg" / "sub-01_desc-MetricLog_meg.json").write_text('{"x": 1}')
    # A released form: 1.2.0's modality-first folders.
    old = tmp_path / "o" / "MEEGqc"
    folder = old / "calculation" / "meg" / "sub-009" / "ses-1"
    folder.mkdir(parents=True)
    (folder / "sub-009_ses-1_task-deduction_run-1_desc-STDs_meg.tsv").write_text("x\n1\n")
    for root in (profile, eeg, old):
        write(bids_analysis(root, holder=holder if root == profile else None,
                            profile="p1" if root == profile else None), "readme", "x\n")
        judged = held(root)
        assert judged.deciding == {"bids", "meegqc"} and judged.layouts == {"bids", "meegqc"}, root


def test_a_bids_analysis_is_read_in_its_own_layout(tmp_path):
    ds = _dataset(tmp_path)
    raw = ds / "sub-009" / "ses-1" / "meg" / "sub-009_ses-1_task-deduction_run-1_meg.fif"
    raw.parent.mkdir(parents=True)
    raw.touch()
    calculated = _calculated(ds, "bids")
    write(calculated, "run_log", "x\n", started="2026-11-30_101010", run="calculation", n="")
    analysis = analysis_for(ds)  # a step after the calculation: no choice of its own
    assert analysis.layout == "bids"
    inventory = scan(analysis)
    assert {f.layout for f in inventory.found} == {"bids"}, "the shared files too"
    assert inventory.layouts == {("bids", "unreleased")}
    (metrics,) = select(inventory, "simple_metrics")
    assert beside(metrics, "head_motion").layout == "bids"
    assert [a.layout for a in analyses_in(ds)] == ["bids"]
    assert [a.layout for a in analyses_near(raw)] == ["bids"]
    # A report apart from the calculation follows it.
    assert analysis_for(ds, tmp_path / "out", create=True).layout == "bids"


def test_the_summaries_and_the_gqi_add_to_a_bids_analysis_in_its_layout(tmp_path):
    from meg_qc import summaries
    from meg_qc.calculation.metrics.summary_report_GQI import generate_gqi_summary
    tables = _load("recording_tables", REPO / "tests" / "fixtures" / "recording_tables.py")
    ds = _dataset(tmp_path)
    calculated = analysis_for(ds, output_format="bids", create=True, calculation=True)
    write_description(calculated, "calculation", calculation=True)
    tables.write_recording(calculated, REC)
    (analysis,) = analyses_in(ds)
    assert analysis.layout == "bids"
    done = summaries.summarize(analysis)
    assert done.recordings and not done.failed
    generate_gqi_summary(analysis_for(ds, create=True), str(SETTINGS / "settings.ini"))
    inventory = scan(analysis_for(ds))
    assert select(inventory, "recording_summary") and select(inventory, "gqi_table")
    assert held(analysis.root).layouts == {"bids"}, "nothing of the MEEGqc layout's own"


# --------------------------------------------------------------------------- #
# Never two layouts in one folder
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("holds, chosen", [("bids", "meegqc"), ("meegqc", "bids")])
def test_a_calculation_is_refused_in_a_folder_of_the_other_layout(tmp_path, holds, chosen):
    ds = _dataset(tmp_path)
    _calculated(ds, holds)
    before = _tree(ds)
    with pytest.raises(MixedLayouts) as exc:
        analysis_for(ds, output_format=chosen, create=True, calculation=True)
    names = {"meegqc": "the MEEGqc layout", "bids": "the BIDS layout"}
    text = str(exc.value)
    assert text.startswith(f"{ds / 'derivatives' / 'MEEGqc'} holds MEEGqc outputs in {names[holds]}")
    assert f"would write {names[chosen]} there (output_format = {chosen})" in text
    assert f"Choose output_format = {holds} to add to it" in text and text.endswith(
        f"convert the folder to {names[chosen]} first with {CONVERT}.")
    assert _tree(ds) == before, "refused before anything is made or written"
    # In its own layout it goes on.
    assert analysis_for(ds, output_format=holds, create=True, calculation=True).layout == holds


def test_a_folder_that_mixes_the_layouts_is_refused_for_both(tmp_path):
    ds = _dataset(tmp_path)
    root = _calculated(ds, "meegqc").root
    write(Analysis(root=root, source=root, dataset=ds, layout="bids"), "readme", "x\n")
    folder = root / "calculation" / "meg" / "sub-009" / "ses-1"
    folder.mkdir(parents=True)
    (folder / "sub-009_ses-1_task-deduction_run-1_desc-STDs_meg.tsv").write_text("x\n1\n")
    assert held(root).layouts == {"meegqc", "bids"}
    for chosen in ("meegqc", "bids", None):
        with pytest.raises(MixedLayouts, match=f"in the BIDS layout and the MEEGqc layout at once.*{CONVERT}"):
            analysis_for(ds, output_format=chosen, create=True, calculation=chosen is not None)


def test_a_profile_is_refused_only_where_it_would_write_beside_an_analysis_of_the_other_layout(tmp_path):
    profile = dict(analysis_mode="new-profile", analysis_id="p1")
    # A BIDS profile would write its README and .bidsignore into a MEEGqc
    # folder that is a MEEGqc-layout analysis itself.
    ds = _dataset(tmp_path, "m")
    _calculated(ds, "meegqc")
    with pytest.raises(MixedLayouts, match="the profile p1 in the BIDS layout would write README and .bidsignore"):
        analysis_for(ds, output_format="bids", create=True, calculation=True, **profile)
    assert not (ds / "derivatives" / "MEEGqc" / "profiles").exists()
    assert analysis_for(ds, output_format="meegqc", create=True, calculation=True, **profile).layout == "meegqc"
    # A MEEGqc profile writes nothing beside a BIDS-layout analysis.
    ds = _dataset(tmp_path, "b")
    _calculated(ds, "bids")
    assert analysis_for(ds, output_format="meegqc", create=True, calculation=True, **profile).layout == "meegqc"
    # Profiles of both layouts in one MEEGqc folder: each its own analysis.
    ds = _dataset(tmp_path, "p")
    _calculated(ds, "meegqc", analysis_mode="new-profile", analysis_id="m1")
    _calculated(ds, "bids", analysis_mode="new-profile", analysis_id="b1")
    assert detect(ds) == {("meegqc", K.CURRENT), ("bids", "unreleased")}
    assert [analysis_for(ds, analysis_mode="reuse-profile", analysis_id=p).layout for p in ("m1", "b1")] == [
        "meegqc", "bids"]
    # ... but no MEEGqc-layout analysis into the folder its BIDS profiles describe.
    with pytest.raises(MixedLayouts, match="holds MEEGqc outputs in the BIDS layout"):
        analysis_for(ds, output_format="meegqc", create=True, calculation=True)


def test_reports_apart_are_refused_into_a_folder_of_the_other_layout(tmp_path):
    ds = _dataset(tmp_path)
    own = _calculated(ds, "bids")
    out = tmp_path / "out"
    apart = analysis_for(ds, out, output_format="meegqc", create=True, calculation=True)
    write(apart, "dataset_qa_report", "<html></html>", modality="meg")
    folder = apart.root / "reports" / "meg"  # a dataset report where 1.2.0 put it: the MEEGqc layout's
    folder.mkdir(parents=True)
    (folder / "desc-datasetQaReport_meg.html").write_text("<html></html>")
    before = _tree(out)
    with pytest.raises(MixedLayouts) as exc:
        analysis_for(ds, out, create=True)
    assert f"this run would write the BIDS layout there, the layout of the outputs in {own.root}" in str(exc.value)
    assert _tree(out) == before


def test_every_command_refuses_with_its_sentence(tmp_path, monkeypatch, capsys):
    ds = _dataset(tmp_path)
    root = _calculated(ds, "bids").root
    before = _tree(ds)
    with pytest.raises(SystemExit) as exc:
        _cli(monkeypatch, "run-meegqc", ["--inputdata", str(ds), "--output_format", "meegqc"])
    assert exc.value.code == 2 and "MEEGqc never mixes the two layouts" in capsys.readouterr().err
    assert _tree(ds) == before
    # A folder that mixes them: the GQI and the reports cannot add to it.
    folder = root / "calculation" / "meg" / "sub-009" / "ses-1"
    folder.mkdir(parents=True)
    (folder / "sub-009_ses-1_task-deduction_run-1_desc-STDs_meg.tsv").write_text("x\n1\n")
    for entry, flags in (("globalqualityindex", []), ("run-meegqc-plotting", ["--dataset-report"])):
        with pytest.raises(SystemExit) as exc:
            _cli(monkeypatch, entry, ["--inputdata", str(ds), *flags])
        assert exc.value.code == 2, entry
        assert "at once, so MEEGqc cannot tell which to add to" in capsys.readouterr().err, entry


# --------------------------------------------------------------------------- #
# Earlier reviews' items
# --------------------------------------------------------------------------- #
def test_with_no_valid_subject_the_setup_time_is_the_setup_stage_s(tmp_path):
    """It was recorded as the "finish" stage (Description and temporary
    files), the stages file's only row."""
    import csv
    from meg_qc.test import run_calculation_dispatch
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "dataset_description.json").write_text(json.dumps({"Name": "ds", "BIDSVersion": "1.9.0"}))
    run_calculation_dispatch([str(ds)], str(SETTINGS / "settings.ini"), str(SETTINGS / "settings_internal.ini"),
                             logger=lambda _: None)
    (stages,) = select(scan(analysis_for(ds)), "stage_timings")
    with open(stages.path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["stage_id"] for r in rows] == ["setup", "finish"]


def test_the_comparison_masks_every_duration_form_whole():
    from meg_qc import timing
    for seconds in (0, 0.04, 0.4, 2.6, 9.94, 9.96, 42, 59.6, 373.2, 3599.5, 7503, 97212, 1e6):
        for style in timing.DURATION_FORMATS:
            text = timing.format_duration(seconds, style)
            assert compare._DURATION.sub("<duration>", f"took {text}.") == "took <duration>.", (seconds, style, text)
    # Words that are not a duration stay.
    assert compare._DURATION.sub("<duration>", "10 subjects in 3 sessions") == "10 subjects in 3 sessions"
