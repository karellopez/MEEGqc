"""No caller depends on where a file lives (MEEGQC_NEXT_ROUND_PLAN M2.2,
step 10), on synthetic content.

A third layout, defined for the tests only (tests/fixtures/third_layout.py),
puts every output at another place than the MEEGqc layout: other folders,
other nesting, names that hold no desc, metric, channel type or modality.
Every analysis made while it is registered writes through it. What is
written through it must hold what the MEEGqc layout's files hold, file for
file (paired by kind, recording and values), and the package and its
callers must find, order and read it the same way. The same proof on real
recordings, calculation to dataset reports, is
tests/realdata/test_third_layout.py.
"""
from __future__ import annotations

import configparser
import importlib.util
from pathlib import Path

import mne
import pandas as pd
import pytest

from meg_qc.outputs import (
    Analysis, analysis_for, beside, detect, found_for, listed_as, next_attempt, path_for, read,
    recording_from_raw, scan, select, write,
)
from meg_qc.outputs import kinds as K
from meg_qc.outputs import layout_bids, layout_meegqc
from meg_qc.outputs.location import holds_calculation

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


third = _load("third_layout", REPO / "tests" / "fixtures" / "third_layout.py")
compare = _load("compare_outputs", REPO / "scripts" / "compare_outputs.py")

REC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif")
FLAT = recording_from_raw("sub-012_task-rest_meg.fif")
EEG = recording_from_raw("sub-01_ses-eeg_task-action_run-01_eeg.set")
#: A name that begins another's (``acq`` follows ``task``): sorted by the
#: recordings' names it comes first, by MEEGqc's file names after ``ACQ``.
SHORT = recording_from_raw("sub-020_task-rest_meg.fif")
ACQ = recording_from_raw("sub-020_task-rest_acq-x_meg.fif")
#: A value for every value a kind's name has.
VALUES = {"ch": "Mag", "source": "", "metric": "ECG", "attempt": "1", "stamp": "Date20261126Time101010",
          "started": "2026-11-26_101010", "run": "calculation", "n": "", "subject": "009", "modality": "meg",
          "run_log": "2026-11-26_101010_calculation", "task": "deduction", "matrix": "STDs", "table": "STDs"}
#: Kinds this proof writes: every kind of today's, except those neither
#: layout writes (README, .bidsignore, the retired kinds), the temporary
#: files and the external folder's description (kept where the MEEGqc
#: layout keeps them, tests/fixtures/third_layout.py says why).
WRITTEN = [k.name for k in K.KINDS
           if k.until is None and k.name not in layout_meegqc.NOT_WRITTEN and k.level != "temporary"
           and k.name != "external_root_description"]


@pytest.fixture
def registered(monkeypatch):
    third.register(monkeypatch)


def _analyses(tmp_path):
    """The same profile analysis in the MEEGqc layout and in the third one."""
    out = []
    for layout in ("meegqc", "third"):
        holder = tmp_path / layout / "MEEGqc"
        root = holder / "profiles" / "p1"
        out.append(Analysis(root=root, source=root, dataset=tmp_path / "ds", layout=layout, holder=holder,
                            profile="p1"))
    return out


def _params(kind_name):
    # What a plugin found has the plugin's name (its own name requires one).
    source = {"source": "megnet"} if kind_name == "reference_components" else {}
    return {p: source.get(p, VALUES[p]) for p in K.kind(kind_name).params}


def _content(kind_name, tmp_path):
    k = K.kind(kind_name)
    if kind_name in K.TIMINGS:
        # One recording's levels or stages, as a run log's timings hold them.
        from meg_qc import timing
        units = timing.units_from_results([{"sub": "009", "recording": REC.stem, "process": 7,
                                            "span": {"started": 0.0, "ended": 1.5},
                                            "timings": [{"stage": "STD", "started": 0.0, "seconds": 1.5}]}])
        timings = timing.timings_of(units, span=timing.Span(0.0, 2.0), name="ds", process=7)
        return list(timings.levels if kind_name == "timings" else timings.stages)
    if kind_name == "used_settings":
        from meg_qc.calculation.initial_meg_qc import settings_snapshot
        given = tmp_path / "given.ini"
        given.write_text(SETTINGS.read_text(encoding="utf-8"), encoding="utf-8")
        return settings_snapshot(given)
    if kind_name == "gqi_settings":
        cfg = configparser.ConfigParser()
        cfg["GlobalQualityIndex"] = {"std_lvl": "1"}
        return cfg
    return {
        "table": lambda: pd.DataFrame({"Name": ["MEG0111", "MEG0121"], "value": [1.5, 2.5]}),
        "json": lambda: {"kind": kind_name, "values": [1, 2]},
        "jsonl": lambda: [{"recording": REC.stem, "status": "ok"}],
        "info": lambda: mne.create_info(["MEG0111", "MEG0121"], 250.0, ["mag", "grad"]),
    }.get(k.form, lambda: f"{kind_name}\n")()


def _write_every_kind(analysis, tmp_path):
    for name in WRITTEN:
        k = K.kind(name)
        recording = REC if k.level == "recording" else None
        write(analysis, name, _content(name, tmp_path), recording=recording, **_params(name))


# --------------------------------------------------------------------------- #
# The layout
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("recording", [REC, FLAT, EEG], ids=["session", "no session", "eeg"])
def test_every_kind_has_another_place_and_name_in_the_third_layout(recording):
    for name in WRITTEN:
        k = K.kind(name)
        rec = recording if k.level == "recording" else None
        mine = third.relpath(name, rec, _params(name))
        theirs = layout_meegqc.relpath(name, rec, _params(name))
        assert mine.rsplit("/", 1)[0] != theirs.rsplit("/", 1)[0], f"{name}: the same folder"
        assert mine.rsplit("/", 1)[-1] != theirs.rsplit("/", 1)[-1], f"{name}: the same name"
        matched = third.match(mine)
        # The MEEGqc folder's description is where an analysis's is, in its
        # own folder (as in the MEEGqc layout): a scan of that folder reads it
        # as its description.
        read_as = "description" if name == "holder_description" else name
        assert (matched.kind, matched.recording, dict(matched.params)) == (read_as, rec, _params(name))
        assert layout_meegqc.match(mine) is None and layout_bids.match(mine) is None
        assert third.match(theirs) is None
        file_name = mine.rsplit("/", 1)[-1].lower()
        for marker in ("desc-", "std", "psd", "ecg", "eog", "mag", "grad", "_meg", "_eeg", "head", "muscle"):
            assert marker not in file_name, f"{name}: {file_name} holds {marker!r}"


#: The kinds the MEEGqc layout does not write and the BIDS layout does, but
#: the files a BIDS rule defines (a layout writes those only when its
#: BIDS_DEFINED lists them: this one does not).
BEYOND_MEEGQC = sorted(name for name in layout_meegqc.NOT_WRITTEN if name not in K.BIDS_FILES)


def test_the_third_layout_places_what_only_the_bids_layout_writes():
    """The READMEs and .bidsignore files have a place here too (another than
    the BIDS layout's), as the column descriptions have (which both other
    layouts write, 14e), so what writes them is proven not to depend on
    where a file lives; the MEEGqc folder's sit where an analysis's of the
    same name do, as its description does. The files a BIDS rule defines are
    the BIDS layout's alone (they are BIDS's names): none here."""
    assert BEYOND_MEEGQC == ["bidsignore", "holder_bidsignore", "holder_readme", "readme"]
    assert sorted(set(layout_meegqc.NOT_WRITTEN) - set(BEYOND_MEEGQC)) == sorted(K.BIDS_FILES)
    for name in K.BIDS_FILES:
        with pytest.raises(K.NotInLayout, match="no place"):
            third.relpath(name, REC, {"source": "megnet"} if "physio" in name else {})
    for name in BEYOND_MEEGQC + ["column_descriptions"]:
        params = {"table": "STDs", "modality": "meg"} if name == "column_descriptions" else {}
        mine = third.relpath(name, None, params)
        assert mine != layout_bids.relpath(name, None, params) and mine.split("/")[0] in ("run-info", "overview")
        matched = third.match(mine)
        read_as = name.replace("holder_", "")
        assert (matched.kind, dict(matched.params)) == (read_as, params)
        assert layout_bids.match(mine) is None and layout_meegqc.match(mine) is None
        for marker in ("desc-", "readme", "bidsignore", "_meg"):
            assert marker not in mine.rsplit("/", 1)[-1].lower(), (name, mine)
    with pytest.raises(KeyError):
        third.relpath("column_descriptions", None, {"table": "STDs"})


def test_registering_makes_every_analysis_write_the_third_layout(tmp_path, registered):
    dataset = tmp_path / "ds"
    dataset.mkdir()
    analysis = analysis_for(dataset)
    assert analysis.layout == "third"
    assert not holds_calculation(analysis.root)
    write(analysis, "std_per_channel", _content("std_per_channel", tmp_path), recording=REC)
    assert holds_calculation(analysis.root)
    assert (analysis.root / third.RESULTS_FOLDER).is_dir() and not (analysis.root / K.CALCULATION).exists()
    # A folder of any name holding a third-layout calculation is one.
    elsewhere = Analysis(root=tmp_path / "copied", source=tmp_path / "copied", dataset=dataset, layout="third")
    write(elsewhere, "std_per_channel", _content("std_per_channel", tmp_path), recording=REC)
    assert detect(tmp_path / "copied") == {("third", "test")}


def test_the_viewer_s_search_finds_an_analysis_in_any_layout(tmp_path, registered):
    """The QC Viewer's search took an analysis folder to be one holding a
    folder named calculation, and climbed from a folder inside one to it."""
    from meg_qc.outputs import analyses_near
    dataset = tmp_path / "ds"
    raw = dataset / "sub-009" / "ses-1" / "meg" / "sub-009_ses-1_task-deduction_run-1_meg.fif"
    raw.parent.mkdir(parents=True)
    raw.touch()
    (dataset / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    analysis = analysis_for(dataset, create=True, calculation=True)
    write(analysis, "simple_metrics", {"STD": {}}, recording=REC)
    assert [a.root for a in analyses_near(raw)] == [analysis.root]
    inside = path_for(analysis, "simple_metrics", REC).parent.parent  # qc-results/M/009/1
    assert [a.root for a in analyses_near(None, (inside,))] == [analysis.root]


# --------------------------------------------------------------------------- #
# The package reads, finds and orders the third layout as the MEEGqc one
# --------------------------------------------------------------------------- #
def test_a_whole_analysis_holds_the_same_files_in_both_layouts(tmp_path, registered):
    meegqc, other = _analyses(tmp_path)
    _write_every_kind(meegqc, tmp_path)
    _write_every_kind(other, tmp_path)
    problems, beyond = third.pair(meegqc, other, tmp_path / "paired")
    assert not any(problems.values()) and not beyond, (problems, beyond)
    assert compare.main([str(meegqc.root), str(tmp_path / "paired"), "--strict-order"]) == 0
    # The same files, in the same order, every one read back as written.
    a, b = scan(meegqc), scan(other)
    assert not a.unknown and not b.unknown and not b.duplicates
    assert b.layouts == {("third", "test")}
    assert [(f.kind, f.recording, f.params) for f in a.found] == [(f.kind, f.recording, f.params) for f in b.found]
    assert [listed_as(f) for f in b.found] == [f.relpath for f in a.found]
    for fa, fb in zip(a.found, b.found):
        if fa.kind not in ("description", "holder_description"):
            assert fb.layout == "third" and fb.relpath != fa.relpath
    assert detect(other.holder) == {("third", "test")}


def test_the_folders_around_an_analysis_are_found_where_its_layout_puts_them(tmp_path, registered):
    """The MEEGqc folder's description above a profile was looked for by
    the MEEGqc layout's name in every layout."""
    meegqc, other = _analyses(tmp_path)
    for analysis in (meegqc, other):
        write(analysis, "holder_description", {"Name": "x"})
    for analysis in (meegqc, other):
        (found,) = select(scan(analysis), "holder_description")
        assert found.path == path_for(analysis, "holder_description") and found.layout == analysis.layout
    assert path_for(other, "holder_description") != path_for(meegqc, "holder_description")


def test_next_attempt_beside_and_found_for_follow_the_layout(tmp_path, registered):
    meegqc, other = _analyses(tmp_path)
    for analysis in (meegqc, other):
        write(analysis, "gqi_table", _content("gqi_table", tmp_path), attempt=1, modality="meg")
        write(analysis, "gqi_settings", _content("gqi_settings", tmp_path), attempt=2)
        assert next_attempt(analysis) == 3
        table = write(analysis, "ecg_per_channel", _content("ecg_per_channel", tmp_path), recording=REC, source="")
        (found,) = select(scan(analysis), "ecg_per_channel")
        assert found.path == table
        reference = beside(found, "ecg_reference", source="")
        assert reference == found_for(analysis, "ecg_reference", REC, source="")
        assert reference.path == path_for(analysis, "ecg_reference", REC, source="")
    # 1.2.0 made an empty attempt folder when an attempt found no recording.
    (meegqc.root / K.SUMMARY_REPORTS / "global_quality_index_7").mkdir()
    assert next_attempt(meegqc) == 8


def test_the_command_line_sees_results_in_any_layout(tmp_path, registered):
    """It looked for a folder named calculation."""
    from meg_qc.test import _has_calculation_results
    _, other = _analyses(tmp_path)
    assert not _has_calculation_results(other)
    write(other, "simple_metrics", {"STD": {}}, recording=REC)
    assert _has_calculation_results(other)


def test_reports_apart_from_the_calculation_read_it_in_any_layout(tmp_path, registered):
    """An output folder holding no calculation reads the dataset's own (D4):
    whether it holds one was a folder named calculation."""
    dataset = tmp_path / "ds"
    dataset.mkdir()
    own = analysis_for(dataset, create=True, calculation=True)
    write(own, "simple_metrics", {"STD": {}}, recording=REC)
    apart = analysis_for(dataset, tmp_path / "out", create=True)
    assert apart.source == own.root and apart.root != own.root
    write(apart, "simple_metrics", {"STD": {}}, recording=REC)
    assert analysis_for(dataset, tmp_path / "out").source == apart.root


# --------------------------------------------------------------------------- #
# Callers write and order the same in every layout
# --------------------------------------------------------------------------- #
def _metrics(modality, noisy=10.0):
    sensor = "eeg" if modality == "eeg" else "mag"
    chans = {f"CH{i:03d}": [0.1 * i, 0.0] for i in range(4)}
    return {
        "STD": {"STD_all_time_series": {sensor: {"percent_of_noisy_ch": noisy, "percent_of_flat_ch": 0.0}}},
        "PTP_MANUAL": {"ptp_manual_all": {sensor: {"percent_of_noisy_ch": 5.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {sensor: {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}}}},
        "ECG": {"all_channels_ranked_by_ECG_contamination_level": {sensor: chans}, "description": "ECG"},
        "EOG": {"all_channels_ranked_by_EOG_contamination_level": {sensor: chans}, "description": "EOG"},
        "MUSCLE": {},
    }


def test_the_gqi_writes_the_same_in_every_layout(tmp_path, registered):
    from meg_qc.calculation.metrics.summary_report_GQI import generate_gqi_summary
    pairs = _analyses(tmp_path)
    (tmp_path / "ds").mkdir()
    for analysis in pairs:
        for recording in (REC, FLAT, EEG, SHORT, ACQ):
            noisy = 20.0 if recording == ACQ else 10.0  # so the rows' order shows
            write(analysis, "simple_metrics", _metrics(recording.modality, noisy), recording=recording)
        write(analysis, "ecg_reference", pd.DataFrame({"signal_source": ["recorded"]}), recording=FLAT, source="")
        generate_gqi_summary(analysis, str(SETTINGS))
        generate_gqi_summary(analysis, str(SETTINGS))
    meegqc, other = pairs
    problems, beyond = third.pair(meegqc, other, tmp_path / "paired")
    assert not any(problems.values()), problems
    # What the MEEGqc layout does not write and this one does: the README and
    # .bidsignore the descriptions' writer writes beside the analysis's
    # description (the MEEGqc folder's, around the profile, are not paired).
    assert sorted(f.kind for f in beyond) == ["bidsignore", "readme"]
    assert len(select(scan(other), "gqi_table")) == 4, "two attempts, MEG and EEG"
    assert compare.main([str(meegqc.root), str(tmp_path / "paired"), "--strict-order"]) == 0
    table = read(select(scan(meegqc), "gqi_table", attempt=1, modality="meg")[0])
    assert list(table["subject"]) == ["sub-009", "sub-012", "sub-020", "sub-020"]
    assert not table.iloc[2].equals(table.iloc[3]), "ACQ's row and SHORT's tell apart"


def test_descriptions_and_logs_are_written_the_same_in_every_layout(tmp_path, registered, monkeypatch):
    import meg_qc
    from meg_qc import derivative_description as dd
    from meg_qc import logs, timing
    from meg_qc.calculation.meg_qc_pipeline import _recording_log
    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "dataset_description.json").write_text('{"Name": "Study", "BIDSVersion": "1.9.0"}')
    for analysis in _analyses(tmp_path):
        # Another profile computed by 1.2.0, in this layout.
        older = Analysis(root=analysis.holder / "profiles" / "p0", source=analysis.holder / "profiles" / "p0",
                         dataset=analysis.dataset, layout=analysis.layout, holder=analysis.holder, profile="p0")
        write(older, "profile_manifest", {"meg_qc_version": "1.2.0", "timestamp": "2026-01-01T10:00:00"})
        monkeypatch.setattr(meg_qc, "__version__", "1.3.0")
        dd.write_description(analysis, "calculation")
        dd.write_description(analysis, "subject reports")
        own, holder = (read(found_for(analysis, kind)) for kind in ("description", "holder_description"))
        assert own["GeneratedBy"][-1]["Description"] == "Written by this version: calculation, subject reports."
        assert [e["Version"] for e in holder["GeneratedBy"]] == ["1.2.0", "1.3.0"]
        with logs.run_log(analysis, "calculation") as run_file:
            log = _recording_log(analysis, run_file.run, "/d/sub-009_ses-1_task-deduction_run-1_meg.fif")
            with logs.recording_log(log.path, REC.stem):
                print("___MEGqc___: Starting ECG...")
            units = timing.units_from_results([{"sub": "009", "recording": REC.stem, "process": 7,
                                                "timings": [{"stage": "STD", "started": 0.0, "seconds": 1.0}]}])
            timing.end_log_with_timings(analysis, run_file, units, span=timing.Span(0.0, 1.0), name="ds")
        inventory = scan(analysis)
        (run,) = select(inventory, "run_log")
        (timings,) = select(inventory, "timings")
        (stages,) = select(inventory, "stage_timings")
        (recording_log,) = select(inventory, "recording_log")
        assert timings.param("run_log") == stages.param("run_log") == recording_log.param("run_log") == run_file.run
        assert run_file.run == K.fill(K.RUN_NAME, dict(run.params))
        assert "Starting ECG" in read(recording_log)


def test_report_inputs_and_dataset_records_are_listed_alike_in_every_layout(tmp_path, registered):
    from meg_qc.plotting.meg_qc_dataset_plots import _machine_readable_rows, ChTypeAccumulator
    from meg_qc.summaries import run_records
    from meg_qc.plotting.meg_qc_plots import report_inputs, report_metrics
    listed = []
    for analysis in _analyses(tmp_path):
        for recording in (REC, FLAT, recording_from_raw("sub-009_ses-1_task-deduction_acq-x_run-1_meg.fif")):
            for name in ("std_per_channel", "psd_per_channel", "psd_noise", "psd_waves", "ecg_reference",
                         "ecg_per_channel", "muscle", "simple_metrics", "report_texts", "recording_info"):
                write(analysis, name, _content(name, tmp_path), recording=recording, **_params(name))
            write(analysis, "ecg_reference", _content("ecg_reference", tmp_path), recording=recording,
                  source="megnet")
        inventory = scan(analysis)
        by_relpath = {f.relpath: f for f in inventory.found}
        inputs = report_inputs(inventory, report_metrics(inventory))
        records = run_records(inventory)
        accumulator = ChTypeAccumulator()
        accumulator.sources.update(f for record in records.values() for f in record.found.values())
        listed.append((
            {sub: [(d.metric, d.found.kind, d.found.recording, d.found.params) for d in derivs]
             for sub, derivs in inputs.items()},
            [(key, list(record.found)) for key, record in records.items()],
            # The rows shown, as the MEEGqc layout names their files.
            [listed_as(by_relpath[row]) for row in _machine_readable_rows({"x": accumulator})],
        ))
    (inputs_a, records_a, rows_a), (inputs_b, records_b, rows_b) = listed
    assert inputs_a == inputs_b and records_a == records_b
    assert rows_a == rows_b and len(rows_a) > 20


def test_the_subject_report_s_gqi_card_and_info_are_drawn_alike_in_every_layout(tmp_path, registered):
    """The card listed its source tables sorted by their paths, and the
    recording's Info table took its element ids from its file's name."""
    from meg_qc.plotting.meg_qc_plots import (
        _build_subject_gqi_metric_panel, _collect_subject_gqi_task_rows, _safe_load_raw_info_html)
    shown = []
    for analysis in _analyses(tmp_path):
        for attempt in (1, 2, 10):
            for modality in ("meg", "eeg"):
                table = pd.DataFrame({"subject": ["sub-009"], "task": ["rest"], "GQI": [80 + attempt],
                                      "modality": [modality]})
                write(analysis, "gqi_table", table, attempt=attempt, modality=modality)
        write(analysis, "recording_info", _content("recording_info", tmp_path), recording=REC)
        inventory = scan(analysis)
        tables = sorted(select(inventory, "gqi_table"), key=listed_as)
        names = {f.relpath: listed_as(f) for f in tables}
        html = _build_subject_gqi_metric_panel(_collect_subject_gqi_task_rows(subject="009", gqi_tables=tables))
        for theirs, ours in sorted(names.items(), key=lambda item: -len(item[0])):
            html = html.replace(theirs, ours).replace(theirs.rsplit("/", 1)[-1], ours.rsplit("/", 1)[-1])
        (info,) = select(inventory, "recording_info")
        shown.append((html, _safe_load_raw_info_html(info)))
    (panel_a, info_a), (panel_b, info_b) = shown
    assert panel_a == panel_b and panel_a.count("<li><code>") == 6
    assert info_a == info_b and info_a
