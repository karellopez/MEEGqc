"""The BIDS layout holds a whole run (MEEGQC_NEXT_ROUND_PLAN 2.4a, 2.4b), on
synthetic content: every kind written through it, the descriptions, READMEs,
``.bidsignore`` files and column descriptions, and the files a BIDS rule
defines made from each recording's tables as the calculation makes them
(meg_qc.bids_files, tests/fixtures/recording_tables.py), checked against
MEEGqc's own BIDS rules (tests/fixtures/bids_rules.py); the MEEGqc layout
gets the column descriptions and none of the other new files. The same on
real recordings, calculation to dataset reports:
tests/realdata/test_bids_layout.py.
"""
from __future__ import annotations

import configparser
import importlib.util
import json
import re
from dataclasses import replace
from pathlib import Path

import mne
import pandas as pd
import pytest

from meg_qc import bids_files
from meg_qc import derivative_description as dd
from meg_qc.outputs import (Analysis, analysis_for, columns, header, path_for, read, recording_from_raw, scan, select,
                            write)
from meg_qc.outputs import kinds as K
from meg_qc.outputs.location import holds_calculation

REPO = Path(__file__).resolve().parents[1]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = _load("bids_rules", REPO / "tests" / "fixtures" / "bids_rules.py")
recording_tables = _load("recording_tables", REPO / "tests" / "fixtures" / "recording_tables.py")

REC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif")
FLAT = recording_from_raw("sub-012_task-rest_meg.fif")
EEG = recording_from_raw("sub-01_ses-eeg_task-action_run-01_eeg.set")
#: A MaxFiltered recording beside the raw one (proc kept in its names, 14e).
PROC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_proc-sss_meg.fif")
#: A value for every ``{value}`` of a column template (meg_qc.outputs.columns).
_SAMPLE = {"n": "0", "frequency": "1.0", "seconds": "-0.08", "low": "0.5", "high": "4", "band": "delta",
           "type": "mag", "metric": "STD", "flag": "noisy", "reference": "ECG", "part": "ch",
           "setting": "std_lvl", "channel": "STI101"}
_VALUES = {"ch": "Mag", "source": "", "metric": "ECG", "attempt": "1", "stamp": "Date20261126Time101010",
           "started": "2026-11-26_101010", "run": "calculation", "n": "", "task": "deduction", "matrix": "STDs",
           "run_log": "2026-11-26_101010_calculation", "subject": "009"}


def _columns_of(kind_name):
    """Column names a table of ``kind_name`` has: every name the registry
    describes, a template's with sample values."""
    return [re.sub(r"\{(\w+)\}", lambda m: _SAMPLE[m.group(1)], key) for key in columns.COLUMNS[kind_name]]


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
    if k.form == "table":
        names = _columns_of(kind_name)
        return pd.DataFrame([[1.0] * len(names)], columns=names)
    return {
        "json": lambda: {"kind": kind_name},
        "jsonl": lambda: [{"recording": REC.stem, "status": "ok"}],
        "info": lambda: mne.create_info(["MEG0111", "MEG0121"], 250.0, ["mag", "grad"]),
    }.get(k.form, lambda: f"{kind_name}\n")()


#: The files the descriptions' writer writes (meg_qc.derivative_description).
_DESCRIBING = ("description", "holder_description", "readme", "bidsignore", "holder_readme", "holder_bidsignore",
               "column_descriptions", "external_root_description")
#: What a run writes, kind by kind, but those and the files a BIDS rule
#: defines (written from each recording's tables, as the calculation does).
_WRITTEN = [k.name for k in K.KINDS if k.until is None and k.level != "temporary" and k.name not in _DESCRIBING
            and k.name not in K.BIDS_FILES]
#: What the recordings' tables were computed with (recording_tables.py).
_COMPUTED = bids_files.Computed(muscle_threshold=recording_tables.THRESHOLD,
                                muscle_min_length_good=recording_tables.MIN_LENGTH_GOOD)


def _write_run(analysis, tmp_path):
    """Every kind of a run, for four recordings (MEG with and without a
    session, one MaxFiltered, EEG); each recording's tables then as the
    calculation writes them and the files a BIDS rule defines made from
    them; then the descriptions and the column descriptions as the
    calculation writes them at its end."""
    dd.write_description(analysis, "calculation", calculation=True)
    for name in _WRITTEN:
        k = K.kind(name)
        values = {p: _VALUES.get(p, "") for p in k.params}
        if name == "reference_components":
            values["source"] = "megnet"
        if k.level == "recording":
            for recording in (REC, FLAT, PROC, EEG):
                if name == "head_motion" and recording.modality != "meg":
                    continue
                write(analysis, name, _content(name, tmp_path), recording=recording, **values)
                if "source" in k.params and name != "reference_components":
                    write(analysis, name, _content(name, tmp_path), recording=recording, **{**values, "source": "megnet"})
        elif "modality" in k.params:
            for modality in K.MODALITIES:
                write(analysis, name, _content(name, tmp_path), **{**values, "modality": modality})
        else:
            write(analysis, name, _content(name, tmp_path), **values)
    for recording in (REC, FLAT, PROC, EEG):
        eeg = recording.modality == "eeg"
        founds = recording_tables.write_recording(analysis, recording, eeg=eeg, head=not eeg, megnet=not eeg)
        bids_files.write_files(analysis, founds, _COMPUTED, log=lambda line: None)
    written = dd.write_column_descriptions(analysis)
    dd.write_description(analysis, "calculation", calculation=True)
    return written


def _dataset(tmp_path):
    dataset = tmp_path / "ds"
    dataset.mkdir(exist_ok=True)
    (dataset / "dataset_description.json").write_text(
        json.dumps({"Name": "Study", "BIDSVersion": "1.9.0", "DatasetDOI": "10.1234/abc"}), encoding="utf-8")
    return dataset


@pytest.mark.parametrize("profile", [None, "p1"], ids=["without profiles", "profile"])
def test_a_whole_run_in_the_bids_layout_follows_meegqc_s_bids_rules(tmp_path, profile):
    dataset = _dataset(tmp_path)
    holder = dataset / "derivatives" / "MEEGqc"
    root = holder / "profiles" / profile if profile else holder
    analysis = Analysis(root=root, source=root, dataset=dataset, layout="bids",
                        holder=holder if profile else None, profile=profile)
    written = _write_run(analysis, tmp_path)
    assert rules.dataset_problems(root / "calculation") == []
    assert rules.meegqc_folder_problems(holder) == []
    # The MaxFiltered recording's motion and events files are outside their
    # rules (its proc), so .bidsignore lists them; its channels and physio
    # files are the MEG rules' (they allow proc), as are the raw one's.
    calculation = root / "calculation"
    defined = sorted(p.relative_to(calculation).as_posix() for p in calculation.rglob("*")
                     if p.is_file() and ("_desc-meegqc_" in p.name or p.parent.name == "motion"
                                         or "_physio." in p.name))
    assert len(defined) == 34, defined  # MEG 3 x 10, EEG 4
    ignore = (calculation / ".bidsignore").read_text(encoding="utf-8").splitlines()
    ignored = sorted(rel.rsplit("/", 1)[-1] for rel in defined if rules._ignored(rel, ignore))
    proc = "sub-009_ses-1_task-deduction_run-1_proc-sss"
    assert ignored == sorted([f"{proc}_desc-meegqc_events.json", f"{proc}_desc-meegqc_events.tsv"] + [
        f"sub-009_ses-1_task-deduction_tracksys-chpi_run-1_proc-sss_{end}"
        for end in ("motion.tsv", "motion.json", "channels.tsv", "channels.json")])
    inventory = scan(analysis)
    assert inventory.unknown == () and inventory.duplicates == ()
    # One column description per kind of table and modality, at the top of
    # the derivative dataset, in the order the tables are listed.
    tables = {(K.fill(K.kind(f.kind).desc, dict(f.params)),
               f.recording.modality if f.recording else f.param("modality"))
              for f in inventory.found if f.kind in K.RESULT_TABLES}
    assert {(f.param("table"), f.param("modality")) for f in select(inventory, "column_descriptions")} == tables
    assert len(written) == len(tables)
    motion = read(select(inventory, "column_descriptions", table="HeadMotion")[0])
    assert list(motion) == list(recording_tables.tables(REC)[("head_motion", ())].columns)
    assert path_for(analysis, "column_descriptions", table="HeadMotion", modality="meg").name == \
        "desc-HeadMotion_meg.json"
    # No column description describes a file a BIDS rule defines: its own sidecar does.
    assert not {f.param("table") for f in select(inventory, "column_descriptions")} & {"meegqc"}
    description = read(select(inventory, "description")[0])
    assert description["SourceDatasets"] == [{"DOI": "doi:10.1234/abc"}]
    own = read(select(inventory, "holder_description")[0])
    assert own["DatasetType"] == "derivative" and own["GeneratedBy"][-1]["Name"] == "MEEGqc"


@pytest.mark.parametrize("profile", [None, "p1"], ids=["without profiles", "profile"])
def test_what_meegqc_did_not_write_at_the_top_of_its_folder_is_in_its_bidsignore(tmp_path, profile):
    """M3.0b item 9: a file (or folder) at the top of a BIDS-layout MEEGqc
    folder that MEEGqc did not write was in no .bidsignore (only the
    derivative dataset's named such files), so a BIDS validator reading the
    MEEGqc folder as the derivative dataset it describes reported it. It is
    named as the derivative dataset's are (anchored, wildcards literal), by
    every writer of the file; the operating system's files, a run's
    temporary folders and hidden names are not, as there."""
    from meg_qc.outputs import foreign
    dataset = _dataset(tmp_path)
    holder = dataset / "derivatives" / "MEEGqc"
    root = holder / "profiles" / profile if profile else holder
    analysis = Analysis(root=root, source=root, dataset=dataset, layout="bids",
                        holder=holder if profile else None, profile=profile)
    dd.write_description(analysis, "calculation", calculation=True)
    (holder / "my notes.txt").write_text("x")
    (holder / "notes [1].txt").write_text("x")
    (holder / "mine").mkdir()
    (holder / "mine" / "a.txt").write_text("x")
    for name in ("Thumbs.db", ".hidden"):
        (holder / name).write_text("x")
    (holder / K.OLD_TEMPORARY).mkdir()
    expected = ["# Files here that MEEGqc did not write.", "/mine/", "/my notes.txt", "/notes [[]1].txt"]
    for step in ("subject reports", "Global Quality Index"):
        dd.write_description(analysis, step)
        assert (holder / ".bidsignore").read_text(encoding="utf-8").splitlines()[-4:] == expected, step
    assert [p for p in rules.meegqc_folder_problems(holder)
            if not p.startswith(("Thumbs.db", K.OLD_TEMPORARY))] == []
    assert foreign.at_top(holder / "not there", "bids") == []
    # The derivative dataset's own .bidsignore is unchanged by them.
    assert "# Files here that MEEGqc did not write." not in (root / "calculation" / ".bidsignore").read_text()


def test_the_readmes_name_the_folders_the_layout_writes(tmp_path):
    dataset = _dataset(tmp_path)
    root = dataset / "derivatives" / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=dataset, layout="bids")
    dd.write_description(analysis, "calculation", calculation=True)
    readme = (root / "calculation" / "README").read_text(encoding="utf-8")
    for text in ("BIDS derivative dataset", "sub-<label>/ses-<label>/meg/", "sub-<label>/ses-<label>/motion/",
                 "desc-DatasetRecordings_meg.tsv", "desc-<table>_meg.json", "desc-ChannelSummary",
                 # The files a BIDS rule defines, named by the layout (2.4b).
                 "sub-<label>_task-<label>_desc-meegqc_channels.tsv", "sub-<label>_task-<label>_desc-meegqc_events.tsv",
                 "BAD_muscle", "sub-<label>_task-<label>_recording-<plugin>_physio.tsv.gz",
                 "sub-<label>_task-<label>_tracksys-chpi_motion.tsv", "desc-HeadMotion",
                 dd.DOCUMENTATION_URL):
        assert text in " ".join(readme.split()), text
    holder = (root / "README").read_text(encoding="utf-8")
    for text in ("profiles/<id>/", "calculation/", "reports/sub-<label>/meg/", "summary_reports/", "config/",
                 "logs/", dd.DOCUMENTATION_URL):
        assert text in holder, text
    # Where the reports are (14g): a dataset's at the top, those across datasets in their folder.
    assert "the dataset's at the top, those across datasets in reports/multi-dataset/" in " ".join(holder.split())
    for text in (readme, holder):
        assert "\u2014" not in text and not re.search(r"[^\x00-\x7f]", text), "plain ASCII, no em dash"
    ignore = (root / "calculation" / ".bidsignore").read_text(encoding="utf-8").splitlines()
    assert ignore[0].startswith("#") and "sub-*_desc-STDs_meg.tsv" in ignore and "desc-*_eeg.json" in ignore
    assert (root / ".bidsignore").read_text(encoding="utf-8").splitlines()[1:3] == ["profiles/", "calculation/"]


def test_the_meegqc_layout_describes_its_columns_and_writes_no_readme_or_bidsignore(tmp_path):
    """The MEEGqc layout gets the column descriptions too (14e: "we should
    describe the columns"): one JSON per kind of table at the top of
    calculation/, which applies by BIDS inheritance to every table of that
    desc below (the layout is subject first), holding what the BIDS layout's
    holds; and still no README or .bidsignore."""
    dataset = _dataset(tmp_path)
    described = {}
    for layout in ("meegqc", "bids"):
        for profile in (None, "p1"):
            holder = tmp_path / layout / str(profile) / "MEEGqc"
            root = holder / "profiles" / profile if profile else holder
            analysis = Analysis(root=root, source=root, dataset=dataset, holder=holder if profile else None,
                                profile=profile, layout=layout)
            written = _write_run(analysis, tmp_path)
            inventory = scan(analysis)
            assert inventory.unknown == () and inventory.duplicates == ()
            found = select(inventory, "column_descriptions")
            assert sorted(Path(p) for p in written) == sorted(Path(f.path) for f in found)
            described[layout, profile] = {(f.param("table"), f.param("modality")): read(f) for f in found}
            if layout == "bids":
                continue
            names = {p.name for p in holder.rglob("*")}
            assert "README" not in names and ".bidsignore" not in names
            assert sorted(f.kind for f in inventory.found if f.kind.endswith("description")) == \
                ["description"] + (["holder_description"] if profile else [])
            # Every table's columns, described by the JSONs that apply to it by
            # BIDS inheritance (tests/fixtures/bids_rules.py's rule).
            calculation = root / "calculation"
            top = {}
            for path in calculation.glob("*.json"):
                if path.name != "dataset_description.json":
                    entities, suffix, _extension, _problems = rules.parse(path.name)
                    top[path.name] = (entities or [], suffix)
            tables = [f for f in inventory.found if f.kind in K.RESULT_TABLES]
            assert tables
            for table in tables:
                rel = Path(table.path).relative_to(calculation).as_posix()
                sidecars = rules._sidecar_for(rel, top)
                assert sidecars, rel
                columns_of = set().union(*(json.loads((calculation / n).read_text()) for n in sidecars))
                assert set(header(table)) <= columns_of, rel
            assert path_for(analysis, "column_descriptions", table="HeadMotion", modality="meg").name == \
                "desc-HeadMotion_meg.json"
    assert described["meegqc", None] == described["bids", None] == described["meegqc", "p1"] == \
        described["bids", "p1"]


def test_a_report_apart_from_the_calculation_makes_no_results_folder(tmp_path, monkeypatch):
    """A report written into an output folder that holds no calculation
    (decision D4) wrote the derivative dataset's description there in the
    BIDS layout, and the folder then looked like one holding a calculation."""
    dataset = _dataset(tmp_path)
    own = analysis_for(dataset, output_format="bids", create=True, calculation=True)
    dd.write_description(own, "calculation", calculation=True)
    write(own, "simple_metrics", {"STD": {}}, recording=REC)
    # The reports follow the calculation's layout.
    apart = analysis_for(dataset, tmp_path / "out", create=True)
    assert apart.layout == "bids" and apart.source == own.root
    dd.write_description(apart, "subject reports")
    assert not holds_calculation(apart.root)
    assert (apart.root / "dataset_description.json").is_file(), "MEEGqc's own description is written"
    assert analysis_for(dataset, tmp_path / "out").source == own.root
    # No external folder description in the BIDS layout (decision D5).
    assert not (tmp_path / "out" / "ds" / "dataset_description.json").exists()
    analysis_for(dataset, tmp_path / "out2", output_format="meegqc", create=True, calculation=True)
    assert json.loads((tmp_path / "out2" / "ds" / "dataset_description.json").read_text())["Name"] == "Study"


def test_the_column_descriptions_follow_the_tables(tmp_path):
    dataset = _dataset(tmp_path)
    root = dataset / "derivatives" / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=dataset, layout="bids")
    std = pd.DataFrame([[0, "MEG0111", 1e-12, 2e-12]], columns=["", "Name", "STD epoch_0", "STD epoch_1"])
    write(analysis, "std_per_channel", std, recording=REC)
    write(analysis, "std_per_channel", std.assign(**{"STD epoch_2": 3e-12, "Unexpected": 1}), recording=FLAT)
    write(analysis, "muscle", pd.DataFrame({"data_times": [0.0]}), recording=EEG)
    dd.write_column_descriptions(analysis)
    stds = read(select(scan(analysis), "column_descriptions", table="STDs", modality="meg")[0])
    # Every column of every STDs table, in the order they first appear; a
    # column the registry does not describe is left out.
    assert list(stds) == ["", "Name", "STD epoch_0", "STD epoch_1", "STD epoch_2"]
    assert stds["STD epoch_2"]["Description"].startswith("Standard deviation of the channel's signal in epoch 2,")
    assert select(scan(analysis), "column_descriptions", table="Muscle", modality="eeg")
    # The tables of a kind gone: its description goes too.
    for found in select(scan(analysis), "muscle"):
        Path(found.path).unlink()
    dd.write_column_descriptions(analysis)
    assert not select(scan(analysis), "column_descriptions", table="Muscle")
    assert (root / "calculation" / "desc-STDs_meg.json").read_text(encoding="utf-8").endswith("}\n")


def test_every_table_kind_has_its_columns_described():
    tables = [k.name for k in K.KINDS if k.form in ("table", "headerless") and k.until is None]
    assert sorted(columns.COLUMNS) == sorted(tables)
    for name in tables:
        assert columns.COLUMNS[name], name
        for key, text in columns.COLUMNS[name].items():
            assert text.endswith(".") and "\u2014" not in text, (name, key)
    # A template describes each column it names, with the column's values.
    assert columns.description("std_per_channel", "PSD_Hz_12.5") == (
        "Amplitude spectral density of the channel at 12.5 Hz: the square root of its power spectral density "
        "(Welch), in T/sqrt(Hz), T/m/sqrt(Hz) or V/sqrt(Hz).")
    assert columns.description("gqi_table", "PTP_ep_grad_flat_percentage") == \
        "Percent of epochs the PTP metric found flat for the grad channels."
    assert columns.description("stimulus", "STI101").startswith("The stimulus channel's value")
    assert columns.undescribed("std_per_channel", ["Name", "nonsense"]) == ["nonsense"]


def test_every_column_of_the_golden_tables_is_described():
    """Against the real headers of every table of the golden outputs
    (tests/fixtures/golden_table_headers.tsv, made from them by
    make_golden_headers.py): no column of any kind of table is left without
    a description, and the summaries' tables have exactly the registry's."""
    rows = [line.split("\t", 1) for line in
            (REPO / "tests" / "fixtures" / "golden_table_headers.tsv").read_text(encoding="utf-8").splitlines()
            if line and not line.startswith("#") and line != "kind\tcolumn"]
    by_kind = {}
    for kind, column in rows:
        by_kind.setdefault(kind, []).append(column)
    assert len(rows) > 5000 and len(by_kind) == 37, "every kind of table of the golden outputs"
    assert {kind: columns.undescribed(kind, names) for kind, names in by_kind.items()
            if columns.undescribed(kind, names)} == {}
    for kind in ("channel_summary", "epoch_summary", "muscle_profile", "psd_profile", "dataset_recordings",
                 "dataset_channels", "dataset_muscle_profile"):
        assert by_kind[kind] == columns.names(kind), kind


def test_the_subject_report_s_gqi_card_names_no_layout_s_path():
    from meg_qc.plotting.meg_qc_plots import _build_subject_gqi_metric_panel
    html = _build_subject_gqi_metric_panel([{"attempt": 1, "modality": "meg", "task": "rest", "GQI": 80,
                                             "tsv_path": "x/table.tsv", "tsv_listed": "x/table.tsv"}])
    text = re.sub(r"<li>.*?</li>|<td>.*?</td>", "", html)
    for marker in (K.SUMMARY_REPORTS, K.GROUP_METRICS, "desc-", "{meg,eeg}", ".tsv"):
        assert marker not in text, marker
    assert "Global Quality Index tables" in text


def test_the_viewer_climbs_as_deep_as_the_layouts_nest(tmp_path, monkeypatch):
    from meg_qc.outputs import analyses_near, location
    assert location.results_depth() == 3
    third = _load("third_layout", REPO / "tests" / "fixtures" / "third_layout.py")
    third.register(monkeypatch)
    assert location.results_depth() == 4  # qc-results/M/<subject>/<session>/<code>/
    dataset = _dataset(tmp_path)
    analysis = analysis_for(dataset, create=True, calculation=True)
    deepest = write(analysis, "simple_metrics", {"STD": {}}, recording=REC).parent
    assert [a.root for a in analyses_near(None, (deepest,))] == [analysis.root]
    bids = replace(analysis, layout="bids")
    write(bids, "bids_motion", pd.DataFrame({"latency": [0.0, 1.0]}), recording=REC)
    motion = path_for(bids, "bids_motion", REC).parent
    assert motion.parts[-4:] == ("calculation", "sub-009", "ses-1", "motion")
    assert [a.root for a in analyses_near(None, (motion,))] == [analysis.root]
