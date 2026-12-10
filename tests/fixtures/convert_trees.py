"""Analysis folders for the tests of the layout conversion (roadmap 2.6a,
meg_qc.outputs.convert), small and synthetic, written by today's writers in
either layout, and the forms released versions wrote.

``analysis(dataset, layout)`` writes what a calculation, the Global Quality
Index and the reports of today's version leave in an analysis folder, each
file through the writer that writes it: the descriptions (and in the BIDS
layout the READMEs and ``.bidsignore`` files), a settings snapshot of the
package's settings saying the layout, its list of recordings, the profile
manifest, three recordings' tables (two MEG recordings with a plugin's
reference and head motion, one EEG recording; tests/fixtures/recording_tables.py),
their summaries and the dataset's (meg_qc.summaries), the column
descriptions, in the BIDS layout the files a BIDS rule defines
(meg_qc.bids_files), a subject's and the dataset's reports showing the
settings as the reports do, the metric logs, a GQI attempt, a run log and a
recording's log, and the progress records. Every clock in a name is fixed,
so two folders written in the two layouts hold the same names wherever the
layouts agree.

``released(root, generation)`` writes the tables of two recordings as a
released version named and placed them (``0.7.0``: ``calculation/sub-X/``,
underscore names; ``0.9.0``: ``calculation/<mod>/sub-X/``, underscore names;
``1.0.8``: the same with today's names; ``1.1.1``: ``calculation/<mod>/sub-X/ses-Y/``,
a split recording's names with ``split-01``), with a settings snapshot
without ``output_format`` and a manifest without it, as 1.2.0 wrote them,
the second recording's one-byte stimulus file (it has no stimulus channel),
and the first subject's report and the dataset's QA and QC reports as that
release named them (``0.7.0``: ``reports/QA_group_report_<dataset>.html``,
MEG only and with no modality in the name, as the released 0.7.9 run wrote
it). ``RETIRED`` names a file of each kind no version writes any more, in the
form of the release that last wrote it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SETTINGS = REPO / "meg_qc" / "settings" / "settings.ini"
#: The clock of every name.
STAMP = "Date20261130Time020051"
STARTED = "2026-11-30_020039"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tables = _load("recording_tables", REPO / "tests" / "fixtures" / "recording_tables.py")

RAWS = ("sub-009_ses-1_task-deduction_run-1_meg.fif", "sub-012_ses-1_task-deduction_run-1_meg.fif",
        "sub-01_ses-eeg_task-action_run-01_eeg.set")


def recordings():
    from meg_qc.outputs import recording_from_raw
    return [recording_from_raw(raw) for raw in RAWS]


def dataset(root: Path, name: str = "ds") -> Path:
    """A raw dataset with its description (the converted descriptions'
    Name and DOI come from it)."""
    ds = Path(root) / name
    ds.mkdir(parents=True, exist_ok=True)
    (ds / "dataset_description.json").write_text(json.dumps(
        {"Name": "A study", "BIDSVersion": "1.9.0", "DatasetDOI": "10.18112/openneuro.ds000000.v1.0.0"}))
    return ds


def _report(analysis) -> str:
    """A report's page with its settings table, as the reports render it."""
    from meg_qc.outputs import find
    spec = importlib.util.spec_from_file_location("released_settings", Path(__file__).with_name("released_settings.py"))
    released = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(released)
    (snapshot,) = find(analysis, "used_settings")
    table = released.render_settings_cards(released.parse_ini_settings_to_sections(snapshot))
    return f"<html><body><h1>Report</h1>{table}</body></html>"


def _bids_files(analysis) -> None:
    from meg_qc import bids_files
    from meg_qc.calculation.settings_reading import get_all_config_params
    from meg_qc.outputs import find, scan
    from meg_qc.outputs.kinds import IN_RECORDING_FOLDER

    (snapshot,) = find(analysis, "used_settings")
    computed = bids_files.Computed.from_settings(get_all_config_params(str(snapshot.path)))
    by_recording = {}
    for found in scan(analysis).found:
        if found.kind in IN_RECORDING_FOLDER and found.recording is not None:
            by_recording.setdefault(found.recording, []).append(found)
    for founds in by_recording.values():
        bids_files.write_files(analysis, founds, computed, log=lambda _line: None)


def _run_files(analysis, layout: str) -> None:
    """The settings snapshot and its list of recordings, and the manifest,
    as the calculation writes them."""
    from meg_qc.calculation.settings_reading import settings_snapshot
    from meg_qc.outputs import write

    write(analysis, "used_settings", settings_snapshot(SETTINGS, layout), stamp=STAMP)
    write(analysis, "used_settings_recordings", {f"UsedSettings{STAMP}": list(RAWS)}, stamp=STAMP)
    write(analysis, "profile_manifest", {
        "analysis_mode": "non-profile" if analysis.profile is None else "reuse-profile",
        "analysis_id": analysis.profile, "timestamp": "2026-11-30T02:00:51",
        "config_file_path": f"config/desc-UsedSettings{STAMP}_settings.ini", "config_file_name": "settings.ini",
        "config_sha1": "0" * 40, "existing_config_policy": "provided", "processed_subjects_policy": "skip",
        "output_format": layout, "meg_qc_version": "1.2.0"})


def _reports_and_logs(analysis) -> None:
    from meg_qc.outputs import write

    page = _report(analysis)
    for rec in recordings():
        write(analysis, "subject_report", page, subject=rec.subject, modality=rec.modality)
        write(analysis, "metric_log", {"subject": rec.subject, "metrics": [{"metric": "STDs", "status": "OK"}]},
              subject=rec.subject, modality=rec.modality)
        write(analysis, "metric_log_text", f"Subject {rec.subject}: STDs OK\n", subject=rec.subject,
              modality=rec.modality)
        write(analysis, "gqi_recording", {"GQI": 80.5, "recording": rec.stem}, recording=rec, attempt="1")
        write(analysis, "progress", [{"recording": rec.stem, "status": "ok", "errors": [], "t": "2026-11-30T01:00:51Z"}],
              subject=rec.subject)
        write(analysis, "recording_log", f"Recording {rec.stem}\n", recording=rec, run_log=f"{STARTED}_calculation")
    for modality in ("meg", "eeg"):
        write(analysis, "dataset_qa_report", page, modality=modality)
        write(analysis, "gqi_table", pd.DataFrame({"subject": ["009"], "GQI": [80.5]}), attempt="1", modality=modality)
    write(analysis, "gqi_settings", "[GlobalQualityIndex]\nstd = 1\n", attempt="1")
    write(analysis, "run_log", "MEEGqc calculation log\n", started=STARTED, run="calculation", n="")


def analysis(ds: Path, layout: str, *, profile=None):
    """An analysis of ``ds`` in ``layout`` (``profile``: a profile's), as
    today's version leaves it after a calculation, the GQI and the reports
    (see the module docstring). Returns its :class:`meg_qc.outputs.Analysis`."""
    from meg_qc import summaries
    from meg_qc.derivative_description import write_column_descriptions, write_description
    from meg_qc.outputs import analysis_for

    mode = {"analysis_mode": "new-profile", "analysis_id": profile} if profile else {}
    out = analysis_for(ds, output_format=layout, create=True, calculation=True, **mode)
    write_description(out, "calculation", calculation=True)
    _run_files(out, layout)
    for rec in recordings():
        eeg = rec.modality == "eeg"
        tables.write_recording(out, rec, eeg=eeg, head=not eeg, megnet=not eeg)
    summaries.summarize(out, log=lambda _line: None)
    write_column_descriptions(out)
    if layout == "bids":
        _bids_files(out)
    _reports_and_logs(out)
    write_description(out, "subject reports")
    return out


# --------------------------------------------------------------------------- #
# Forms released versions wrote
# --------------------------------------------------------------------------- #
#: The raw files of a released form's two recordings (1.1.1 kept the first's split).
RELEASED_RAWS = ("sub-01_ses-1_task-rest_meg.fif", "sub-02_ses-1_task-rest_meg.fif")


#: The first subject's report and the dataset's QA and QC reports of each
#: released form (the dataset is named ``ds``), as the release names them
#: (meg_qc.outputs.layout_meegqc.OLD_PATHS).
RELEASED_REPORTS = {
    "0.7.0": ("reports/sub-01/sub-01_desc-subject_qa_report_meg.html", "reports/QA_group_report_ds.html",
              "reports/QC_group_report_ds_attempt_1.html"),
    "0.9.0": ("reports/meg/sub-01/sub-01_desc-subject_qa_report_meg.html", "reports/meg/QA_group_report_ds_meg.html",
              "reports/meg/QC_group_report_ds_attempt_1_meg.html"),
    "1.0.8": ("reports/meg/sub-01/sub-01_desc-subjectQaReport_meg.html", "reports/meg/desc-datasetQaReport_meg.html",
              "reports/meg/desc-datasetQcReportAttempt1_meg.html"),
    "1.1.1": ("reports/meg/sub-01/sub-01_desc-subjectQaReport_meg.html", "reports/meg/desc-datasetQaReport_meg.html",
              "reports/meg/desc-datasetQcReportAttempt1_meg.html"),
}
#: A file of each kind no version writes any more: (kind, the generation of
#: the folder it is in, its path there), each as the release that last wrote
#: it named it (meg_qc.outputs.layout_meegqc.OLD_PATHS, kinds.KINDS).
RETIRED = (
    ("gqi_figure", "0.7.0", "summary_reports/group_metrics/Global_Quality_Index_attempt_1.png"),
    ("metric_report", "0.7.0", "reports/sub-01/sub-01_ses-1_task-rest_desc-STDs_meg.html"),
    ("summary_qc_report", "0.7.0", "reports/sub-01/sub-01_ses-1_task-rest_desc-summary_qc_report_meg.html"),
    ("ptp_auto_annotations", "0.9.0", "calculation/meg/sub-01/sub-01_ses-1_task-rest_desc-ptp_amplitude_annots_mag_meg.tsv"),
)


#: The ``dataset_description.json`` every version up to 1.2.0 wrote into its
#: MEEGqc folder: ancpbids' copy of the raw dataset's description (the
#: released 1.1.2 run's, its raw dataset's values replaced by the test
#: dataset's), and the stub 0.7.x wrote into a profile's folder.
ANCPBIDS_COPY = {
    "name": "dataset_description.json", "extension": None, "uri": None, "contents": None, "Name": "A study",
    "BIDSVersion": "BIDS 1.2.0", "HEDVersion": None, "DatasetType": None, "License": "CC0",
    "HowToAcknowledge": None, "DatasetDOI": "10.18112/openneuro.ds000000.v1.0.0",
    "Authors": ["A. Author"], "Funding": [], "EthicsApprovals": [], "ReferencesAndLinks": [],
    "GeneratedBy": {"Name": "MEG QC Pipeline", "Version": None, "Description": None, "CodeURL": None,
                    "Container": []},
    "SourceDatasets": []}
PROFILE_STUB = {"Name": "MEG QC Pipeline", "BIDSVersion": "1.0.1", "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "MEG QC Pipeline"}]}


def _old_desc(desc: str) -> str:
    from meg_qc.outputs import kind_for_desc
    from meg_qc.outputs import kinds as K

    kind, params = kind_for_desc(desc)
    if not kind.aliases:
        return desc
    values = dict(params)
    if "ch" in values:
        values["ch_low"] = values["ch"].lower()
    return K.fill(kind.aliases[0], values)


def _released_folder(root: Path, generation: str, rec):
    return {"0.7.0": root / "calculation" / f"sub-{rec.subject}",
            "0.9.0": root / "calculation" / rec.modality / f"sub-{rec.subject}",
            "1.0.8": root / "calculation" / rec.modality / f"sub-{rec.subject}",
            "1.1.1": root / "calculation" / rec.modality / f"sub-{rec.subject}" / f"ses-{rec.session}"}[generation]


def _write_old(path: Path, form: str, content) -> None:
    import mne

    if form == "info":
        mne.io.write_info(path, content, overwrite=True)
    elif isinstance(content, pd.DataFrame):
        content.to_csv(path, sep="\t", index=not isinstance(content.index, pd.RangeIndex))
    else:
        path.write_text(json.dumps(content, indent=4))


def released(root: Path, generation: str, raws=RELEASED_RAWS, listed=None) -> Path:
    """The MEEGqc folder ``root`` as release ``generation`` wrote it (see the
    module docstring): two MEG recordings' metric tables (no summary: they
    came in M2.3), named after ``raws``, its settings snapshot listing
    ``listed`` (the raw files' names; ``raws`` when None) and its manifest.
    Returns ``root``."""
    from meg_qc.outputs import kind, recording_from_raw
    from meg_qc.outputs import kinds as K

    raws = list(raws)
    if generation == "1.1.1":
        raws[0] = "sub-01_ses-1_task-rest_split-01_meg.fif"
    for raw in raws:
        rec = recording_from_raw(raw)
        folder = _released_folder(Path(root), generation, rec)
        folder.mkdir(parents=True, exist_ok=True)
        stem = raw.rpartition("_")[0] if generation == "1.1.1" else rec.stem
        for (name, params), content in tables.tables(rec, megnet=False, head=False).items():
            k = kind(name)
            if name in K.RECORDING_SUMMARIES or k.since in ("1.2.0", "M2.3", "M2.4"):
                continue
            desc = K.fill(k.desc, dict(params))
            written = _old_desc(desc) if generation in ("0.7.0", "0.9.0") else desc
            _write_old(folder / f"{stem}_desc-{written}_{rec.modality}{k.extension}", k.form, content)
        if raw == raws[-1]:
            # The second recording has no stimulus channel: up to 1.2.0 a
            # one-byte file, no header (the released 1.0.7 run's EEG recordings).
            (folder / f"{stem}_desc-stimulus_{rec.modality}.tsv").write_bytes(b"\n")
    for rel in RELEASED_REPORTS[generation]:
        path = Path(root).joinpath(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"<html><body><h1>{rel}</h1></body></html>", encoding="utf-8")
    config = Path(root) / "config"
    config.mkdir(parents=True, exist_ok=True)
    text = SETTINGS.read_text(encoding="utf-8").replace("\noutput_format = meegqc\n", "\n")
    suffix = "meg" if generation == "0.7.0" else "settings"
    (config / f"desc-UsedSettings{STAMP}_{suffix}.ini").write_text(text, encoding="utf-8")
    (config / f"desc-UsedSettings{STAMP}_{suffix}.json").write_text(
        json.dumps({f"UsedSettings{STAMP}": list(listed or raws)}, indent=4))
    (Path(root) / "profile_manifest.json").write_text(json.dumps(
        {"analysis_mode": "non-profile", "analysis_id": None, "timestamp": "2026-07-16T10:00:00",
         "config_file_path": "/home/user/settings.ini", "meg_qc_version": "1.1.2"}, indent=2))
    return Path(root)
