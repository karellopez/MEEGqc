"""meg_qc.outputs layouts: today's names (every file of the golden outputs),
the forms released versions wrote, and the BIDS layout's skeleton."""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from meg_qc.outputs import Analysis, NotDecided, detect, path_for, scan, write
from meg_qc.outputs import kinds as K
from meg_qc.outputs import layout_bids, layout_meegqc
from meg_qc.outputs.names import recording_from_raw

FIXTURE = Path(__file__).parent / "fixtures" / "golden_output_names.tsv"


def golden_rows():
    rows = []
    for line in FIXTURE.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or line.startswith("golden\t"):
            continue
        rows.append(tuple(line.split("\t")))
    return rows


def golden_analysis(base: Path, golden: str, placement: str, profile: str, folder: str) -> Analysis:
    root = base / golden / folder
    holder = root.parent.parent if profile else None
    external = (holder or root).parent.parent if placement == "external" else None
    return Analysis(root=root, source=root, dataset=base / "dataset", holder=holder,
                    external_root=external, profile=profile or None)


# --------------------------------------------------------------------------- #
# Today's names: the golden outputs
# --------------------------------------------------------------------------- #
def test_the_fixture_lists_every_golden_file():
    rows = golden_rows()
    per_variant = {g: sum(1 for r in rows if r[0] == g) for g in ("G1", "G2", "G3", "G4", "G5")}
    # The design's counts (MEEGQC_NEXT_ROUND_PLAN M2.2 section 6), with the
    # summaries of 2.3a (G1 +14, G2 +10, G3 +20, G4 +14, G5 +28) and no
    # stimulus file for G4's two EEG recordings without a stimulus channel.
    assert per_variant == {"G1": 117, "G2": 77, "G3": 184, "G4": 88, "G5": 244}
    assert {r[1] for r in rows} == {"in-dataset", "external", "literal"}
    assert not any(r[4].startswith("/") or ":" in r[4] for r in rows)


def test_every_golden_file_is_a_kind_and_its_path_is_built_back(tmp_path):
    kinds_seen = set()
    for golden, placement, profile, folder, rel in golden_rows():
        analysis = golden_analysis(tmp_path, golden, placement, profile, folder)
        if rel.startswith("../"):
            target = Path(os.path.normpath(analysis.root / rel))
            kind = "holder_description" if analysis.holder and target.parent == analysis.holder \
                else "external_root_description"
            assert path_for(analysis, kind) == target, rel
            kinds_seen.add(kind)
            continue
        found = layout_meegqc.match(rel)
        assert found is not None, f"{golden}: no kind for {rel}"
        assert found.variant == K.CURRENT, rel
        rebuilt = path_for(analysis, found.kind, found.recording, **dict(found.params))
        assert rebuilt == analysis.root.joinpath(*rel.split("/")), rel
        kinds_seen.add(found.kind)
    assert len(kinds_seen) == 57  # 48 and the nine summary kinds


def test_a_scan_of_the_golden_trees_finds_every_file_and_nothing_unknown(tmp_path):
    analyses = {}
    for golden, placement, profile, folder, rel in golden_rows():
        analysis = golden_analysis(tmp_path, golden, placement, profile, folder)
        path = Path(os.path.normpath(analysis.root / rel))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        analyses.setdefault(analysis, set()).add(rel)
    for analysis, rels in analyses.items():
        inventory = scan(analysis)
        assert inventory.unknown == ()
        assert inventory.duplicates == ()
        assert {f.relpath for f in inventory.found} == rels
        assert inventory.layouts == {("meegqc", K.CURRENT)}
        assert all(f.path.is_file() for f in inventory.found)


# --------------------------------------------------------------------------- #
# The forms released versions wrote
# --------------------------------------------------------------------------- #
_STEM = "sub-009_ses-1_task-deduction_run-1"
_FLAT = "sub-CC320904_task-smt"
#: (generation, path relative to <M>, kind, values, where the name comes from).
RELEASED = (
    # calculation/sub-X/ (no modality folder), up to 0.7.9
    ("0.7.0", f"calculation/sub-009/{_STEM}_desc-Noisy_epochs_on_std_base_mag_meg.tsv", "std_noisy_epochs",
     {"ch": "Mag"}, "a66c6c50 STD_meg_qc.py:244 ('Noisy_epochs_on_'+std_or_ptp+'_base_'+ch_type)"),
    ("0.7.0", f"calculation/sub-009/{_STEM}_desc-ptp_per_epoch_vs_mean_ratio_grad_meg.tsv", "ptp_epoch_ratio",
     {"ch": "Grad"}, "9f217b50 STD_meg_qc.py (std_or_ptp+'_per_epoch_vs_mean_ratio_'+ch_type)"),
    ("0.7.0", f"calculation/sub-009/{_STEM}_desc-STDs_meg.tsv", "std_per_channel", {},
     "a66c6c50 STD_meg_qc.py (chs_dict_to_csv 'STDs'); subject_folder = calculation/sub-X"),
    ("0.7.0", f"calculation/sub-009/{_STEM}_desc-RawInfo_meg.fif", "recording_info", {},
     "a66c6c50 meg_qc_pipeline.py:792 (info -> .fif)"),
    ("0.7.0", f"calculation/sub-009/{_STEM}_desc-ptp_amplitude_annots_mag_meg.tsv", "ptp_auto_annotations",
     {"ch": "Mag"}, "a66c6c50 Peaks_auto_meg_qc.py:87"),
    # calculation/<mod>/sub-X/ with the underscore names, 0.9.0 to 1.0.7
    ("0.9.0", f"calculation/meg/sub-009/{_STEM}_desc-abs_ampl_grad_meg.tsv", "psd_absolute_amplitude",
     {"ch": "Grad"}, "dd42ece4 PSD_meg_qc.py:212 ('abs_ampl_'+m_or_g); modality_folder"),
    ("0.9.0", "calculation/eeg/sub-01/sub-01_ses-eeg_task-action_run-01_desc-relative_ampl_eeg_eeg.tsv",
     "psd_relative_amplitude", {"ch": "Eeg"}, "dd42ece4 PSD_meg_qc.py:213"),
    ("0.9.0", f"calculation/meg/sub-CC320904/{_FLAT}_desc-ampl_by_Nfreq_mag_meg.tsv", "psd_amplitude_by_nfreq",
     {"ch": "Mag"}, "43de63d5 PSD_meg_qc.py:214"),
    ("0.9.0", f"calculation/meg/sub-CC320904/{_FLAT}_desc-ptp_amplitude_annots_grad_meg.tsv",
     "ptp_auto_annotations", {"ch": "Grad"}, "dd42ece4 Peaks_auto_meg_qc.py (removed in 87a9518d, 0.9.6)"),
    # a session without its folder, 1.0.8 to 1.1.0 (ses-Y/ added in 08089eda)
    ("1.0.8", f"calculation/meg/sub-009/{_STEM}_desc-NoisyEpochsOnSTDBaseMag_meg.tsv", "std_noisy_epochs",
     {"ch": "Mag"}, "51a3bcce meg_qc_pipeline.py:1589 (modality_folder / sub-X, no ses)"),
    ("1.0.8", f"calculation/meg/sub-009/{_STEM}_desc-ECGchannel_meg.tsv", "ecg_reference", {"source": ""},
     "768c7d3c"),
    # ...which for a recording without a session is today's form
    ("1.1.1", f"calculation/meg/sub-CC320904/{_FLAT}_desc-STDs_meg.tsv", "std_per_channel", {}, "today"),
    # the GQI
    ("0.9.0", f"summary_reports/global_quality_index_1/sub-009/{_STEM}_desc-GlobalSummaryReport_attempt1_meg.json",
     "gqi_recording", {"attempt": "1"}, "751ba29e to 43de63d5 summary_report_GQI.py (GlobalSummaryReport_attempt)"),
    ("0.9.0", "summary_reports/group_metrics/meg/Global_Quality_Index_attempt_2_meg.tsv", "gqi_table",
     {"attempt": "2", "modality": "meg"}, "dd42ece4 summary_report_GQI.py:736"),
    ("0.7.0", "summary_reports/group_metrics/Global_Quality_Index_attempt_1.tsv", "gqi_table",
     {"attempt": "1", "modality": "meg"}, "751ba29e summary_report_GQI.py:646, 12a387f6:682"),
    ("0.6.1", "summary_reports/group_metrics/Global_Quality_Index_attempt_1.png", "gqi_figure",
     {"attempt": "1"}, "751ba29e summary_report_GQI.py:648"),
    ("0.9.0", "summary_reports/config/global_quality_index_3.ini", "gqi_settings", {"attempt": "3"},
     "751ba29e summary_report_GQI.py:661 to 43de63d5:752"),
    # the settings snapshot, suffix meg up to 0.7.9
    ("0.7.0", "config/desc-UsedSettingsDate20260306Time101010_meg.ini", "used_settings",
     {"stamp": "Date20260306Time101010"}, "a66c6c50 meg_qc_pipeline.py:184 (suffix 'meg')"),
    ("0.7.0", "config/desc-UsedSettingsDate20260306Time101010_meg.json", "used_settings_recordings",
     {"stamp": "Date20260306Time101010"}, "9f217b50 meg_qc_pipeline.py:526"),
    ("1.1.1", "config/desc-UsedSettingsDate20260402Time101010_settings.ini", "used_settings",
     {"stamp": "Date20260402Time101010"}, "dd42ece4 meg_qc_pipeline.py:652 (suffix 'settings')"),
    # subject reports
    ("0.9.0", "reports/meg/sub-009/sub-009_desc-subject_qa_report_meg.html", "subject_report",
     {"subject": "009", "modality": "meg"}, "43de63d5 meg_qc_plots.py:3309"),
    ("0.9.0", "reports/eeg/sub-01/sub-01_desc-subject_qa_report_eeg.html", "subject_report",
     {"subject": "01", "modality": "eeg"}, "43de63d5 meg_qc_plots.py:3332"),
    ("0.9.0", "reports/sub-009/sub-009_desc-subject_qa_report_meg.html", "subject_report",
     {"subject": "009", "modality": ""}, "12a387f6 meg_qc_plots.py:2226, 43de63d5:3349"),
    ("1.1.1", "reports/meg/sub-009/sub-009_desc-MetricLog_meg.json", "metric_log",
     {"subject": "009", "modality": "meg"}, "dd42ece4 meg_qc_plots.py:2850"),
    # dataset and multi-dataset reports
    ("0.9.0", "reports/meg/QA_group_report_ds_meg_example_1_meg.html", "dataset_qa_report", {"modality": "meg"},
     "dd42ece4 meg_qc_group_plots.py:8083"),
    ("0.9.0", "reports/eeg/QC_group_report_ds_eeg_example_1_attempt_2_eeg.html", "dataset_qc_report",
     {"attempt": "2", "modality": "eeg"}, "dd42ece4 meg_qc_group_qc_plots.py:3503, 3531"),
    ("0.9.0", "reports/meg/QC_group_report_multi_ds_a_ds_b_meg.html", "multi_qc_report",
     {"attempt": "", "modality": "meg"}, "dd42ece4 meg_qc_group_qc_plots.py:3633"),
    ("0.9.0", "reports/meg/QA_multi_sample_report_ds_a_vs_ds_b_meg.html", "multi_qa_report",
     {"modality": "meg"}, "dd42ece4 meg_qc_multi_sample_group_plots.py:2466"),
    ("0.7.0", "reports/QA_group_report_ds_meg_example_1.html", "dataset_qa_report", {"modality": ""},
     "12a387f6 meg_qc_group_plots.py:7938"),
    ("0.7.0", "reports/QC_group_report_ds_meg_example_1_attempt_1.html", "dataset_qc_report",
     {"attempt": "1", "modality": ""}, "12a387f6 meg_qc_group_qc_plots.py:3212"),
    ("0.7.0", "reports/QC_group_report_multi_ds_a_ds_b.html", "multi_qc_report", {"attempt": "", "modality": ""},
     "12a387f6 meg_qc_group_qc_plots.py:3284"),
    ("0.7.0", "reports/QA_multi_sample_report_ds_a_vs_ds_b.html", "multi_qa_report", {"modality": ""},
     "12a387f6 meg_qc_multi_sample_group_plots.py:2383"),
    # reports written per metric through ancpbids, up to 0.6.4
    ("0.6.1", f"reports/sub-009/{_STEM}_desc-STDs_meg.html", "metric_report", {},
     "a66c6c50 meg_qc_plots.py:746, 751ba29e:649 (desc = the metric)"),
    ("0.6.1", f"reports/sub-009/{_STEM}_desc-summary_qc_report_meg.html", "summary_qc_report", {},
     "751ba29e meg_qc_plots.py:660"),
    # files whose name never changed
    ("1.1.1", "profile_manifest.json", "profile_manifest", {}, "12a387f6 meg_qc_pipeline.py:579"),
    ("1.1.1", "excluded_subjects", "excluded_subjects", {}, "a66c6c50 meg_qc_pipeline.py:1137"),
)


@pytest.mark.parametrize("generation, rel, kind, values, where", RELEASED,
                         ids=[r[1].rsplit("/", 1)[-1] for r in RELEASED])
def test_a_released_version_s_file_is_read_as_its_kind(generation, rel, kind, values, where):
    found = layout_meegqc.match(rel)
    assert found is not None, f"{rel} ({where})"
    assert (found.kind, found.variant) == (kind, generation), where
    assert dict(found.params) == {p: values.get(p, "") for p in K.kind(kind).params}


@pytest.mark.parametrize("rel", [
    # an underscore name in a ses-Y folder: no version wrote that
    f"calculation/meg/sub-009/ses-1/{_STEM}_desc-Noisy_epochs_on_std_base_mag_meg.tsv",
    f"calculation/meg/sub-012/ses-1/{_STEM}_desc-STDs_meg.tsv",      # another subject's folder
    f"calculation/eeg/sub-009/ses-1/{_STEM}_desc-STDs_meg.tsv",      # another modality's folder
    f"calculation/meg/sub-009/ses-2/{_STEM}_desc-STDs_meg.tsv",      # another session's folder
    "calculation/meg/sub-009/ses-1/sub-009_task-x_ses-1_desc-STDs_meg.tsv",  # not in ENTITY_ORDER
    "calculation/meg/sub-009/sub-009_foo-1_desc-STDs_meg.tsv",       # an entity no schema has
    f"calculation/meg/sub-009/ses-1/{_STEM}_desc-STDs_meg.json",     # another extension
    f"calculation/meg/sub-009/ses-1/{_STEM}_desc-Unknown_meg.tsv",
    f"summary_reports/global_quality_index_2/sub-009/{_STEM}_desc-GlobalSummaryReportAttempt1_meg.json",
    "calculation/notes.txt",
])
def test_names_no_version_wrote_are_not_read(rel):
    assert layout_meegqc.match(rel) is None


def _tree(base: Path, rels):
    for rel in rels:
        path = base.joinpath(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_detect_names_the_forms_a_folder_holds(tmp_path):
    rels = [r[1] for r in RELEASED]
    _tree(tmp_path / "ds" / "derivatives" / "MEEGqc", rels)
    expected = {("meegqc", r[0]) for r in RELEASED}
    assert detect(tmp_path / "ds") == expected                       # from the dataset
    assert detect(tmp_path / "ds" / "derivatives" / "MEEGqc") == expected
    # A profile of an external output folder is found from its top.
    _tree(tmp_path / "out" / "ds" / "derivatives" / "MEEGqc" / "profiles" / "p1", [rels[0]])
    assert detect(tmp_path / "out" / "ds") == {("meegqc", "0.7.0")}


def test_a_folder_named_meg_qc_holds_versions_before_1_0_8(tmp_path):
    """Its files are at most 0.9.0's form, even those whose names did not
    change (variant f: the folder was renamed in 305d1f88)."""
    _tree(tmp_path / "ds" / "derivatives" / "Meg_QC",
          [f"calculation/meg/sub-CC320904/{_FLAT}_desc-STDs_meg.tsv", "profile_manifest.json"])
    assert detect(tmp_path / "ds") == {("meegqc", "0.9.0")}
    old = tmp_path / "ds" / "derivatives" / "Meg_QC"
    inventory = scan(Analysis(root=old, source=old, dataset=tmp_path / "ds"))
    assert {f.variant for f in inventory.found} == {"0.9.0"}


def test_an_older_copy_beside_today_s_is_a_duplicate(tmp_path):
    """1.0.8 wrote sub-009's results without the ses-1 folder; a re-run with
    today's version writes them in ses-1/. The newest file is the one found."""
    root = tmp_path / "MEEGqc"
    old = f"calculation/meg/sub-009/{_STEM}_desc-STDs_meg.tsv"
    new = f"calculation/meg/sub-009/ses-1/{_STEM}_desc-STDs_meg.tsv"
    _tree(root, [old, new])
    os.utime(root / old, (1_000_000_000, 1_000_000_000))
    inventory = scan(Analysis(root=root, source=root, dataset=tmp_path))
    assert [f.relpath for f in inventory.found] == [new]
    assert [(f.relpath, f.variant) for f in inventory.duplicates] == [(old, "1.0.8")]
    assert inventory.layouts == {("meegqc", "1.1.1"), ("meegqc", "1.0.8")}


# --------------------------------------------------------------------------- #
# The BIDS layout's skeleton
# --------------------------------------------------------------------------- #
_REC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif", "meg")


def test_the_bids_layout_puts_a_recording_s_results_in_sub_ses_modality(tmp_path):
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path, layout="bids")
    path = path_for(analysis, "std_noisy_epochs", _REC, ch="Mag")
    assert path == root / "calculation" / "sub-009" / "ses-1" / "meg" / f"{_STEM}_desc-NoisyEpochsOnSTDBaseMag_meg.tsv"
    flat = recording_from_raw("sub-CC320904_task-smt_meg.fif", "meg")
    assert layout_bids.relpath("std_per_channel", flat) == f"calculation/sub-CC320904/meg/{_FLAT}_desc-STDs_meg.tsv"
    assert layout_bids.relpath("description") == "calculation/dataset_description.json"
    assert layout_bids.relpath("readme") == "calculation/README"
    assert layout_bids.relpath("bidsignore") == "calculation/.bidsignore"
    assert layout_bids.relpath("gqi_table", params={"attempt": 1, "modality": "meg"}) == \
        layout_meegqc.relpath("gqi_table", params={"attempt": 1, "modality": "meg"})


#: What section 14 of MEEGQC_NEXT_ROUND_PLAN decided, and only that: a
#: recording's results in ``calculation/sub-X/[ses-Y/]<mod>/`` under today's
#: names (the plan keeps the stimulus table and the two head tables open), the
#: profile's description, README and .bidsignore in ``calculation/`` (the
#: derivative dataset), MEEGqc's own description in the MEEGqc folder, and
#: the GQI, the settings snapshots and the temporary files where the MEEGqc
#: layout keeps them.
_DECIDED_IN_RECORDING_FOLDER = tuple(k for k in K.IN_RECORDING_FOLDER
                                     if k not in ("stimulus", "head_positions", "head_motion"))
_DECIDED_IN_CALCULATION = {"description": "dataset_description.json", "readme": "README",
                           "bidsignore": ".bidsignore"}
_DECIDED_AS_MEEGQC = ("gqi_recording", "gqi_table", "gqi_settings", "used_settings", "used_settings_recordings",
                      "holder_description", "temp_recording", "temp_plugin_recording", "temp_plugin_cache",
                      ) + K.DATASET_SUMMARIES  # the dataset's summaries at the top of calculation/ (section 13)
_DECIDED = set(_DECIDED_IN_RECORDING_FOLDER) | set(_DECIDED_IN_CALCULATION) | set(_DECIDED_AS_MEEGQC)
_ANY_VALUES = {"ch": "Grad", "source": "", "metric": "ECG", "attempt": "2", "stamp": "Date20261126Time101010",
               "started": "2026-11-26_101010", "run": "calculation", "n": "", "subject": "009", "modality": "meg",
               "run_log": "2026-11-26_101010_calculation", "step": "FILTERED", "hash": "0123456789ab",
               "plugin": "megnet", "task": "rest", "matrix": "STDs"}


def _values(kind_name):
    values = {p: _ANY_VALUES[p] for p in K.kind(kind_name).params}
    if kind_name == "reference_components":
        values["source"] = "megnet"  # a plugin's: its name requires one
    return values


@pytest.mark.parametrize("raw, folder", [
    ("sub-009_ses-1_task-deduction_run-1_meg.fif", "calculation/sub-009/ses-1/meg"),
    ("sub-CC320904_task-smt_meg.fif", "calculation/sub-CC320904/meg"),
    ("sub-01_ses-eeg_task-action_run-01_eeg.set", "calculation/sub-01/ses-eeg/eeg"),
], ids=["session", "no session", "eeg"])
def test_the_bids_layout_names_a_recording_s_results_as_section_14_decided(raw, folder):
    """sub-X/[ses-Y/]<mod>/ (the folder order BIDS has), today's file names."""
    recording = recording_from_raw(raw)
    for name in _DECIDED_IN_RECORDING_FOLDER:
        today = layout_meegqc.relpath(name, recording, _values(name)).rsplit("/", 1)[-1]
        assert layout_bids.relpath(name, recording, _values(name)) == f"{folder}/{today}", name


def test_the_bids_layout_puts_the_derivative_dataset_s_files_in_calculation(tmp_path):
    for name, file_name in _DECIDED_IN_CALCULATION.items():
        assert layout_bids.relpath(name) == f"calculation/{file_name}"
    holder = tmp_path / "derivatives" / "MEEGqc"
    profile = Analysis(root=holder / "profiles" / "p1", source=holder / "profiles" / "p1", dataset=tmp_path,
                       layout="bids", holder=holder, profile="p1")
    assert path_for(profile, "description") == holder / "profiles" / "p1" / "calculation" / "dataset_description.json"
    assert path_for(profile, "holder_description") == holder / "dataset_description.json", \
        "MEEGqc's own description, in the MEEGqc folder"


@pytest.mark.parametrize("name", _DECIDED_AS_MEEGQC)
def test_the_bids_layout_keeps_the_gqi_the_settings_and_the_temporary_files_where_meegqc_does(name):
    recording = _REC if K.kind(name).level in ("recording", "temporary") else None
    assert layout_bids.relpath(name, recording, _values(name)) == \
        layout_meegqc.relpath(name, recording, _values(name))


@pytest.mark.parametrize("name", [k.name for k in K.KINDS if k.until is None and k.name not in _DECIDED])
def test_the_bids_layout_refuses_every_kind_section_14_left_open(tmp_path, name):
    """Every kind not decided, found from the registry (a kind added later is
    refused until 2.4 decides it), with the sentence, and nothing is written."""
    sentence = f"the BIDS layout does not define {name} yet (MEEGQC_NEXT_ROUND_PLAN 2.4)"
    recording = _REC if K.kind(name).level == "recording" else None
    with pytest.raises(NotDecided) as caught:
        layout_bids.relpath(name, recording, _values(name))
    assert str(caught.value) == sentence == layout_bids.refusal(name)
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path, layout="bids", holder=tmp_path,
                        external_root=tmp_path / "out")
    with pytest.raises(NotDecided, match=re.escape(sentence)):
        write(analysis, name, "x", recording=recording, **_values(name))
    assert not root.exists()


def test_the_bids_layout_writes_no_retired_kind():
    for k in K.KINDS:
        if k.until is not None:
            with pytest.raises(K.NotInLayout, match=f"not written since MEEGqc {re.escape(k.until)}") as caught:
                layout_bids.relpath(k.name, _REC, _values(k.name))
            assert not isinstance(caught.value, NotDecided)


def test_the_bids_layout_reads_its_own_names_back(tmp_path):
    rels = [layout_bids.relpath(k, _REC, {"ch": "Grad", "source": "", "metric": "ECG"})
            for k in K.IN_RECORDING_FOLDER
            if k not in layout_bids.UNDECIDED_RECORDING_KINDS and k != "reference_components"]
    rels += ["calculation/dataset_description.json", "calculation/README", "calculation/.bidsignore"]
    for rel in rels:
        found = layout_bids.match(rel)
        assert found is not None and found.layout == "bids", rel
        assert layout_meegqc.match(rel) is None, rel  # no name means two things
    root = tmp_path / "MEEGqc"
    _tree(root, rels)
    inventory = scan(Analysis(root=root, source=root, dataset=tmp_path, layout="bids"))
    assert inventory.unknown == () and len(inventory.found) == len(rels)
    assert inventory.layouts == {("bids", "unreleased")}


def test_the_meegqc_layout_writes_no_readme():
    with pytest.raises(K.NotInLayout, match="writes no README"):
        layout_meegqc.relpath("readme")
    with pytest.raises(K.NotInLayout, match="not written since MEEGqc 0.9.5"):
        layout_meegqc.relpath("ptp_auto_annotations", _REC, {"ch": "Mag"})
