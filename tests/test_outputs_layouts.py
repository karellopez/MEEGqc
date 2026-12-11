"""meg_qc.outputs layouts: today's names (every file of the golden outputs),
the forms released versions wrote, and the BIDS layout's skeleton."""

from __future__ import annotations

import os
import re
from dataclasses import replace
from pathlib import Path

import pytest

from meg_qc.outputs import Analysis, NotDecided, detect, path_for, scan, write
from meg_qc.outputs import files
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
    # summaries of 2.3a (G1 +14, G2 +10, G3 +20, G4 +14, G5 +28), no
    # stimulus file for G4's two EEG recordings without a stimulus channel,
    # the column descriptions of 2.4a+ (G1 +41, G2 +46, G3 +52, G4 +27,
    # G5 +92), the timings of every run log of the timing step (G1 +3, G2 +3,
    # G3 +8, G4 +3, G5 +2) and the stages file of each calculation of step A
    # (G1 +1, G2 +1, G3 +2, G4 +1, G5 +2), and each recording's Digitization and
    # PSDAperiodic tables of M3.4 with their two column descriptions (G1 +6, G2
    # +4, G3 +12, G4 +6, G5 +12), one dataset report of M3.3c2 (no QC dataset
    # report and no plotting-qc log and timings: G1 -3, G2 -3, G3 -6, G4 -3),
    # and the Drift table of M3.3c2n with its column description where a
    # recording is long enough (30 s at 0.1 Hz: G2's complete recording, +2), and one multi-dataset report of
    # decision 16 (3.3c3: no multi-dataset QC report, G3 -1).
    assert per_variant == {"G1": 167, "G2": 131, "G3": 255, "G4": 124, "G5": 356}
    assert {r[1] for r in rows} == {"in-dataset", "external", "literal"}
    assert not any(r[4].startswith("/") or ":" in r[4] for r in rows)
    # Subject first, no split in any name (14e): G5's split recording too.
    assert not any("split" in r[4] for r in rows)
    assert not any(r[4].startswith(("calculation/meg/", "calculation/eeg/")) for r in rows)
    # No modality folder beside the subjects' report folders (14g).
    assert not any(r[4].startswith(("reports/meg/", "reports/eeg/")) for r in rows)
    assert sum(r[4].startswith("reports/multi-dataset/desc-multiDatasetReport") for r in rows) == 1   # G3's
    assert any("sub-M87100058_ses-01_task-pst_run-1_desc-" in r[4] for r in rows)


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
    assert len(kinds_seen) == 61  # 48, the ten summary kinds, the column descriptions, the stage timings,
    #                                 the Digitization and PSDAperiodic tables (M3.4), the Drift table (M3.3c2n),
    #                                 no QC dataset report (one dataset report since M3.3c2), no multi-dataset
    #                                 QC report (one multi-dataset report since M3.3c3)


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
_SPLIT = "sub-M87100058_ses-01_task-pst_run-1_split-01"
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
    # ...which for a recording without a session is 1.1.1's form
    ("1.1.1", f"calculation/meg/sub-CC320904/{_FLAT}_desc-STDs_meg.tsv", "std_per_channel", {},
     "b16857e1 to e8d87520"),
    # the modality before the subject, with ses-Y/, 1.1.1 to 1.2.0 (08089eda to e8d87520)
    ("1.1.1", f"calculation/meg/sub-009/ses-1/{_STEM}_desc-STDs_meg.tsv", "std_per_channel", {},
     "e8d87520 output_paths.py (calculation/<mod>/sub-X/ses-Y)"),
    ("1.1.1", "calculation/eeg/sub-01/ses-eeg/sub-01_ses-eeg_task-action_run-01_desc-PSDnoiseEeg_eeg.tsv",
     "psd_noise", {"ch": "Eeg"}, "e8d87520"),
    # a split recording's names with split-01, 1.1.1 to 1.2.0 (finding F11)
    ("1.1.1", f"calculation/meg/sub-M87100058/ses-01/{_SPLIT}_desc-STDs_meg.tsv", "std_per_channel", {},
     "e8d87520 meg_qc_pipeline.py (_raw_entities: the raw labels, split-01 kept)"),
    ("0.9.0", f"calculation/meg/sub-M87100058/{_SPLIT}_desc-abs_ampl_grad_meg.tsv", "psd_absolute_amplitude",
     {"ch": "Grad"}, "dd42ece4"),
    ("1.1.1", f"summary_reports/global_quality_index_1/sub-M87100058/{_SPLIT}_desc-GlobalSummaryReportAttempt1_meg.json",
     "gqi_recording", {"attempt": "1"}, "e8d87520 summary_report_GQI.py"),
    ("1.1.1", f"logs/2026-11-26_122821_calculation/{_SPLIT}_meg.log", "recording_log",
     {"run_log": "2026-11-26_122821_calculation"}, "e8d87520 logs.py"),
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
    ("M2.4", "config/desc-UsedSettingsDate20260402Time101010_settings.ini", "used_settings",
     {"stamp": "Date20260402Time101010"}, "dd42ece4 meg_qc_pipeline.py:652 (suffix 'settings'), today"),
    # subject reports
    ("0.9.0", "reports/meg/sub-009/sub-009_desc-subject_qa_report_meg.html", "subject_report",
     {"subject": "009", "modality": "meg"}, "43de63d5 meg_qc_plots.py:3309"),
    ("0.9.0", "reports/eeg/sub-01/sub-01_desc-subject_qa_report_eeg.html", "subject_report",
     {"subject": "01", "modality": "eeg"}, "43de63d5 meg_qc_plots.py:3332"),
    ("0.9.0", "reports/sub-009/sub-009_desc-subject_qa_report_meg.html", "subject_report",
     {"subject": "009", "modality": ""}, "12a387f6 meg_qc_plots.py:2226, 43de63d5:3349"),
    ("1.1.1", "reports/meg/sub-009/sub-009_desc-MetricLog_meg.json", "metric_log",
     {"subject": "009", "modality": "meg"}, "dd42ece4 meg_qc_plots.py:2850, to e8d87520"),
    ("1.1.1", "reports/eeg/sub-01/sub-01_desc-MetricLog_meg.txt", "metric_log_text",
     {"subject": "01", "modality": "eeg"}, "dd42ece4 to e8d87520 (always _meg)"),
    ("1.1.1", "reports/meg/sub-009/sub-009_desc-subjectQaReport_meg.html", "subject_report",
     {"subject": "009", "modality": "meg"}, "305d1f88 to e8d87520 meg_qc_plots.py (modality folder first)"),
    # dataset and multi-dataset reports in the modality's folder, 1.0.8 to 1.2.0
    ("1.1.1", "reports/meg/desc-datasetQaReport_meg.html", "dataset_qa_report", {"modality": "meg"},
     "305d1f88 to e8d87520 meg_qc_dataset_plots.py (modality folder)"),
    ("1.1.1", "reports/eeg/desc-datasetQcReportAttempt2_eeg.html", "dataset_qc_report",
     {"attempt": "2", "modality": "eeg"}, "305d1f88 to e8d87520 meg_qc_dataset_qc_plots.py"),
    ("1.1.1", "reports/meg/desc-datasetQcReport_meg.html", "dataset_qc_report",
     {"attempt": "", "modality": "meg"}, "305d1f88 to e8d87520 (a table the user gave)"),
    ("1.1.1", "reports/meg/desc-multiDatasetQaReportDate20260402Time101010_meg.html", "multi_qa_report",
     {"stamp": "Date20260402Time101010", "modality": "meg"}, "305d1f88 to e8d87520 meg_qc_multi_dataset_plots.py"),
    ("1.1.1", "reports/eeg/desc-multiDatasetQcReportAttempt1Date20260402Time101010_eeg.html", "multi_qc_report",
     {"attempt": "1", "stamp": "Date20260402Time101010", "modality": "eeg"},
     "305d1f88 to e8d87520 meg_qc_dataset_qc_plots.py"),
    # dataset and multi-dataset reports, up to 1.0.7
    ("0.9.0", "reports/meg/QA_group_report_ds_meg_example_1_meg.html", "dataset_qa_report", {"modality": "meg"},
     "dd42ece4 meg_qc_group_plots.py:8083"),
    ("0.9.0", "reports/eeg/QC_group_report_ds_eeg_example_1_attempt_2_eeg.html", "dataset_qc_report",
     {"attempt": "2", "modality": "eeg"}, "dd42ece4 meg_qc_group_qc_plots.py:3503, 3531"),
    ("0.9.0", "reports/meg/QC_group_report_multi_ds_a_ds_b_meg.html", "multi_qc_report",
     {"attempt": "", "modality": "meg"}, "dd42ece4 meg_qc_group_qc_plots.py:3633"),
    ("0.9.0", "reports/meg/QA_multi_sample_report_ds_a_vs_ds_b_meg.html", "multi_qa_report",
     {"modality": "meg"}, "dd42ece4 meg_qc_multi_sample_group_plots.py:2466"),
    # 0.7.0 to 0.7.9 computed MEG only: a dataset's report is the MEG one
    # (released 0.7.9 run: reports/QA_group_report_ds_meg_example_1.html).
    ("0.7.0", "reports/QA_group_report_ds_meg_example_1.html", "dataset_qa_report", {"modality": "meg"},
     "12a387f6 meg_qc_group_plots.py:7938"),
    ("0.7.0", "reports/QC_group_report_ds_meg_example_1_attempt_1.html", "dataset_qc_report",
     {"attempt": "1", "modality": "meg"}, "12a387f6 meg_qc_group_qc_plots.py:3212"),
    ("0.7.0", "reports/QC_group_report_multi_ds_a_ds_b.html", "multi_qc_report", {"attempt": "", "modality": "meg"},
     "12a387f6 meg_qc_group_qc_plots.py:3284"),
    ("0.7.0", "reports/QA_multi_sample_report_ds_a_vs_ds_b.html", "multi_qa_report", {"modality": "meg"},
     "12a387f6 meg_qc_multi_sample_group_plots.py:2383"),
    # reports written per metric through ancpbids, up to 0.6.4
    ("0.6.1", f"reports/sub-009/{_STEM}_desc-STDs_meg.html", "metric_report", {"report": "STDs"},
     "a66c6c50 meg_qc_plots.py:746, 751ba29e:649 (desc = the metric)"),
    ("0.6.1", f"reports/sub-009/{_STEM}_desc-summary_qc_report_meg.html", "summary_qc_report", {},
     "751ba29e meg_qc_plots.py:660"),
    # files whose name never changed
    ("M2.4", "profile_manifest.json", "profile_manifest", {}, "12a387f6 meg_qc_pipeline.py:579"),
    ("M2.4", "excluded_subjects", "excluded_subjects", {}, "a66c6c50 meg_qc_pipeline.py:1137"),
)


@pytest.mark.parametrize("generation, rel, kind, values, where", RELEASED,
                         ids=[r[1].rsplit("/", 1)[-1] for r in RELEASED])
def test_a_released_version_s_file_is_read_as_its_kind(generation, rel, kind, values, where):
    found = layout_meegqc.match(rel)
    assert found is not None, f"{rel} ({where})"
    assert (found.kind, found.variant) == (kind, generation), where
    assert dict(found.params) == {p: values.get(p, "") for p in K.kind(kind).params}
    if found.recording is not None:
        # A split recording's names of 1.2.0 are the recording's, as today's
        # names without split are (14e).
        assert found.recording.entity("split") is None
        assert f"/{found.recording.stem}_" in "/" + rel.replace("_split-01", "")


@pytest.mark.parametrize("old, new", [
    (f"calculation/meg/sub-009/ses-1/{_STEM}_desc-STDs_meg.tsv",
     f"calculation/sub-009/ses-1/meg/{_STEM}_desc-STDs_meg.tsv"),
    (f"calculation/meg/sub-M87100058/ses-01/{_SPLIT}_desc-ECGchannel_meg.tsv",
     "calculation/sub-M87100058/ses-01/meg/sub-M87100058_ses-01_task-pst_run-1_desc-ECGchannel_meg.tsv"),
    ("calculation/eeg/sub-01/ses-eeg/sub-01_ses-eeg_task-action_run-01_desc-STDs_eeg.tsv",
     "calculation/sub-01/ses-eeg/eeg/sub-01_ses-eeg_task-action_run-01_desc-STDs_eeg.tsv"),
    ("reports/meg/sub-009/sub-009_desc-subjectQaReport_meg.html", "reports/sub-009/meg/sub-009_desc-subjectReport_meg.html"),
    ("reports/eeg/sub-01/sub-01_desc-MetricLog_meg.json", "reports/sub-01/eeg/sub-01_desc-MetricLog_eeg.json"),
    ("reports/meg/desc-datasetQaReport_meg.html", "reports/desc-datasetReport_meg.html"),
    ("reports/eeg/desc-datasetQcReportAttempt3_eeg.html", "reports/desc-datasetQcReportAttempt3_eeg.html"),
    ("reports/meg/desc-multiDatasetQaReportDate20260402Time101010_meg.html",
     "reports/multi-dataset/desc-multiDatasetReportDate20260402Time101010_meg.html"),
    ("reports/meg/desc-multiDatasetQcReportAttempt2Date20260402Time101010_meg.html",
     "reports/multi-dataset/desc-multiDatasetQcReportAttempt2Date20260402Time101010_meg.html"),
    (f"summary_reports/global_quality_index_2/sub-M87100058/{_SPLIT}_desc-GlobalSummaryReportAttempt2_meg.json",
     "summary_reports/global_quality_index_2/sub-M87100058/"
     "sub-M87100058_ses-01_task-pst_run-1_desc-GlobalSummaryReportAttempt2_meg.json"),
], ids=["session", "split", "eeg", "subject report", "metric log", "dataset QA report", "dataset QC report",
        "multi QA report", "multi QC report", "gqi split"])
def test_1_2_0_s_names_are_the_same_kind_recording_and_values_as_today_s(old, new):
    """1.2.0 put the modality first, kept split-01 and kept a dataset's
    reports and those across datasets in the modality's folder; today's form
    puts the subject first, names no split, puts a dataset's reports at the
    top of reports/ and those across datasets in reports/multi-dataset/.
    Both are read as the same file."""
    was, now = layout_meegqc.match(old), layout_meegqc.match(new)
    assert (was.kind, was.recording, was.params, was.variant) == (now.kind, now.recording, now.params, "1.1.1")
    assert now.variant == K.CURRENT
    assert layout_meegqc.relpath(now.kind, now.recording, dict(now.params)) == new


@pytest.mark.parametrize("rel", [
    # an underscore name in a ses-Y folder: no version wrote that
    f"calculation/meg/sub-009/ses-1/{_STEM}_desc-Noisy_epochs_on_std_base_mag_meg.tsv",
    f"calculation/sub-009/ses-1/meg/{_STEM}_desc-Noisy_epochs_on_std_base_mag_meg.tsv",
    f"calculation/meg/sub-012/ses-1/{_STEM}_desc-STDs_meg.tsv",      # another subject's folder
    f"calculation/sub-012/ses-1/meg/{_STEM}_desc-STDs_meg.tsv",
    f"calculation/eeg/sub-009/ses-1/{_STEM}_desc-STDs_meg.tsv",      # another modality's folder
    f"calculation/sub-009/ses-1/eeg/{_STEM}_desc-STDs_meg.tsv",
    f"calculation/meg/sub-009/ses-2/{_STEM}_desc-STDs_meg.tsv",      # another session's folder
    f"calculation/sub-009/ses-2/meg/{_STEM}_desc-STDs_meg.tsv",
    f"calculation/sub-009/meg/{_STEM}_desc-STDs_meg.tsv",            # today's order without its ses-Y
    f"calculation/sub-009/meg/ses-1/{_STEM}_desc-STDs_meg.tsv",      # the session after the modality
    "calculation/sub-CC320904/ses-1/meg/sub-CC320904_task-smt_desc-STDs_meg.tsv",  # a session it has not
    # today's order names no part of a split recording
    f"calculation/sub-M87100058/ses-01/meg/{_SPLIT}_desc-STDs_meg.tsv",
    "calculation/meg/sub-M87100058/ses-01/sub-M87100058_ses-01_task-pst_split-01_run-1_desc-STDs_meg.tsv",
    "calculation/meg/sub-009/ses-1/sub-009_task-x_ses-1_desc-STDs_meg.tsv",  # not in ENTITY_ORDER
    "calculation/meg/sub-009/sub-009_foo-1_desc-STDs_meg.tsv",       # an entity no schema has
    f"calculation/meg/sub-009/ses-1/{_STEM}_desc-STDs_meg.json",     # another extension
    f"calculation/meg/sub-009/ses-1/{_STEM}_desc-Unknown_meg.tsv",
    f"summary_reports/global_quality_index_2/sub-009/{_STEM}_desc-GlobalSummaryReportAttempt1_meg.json",
    "calculation/desc-Unknown_meg.json",                             # a column description of no table
    "calculation/notes.txt",
])
def test_names_no_version_wrote_are_not_read(rel):
    assert layout_meegqc.match(rel) is None


@pytest.mark.parametrize("extension, kind", [("json", "metric_log"), ("txt", "metric_log_text")])
def test_a_metric_log_is_named_by_its_modality_and_the_eeg_one_named_meg_is_still_read(extension, kind):
    """The metric logs were named _meg in an EEG subject's folder too (M2.4 up to 3.3c5, no release): today's name
    is the modality's, and the old one is read as the same file, of today's generation (no release lies between)."""
    today = f"reports/sub-01/eeg/sub-01_desc-MetricLog_eeg.{extension}"
    old = f"reports/sub-01/eeg/sub-01_desc-MetricLog_meg.{extension}"
    assert layout_meegqc.relpath(kind, None, {"subject": "01", "modality": "eeg"}) == today
    assert layout_meegqc.relpath(kind, None, {"subject": "01", "modality": "meg"}) == \
        f"reports/sub-01/meg/sub-01_desc-MetricLog_meg.{extension}"
    assert layout_meegqc.relpath(kind, None, {"subject": "01"}) == f"reports/sub-01/sub-01_desc-MetricLog_meg.{extension}"
    now, was = layout_meegqc.match(today), layout_meegqc.match(old)
    assert (was.kind, was.params, was.variant) == (now.kind, now.params, now.variant) == (
        kind, (("subject", "01"), ("modality", "eeg")), K.CURRENT)
    assert layout_meegqc.match(f"reports/sub-01/meg/sub-01_desc-MetricLog_eeg.{extension}") is None


def _tree(base: Path, rels):
    for rel in rels:
        path = base.joinpath(*rel.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def test_detect_names_the_forms_a_folder_holds(tmp_path):
    rels = [r[1] for r in RELEASED]
    _tree(tmp_path / "ds" / "derivatives" / "MEEGqc", rels)
    expected = {("meegqc", r[0]) for r in RELEASED}
    assert ("meegqc", K.CURRENT) in expected and ("meegqc", "1.1.1") in expected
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
    """1.0.8 wrote sub-009's results without the ses-1 folder and 1.2.0 with
    the modality first; a re-run with today's version writes them in
    sub-009/ses-1/meg/. The newest file is the one found, the others are
    older copies of the same file (a split recording's too)."""
    root = tmp_path / "MEEGqc"
    old = f"calculation/meg/sub-009/{_STEM}_desc-STDs_meg.tsv"
    released = f"calculation/meg/sub-009/ses-1/{_STEM}_desc-STDs_meg.tsv"
    new = f"calculation/sub-009/ses-1/meg/{_STEM}_desc-STDs_meg.tsv"
    split_old = f"calculation/meg/sub-M87100058/ses-01/{_SPLIT}_desc-STDs_meg.tsv"
    split_new = "calculation/sub-M87100058/ses-01/meg/sub-M87100058_ses-01_task-pst_run-1_desc-STDs_meg.tsv"
    _tree(root, [old, released, new, split_old, split_new])
    os.utime(root / old, (1_000_000_000, 1_000_000_000))
    os.utime(root / released, (1_000_000_100, 1_000_000_100))
    os.utime(root / split_old, (1_000_000_000, 1_000_000_000))
    inventory = scan(Analysis(root=root, source=root, dataset=tmp_path))
    assert [f.relpath for f in inventory.found] == [new, split_new]
    assert sorted((f.relpath, f.variant) for f in inventory.duplicates) == \
        sorted([(old, "1.0.8"), (released, "1.1.1"), (split_old, "1.1.1")])
    assert inventory.layouts == {("meegqc", K.CURRENT), ("meegqc", "1.1.1"), ("meegqc", "1.0.8")}


# --------------------------------------------------------------------------- #
# The BIDS layout (MEEGQC_NEXT_ROUND_PLAN 14, 14c and 14d)
# --------------------------------------------------------------------------- #
_REC = recording_from_raw("sub-009_ses-1_task-deduction_run-1_meg.fif", "meg")
_ANY_VALUES = {"ch": "Grad", "source": "", "metric": "ECG", "attempt": "2", "stamp": "Date20261126Time101010",
               "started": "2026-11-26_101010", "run": "calculation", "n": "", "subject": "009", "modality": "meg",
               "run_log": "2026-11-26_101010_calculation", "step": "FILTERED", "hash": "0123456789ab",
               "plugin": "megnet", "task": "rest", "matrix": "STDs", "table": "STDs", "report": "STDs"}


def _values(kind_name):
    values = {p: _ANY_VALUES[p] for p in K.kind(kind_name).params}
    if kind_name == "reference_components" or kind_name.startswith("bids_physio"):
        values["source"] = "megnet"  # a plugin's: its name requires one
    return values


def test_the_bids_layout_puts_a_recording_s_results_in_sub_ses_modality(tmp_path):
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path, layout="bids")
    path = path_for(analysis, "std_noisy_epochs", _REC, ch="Mag")
    assert path == root / "calculation" / "sub-009" / "ses-1" / "meg" / f"{_STEM}_desc-NoisyEpochsOnSTDBaseMag_meg.tsv"
    flat = recording_from_raw("sub-CC320904_task-smt_meg.fif", "meg")
    assert layout_bids.relpath("std_per_channel", flat) == f"calculation/sub-CC320904/meg/{_FLAT}_desc-STDs_meg.tsv"


#: Section 14d's table: where the BIDS layout puts each kind that was still
#: undecided, and the derivative dataset's and the MEEGqc folder's files.
_DECIDED_14D = [
    ("stimulus", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-stimulus_meg.tsv"),
    ("head_positions", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-Head_meg.tsv"),
    # The MEEGqc head motion table beside the recording's other results (2.4b)...
    ("head_motion", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-HeadMotion_meg.tsv"),
    # ...and the motion datatype's files, entities in BIDS order: tracksys
    # after task, before acq and run.
    ("bids_motion", _REC, {}, "calculation/sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_motion.tsv"),
    ("bids_motion_sidecar", _REC, {},
     "calculation/sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_motion.json"),
    ("bids_motion_channels", _REC, {},
     "calculation/sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_channels.tsv"),
    ("bids_motion_channels_sidecar", _REC, {},
     "calculation/sub-009/ses-1/motion/sub-009_ses-1_task-deduction_tracksys-chpi_run-1_channels.json"),
    ("bids_motion", recording_from_raw("sub-A2004_task-auditory_meg.ds"), {},
     "calculation/sub-A2004/motion/sub-A2004_task-auditory_tracksys-chpi_motion.tsv"),
    ("bids_motion", recording_from_raw("sub-1_ses-2_task-x_acq-y_run-3_proc-sss_meg.fif"), {},
     "calculation/sub-1/ses-2/motion/sub-1_ses-2_task-x_tracksys-chpi_acq-y_run-3_proc-sss_motion.tsv"),
    # proc and recording kept, split not (14e)
    ("bids_motion", recording_from_raw("sub-1_task-x_run-3_split-01_recording-b_meg.fif"), {},
     "calculation/sub-1/motion/sub-1_task-x_tracksys-chpi_run-3_recording-b_motion.tsv"),
    # The channels, events and a plugin's physio beside the recording's tables (14b).
    ("bids_channels", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-meegqc_channels.tsv"),
    ("bids_channels_sidecar", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-meegqc_channels.json"),
    ("bids_events", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-meegqc_events.tsv"),
    ("bids_events_sidecar", _REC, {}, f"calculation/sub-009/ses-1/meg/{_STEM}_desc-meegqc_events.json"),
    ("bids_channels", recording_from_raw("sub-01_ses-eeg_task-action_run-01_eeg.set"), {},
     "calculation/sub-01/ses-eeg/eeg/sub-01_ses-eeg_task-action_run-01_desc-meegqc_channels.tsv"),
    # desc is not allowed on physio, recording is: in BIDS order, before chunk and after split.
    ("bids_physio", _REC, {"source": "megnet"},
     f"calculation/sub-009/ses-1/meg/{_STEM}_recording-megnet_physio.tsv.gz"),
    ("bids_physio_sidecar", recording_from_raw("sub-1_task-x_run-3_proc-sss_meg.fif"), {"source": "megnet"},
     "calculation/sub-1/meg/sub-1_task-x_run-3_proc-sss_recording-megnet_physio.json"),
    ("subject_report", None, {"subject": "009", "modality": "meg"},
     "reports/sub-009/meg/sub-009_desc-subjectReport_meg.html"),
    ("metric_log", None, {"subject": "01", "modality": "eeg"}, "reports/sub-01/eeg/sub-01_desc-MetricLog_eeg.json"),
    ("metric_log_text", None, {"subject": "01", "modality": "eeg"}, "reports/sub-01/eeg/sub-01_desc-MetricLog_eeg.txt"),
    # A subject report without a modality keeps the MEEGqc layout's name.
    ("subject_report", None, {"subject": "009", "modality": ""}, "reports/sub-009/sub-009_desc-subjectReport_meg.html"),
    ("dataset_qa_report", None, {"modality": "meg"}, "reports/desc-datasetReport_meg.html"),
    ("dataset_qc_report", None, {"attempt": "3", "modality": "eeg"}, "reports/desc-datasetQcReportAttempt3_eeg.html"),
    ("dataset_qc_report", None, {"attempt": "", "modality": "meg"}, "reports/desc-datasetQcReport_meg.html"),
    ("description", None, {}, "calculation/dataset_description.json"),
    ("readme", None, {}, "calculation/README"),
    ("bidsignore", None, {}, "calculation/.bidsignore"),
    ("column_descriptions", None, {"table": "NoisyEpochsOnSTDBaseMag", "modality": "meg"},
     "calculation/desc-NoisyEpochsOnSTDBaseMag_meg.json"),
    ("column_descriptions", None, {"table": "DatasetSTDs", "modality": "eeg"}, "calculation/desc-DatasetSTDs_eeg.json"),
    ("column_descriptions", None, {"table": "HeadMotion", "modality": "meg"}, "calculation/desc-HeadMotion_meg.json"),
    ("holder_description", None, {}, "dataset_description.json"),
    ("holder_readme", None, {}, "README"),
    ("holder_bidsignore", None, {}, ".bidsignore"),
]


@pytest.mark.parametrize("name, recording, values, expected", _DECIDED_14D,
                         ids=[f"{row[0]}-{i}" for i, row in enumerate(_DECIDED_14D)])
def test_the_bids_layout_places_every_kind_as_14d_decided(name, recording, values, expected):
    assert layout_bids.relpath(name, recording, values) == expected
    found = files._match(expected)
    # A name both layouts give is read as the MEEGqc layout's: the top
    # description is the analysis's there (a scan lists it by its kind,
    # holder_description, where the BIDS layout puts it apart).
    kind = "description" if name == "holder_description" else name
    assert (found.kind, found.recording, dict(found.params)) == \
        (kind, recording, {p: values.get(p, "") for p in K.kind(name).params})


@pytest.mark.parametrize("raw, folder", [
    ("sub-009_ses-1_task-deduction_run-1_meg.fif", "calculation/sub-009/ses-1/meg"),
    ("sub-CC320904_task-smt_meg.fif", "calculation/sub-CC320904/meg"),
    ("sub-01_ses-eeg_task-action_run-01_eeg.set", "calculation/sub-01/ses-eeg/eeg"),
], ids=["session", "no session", "eeg"])
def test_the_bids_layout_names_a_recording_s_results_as_section_14_decided(raw, folder):
    """sub-X/[ses-Y/]<mod>/ (the folder order BIDS has), today's file names,
    the head motion table's too (its BIDS form is a file of its own)."""
    recording = recording_from_raw(raw)
    for name in K.IN_RECORDING_FOLDER:
        today = layout_meegqc.relpath(name, recording, _values(name)).rsplit("/", 1)[-1]
        assert layout_bids.relpath(name, recording, _values(name)) == f"{folder}/{today}", name


def test_the_motion_files_are_a_meg_recording_s_and_every_bids_file_needs_a_task():
    eeg = recording_from_raw("sub-01_ses-eeg_task-action_run-01_eeg.set")
    for name in ("bids_motion", "bids_motion_sidecar", "bids_motion_channels", "bids_motion_channels_sidecar"):
        with pytest.raises(ValueError, match="head motion is a MEG recording's"):
            layout_bids.relpath(name, eeg)
    no_task = recording_from_raw("sub-01_run-1_meg.fif")
    for name in K.BIDS_FILES:
        with pytest.raises(ValueError, match="no task"):
            layout_bids.relpath(name, no_task, _values(name))
    # One recording entity in a name: a recording that has one has no physio file of a plugin's.
    with pytest.raises(ValueError, match="recording entity already"):
        layout_bids.relpath("bids_physio", recording_from_raw("sub-1_task-x_recording-b_meg.fif"), {"source": "megnet"})
    with pytest.raises(KeyError, match="give source"):
        layout_bids.relpath("bids_physio", _REC, {})
    # The MEEGqc layout writes none of them.
    for name in K.BIDS_FILES:
        with pytest.raises(K.NotInLayout, match="a file a BIDS rule defines"):
            layout_meegqc.relpath(name, _REC, _values(name))


def test_the_bids_layout_puts_the_derivative_dataset_s_files_in_calculation(tmp_path):
    holder = tmp_path / "derivatives" / "MEEGqc"
    profile = Analysis(root=holder / "profiles" / "p1", source=holder / "profiles" / "p1", dataset=tmp_path,
                       layout="bids", holder=holder, profile="p1")
    assert path_for(profile, "description") == holder / "profiles" / "p1" / "calculation" / "dataset_description.json"
    for name, file_name in (("holder_description", "dataset_description.json"), ("holder_readme", "README"),
                            ("holder_bidsignore", ".bidsignore")):
        assert path_for(profile, name) == holder / file_name, "MEEGqc's own, in the MEEGqc folder"
    # Without profiles the MEEGqc folder is the analysis folder: its own
    # files are at its top, the derivative dataset's in calculation/.
    plain = Analysis(root=holder, source=holder, dataset=tmp_path, layout="bids")
    assert path_for(plain, "holder_description") == holder / "dataset_description.json"
    assert path_for(plain, "description") == holder / "calculation" / "dataset_description.json"
    # In the MEEGqc layout the two are one file, the analysis's.
    with pytest.raises(ValueError, match="is not a profile"):
        path_for(replace(plain, layout="meegqc"), "holder_description")


@pytest.mark.parametrize("name", sorted(layout_bids.SAME_AS_MEEGQC))
def test_the_bids_layout_keeps_what_is_outside_the_dataset_where_meegqc_does(name):
    """The GQI, the settings snapshots, the logs, the run's records, the
    reports across datasets and the temporary files (14d), and the dataset's
    summaries at the top of calculation/ (section 13)."""
    recording = _REC if K.kind(name).level in ("recording", "temporary") else None
    assert layout_bids.relpath(name, recording, _values(name)) == \
        layout_meegqc.relpath(name, recording, _values(name))


def test_every_kind_has_a_place_in_the_bids_layout(tmp_path):
    """Found from the registry, so a kind added later must be placed: only the
    retired kinds (as retired) and the external folder's description
    (decision D5) are refused."""
    placed = []
    for k in K.KINDS:
        recording = _REC if k.level in ("recording", "temporary") else None
        if k.until is not None:
            with pytest.raises(K.NotInLayout, match=f"not written since MEEGqc {re.escape(k.until)}") as caught:
                layout_bids.relpath(k.name, recording, _values(k.name))
            assert not isinstance(caught.value, NotDecided)
            continue
        if k.name == "external_root_description":
            with pytest.raises(K.NotInLayout, match="decision D5") as caught:
                layout_bids.relpath(k.name)
            assert not isinstance(caught.value, NotDecided)
            continue
        placed.append(layout_bids.relpath(k.name, recording, _values(k.name)))
    assert len(placed) == len(set(placed)), "two kinds at one place"
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path, layout="bids", external_root=tmp_path / "out")
    with pytest.raises(K.NotInLayout, match="decision D5"):
        write(analysis, "external_root_description", {"Name": "x"})
    assert not root.exists() and not (tmp_path / "out").exists()


_BIDS_RECORDINGS = [_REC, recording_from_raw("sub-CC320904_task-smt_meg.fif"),
                    recording_from_raw("sub-01_ses-eeg_task-action_run-01_eeg.set"),
                    recording_from_raw("sub-1_task-x_acq-y_run-3_split-01_meg.fif"),
                    # proc and recording stay in a name (they mark other data, 14e)
                    recording_from_raw("sub-1_task-x_run-3_proc-sss_meg.fif"),
                    recording_from_raw("sub-2_ses-a_task-x_recording-b_meg.fif")]


def _every_bids_name():
    """(relpath, kind, recording, values) of every kind of today's, several
    recordings and values, in the BIDS layout."""
    out = []
    for k in K.KINDS:
        # Temporary files are scratch space named as the MEEGqc layout names
        # them (its tests cover them).
        if k.until is not None or k.name == "external_root_description" or k.level == "temporary":
            continue
        recordings = _BIDS_RECORDINGS if k.level == "recording" else [None]
        for recording in recordings:
            if k.name.startswith(("bids_motion", "bids_headshape")) and recording.modality != "meg":
                continue
            if k.name.startswith("bids_physio") and recording.entity("recording") is not None:
                continue
            variants = [_values(k.name)]
            if "source" in k.params and k.name != "reference_components":
                variants.append({**_values(k.name), "source": "megnet"})
            if k.name == "column_descriptions":
                variants += [{"table": t, "modality": m} for t, m in (("ECGchannelmegnet", "meg"),
                             ("DatasetRecordings", "eeg"), ("HeadMotion", "meg"), ("ECGcomponentsmegnet", "meg"))]
            if k.name == "dataset_matrix":
                variants.append({**_values(k.name), "task": ""})
            if k.level == "subject" and "modality" in k.params:
                variants.append({**_values(k.name), "subject": "01", "modality": "eeg"})
            for values in variants:
                out.append((layout_bids.relpath(k.name, recording, values), k.name, recording,
                            {p: str(values.get(p, "")) for p in k.params}))
    return out


def _meegqc_relpath(name, recording, values):
    try:
        return layout_meegqc.relpath(name, recording, values)
    except K.NotInLayout:
        return None


def test_the_bids_layout_reads_every_name_it_writes_back(tmp_path):
    """Every name, read by the layouts in the order a scan offers them
    (the MEEGqc layout first: the names both layouts write are its), gives
    back its kind, recording and values; a name only the BIDS layout writes
    is not read as a MEEGqc-layout file. Since the MEEGqc layout is subject
    first too (14e) and puts a dataset's reports at the top of reports/
    (14g), the two differ only by what the BIDS layout adds or places
    otherwise: the files a BIDS rule defines, and the derivative dataset's
    and the MEEGqc folder's own files (both name the metric logs by their
    modality since 3.3c5)."""
    rels, apart = [], set()
    for rel, name, recording, values in _every_bids_name():
        found = files._match(rel)
        assert found is not None, rel
        expected_kind = "description" if name == "holder_description" else name
        assert (found.kind, found.recording, dict(found.params)) == (expected_kind, recording, values), rel
        if _meegqc_relpath(name, recording, values) == rel:
            assert found.layout == "meegqc", rel
        elif name != "holder_description":
            assert layout_meegqc.match(rel) is None and found.layout == "bids", rel
            apart.add(name)
        rels.append(rel)
    assert apart == {"description", "readme", "bidsignore", "holder_readme", "holder_bidsignore"} | set(K.BIDS_FILES)
    root = tmp_path / "MEEGqc"
    _tree(root, rels)
    inventory = scan(Analysis(root=root, source=root, dataset=tmp_path, layout="bids"))
    assert inventory.unknown == () and inventory.duplicates == ()
    # The MEEGqc folder's own three files are listed by their kind (the
    # analysis folder is the MEEGqc folder without profiles).
    assert {f.relpath: f.kind for f in inventory.found if f.relpath in ("dataset_description.json", "README",
                                                                          ".bidsignore")} == \
        {"dataset_description.json": "holder_description", "README": "holder_readme",
         ".bidsignore": "holder_bidsignore"}


def test_the_bids_layout_s_bidsignore_lists_every_meegqc_file_and_no_bids_one():
    """Generated from the registry and the layout: every file the layout puts
    in the derivative dataset is ignored, but the dataset's own description,
    README and .bidsignore and the files a BIDS rule defines (the channels,
    events, physio and motion files), unless a name carries an entity its
    rule lacks (a recording's proc in its events or motion files, its
    recording in its channels); nothing outside the dataset is named. Judged
    by MEEGqc's own BIDS rules (tests/fixtures/bids_rules.py: the
    specification's entities per datatype and suffix)."""
    import fnmatch
    import importlib.util

    from meg_qc.outputs import dataset_files

    spec = importlib.util.spec_from_file_location("bids_rules", Path(__file__).parent / "fixtures" / "bids_rules.py")
    rules = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rules)
    lines = dataset_files.bidsignore_lines("bids")
    # Name patterns, matched at any depth, and for an entity one rule allows
    # and another does not, a pattern of the folder and suffix whose rule lacks it.
    assert all("/" not in line or re.fullmatch(r"\*\*/(meg|eeg|motion)/\*_[a-z]+-\*_[a-z]+\.\*", line)
               for line in lines), lines
    kept = {"description", "readme", "bidsignore"}
    decided = {}
    for rel, name, recording, values in _every_bids_name():
        if not rel.startswith("calculation/"):
            continue
        inside = rel[len("calculation/"):]
        ignored = rules._ignored(inside, lines)
        bids_named = name in kept or rules._rule_of(inside) is not None
        assert ignored != bids_named, (rel, ignored)
        if name in K.BIDS_FILES:
            decided[inside.rsplit("/", 1)[-1]] = ignored
        if name in K.BIDS_FILES:
            assert bids_named == ({key for key, _ in recording.entities} <=
                                  set(layout_bids.BIDS_DEFINED[name][recording.modality])), rel
    assert decided["sub-009_ses-1_task-deduction_tracksys-chpi_run-1_motion.tsv"] is False
    assert decided["sub-1_task-x_tracksys-chpi_run-3_proc-sss_motion.tsv"] is True
    assert decided["sub-2_ses-a_task-x_tracksys-chpi_recording-b_motion.tsv"] is True
    assert decided["sub-1_task-x_run-3_proc-sss_desc-meegqc_channels.tsv"] is False, "MEG channels allow proc"
    assert decided["sub-1_task-x_run-3_proc-sss_desc-meegqc_events.tsv"] is True, "events do not"
    assert decided["sub-1_task-x_run-3_proc-sss_recording-megnet_physio.tsv.gz"] is False
    assert decided["sub-2_ses-a_task-x_recording-b_desc-meegqc_channels.tsv"] is True
    # Generated from the rules: an entity no rule allows is one name
    # pattern, one some rule allows a pattern per folder and suffix lacking it.
    assert "*_ce-*" in lines and "**/motion/*_proc-*_motion.*" in lines and "**/eeg/*_proc-*_channels.*" in lines
    assert "**/meg/*_proc-*_channels.*" not in lines and "**/meg/*_proc-*_events.*" in lines
    rule_lines = [line for line in lines if line.startswith(("*_", "**/"))]
    assert len(rule_lines) == 61
    # A recording's coordinate system file is outside its rule with a run
    # (BIDS allows none on it), its head shape file always (no task).
    assert "**/meg/*_run-*_coordsystem.*" in lines and "**/meg/*_task-*_headshape.*" in lines
    assert not any(f"_{key}-" in line for line in rule_lines for key in ("sub", "ses", "task", "acq", "run", "desc",
                                                                        "split")
                   if not line.endswith(("_coordsystem.*", "_headshape.*")))
    assert not any(f"_{key}-" in line for line in rule_lines for key in ("sub", "ses", "acq", "desc", "split"))
    holder = dataset_files.bidsignore_lines("bids", "holder_bidsignore")
    assert holder[0] == "profiles/" and "calculation/" in holder and "reports/" in holder
    assert holder[-1] == f"{K.RETIRED}/", "where a conversion keeps what only earlier versions wrote"
    assert not any(line.startswith(".") for line in holder)
    for name in ("dataset_description.json", "README", ".bidsignore"):
        assert not any(fnmatch.fnmatchcase(name, line.rstrip("/")) for line in holder), name


@pytest.mark.parametrize("table, modality, expected", [
    ("NoisyEpochsOnSTDBaseMag", "meg", "calculation/desc-NoisyEpochsOnSTDBaseMag_meg.json"),
    ("DatasetSTDs", "eeg", "calculation/desc-DatasetSTDs_eeg.json"),
    ("HeadMotion", "meg", "calculation/desc-HeadMotion_meg.json"),
    ("ECGchannelmegnet", "meg", "calculation/desc-ECGchannelmegnet_meg.json"),
])
def test_the_meegqc_layout_describes_the_columns_at_the_top_of_calculation(table, modality, expected):
    """One JSON per kind of table (14e: the MEEGqc layout describes its
    columns too), where BIDS inheritance applies it to every table of that
    desc below (both layouts are subject first); read back as its kind."""
    values = {"table": table, "modality": modality}
    assert layout_meegqc.relpath("column_descriptions", None, values) == expected
    found = layout_meegqc.match(expected)
    assert (found.kind, dict(found.params), found.variant) == ("column_descriptions", values, K.CURRENT)


def test_the_meegqc_layout_writes_no_readme():
    with pytest.raises(K.NotInLayout, match="writes no README"):
        layout_meegqc.relpath("readme")
    with pytest.raises(K.NotInLayout, match="not written since MEEGqc 0.9.5"):
        layout_meegqc.relpath("ptp_auto_annotations", _REC, {"ch": "Mag"})
