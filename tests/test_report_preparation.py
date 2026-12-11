"""How the reports say what the calculation stored of a recording's preparation (3.3c4: meg_qc.report.preparation):
the projectors, the head localization's signal, the typical amplitude and its range, the channels typed; each in
words, in a table's cell and counted over a dataset, for the blocks as the calculation writes them and for outputs
written before them (nothing said). And the readers beside them: a run log's header read as UTF-8 (said when it is
not), the spectra an aperiodic line was fitted to, a recording's broken file."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from meg_qc.report import preparation as PREP

MEG = {"PROJECTORS": {"setting": False, "in_file": ["a : PCA-v1", "a : PCA-v2"], "applied": []},
       "CHPI": {"setting": True, "frequencies": [293.0, 307.0], "removed": True, "why_not": "", "t_step_s": 0.05},
       "AMPLITUDE_CHECK": {"mag": {"typical": 4.557e-12, "unit": "T", "low": 1e-15, "high": 1e-6, "plausible": True},
                           "grad": {"typical": 9.7e-12, "unit": "T/m", "low": 1e-14, "high": 1e-4, "plausible": True},
                           "eeg": None}}
EEG = {"PROJECTORS": {"setting": True, "in_file": [], "applied": ["avg"]}, "CHPI": None,
       "AMPLITUDE_CHECK": {"eeg": {"typical": 61.9, "unit": "V", "low": 1e-8, "high": 1.0, "plausible": False},
                           "mag": None, "grad": None}}
KEPT = {"CHPI": {"setting": False, "frequencies": [293.0], "removed": False,
                 "why_not": "kept: [Filtering] remove_chpi is False"}}


def test_a_value_is_said_with_the_prefix_that_reads_best():
    assert PREP.si(4.557e-12, "T") == "4.56 pT" and PREP.si(61.9, "V") == "61.9 V" and PREP.si(1e-8, "V") == "10 nV"
    assert PREP.si(1e-18, "T") == "0.001 fT", "the smallest prefix is femto"
    assert PREP.si(0, "V") == "0 V" and PREP.si(float("nan"), "V") == "n/a V" and PREP.si("x", "V") == "n/a"


def test_the_projectors_in_words_a_cell_and_counted():
    assert PREP.projector_words(MEG).startswith("2 projectors in the file, not applied ([GENERAL] apply_projectors = "
                                                "False): every quality metric read the data as recorded.")
    assert PREP.projector_words(EEG) == ("1 projector applied to the data before every quality metric ([GENERAL] "
                                         "apply_projectors = True): avg")
    assert PREP.projector_words({}) == "" and PREP.projector_cell({}) == "" and PREP.projector_counts({}) is None
    assert (PREP.projector_cell(MEG), PREP.projector_cell(EEG)) == ("2 in the file, none applied", "1 applied")
    none = {"PROJECTORS": {"setting": False, "in_file": [], "applied": []}}
    assert PREP.projector_words(none) == "none in the file ([GENERAL] apply_projectors = False)"
    assert PREP.projector_cell(none) == "none"
    assert PREP.projector_summary([MEG, EEG]) == ("in the file of 1 of 2 recordings, applied in 1 ([GENERAL] "
                                                  "apply_projectors = False, True)")
    assert PREP.projector_summary([none, none]) == ("none in the file of any of the 2 recordings ([GENERAL] "
                                                    "apply_projectors = False)")
    assert PREP.projector_summary([{}]) == ""


def test_the_head_localization_removed_or_why_not():
    words = PREP.chpi_words(MEG)
    assert words.startswith("removed before the quality metrics: the coils' sines at 293, 307 Hz (MNE's filter_chpi, "
                            "a time step of 0.05 s; [Filtering] remove_chpi = True)")
    assert PREP.chpi_words(KEPT) == "kept: [Filtering] remove_chpi is False (the coils at 293 Hz)"
    assert PREP.chpi_words({"CHPI": {"setting": True, "frequencies": [], "removed": False, "why_not": ""}}) == (
        "kept ([Filtering] remove_chpi = True)")
    assert PREP.chpi_words(EEG) == "" and PREP.chpi_cell(EEG) == ""
    assert PREP.chpi_cell(MEG) == "removed (293, 307 Hz)"
    assert PREP.chpi_cell(KEPT) == "kept: [Filtering] remove_chpi is False (the coils at 293 Hz)"
    assert PREP.chpi_summary([MEG, KEPT, KEPT, EEG]) == ("removed before the quality metrics in 1 of 3 recordings; "
                                                         "kept: [Filtering] remove_chpi is False (2 of 3 recordings)")
    assert PREP.chpi_summary([KEPT]) == "kept: [Filtering] remove_chpi is False (1 of 1 recordings)"
    assert PREP.chpi_summary([EEG]) == ""


def test_the_typical_amplitude_within_or_outside_what_the_sensors_record():
    rows = dict(PREP.amplitude_rows(MEG))
    assert rows == {"Typical amplitude, magnetometers": "typical 4.56 pT (the median of the channels' STD), within "
                                                        "what such sensors can record (1 fT to 1 µT)",
                    "Typical amplitude, gradiometers": "typical 9.7 pT/m (the median of the channels' STD), within "
                                                       "what such sensors can record (10 fT/m to 100 µT/m)"}
    assert PREP.implausible(MEG) == {} and list(PREP.implausible(EEG)) == ["eeg"]
    assert PREP.amplitude_cell(EEG) == "EEG 61.9 V: outside what such sensors can record (10 nV to 1 V)"
    assert PREP.amplitude_cell(MEG) == "MAG 4.56 pT; GRAD 9.7 pT/m"
    assert PREP.warning_words(EEG["AMPLITUDE_CHECK"]["eeg"], "eeg") == (
        "The EEG channels' typical amplitude, 61.9 V (6.19e7 µV as this report shows its values), is outside what such "
        "a sensor can record (10 nV to 1 V): the file's values are very likely in another unit than it says. Nothing "
        "was rescaled: every amplitude of this recording is shown as read.")
    assert "as this report shows" not in PREP.warning_words({"typical": None, "unit": "V"}, "eeg")
    assert PREP.amplitude_summary([MEG, MEG]) == "within what the sensors can record (2 of 2 recordings)"
    assert PREP.amplitude_summary([MEG, EEG]).startswith("outside what the sensors can record in 1 of 2 recordings "
                                                         "(EEG): their values are shown as read, never rescaled")
    assert PREP.amplitude_summary([{}]) == "" and PREP.amplitude(MEG, "eeg") is None


def test_the_alerts_name_the_recordings_and_datasets():
    check = EEG["AMPLITUDE_CHECK"]["eeg"]
    import html

    one = html.unescape(PREP.recordings_alert([("sub-01, task a", check)], 3, "eeg"))
    assert "Implausible EEG amplitudes in 1 of 3 recordings" in one and "sub-01, task a, 61.9 V" in one
    assert "beside the other recordings'" in one
    many = html.unescape(PREP.recordings_alert([(f"sub-{k:02d}", check) for k in range(25)], 25, "eeg"))
    assert "and 5 more (About this report lists every one)" in many and "beside the other" not in many
    other = dict(check, typical=72.9)
    multi = html.unescape(PREP.datasets_alert([("ds_a", [check, other], 2), ("ds_b", [check], 4)], 3, "eeg"))
    assert "in 2 of 3 datasets" in multi and "ds_a: 2 of 2 recordings (61.9 V to 72.9 V)" in multi
    assert "ds_b: 1 of 4 recordings (61.9 V)" in multi and "beside the other datasets'" in multi


def test_the_channel_types_the_calculation_gave():
    lines = ["Data not resampled.", "Corrected channel types from BIDS channels.tsv for 1 channel(s): D1→ecg",
             "Typed by their names, channels.tsv giving no type (n/a), 2 channel(s): E1→eog, EKG→ecg"]
    assert PREP.type_notes(lines) == lines[1:]


def test_a_run_log_header_is_read_as_utf8_and_said_when_not(tmp_path):
    from meg_qc.report.info import calculation_header, log_header

    head = ("MEEGqc calculation log, started 2026-12-10T21:57:17\n  MEEGqc 1.2.0\n  Python 3.12.13 (/somewhere/python)\n"
            "  Command: run_megqc --inputdata /data/ds\n  Dataset: /data/ds\n\n2026-12-10 INFO later\n")
    good = tmp_path / "run.log"
    good.write_text(head, encoding="utf-8")
    got = log_header(good)
    assert got == {"file": "run.log", "started": "2026-12-10 21:57:17", "command": "run_megqc --inputdata /data/ds",
                   "dataset": "/data/ds", "software": "MEEGqc 1.2.0; Python 3.12.13 (/somewhere/python)"}
    latin = tmp_path / "latin.log"
    latin.write_bytes(head.replace("/data/ds\n  Dataset", "/data/d\xe9s\n  Dataset").encode("latin-1"))
    said = log_header(latin)
    assert said["problem"].startswith("latin.log is not UTF-8 text: its byte ") and said["command"].endswith("d�s")
    assert log_header(tmp_path / "missing.log") == {} and log_header(None) == {}
    assert calculation_header(SimpleNamespace(found=[])) == {}
    from meg_qc.report.info import report_information

    shown = report_information(built="b", calc=said, summaries=[], attempts=[], report_command="x", options=[],
                               parts_note="")
    assert "notebox warn" in shown and said["problem"] in shown


def test_the_fitted_spectra_and_a_broken_file_are_read_as_absent(monkeypatch):
    from meg_qc.report import dataset_reading as DR
    from meg_qc.report.measures import _fitted_spectra

    rows = pd.DataFrame({"name": ["A"], "exponent": [1.0], "Power_Hz_2": [1e-26], "Power_Hz_2.25": [9e-27]})
    freqs, power = _fitted_spectra(rows)
    assert np.array_equal(freqs, [2.0, 2.25]) and np.array_equal(power, [[1e-26, 9e-27]])
    assert _fitted_spectra(rows[["name", "exponent"]]) == (None, None)

    def broken(_found):
        raise ValueError("not JSON")
    monkeypatch.setattr(DR, "read", broken)
    assert DR._json_of(object()) == {} and DR._json_of(None) == {}


def test_a_dataset_without_any_reference_has_no_provenance_card():
    from meg_qc.report.dataset_quality import QualityPages, _source_counts

    recs = [SimpleNamespace(summary={"ecg": {}}, text=lambda c: ""), SimpleNamespace(summary={}, text=lambda c: "")]
    me = SimpleNamespace(data=SimpleNamespace(recordings=recs))
    assert QualityPages.provenance_card(me, "ecg") is None
    plain = [SimpleNamespace(summary={"ecg": {"x": 1}}, text=lambda c: "recorded" if c == "ecg_signal_source" else "")]
    assert _source_counts(plain, "ecg") == {"recorded": 1}
