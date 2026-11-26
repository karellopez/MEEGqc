"""A recording's results are written where the selected output layout says,
by the calculation's own writer (meg_qc_pipeline._write_recording)."""

from pathlib import Path

import pandas as pd
import pytest

from meg_qc.calculation.meg_qc_pipeline import _write_recording
from meg_qc.calculation.objects import QC_derivative
from meg_qc.outputs import analysis_for, recording_from_raw

RAW = "sub-01_task-rest_run-01_meg.fif"


@pytest.mark.parametrize("output_layout", ["bids", "literal"])
@pytest.mark.parametrize("profile", [None, "layout-test"])
def test_recording_derivative_output_layout(tmp_path, output_layout, profile):
    source = tmp_path / "dataset"
    raw_dir = source / "sub-01" / "meg"
    raw_dir.mkdir(parents=True)
    (source / "dataset_description.json").write_text(
        '{"Name": "source", "BIDSVersion": "1.8.0"}', encoding="utf-8"
    )
    (raw_dir / RAW).touch()
    values = pd.DataFrame({"STD": [1.0, 2.0]})
    result = {
        "meg_system": "MEG",
        "QC_derivs": {"STD": [QC_derivative(values, "STDs", "df")]},
    }
    output = tmp_path / "output"
    analysis = analysis_for(source, output, output_layout,
                            "new-profile" if profile else "non-profile", profile,
                            create=True, calculation=True)

    written = _write_recording(result, analysis, recording_from_raw(raw_dir / RAW))

    root = output / source.name / "derivatives" if output_layout == "bids" else output
    segments = ["profiles", profile] if profile else []
    target = (
        root / "MEEGqc" / Path(*segments) / "calculation" / "meg" / "sub-01"
        / "sub-01_task-rest_run-01_desc-STDs_meg.tsv"
    )
    assert [f.path for f in written] == [target]
    pd.testing.assert_frame_equal(pd.read_csv(target, sep="\t"), values)
    assert not (source / "derivatives").exists()
    if output_layout == "literal":
        assert not (output / "derivatives").exists()


def test_the_data_decides_the_modality_of_the_results(tmp_path):
    """A ``_meg`` file that holds EEG channels only is read as EEG (the
    safeguard of initial_meg_qc.load_data): its results are EEG files."""
    analysis = analysis_for(tmp_path / "ds", create=True, calculation=True)
    result = {"meg_system": "EEG",
              "QC_derivs": {"STD": [QC_derivative(pd.DataFrame({"a": [1]}), "STDs", "df")]}}
    _write_recording(result, analysis, recording_from_raw("sub-01_task-x_meg.fif"))
    assert [p.relative_to(analysis.root).as_posix() for p in analysis.root.rglob("*.tsv")] == [
        "calculation/eeg/sub-01/sub-01_task-x_desc-STDs_eeg.tsv"]


@pytest.mark.parametrize("name, content_type", [("STDsByMoon", "df"), ("STDs", "json"), ("STDs", "plain")])
def test_a_result_that_is_no_output_kind_writes_nothing(tmp_path, name, content_type):
    """The registry names every result the calculation writes: one it does
    not know, or a content its kind does not hold, stops the recording's write
    before any of its files is written (1.2.0 wrote a "dummy text" file)."""
    analysis = analysis_for(tmp_path / "ds", create=True, calculation=True)
    result = {"meg_system": "MEG", "QC_derivs": {
        "a": [QC_derivative(pd.DataFrame({"a": [1]}), "Sensors", "df")],
        "b": [QC_derivative({"x": 1}, name, content_type)]}}
    with pytest.raises(ValueError, match="no output kind"):
        _write_recording(result, analysis, recording_from_raw("sub-01_task-x_meg.fif"))
    assert not (analysis.root / "calculation").exists()
