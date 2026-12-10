"""What is left of meg_qc/plotting/universal_plots after the reports moved to meg_qc/report (3.3c3): the
calculation's channel-type titles and units, and each channel's epoch values put on its channel object."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from meg_qc.plotting.universal_plots import assign_epoched_std_ptp_to_channels, get_tit_and_unit


@pytest.mark.parametrize("kind, psd, expected", [
    ("mag", False, ("Magnetometers", "Tesla")), ("mag", True, ("Magnetometers", "Tesla/Hz")),
    ("grad", False, ("Gradiometers", "Tesla/m")), ("grad", True, ("Gradiometers", "Tesla/m / Hz")),
    ("eeg", False, ("EEG channels", "Volts")), ("eeg", True, ("EEG channels", "Volts/Hz")),
    ("ECG", False, ("ECG channel", "V")), ("EOG", False, ("EOG channel", "V")), ("stim", False, ("?", "?")),
])
def test_each_channel_type_has_its_title_and_unit(kind, psd, expected):
    assert get_tit_and_unit(kind, psd) == expected


def test_each_channel_takes_its_epoch_values(capsys):
    a, b = SimpleNamespace(name="MEG0111"), SimpleNamespace(name="MEG0121")
    table = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=["MEG0111", "MEG0121"])
    assign_epoched_std_ptp_to_channels("stds", {"Left Frontal": [a], "Right Frontal": [b]}, table)
    assign_epoched_std_ptp_to_channels("peaks", {"Left Frontal": [a]}, table)
    assert list(a.std_epoch) == [1.0, 2.0] and list(b.std_epoch) == [3.0, 4.0] and list(a.ptp_epoch) == [1.0, 2.0]
    assign_epoched_std_ptp_to_channels("other", {"Left Frontal": [a]}, table)
    assert "what_data should be either peaks or stds" in capsys.readouterr().out
