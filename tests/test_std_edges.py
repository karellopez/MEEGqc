"""The STD measure where a recording has no epochs (step Q1.4): the share
of flagged epochs is NaN, the epoch counts are None, the simple metric says
the local part was not calculated and the notes say why."""
from __future__ import annotations

import contextlib
import io

import mne
import numpy as np
import pandas as pd

from meg_qc.calculation.metrics import STD_meg_qc as std
from meg_qc.calculation.objects import QC_channel

PARAMS = {"std_lvl": 1.0, "allow_percent_noisy_flat_epochs": 70, "noisy_channel_multiplier": 1.2,
          "flat_multiplier": 0.5}


def test_no_epochs_is_a_share_of_nan_and_no_percentages():
    assert np.isnan(std.flagged_share(pd.DataFrame(np.zeros((2, 1))), 2, 0)).all()
    empty = pd.DataFrame({"total": []})
    local = std.make_dict_local_std_ptp(PARAMS, empty, empty)
    assert local["total_perc_noisy_ep"] is None and local["total_perc_flat_ep"] is None and local["details"] == []


def test_a_recording_without_epochs_has_its_whole_std_only(tmp_path):
    rng = np.random.default_rng(0)
    names = ["MEG0111", "MEG0121", "MEG0131"]
    raw = mne.io.RawArray(rng.normal(0, 1e-12, (3, 1000)), mne.create_info(names, 100.0, "mag"), verbose=False)
    path = tmp_path / "rec_meg.fif"
    raw.save(path, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()) as said:
        derivs, simple, note = std.STD_meg_qc(PARAMS, {"mag": names},
                                              {"mag": {"All": [QC_channel(name=n, type="mag") for n in names]}},
                                              {"mag": None, "grad": None, "eeg": None}, str(path), ["mag"])
    assert note == "STD per epoch can not be calculated because no events are present. Check stimulus channel."
    assert note in said.getvalue()
    assert simple["STD_epoch"] == {"description": "Not calculated. No epochs found", "mag": None, "grad": None,
                                   "eeg": None}
    assert simple["STD_all_time_series"]["mag"] is not None and [d.name for d in derivs] == ["STDs"]
