"""Peak-to-peak (PtP manual) on real recordings: every channel of a MEGIN, a
CTF and an EEG recording, over the recording and in 2-second epochs, gets
the value of one find_peaks per channel, and none gets 0.0. The numba
version, the default up to 1.2.0, gave 0.0 to the CTF gradiometers and to
every EEG channel, whose signals sit away from zero."""
import contextlib
import io

import mne
import numpy as np
import pytest
from scipy.signal import find_peaks

from meg_qc.calculation.initial_meg_qc import load_data, prepare_header
from meg_qc.calculation.metrics import Peaks_manual_meg_qc as ptp

pytestmark = pytest.mark.realdata

LVL, DIST = 10.0, 20.0  # the package settings' ptp_thresh_lvl and max_pair_dist_sec


def one_at_a_time(x, sfreq):
    """The rule for one channel, one peak at a time (find_peaks on the signal
    and on its inverse, the nearest negative peak by argmin)."""
    thresh = (np.nanmax(x) - np.nanmin(x)) / LVL
    pos = find_peaks(x, prominence=thresh)[0]
    neg = find_peaks(-x, prominence=thresh)[0]
    if pos.size == 0 or neg.size == 0:
        return 0.0
    pairs = [x[p] - x[neg[k]] for p in pos
             for k in [np.abs(neg - p).argmin()] if abs(neg[k] - p) <= DIST * sfreq / 2]
    return np.mean(np.array(pairs)) if pairs else x[pos].max() - x[neg].min()


@pytest.mark.parametrize("dataset, pattern, kinds", [
    ("ds_meg_example_1", "sub-*/**/*_meg.fif", ("mag", "grad")),
    ("ds_mous", "sub-*/**/*_meg.ds", ("grad",)),  # CTF axial gradiometers
    ("ds_eeg_example_1", "sub-*/**/*_eeg.set", ("eeg",)),
])
def test_every_channel_gets_the_value_of_one_find_peaks(named_dataset, dataset, pattern, kinds):
    path = named_dataset(dataset)
    raw_file = sorted(path.glob(pattern))[0]
    with contextlib.redirect_stdout(io.StringIO()):
        raw, _shielding, system, _modality = load_data(str(raw_file), preload=True)
        raw, channels, _notes = prepare_header(raw, str(raw_file), system,
                                               {"reference_method": "average", "montage": "auto"})
        epochs = mne.make_fixed_length_epochs(raw, duration=2.0, preload=True, verbose="ERROR")
    sfreq = raw.info["sfreq"]
    for kind in kinds:
        names = channels[kind]
        assert names, (dataset, kind)
        with contextlib.redirect_stdout(io.StringIO()):
            whole = ptp.get_ptp_all_data(raw, names, sfreq, LVL, DIST)
            table = ptp.get_ptp_epochs(names, epochs, sfreq, LVL, DIST)
        data = raw.get_data(picks=names)
        expected = np.array([one_at_a_time(x, sfreq) for x in data])
        assert np.array_equal(np.array([whole[name] for name in names]), expected), (dataset, kind)
        assert np.all(expected > 0), (dataset, kind)
        parts = epochs.get_data(picks=names)
        expected = np.array([[one_at_a_time(parts[e, c], sfreq) for e in range(len(parts))]
                             for c in range(len(names))])
        assert np.array_equal(table.values, expected), (dataset, kind)
        assert np.all(expected > 0), (dataset, kind)
