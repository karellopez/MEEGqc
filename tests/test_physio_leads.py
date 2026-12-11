"""ECG and EOG recorded on channels typed EEG (synthetic recordings)."""
import numpy as np
import pytest

from meg_qc.calculation.metrics import ECG_EOG_meg_qc as ee
from meg_qc.calculation.metrics import physio_leads

mne = pytest.importorskip("mne")

SF = 500.0
DUR = 120.0
N = int(SF * DUR)


def _ecg(rng, rate=66.0, amplitude=800e-6):
    """Heartbeats: a sharp R wave and a broad T wave, the intervals varying a little."""
    x = 10e-6 * rng.standard_normal(N)
    t = 1.0
    k = np.arange(-int(0.05 * SF), int(0.05 * SF))
    kt = np.arange(-int(0.15 * SF), int(0.15 * SF))
    while t < DUR - 1:
        c = int(t * SF)
        x[c + k] += amplitude * np.exp(-(k / (0.008 * SF)) ** 2)
        x[c + int(0.3 * SF) + kt] += 0.25 * amplitude * np.exp(-(kt / (0.06 * SF)) ** 2)
        t += 60.0 / rate * rng.uniform(0.95, 1.05)
    return x


def _veog(rng):
    x = 5e-6 * rng.standard_normal(N)
    t = 2.0
    up = (1 - np.cos(np.linspace(0, np.pi, int(0.1 * SF)))) / 2
    down = (1 + np.cos(np.linspace(0, np.pi, int(0.2 * SF)))) / 2
    blink = 200e-6 * np.concatenate([up, down[1:]])
    while t < DUR - 2:
        c = int(t * SF)
        x[c:c + len(blink)] += blink
        t += max(1.0, rng.exponential(4.0))
    return x


def _recording(n_eeg_noise=1, meg=True, seed=0):
    rng = np.random.default_rng(seed)
    data, names, types = [], [], []
    if meg:
        for i in range(3):
            data.append(1e-13 * rng.standard_normal(N))
            names.append(f"MEG{i:04d}")
            types.append("mag")
    data += [_veog(rng), _ecg(rng)]
    names += ["EEG058", "EEG059"]
    types += ["eeg", "eeg"]
    for i in range(n_eeg_noise):
        data.append(20e-6 * rng.standard_normal(N))
        names.append(f"EEG{60 + i:03d}")
        types.append("eeg")
    return mne.io.RawArray(np.array(data), mne.create_info(names, SF, types), verbose=False)


def test_the_ecg_lead_is_found_by_its_heartbeats():
    leads = physio_leads.ecg_leads(_recording())
    assert leads[0].name == "EEG059" and leads[0].usable
    assert leads[0].shown == "EEG059 (ECG)"
    assert leads[0].rate_per_min == pytest.approx(66, abs=6)
    assert not any(h.usable for h in leads[1:])


def test_the_eog_lead_is_found_by_its_blinks_and_the_ecg_is_left_out():
    leads = physio_leads.eog_leads(_recording())
    assert [ch.name for ch in leads if ch.usable] == ["EEG058"]
    assert leads[0].shown == "EEG058 (EOG)"
    assert "EEG059" not in [ch.name for ch in leads]


def test_eeg_recordings_and_eeg_caps_are_never_searched():
    assert physio_leads.candidate_channels(_recording(meg=False)) == []
    assert physio_leads.candidate_channels(_recording(n_eeg_noise=20)) == []
    assert physio_leads.candidate_channels(_recording()) == ["EEG058", "EEG059", "EEG060"]


def test_a_channel_is_named_with_what_it_carries_only_when_typed_eeg():
    raw = _recording()
    assert ee.shown_name(raw, "EEG059", "ECG") == "EEG059 (ECG)"
    assert ee.shown_name(raw, "MEG0001", "ECG") == "MEG0001"
    assert ee.shown_name(raw, "ECG reconstructed", "ECG") == "ECG reconstructed"


def test_suggest_names_the_ecg_lead_without_using_it():
    names, note = ee._ecg_from_eeg_typed(_recording(), {"eeg_typed_channels": "suggest"})
    assert names == []
    assert note.startswith("EEG059 (ECG) looks like an ECG")
    assert "eeg_typed_channels = use" in note and "fixed_channel_names = EEG059" in note


def test_use_takes_the_ecg_lead():
    names, note = ee._ecg_from_eeg_typed(_recording(), {"eeg_typed_channels": "use"})
    assert names == ["EEG059"] and "is used as the ECG" in note


def test_off_does_not_look():
    assert ee._ecg_from_eeg_typed(_recording(), {"eeg_typed_channels": "off"}) == ([], "")
    assert ee._eog_from_eeg_typed(_recording(), {"eeg_typed_channels": "off"}) == ([], "")


@pytest.mark.parametrize("mode, used", [("suggest", False), ("use", True)])
def test_the_eog_lead_is_suggested_or_used(mode, used):
    eog_str, ranked = ee.get_EOG_data(_recording(), {"fixed_channel_names": [], "eeg_typed_channels": mode})
    assert "EEG058 (EOG)" in eog_str
    if used:
        assert ranked[0].name == "EEG058" and ranked[0].usable
        assert "Blinks were found on EEG058 (EOG)" in eog_str
    else:
        assert ranked == []
        assert "looks like an EOG" in eog_str


def test_the_data_is_never_changed():
    raw = _recording()
    before = raw.get_channel_types()
    ee.get_EOG_data(raw, {"fixed_channel_names": [], "eeg_typed_channels": "use"})
    ee._ecg_from_eeg_typed(raw, {"eeg_typed_channels": "use"})
    assert raw.get_channel_types() == before


def test_a_mistyped_mode_is_refused_with_the_choices():
    with pytest.raises(ValueError, match="off, suggest, use"):
        physio_leads.mode_of({"eeg_typed_channels": "maybe"})


def test_a_lead_s_heartbeats_are_found_without_mne_s_lines_in_the_log():
    """Every EEG-typed channel of a MEG recording is searched for heartbeats.
    MNE logs at INFO unless told otherwise, and MEEGqc's calculation log keeps
    what is printed: each search asks MNE for its warnings only, not a dozen
    lines ('Using channel lead', the filter's parameters) per channel (C3b)."""
    signal = _ecg(np.random.default_rng(0))
    with mne.utils.use_log_level("INFO"), mne.utils.catch_logging() as log:
        found = physio_leads.heartbeats("EEG059", signal, SF)
    assert found.usable and found.rate_per_min == pytest.approx(66, abs=6) and log.getvalue() == ""
