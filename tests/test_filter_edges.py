"""The filters at the ends of a recording (3.3c2n).

MNE pads a channel by odd reflection before its IIR filter, which puts the
padding around twice the last sample. A MEGIN recording that ends on its
continuous head localization (a 293 Hz sine of nanotesla on the
gradiometers) meets a step there: the 0.1 Hz high-pass rang with it for tens
of seconds into the data (ds_camcan MEG0912's whole-recording STD was
3.11e-10 against 1.40e-11), and the 140 Hz low-pass passed it into the last
milliseconds (up to 32 % of a camcan gradiometer's STD). ``_filter_mirrored``
mirrors each channel at both ends first (even reflection: three periods of
the filter's edge, at least ``FILTER_MIRROR_SECONDS``), filters with MNE's
design and cuts the mirror off again, for either edge.
"""
import numpy as np
import pytest

from meg_qc.calculation import filtering

mne = pytest.importorskip("mne")

SFREQ = 1000.0
L_FREQ = 0.1
H_FREQ = 140.0


def _parts(seconds=400.0, seed=0, amplitude=1e-9):
    """Two gradiometers: the brain and noise (a 1/f-like signal of about
    ten picotesla per meter) and a 293 Hz sine of ``amplitude``, as a MEGIN
    recording with its head localization on has them: ``(signal, sine)``."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SFREQ)
    t = np.arange(n) / SFREQ
    sine = amplitude * np.sin(2 * np.pi * 293.0 * t + np.array([[0.3], [1.9]]))
    signal = np.cumsum(rng.normal(0, 1e-12, (2, n)), axis=1) * 0.05 + rng.normal(0, 1e-11, (2, n))
    return signal, sine


def _long(seconds=400.0, seed=0, amplitude=1e-9):
    signal, sine = _parts(seconds, seed, amplitude)
    return signal + sine


def _window(data, start_s=100.0, seconds=200.0):
    """Where a recording of ``seconds`` cut out of ``data`` at ``start_s``
    ends near the crest of its first channel's sine: ``(first, last)``."""
    first = int(start_s * SFREQ)
    near = first + int(seconds * SFREQ)
    last = near + int(np.argmax(np.abs(data[0, near:near + 10]))) + 1
    return first, last


def _raw(data, types="grad"):
    names = [f"MEG{i:04d}" for i in range(len(data))]
    return mne.io.RawArray(data.copy(), mne.create_info(names, SFREQ, types), verbose=False)


def _settings(method="iir", l_freq=L_FREQ):
    return {"l_freq": l_freq, "h_freq": H_FREQ, "method": method}


def _long_filtered(data, method="iir", low=False):
    """The long recording filtered as one: the window cut out of it after has
    no edge of its own (the long one's are a hundred seconds away)."""
    raw = _raw(data).filter(L_FREQ, None, method=method, verbose=False)
    return raw.filter(None, H_FREQ, method=method, verbose=False) if low else raw


@pytest.mark.parametrize("method", ["iir", "fir"])
def test_a_recording_ending_on_a_large_sine_is_high_passed_without_ringing(method):
    """The whole STD of what the high-pass keeps under the sine (the sine
    passes it unchanged) is within 1 % of the truth; MNE's padding alone
    (raw.filter, the filter as it was) rings with the step it makes."""
    signal, sine = _parts()
    data = signal + sine
    first, last = _window(data)
    assert abs(data[0, last - 1]) > 0.95e-9  # it ends near the crest of its sine
    truth = (_long_filtered(data, method).get_data() - sine)[:, first:last].std(axis=1)
    raw = _raw(data[:, first:last])
    filtering._highpass(raw, _settings(method), "Elekta")
    made = (raw.get_data() - sine[:, first:last]).std(axis=1)
    assert np.allclose(made, truth, rtol=0.01, atol=0)
    old = _raw(data[:, first:last]).filter(L_FREQ, None, method=method, verbose=False)
    old = (old.get_data() - sine[:, first:last]).std(axis=1)
    assert old[0] > 2 * truth[0]


@pytest.mark.parametrize("method", ["iir", "fir"])
def test_the_whole_amplitude_band_is_the_truth_at_both_edges(method):
    """High-pass then low-pass, both mirrored: the WHOLE recording's STD
    (its outer seconds included) is within 1 % of the no-edge truth, for a
    sine fifty times the signal ending at the crest of one channel and
    between crests on the other; raw.filter's low-pass after the mirrored
    high-pass is not. (A mirror has no step but a corner where the sine is
    cut: a low-pass still passes a little of it, which is why the sine is
    fifty times the signal here and not a hundred.)"""
    data = _long(amplitude=5e-10)
    first, last = _window(data)
    truth = _long_filtered(data, method, low=True).get_data()[:, first:last].std(axis=1)
    raw = _raw(data[:, first:last])
    filtering._highpass(raw, _settings(method), "Elekta")
    filtering._lowpass(raw, _settings(method), "Elekta")
    assert np.allclose(raw.get_data().std(axis=1), truth, rtol=0.01, atol=0)
    old = _raw(data[:, first:last])
    filtering._highpass(old, _settings(method), "Elekta")
    old.filter(None, H_FREQ, method=method, verbose=False)
    assert not np.allclose(old.get_data().std(axis=1), truth, rtol=0.01, atol=0)


def test_the_mirror_is_three_periods_at_least_a_second_and_converges():
    """A longer mirror changes the STD by less than 0.1 %: three periods
    (30 s at 0.1 Hz) are enough for the high-pass, one is not; the
    low-pass's three periods are milliseconds, so the mirror is a second."""
    data = _long()
    first, last = _window(data)
    block = data[:, first:last]

    def std(periods):
        mirror = int(np.ceil(periods / L_FREQ * SFREQ))
        high = filtering.mirrored_filter(block.copy(), SFREQ, L_FREQ, None, "iir", mirror)
        return mne.filter.filter_data(high, SFREQ, None, H_FREQ, method="iir", verbose=False).std(axis=1)

    assert filtering.FILTER_MIRROR_PERIODS == 3 and filtering._mirror_samples(L_FREQ, SFREQ) == 30000
    assert filtering._mirror_samples(H_FREQ, SFREQ) == int(filtering.FILTER_MIRROR_SECONDS * SFREQ)
    reference = std(12)
    assert np.allclose(std(3), reference, rtol=1e-3, atol=0)
    assert not np.allclose(std(1), reference, rtol=1e-2, atol=0)


def test_a_recording_shorter_than_the_mirror_is_mirrored_again_and_again():
    data = _long(seconds=10.0)
    raw = _raw(data)
    filtering._highpass(raw, _settings(), "Elekta")
    mirror = filtering._mirror_samples(L_FREQ, SFREQ)
    assert mirror > data.shape[1]
    expected = mne.filter.filter_data(np.pad(data, ((0, 0), (mirror, mirror)), mode="reflect"), SFREQ, L_FREQ, None,
                                      method="iir", verbose=False)[:, mirror:mirror + data.shape[1]]
    assert np.array_equal(raw.get_data(), expected) and np.isfinite(raw.get_data()).all()
    assert raw.info["highpass"] == L_FREQ


def test_a_low_pass_without_a_high_pass_is_mirrored_too():
    """l_freq 0: no high-pass, the low-pass still mirrored (not raw.filter's)."""
    data = _long(seconds=60.0)
    raw = _raw(data)
    assert filtering._highpass(raw, _settings(l_freq=0), "Elekta") is None
    assert filtering._lowpass(raw, _settings(l_freq=0), "Elekta") == H_FREQ
    mirror = filtering._mirror_samples(H_FREQ, SFREQ)
    assert np.array_equal(raw.get_data(), filtering.mirrored_filter(data.copy(), SFREQ, None, H_FREQ, "iir", mirror))
    assert not np.array_equal(raw.get_data(), _raw(data).filter(None, H_FREQ, method="iir", verbose=False).get_data())
    assert (raw.info["highpass"], raw.info["lowpass"]) == (0.0, H_FREQ)


@pytest.mark.parametrize("edge", ["highpass", "lowpass"])
def test_info_says_the_edge_as_raw_filter_sets_it(edge):
    """Every data channel filtered: info['highpass'] / info['lowpass'] say
    the edge; a MEG recording's EEG channel is filtered too (step C, item 2:
    it was left as recorded), so the edge is said as MNE says it when its
    filter runs on the MEG and EEG channels."""
    step, mne_edges = (filtering._highpass, (L_FREQ, None)) if edge == "highpass" else (filtering._lowpass, (None, H_FREQ))
    raw = _raw(_long(seconds=60.0))
    step(raw, _settings(), "Elekta")
    assert raw.info[edge] == (L_FREQ if edge == "highpass" else H_FREQ)
    mixed = np.vstack([_long(seconds=60.0), _long(seconds=60.0, seed=1)[:1] * 1e3])
    info = mne.create_info(["MEG0001", "MEG0002", "EEG001"], SFREQ, ["grad", "grad", "eeg"])
    ours, mne_s = (mne.io.RawArray(mixed.copy(), info.copy(), verbose=False) for _ in range(2))
    step(ours, _settings(), "Elekta")
    mne_s.filter(*mne_edges, picks=["meg", "eeg"], method="iir", verbose=False)
    assert ours.info[edge] == mne_s.info[edge]
    assert not np.array_equal(ours.get_data(picks="eeg"), mixed[2:])


@pytest.mark.parametrize("edge", ["highpass", "lowpass"])
def test_each_stretch_between_acquisition_skips_is_filtered_on_its_own(edge):
    """As raw.filter: the samples of a BAD_ACQ_SKIP annotation are left as
    they are, the stretches before and after it filtered (each mirrored)."""
    step, edges = (filtering._highpass, (L_FREQ, None)) if edge == "highpass" else (filtering._lowpass, (None, H_FREQ))
    data = _long(seconds=120.0)
    raw = _raw(data)
    raw.set_annotations(mne.Annotations([50.0], [10.0], ["BAD_ACQ_SKIP"]))
    step(raw, _settings(), "Elekta")
    skip = slice(int(50 * SFREQ), int(60 * SFREQ))
    assert np.array_equal(raw.get_data()[:, skip], data[:, skip])
    mirror = filtering._mirror_samples(edges[0] or edges[1], SFREQ)
    after = filtering.mirrored_filter(data[:, skip.stop:].copy(), SFREQ, *edges, "iir", mirror)
    assert np.array_equal(raw.get_data()[:, skip.stop:], after)


@pytest.mark.parametrize("edge", ["highpass", "lowpass"])
def test_the_channels_are_filtered_in_chunks_as_they_are_alone(monkeypatch, edge):
    """Chunks bound the memory the mirror takes; a channel's result does not
    depend on the chunk it was filtered in."""
    step = filtering._highpass if edge == "highpass" else filtering._lowpass
    data = np.vstack([_long(seconds=60.0, seed=s) for s in range(3)])
    whole = _raw(data)
    step(whole, _settings(), "Elekta")
    monkeypatch.setattr(filtering, "FILTER_CHUNK_BYTES", 1)
    alone = _raw(data)
    step(alone, _settings(), "Elekta")
    assert np.array_equal(whole.get_data(), alone.get_data())


def test_the_private_mne_helpers_the_filter_step_uses_keep_their_signatures():
    """_filter_mirrored calls three private MNE helpers (MNE is pinned to one
    version): each called here as it calls them, so a changed signature or
    return fails here and not in the middle of an analysis."""
    from mne.annotations import _annotations_starts_stops
    from mne.filter import _filt_check_picks, _filt_update_info

    info = mne.create_info(["MEG0001", "MEG0002", "EEG001"], SFREQ, ["grad", "grad", "eeg"])
    raw = mne.io.RawArray(np.zeros((3, 20000)), info, verbose=False)
    update_info, rows = _filt_check_picks(raw.info, "meg", L_FREQ, None)
    assert update_info is False and list(rows) == [0, 1]
    update_info, rows = _filt_check_picks(raw.info, ["eeg"], None, H_FREQ)
    assert update_info is False and list(rows) == [2]
    update_info, rows = _filt_check_picks(_raw(np.zeros((2, 10))).info, "meg", None, H_FREQ)
    assert update_info is True and list(rows) == [0, 1]
    info = _raw(np.zeros((2, 10))).info
    _filt_update_info(info, True, L_FREQ, None)
    _filt_update_info(info, True, None, H_FREQ)
    assert (info["highpass"], info["lowpass"]) == (L_FREQ, H_FREQ)
    raw.set_annotations(mne.Annotations([5.0], [2.0], ["BAD_ACQ_SKIP"]))
    starts, stops = _annotations_starts_stops(raw, ("edge", "bad_acq_skip"), invert=True)
    assert list(starts) == [0, 7000] and list(stops) == [5000, 20000]
