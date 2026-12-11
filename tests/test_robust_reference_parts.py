"""The robust average reference's parts one by one (step Q1.5: the mutants
that survived its first tests): the robust spreads per channel, the blocks
and chunks it reads, the reference taken off the rows it was taken from,
PREP's correlation and dropout over windows (the second batch too), each
criterion of one pass, the loop's end and its reasons."""
import warnings

import numpy as np
import pytest

from meg_qc.calculation import robust_reference as RR

mne = pytest.importorskip("mne")

SETTINGS = dict(RR.DEFAULTS)


def test_the_spreads_are_per_row():
    rows = np.array([[1.0, 2.0, 3.0, 4.0, 10.0], [101.0, 102.0, 103.0, 104.0, 150.0]])
    assert list(RR._mad(rows, axis=1)) == [1.0, 1.0]
    assert list(RR._iqr(rows, axis=1)) == [3.75, 13.75]                # MATLAB's quantiles


def test_no_rows_read_is_an_empty_list_and_rows_are_whole_numbers():
    stage = RR._Stage(np.ones((2, 5)), np.ones((2, 5)))
    out = RR._per_channel(stage, np.array([], dtype=int), lambda s, _f: s.sum(axis=1))
    assert out.shape == (0,)
    assert RR._rows(["A", "B"], []).dtype.kind == "i" and list(RR._rows(["A", "B"], ["B"])) == [1]


def test_a_chunk_takes_the_reference_off_the_rows_it_was_taken_from():
    x = np.arange(15.0).reshape(3, 5)
    stage = RR._Stage(x, x * 10, np.ones(5), np.full(5, 2.0), np.array([0, 2]))
    sig, low = stage.chunk(np.array([0, 1]), 1, 3)
    assert sig.tolist() == [[0.0, 1.0], [6.0, 7.0]] and low.tolist() == [[8.0, 18.0], [60.0, 70.0]]
    sig, _low = stage.chunk(np.array([2]))
    assert sig.tolist() == [[9.0, 10.0, 11.0, 12.0, 13.0]]
    assert stage.x[0, 1] == 1.0                                          # the stored rows are not changed
    plain = RR._Stage(x, x)
    assert plain.chunk(np.array([0]))[0].tolist() == [[0.0, 1.0, 2.0, 3.0, 4.0]]


def test_the_mean_or_median_over_rows_sample_by_sample():
    x = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [9.0, 9.0, 9.0], [np.nan, 0.0, 0.0]])
    assert RR._mean_rows(x, np.array([0, 1, 2])).tolist() == [4.0, 5.0, 6.0]
    assert RR._mean_rows(x, np.array([0, 1, 2]), median=True).tolist() == [2.0, 4.0, 6.0]
    assert RR._mean_rows(x, np.array([0, 3])).tolist() == [1.0, 1.0, 1.5]


def test_the_lowpass_is_prep_s_kernel_above_100_hertz_only():
    from scipy.signal import filtfilt

    rng = np.random.default_rng(1)
    data = rng.normal(size=(20, 600))
    at_100 = RR._lowpassed(data, 100.0)
    assert np.array_equal(at_100, data) and at_100 is not data
    out = RR._lowpassed(data, 101.0)
    assert np.allclose(out, filtfilt(RR._prep_kernel(101.0), 1, data, axis=-1))


def test_the_detrend_takes_the_slow_part_off_in_place():
    t = np.arange(2500) / 250.0
    data = np.vstack([5.0 + np.sin(2 * np.pi * 10 * t)])
    out = RR._detrended(data, 250.0, 1.0)
    assert abs(out[0, 500:-500].mean()) < 0.01


def test_the_snr_kind_does_not_make_a_channel_broken_and_a_pass_adds_new_names():
    noisy = {kind: [] for kind in RR.KINDS}
    noisy["snr"], noisy["flat"] = ["A"], ["B"]
    found = {kind: [] for kind in RR.KINDS}
    found["flat"], found["deviation"] = ["B", "C"], ["D"]
    assert RR._accumulate(noisy, found) == {"B", "C", "D"}
    assert noisy["flat"] == ["B", "C"]


@pytest.mark.parametrize("bad, previous, iterations, most, stable", [
    (set(), set(), 2, 4, True),
    (set(), {"B"}, 2, 4, True),
    ({"A"}, {"A"}, 2, 4, True),
    ({"A"}, {"B"}, 2, 4, False),
    ({"A"}, {"A"}, 1, 4, False),
    ({"A"}, {"B"}, 4, 4, False),
    ({"A"}, {"B"}, 5, 4, True),
])
def test_the_loop_ends_as_prep_s(bad, previous, iterations, most, stable):
    assert RR._stable(bad, previous, iterations, most) is stable


def test_the_reasons_of_every_channel_left_out():
    names = ["A", "B", "C", "D", "E", "F", "G"]
    noisy = {kind: [] for kind in RR.KINDS}
    noisy["deviation"], noisy["correlation"] = ["C", "G"], ["H"]
    first = {kind: [] for kind in RR.KINDS}
    first["nan"], first["flat"], first["snr"], first["deviation"] = ["B"], ["D"], ["E"], ["F", "H"]
    out = RR._reasons(names + ["H"], ["A"], noisy, first, good=["F", "G"])
    assert out == {"A": ["manual"], "B": ["nan"], "C": ["deviation"], "D": ["flat"], "E": ["snr"],
                   "H": ["correlation"]}                    # the first pass's deviation is not a reason


def _stage(data, sfreq):
    return RR._Stage(data, RR._lowpassed(data, sfreq))


def _shared(n_channels, n, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.normal(size=n)
    return np.vstack([source + 0.1 * rng.normal(size=n) for _ in range(n_channels)])


def test_too_short_for_a_window_is_no_correlation_nor_dropout():
    stage = _stage(np.ones((3, 100)), 100.0)
    corr, dropout = RR._correlation(stage, np.arange(3), 3, 100.0, SETTINGS)
    assert corr.dtype == bool and dropout.dtype == bool and corr.shape == dropout.shape == (3,)
    assert not corr.any() and not dropout.any()


def test_correlation_and_dropout_in_every_batch_of_windows():
    size, count = 100, 100                                 # 100 one-second windows at 100 Hz: two batches
    data = _shared(5, size * (count + 1) + 1, seed=3)
    rng = np.random.default_rng(4)

    def window(w):
        return slice(w * size, (w + 1) * size)
    data[0, window(0)] = rng.normal(size=size) * 3          # one window of a hundred: not more than 1 %
    data[1, window(0)] = rng.normal(size=size) * 3          # two windows, the second in the second batch
    data[1, window(70)] = rng.normal(size=size) * 3
    data[2, window(65)] = 0.0                              # drops out twice
    data[2, window(80)] = 0.0
    data[3, window(90)] = 0.0                              # once
    corr, dropout = RR._correlation(_stage(data, 100.0), np.arange(5), 5, 100.0, SETTINGS)
    assert corr.tolist() == [False, True, True, False, False]
    assert dropout.tolist() == [False, False, True, False, False]


def test_more_than_two_batches_of_windows_are_all_read():
    size, count = 100, 140
    data = _shared(4, size * (count + 1) + 1, seed=12)
    data[3, 135 * size:137 * size] = np.random.default_rng(13).normal(size=2 * size) * 3
    corr, _d = RR._correlation(_stage(data, 100.0), np.arange(4), 4, 100.0, SETTINGS)
    assert corr.tolist() == [False, False, False, True]


def test_two_channels_alone_in_a_window_are_compared_and_one_is_not():
    rng = np.random.default_rng(5)
    data = np.zeros((3, 100 * 21 + 1))
    data[0], data[1] = rng.normal(size=data.shape[1]), rng.normal(size=data.shape[1])
    corr, dropout = RR._correlation(_stage(data, 100.0), np.arange(3), 3, 100.0, SETTINGS)
    assert corr.tolist() == [True, True, True] and dropout.tolist() == [False, False, True]
    corr, _d = RR._correlation(_stage(data, 100.0), np.arange(3)[[0, 2]], 3, 100.0, SETTINGS)
    assert corr.tolist() == [False, False, True]


def _smooth_cap(n_channels, n, sfreq, seed):
    """Channels sharing one source below 20 Hz, each with a little of its own."""
    from scipy.signal import butter, filtfilt

    rng = np.random.default_rng(seed)
    b, a = butter(4, 20 / (sfreq / 2))
    source = filtfilt(b, a, rng.normal(size=n))
    rows = [source + 0.1 * filtfilt(b, a, rng.normal(size=n)) for _ in range(n_channels)]
    return np.vstack(rows) / source.std()


def test_each_criterion_of_one_pass():
    sfreq, n = 250.0, 250 * 30
    rng = np.random.default_rng(60)
    data = _smooth_cap(12, n, sfreq, seed=6)
    names = ["Z1", "A1"] + [f"C{k}" for k in range(10)]
    data[0] = rng.normal(size=n)                           # high-frequency noise, no correlation
    data[1] = rng.normal(size=n)
    data[2] = 0.0
    data[2, ::50] = 1.0                                    # no median spread, some spread: flat
    data[3, 100] = np.nan
    data[4] *= 7                                           # louder: a deviation PREP's scale finds
    data[5] = 0.0                                          # flat, marked bad: never said flat
    out = RR.noisy_channels(_stage(data, sfreq), names, ["C3"], sfreq, SETTINGS)
    assert out["nan"] == ["C1"] and out["flat"] == ["C0"] and out["deviation"] == ["C2"]
    assert out["hf_noise"] == ["Z1", "A1"] and out["correlation"] == ["Z1", "A1"]
    assert out["snr"] == ["Z1", "A1"]


def test_a_louder_slow_part_is_no_high_frequency_noise():
    sfreq, n = 250.0, 250 * 20
    data = _shared(10, n, seed=7)
    data[0] *= 10
    out = RR.noisy_channels(_stage(data, sfreq), [f"C{k}" for k in range(10)], [], sfreq, SETTINGS)
    assert out["hf_noise"] == [] and out["deviation"] == ["C0"]


def test_high_frequency_noise_from_101_hertz_only():
    n = 101 * 20
    rng = np.random.default_rng(8)
    data = _shared(10, n, seed=8)
    from scipy.signal import butter, filtfilt
    data[0] += filtfilt(*butter(4, 0.9, "high"), rng.normal(size=n)) * 8     # 45.5 to 50.5 Hz
    names = [f"C{k}" for k in range(10)]
    assert RR.noisy_channels(_stage(data, 101.0), names, [], 101.0, SETTINGS)["hf_noise"] == ["C0"]
    assert RR.noisy_channels(_stage(data, 100.0), names, [], 100.0, SETTINGS)["hf_noise"] == []


def test_too_few_usable_channels_are_refused_and_two_are_enough():
    rng = np.random.default_rng(9)
    data = np.zeros((3, 2500))
    data[0] = rng.normal(size=2500) * 1e-5
    with pytest.raises(ValueError, match="^the robust average needs at least two usable EEG channels$"):
        RR.robust_channels(data, ["A", "B", "C"], 250.0)
    data[1] = data[0] + rng.normal(size=2500) * 1e-7
    found = RR.robust_channels(data, ["A", "B", "C"], 250.0)
    assert found.good == ["A", "B"] and found.excluded == {"C": ["flat"]}


def test_a_loop_that_leaves_fewer_than_two_channels_is_refused():
    data = _shared(5, 2500, seed=10) * 1e-5
    data *= np.array([1.0, 2.0, 3.0, 4.0, 5.0])[:, None]
    with pytest.raises(ValueError, match="^the robust average found fewer than two good EEG channels$"):
        RR.robust_channels(data, list("ABCDE"), 250.0, settings={"robust_deviation_threshold": 0.0})


def test_the_data_handed_in_are_detrended_in_place_when_asked_and_whole_numbers_are_read():
    from tests.test_robust_reference import _cap

    names, data = _cap(seconds=20.0)
    data += 1e-3
    kept = data.copy()
    found = RR.robust_channels(data, names, 250.0, copy=False)
    assert abs(data[:, 1000:-1000].mean()) < 1e-6                    # detrended in place
    assert RR.robust_channels(kept, names, 250.0).good == found.good and kept.mean() > 9e-4
    counts = np.round(kept * 1e8).astype(int)
    assert RR.robust_channels(counts, names, 250.0).good == found.good


@pytest.mark.parametrize("usable", [1, 3], ids=["one usable channel", "three alike"])
def test_channels_that_cannot_be_judged_against_each_other_are_counted_broken_without_a_division_by_zero(usable):
    """No spread among the usable channels (one usable channel, or channels
    exactly alike): no z-score is defined; each usable channel counts as
    deviating and noisy, as PyPREP's division by 0 (NaN or infinite) makes
    it, and numpy does not warn (C3.9)."""
    rng = np.random.default_rng(3)
    data = np.zeros((4, 2500))
    data[:usable] = rng.normal(size=2500) * 1e-5                     # the same signal on each usable channel
    names = ["A", "B", "C", "D"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = RR.noisy_channels(RR._Stage(data, RR._lowpassed(data, 250.0)), names, (), 250.0, RR.DEFAULTS)
    assert found["flat"] == names[usable:]
    assert found["deviation"] == names[:usable] and found["hf_noise"] == names[:usable]
    no_spread = RR._z_scores(np.array([1.0, 2.0]), 1.0, 0.0)
    assert no_spread.shape == (2,) and np.isnan(no_spread).all()
    np.testing.assert_array_equal(RR._z_scores(np.array([1.0, 3.0]), 2.0, 0.5), [-2.0, 2.0])


def test_the_deviation_is_each_amplitude_from_the_median_in_robust_standard_deviations_of_the_amplitudes():
    """PREP's deviation criterion: a channel's robust amplitude (its IQR as a
    standard deviation) from the median of the channels', in IQR-based
    standard deviations of those amplitudes; flagged above the threshold."""
    rng = np.random.default_rng(11)
    scales = np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 3.0])
    data = rng.normal(size=(9, 5000)) * scales[:, None] * 1e-5
    names = [f"C{k}" for k in range(9)]
    amplitudes = RR._iqr(data, axis=1) * RR.IQR_TO_SD
    z = (amplitudes - np.median(amplitudes)) / (RR._iqr(amplitudes) * RR.IQR_TO_SD)
    stage = RR._Stage(data, RR._lowpassed(data, 250.0))
    for threshold, flagged in ((0.95 * z[-1], ["C8"]), (1.05 * z[-1], [])):
        found = RR.noisy_channels(stage, names, (), 250.0, {**RR.DEFAULTS, "robust_deviation_threshold": threshold})
        assert found["deviation"] == flagged
