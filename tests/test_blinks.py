"""Which EOG channel carries the blinks, and where they are (synthetic signals)."""
import numpy as np
import pytest

from meg_qc.calculation.metrics import blinks

SF = 500.0
DUR = 120.0


def _blink(amplitude=150e-6, rise=0.1, fall=0.2):
    up = (1 - np.cos(np.linspace(0, np.pi, int(rise * SF)))) / 2
    down = (1 + np.cos(np.linspace(0, np.pi, int(fall * SF)))) / 2
    return amplitude * np.concatenate([up, down[1:]])


def _noise(rng, sd=5e-6):
    return sd * rng.standard_normal(int(DUR * SF))


def _with_blinks(x, rng, per_minute=15, amplitude=150e-6, sign=1, regular=False):
    """Blinks at irregular intervals (at least 1 s apart), as people blink,
    or every ``60 / per_minute`` seconds when ``regular``."""
    times, t = [], 2.0
    while True:
        t += 60.0 / per_minute if regular else max(1.0, rng.exponential(60.0 / per_minute))
        if t > DUR - 2.0:
            break
        times.append(t)
    peaks = []
    for t in times:
        w = _blink(amplitude * rng.uniform(0.8, 1.2)) * sign
        c = int(t * SF)
        x[c:c + len(w)] += w
        peaks.append(c + int(np.argmax(np.abs(w))))
    return x, np.asarray(peaks)


def _with_saccades(x, rng, per_minute=40, amplitude=300e-6):
    level = 0.0
    for t in np.sort(rng.uniform(1, DUR - 1, int(DUR * per_minute / 60))):
        step = amplitude * rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
        if abs(level + step) > 2 * amplitude:
            step = -step
        level += step
        c = int(t * SF)
        x[c:] += step
    return x


def _close(found, truth, tol_s=0.06):
    found = np.asarray(found)
    return sum(1 for t in truth if found.size and np.min(np.abs(found - t)) <= tol_s * SF)


@pytest.mark.parametrize("sign", [1, -1])
def test_blinks_of_either_sign_are_found(sign):
    rng = np.random.default_rng(1)
    x, truth = _with_blinks(_noise(rng), rng, sign=sign)
    ch = blinks.channel_blinks("EOG", x, SF)
    assert ch.usable, ch.problem
    assert ch.polarity == sign
    assert _close(ch.events, truth) >= 0.9 * len(truth)
    assert len(ch.events) <= len(truth) + 1
    assert ch.rate_per_min == pytest.approx(15, abs=2)


def test_saccades_give_few_blink_shaped_peaks():
    """A saccade and a quick return look like a blink; plain steps do not."""
    rng = np.random.default_rng(2)
    ch = blinks.channel_blinks("HEOG", _with_saccades(_noise(rng), rng), SF)
    assert ch.rate_per_min <= 3


def test_blinks_paced_by_a_task_are_still_blinks():
    rng = np.random.default_rng(12)
    x, truth = _with_blinks(_noise(rng), rng, per_minute=15, regular=True)
    ch = blinks.channel_blinks("EOG", x, SF)
    assert ch.usable, ch.problem
    assert _close(ch.events, truth) >= 0.9 * len(truth)


@pytest.mark.parametrize("veog_first", [True, False])
def test_the_channel_with_the_blinks_is_chosen_over_bigger_saccades(veog_first):
    rng = np.random.default_rng(3)
    veog, _ = _with_blinks(_noise(rng), rng)
    heog = _with_saccades(_noise(rng), rng, amplitude=600e-6)
    signals, names = ([veog, heog], ["VEOG", "HEOG"]) if veog_first else ([heog, veog], ["HEOG", "VEOG"])
    ranked = blinks.rank_channels(signals, names, SF)
    assert ranked[0].name == "VEOG" and ranked[0].usable


def test_a_flat_channel_carries_no_blinks():
    ch = blinks.channel_blinks("EOG", np.zeros(int(DUR * SF)), SF)
    assert not ch.usable and "flat" in ch.problem


def test_peaks_of_a_disconnected_channel_are_too_small():
    rng = np.random.default_rng(4)
    x, _ = _with_blinks(_noise(rng, sd=0.3e-6), rng, amplitude=3e-6)
    ch = blinks.channel_blinks("EOG", x, SF)
    assert not ch.usable and "too small" in ch.problem


def test_a_steady_rhythm_is_not_blinks():
    rng = np.random.default_rng(5)
    x = _noise(rng)
    for c in np.arange(int(1 * SF), int((DUR - 1) * SF), int(1.1 * SF)):    # 55 per minute
        w = _blink(300e-6, rise=0.05, fall=0.1)
        x[c:c + len(w)] += w
    ch = blinks.channel_blinks("EOG", x, SF)
    assert not ch.usable and "heartbeats" in ch.problem


def test_too_many_peaks_are_not_blinks():
    rng = np.random.default_rng(6)
    x = _noise(rng)
    for t in np.arange(1.0, DUR - 1.0, 0.7) + rng.uniform(-0.1, 0.1, len(np.arange(1.0, DUR - 1.0, 0.7))):
        w = _blink(200e-6, rise=0.05, fall=0.1)                              # about 85 per minute
        c = int(t * SF)
        x[c:c + len(w)] += w
    ch = blinks.channel_blinks("EOG", x, SF)
    assert not ch.usable and "too many" in ch.problem


def test_no_channel_carrying_blinks_is_said_so():
    rng = np.random.default_rng(7)
    drift = 30e-6 * np.cumsum(rng.standard_normal(int(DUR * SF))) / np.sqrt(DUR * SF) + _noise(rng)
    ranked = blinks.rank_channels([_noise(rng, 0.3e-6), drift], ["A", "B"], SF)
    assert not any(ch.usable for ch in ranked)
    lines = blinks.summary_lines(ranked)
    assert lines[0] == "No EOG channel carries blinks."
    assert len(lines) == 3


def test_the_summary_names_the_chosen_channel_and_every_other():
    rng = np.random.default_rng(8)
    veog, _ = _with_blinks(_noise(rng), rng)
    ranked = blinks.rank_channels([_with_saccades(_noise(rng), rng), veog], ["EOG061", "EOG062"], SF)
    lines = blinks.summary_lines(ranked)
    assert lines[0].startswith("Blinks were found on EOG062")
    assert lines[1].startswith("EOG062: ") and "per minute" in lines[1] and "µV" in lines[1]
    assert lines[2].startswith("EOG061: ")


def test_a_recordings_channels_are_read_by_name():
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(9)
    veog, _ = _with_blinks(_noise(rng), rng)
    raw = mne.io.RawArray(np.vstack([_noise(rng), veog]),
                          mne.create_info(["MEG0111", "EOG062"], SF, ["mag", "eog"]), verbose=False)
    ranked = blinks.rank_raw_channels(raw, ["EOG062", "missing"])
    assert [ch.name for ch in ranked] == ["EOG062"]
    assert blinks.rank_raw_channels(raw, ["missing"]) == []


@pytest.mark.parametrize("volts, text", [(1.5e-6, "1.5 µV"), (20e-6, "20 µV"), (297.4e-6, "297 µV")])
def test_microvolts_read_well(volts, text):
    assert blinks.microvolts(volts) == text
