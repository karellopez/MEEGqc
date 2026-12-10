"""get-meegqc-config writes a valid settings.ini (no fixture data needed)."""
import configparser
import shutil
import subprocess

import pytest
from meg_qc.calculation import settings_reading as calc_settings_reading


def test_get_config_writes_valid_ini(tmp_path):
    exe = shutil.which("get-meegqc-config")
    if exe is None:
        pytest.skip("get-meegqc-config not on PATH (package not installed?)")
    r = subprocess.run([exe, "--target_directory", str(tmp_path), "--filename", "settings.ini"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    ini = tmp_path / "settings.ini"
    assert ini.is_file()
    cp = configparser.ConfigParser()
    cp.read(ini)
    assert "GENERAL" in cp
    assert "GlobalQualityIndex" in cp
    assert cp.has_option("Epoching", "epoching_strategy")
    assert cp.get("Epoching", "epoching_strategy") in ("auto", "events", "fixed")


def _settings_with(tmp_path, section, key, value):
    from importlib.resources import files
    cp = configparser.ConfigParser()
    cp.read(files("meg_qc") / "settings" / "settings.ini")
    cp.set(section, key, value)
    path = tmp_path / "settings.ini"
    with open(path, "w") as fh:
        cp.write(fh)
    return str(path)


def test_eeg_typed_channels_default_to_suggest(tmp_path):
    from meg_qc.calculation.settings_reading import get_all_config_params
    params = get_all_config_params(_settings_with(tmp_path, "GENERAL", "ch_types", "mag, grad"))
    assert params["ECG"]["eeg_typed_channels"] == "suggest"
    assert params["EOG"]["eeg_typed_channels"] == "suggest"
    # The EOG settings that were never read are gone.
    assert "allowed_range_of_peaks_stds" not in params["EOG"]


def test_a_mistyped_eeg_typed_channels_stops_with_a_sentence(tmp_path):
    from meg_qc.calculation.settings_reading import SettingError, get_all_config_params
    with pytest.raises(SettingError) as caught:
        get_all_config_params(_settings_with(tmp_path, "EOG", "eeg_typed_channels", "always"))
    assert str(caught.value) == "[EOG] eeg_typed_channels = always: it must be one of off, suggest, use"


def _settings_without(tmp_path, section, key=None):
    from importlib.resources import files
    cp = configparser.RawConfigParser()
    cp.read(files("meg_qc") / "settings" / "settings.ini")
    if key is None:
        cp.remove_section(section)
    else:
        cp.remove_option(section, key)
    path = tmp_path / "settings.ini"
    with open(path, "w") as fh:
        cp.write(fh)
    return str(path)


def _raw_settings_with(tmp_path, section, key, value):
    """As :func:`_settings_with`, written without interpolation (a value may hold %)."""
    from importlib.resources import files
    cp = configparser.RawConfigParser()
    cp.read(files("meg_qc") / "settings" / "settings.ini")
    cp.set(section, key, value)
    path = tmp_path / "settings.ini"
    with open(path, "w") as fh:
        cp.write(fh)
    return str(path)


@pytest.mark.parametrize("section, key, value, sentence", [
    ("Filtering", "downsample_to_hz", "abc", "[Filtering] downsample_to_hz = abc: it must be a whole number of "
                                             "hertz (1000, for example), or False to skip resampling"),
    ("STD", "std_lvl", "high", "[STD] std_lvl = high: it must be a whole number"),
    ("GENERAL", "STD", "maybe", "[GENERAL] STD = maybe: it must be true or false"),
    ("GENERAL", "data_crop_tmin", "start", "[GENERAL] data_crop_tmin = start: it must be a number"),
    ("GENERAL", "ch_types", "fnirs", "[GENERAL] ch_types = fnirs: it names none of the channel types MEEGqc "
                                     "analyzes (eeg, grad, mag)"),
    ("PSD", "freq_max", "high", "[PSD] freq_max = high: it must be a number"),
    ("Muscle", "threshold_muscle", "5,", "[Muscle] threshold_muscle = 5,: it must be numbers separated by commas"),
    ("Head_movement", "fd_threshold_mm", "q", "[Head_movement] fd_threshold_mm = q: it must be a number"),
    ("GlobalQualityIndex", "bad_ch_weight", "", "[GlobalQualityIndex] bad_ch_weight is empty: it must be a number"),
    ("Epoching", "event_dur", "50%", "[Epoching] event_dur = 50%: it cannot be read ('%' must be followed by "
                                     "'%' or '(', found: '%')"),
    # M3.0c (a): these three were read silently as no filter and as auto.
    ("Filtering", "l_freq", "abc", "[Filtering] l_freq = abc: it must be a number of hertz (0, for example), or "
                                   "empty for no high-pass filter"),
    # M3.0d: a blank h_freq is no low-pass filter, and the sentence says so.
    ("Filtering", "h_freq", "abc", "[Filtering] h_freq = abc: it must be a number of hertz (140, for example), or "
                                   "empty for no low-pass filter"),
    ("Epoching", "epoching_strategy", "sliding", "[Epoching] epoching_strategy = sliding: it must be one of auto, "
                                                 "events, fixed"),
    # M3.0e: a negative rate was kept, and MNE asked to resample to it.
    ("Filtering", "downsample_to_hz", "-500", "[Filtering] downsample_to_hz = -500: it must be a whole number of "
                                              "hertz (1000, for example), or False to skip resampling"),
], ids=lambda v: v if isinstance(v, str) and len(v) < 25 else None)
def test_an_invalid_setting_is_named_with_its_value_and_why(tmp_path, section, key, value, sentence):
    """M3.0b item 6: every invalid value made the parser return None, which
    its callers reported as a ch_types problem."""
    from meg_qc.calculation.settings_reading import SettingError, get_all_config_params
    with pytest.raises(SettingError) as caught:
        get_all_config_params(_raw_settings_with(tmp_path, section, key, value))
    assert str(caught.value) == sentence


@pytest.mark.parametrize("section, key, sentence", [
    ("Filtering", "method", "[Filtering] method is missing"),
    # M3.1c item 3: read as None, and every recording failed with TypeError at the resampling.
    ("Filtering", "downsample_to_hz", "[Filtering] downsample_to_hz is missing"),
    ("Muscle", "muscle_freqs", "[Muscle] muscle_freqs is missing"),
    ("STD", None, "the section [STD] is missing"),
    ("GlobalQualityIndex", None, "the section [GlobalQualityIndex] is missing"),
])
def test_a_missing_setting_is_named(tmp_path, section, key, sentence):
    from meg_qc.calculation.settings_reading import SettingError, get_all_config_params
    with pytest.raises(SettingError) as caught:
        get_all_config_params(_settings_without(tmp_path, section, key))
    assert str(caught.value) == sentence


def test_what_may_be_blank_or_false_still_reads(tmp_path):
    """The tolerant readings are kept: a blank crop end, no filter
    frequency, downsample_to_hz = False."""
    from meg_qc.calculation.settings_reading import get_all_config_params
    path = _raw_settings_with(tmp_path, "Filtering", "downsample_to_hz", "False")
    cp = configparser.RawConfigParser()
    cp.read(path)
    cp.set("GENERAL", "data_crop_tmax", "")
    cp.set("Filtering", "l_freq", "")
    with open(path, "w") as fh:
        cp.write(fh)
    params = get_all_config_params(path)
    assert params["Filtering"]["downsample_to_hz"] is False
    assert params["Filtering"]["l_freq"] is None
    assert params["default"]["crop_tmax"] is None


@pytest.mark.parametrize("value, expected", [("0", False), (" 0 ", False), ("00", False), ("False", False),
                                             ("false", False), ("no", False), ("none", False), ("", False),
                                             ("500", 500), (" 1000 ", 1000), ("2400", 2400)],
                         ids=lambda v: repr(v))
def test_downsample_to_hz_0_is_false_as_the_reader_meant(tmp_path, value, expected):
    """M3.0e: 0 is one of the reader's spellings of False (skip resampling);
    it was read as 0 Hz, because the whole number was read first."""
    from meg_qc.calculation.settings_reading import get_all_config_params
    read = get_all_config_params(_raw_settings_with(tmp_path, "Filtering", "downsample_to_hz", value))
    assert read["Filtering"]["downsample_to_hz"] == expected
    assert type(read["Filtering"]["downsample_to_hz"]) is type(expected)


@pytest.mark.parametrize("value, expected", [("", None), (" ", None), ("0", 0.0), ("1.5", 1.5), (None, None)],
                         ids=["blank", "spaces", "zero", "decimal", "not there"])
@pytest.mark.parametrize("key", ["l_freq", "h_freq"])
def test_a_blank_filter_edge_is_no_filter(tmp_path, key, value, expected):
    """M3.0c (a): a blank (or absent) filter edge stays None, as before; a
    number is read as before."""
    from meg_qc.calculation.settings_reading import get_all_config_params
    path = (_settings_without(tmp_path, "Filtering", key) if value is None
            else _raw_settings_with(tmp_path, "Filtering", key, value))
    assert get_all_config_params(path)["Filtering"][key] == expected


@pytest.mark.parametrize("value, expected", [("", "auto"), ("auto", "auto"), ("events", "events"),
                                             ("Fixed", "fixed"), (None, "auto")],
                         ids=["blank", "auto", "events", "capital", "not there"])
def test_a_blank_epoching_strategy_is_auto(tmp_path, value, expected):
    """M3.0c (a): a blank (or absent) strategy stays auto, a known one is
    read in lower case, as before."""
    from meg_qc.calculation.settings_reading import get_all_config_params
    path = (_settings_without(tmp_path, "Epoching", "epoching_strategy") if value is None
            else _raw_settings_with(tmp_path, "Epoching", "epoching_strategy", value))
    assert get_all_config_params(path)["Epoching"]["epoching_strategy"] == expected


def test_the_shipped_settings_still_read(tmp_path):
    """The package's settings file reads with its filter edges (the 0.1 Hz
    high-pass of decision 18) and strategy."""
    from importlib.resources import files

    from meg_qc.calculation.settings_reading import get_all_config_params
    params = get_all_config_params(str(files("meg_qc") / "settings" / "settings.ini"))
    assert (params["Filtering"]["l_freq"], params["Filtering"]["h_freq"]) == (0.1, 140.0)
    assert params["Epoching"]["epoching_strategy"] == "auto"


def test_a_programming_error_is_not_read_as_an_invalid_setting(tmp_path, monkeypatch):
    """Only what the parsing raises is a setting's fault: anything else is
    not caught (it was reported as an invalid setting)."""
    def broken(_config):
        raise AttributeError("a bug")

    monkeypatch.setattr(calc_settings_reading, "plugin_settings_for_run", broken)
    with pytest.raises(AttributeError, match="a bug"):
        calc_settings_reading.get_all_config_params(_settings_with(tmp_path, "GENERAL", "ch_types", "mag"))


def test_a_conversion_says_which_setting_of_a_snapshot_it_cannot_use(tmp_path):
    """``meegqc-convert-layout`` makes the BIDS events files with the settings
    a recording was computed with; a snapshot it cannot use is named with
    the setting (it said only "could not be read as settings")."""
    from types import SimpleNamespace

    from meg_qc import bids_files
    from meg_qc.outputs.convert_changes import _computed
    said = []
    bad = SimpleNamespace(path=_raw_settings_with(tmp_path, "Muscle", "threshold_muscle", "high"),
                          relpath="config/desc-UsedSettings_settings.ini")
    assert _computed(bad, {}, said.append) == bids_files.Computed()
    assert said == ["___MEGqc___:   config/desc-UsedSettings_settings.ini could not be read as settings "
                    "([Muscle] threshold_muscle = high: it must be numbers separated by commas): the BIDS events "
                    "files made with it have no muscle bursts."]
    (tmp_path / "good").mkdir()
    good = SimpleNamespace(path=_raw_settings_with(tmp_path / "good", "Muscle", "threshold_muscle", "7"),
                           relpath="config/x.ini")
    assert _computed(good, {}, said.append).muscle_threshold == 7.0
    assert len(said) == 1
