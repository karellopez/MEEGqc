"""get-meegqc-config writes a valid settings.ini (no fixture data needed)."""
import configparser
import shutil
import subprocess

import pytest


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
    from meg_qc.calculation.initial_meg_qc import get_all_config_params
    params = get_all_config_params(_settings_with(tmp_path, "GENERAL", "ch_types", "mag, grad"))
    assert params["ECG"]["eeg_typed_channels"] == "suggest"
    assert params["EOG"]["eeg_typed_channels"] == "suggest"
    # The EOG settings that were never read are gone.
    assert "allowed_range_of_peaks_stds" not in params["EOG"]


def test_a_mistyped_eeg_typed_channels_stops_with_a_sentence(tmp_path, capsys):
    from meg_qc.calculation.initial_meg_qc import get_all_config_params
    assert get_all_config_params(_settings_with(tmp_path, "EOG", "eeg_typed_channels", "always")) is None
    assert "[EOG] eeg_typed_channels = always: it must be one of off, suggest, use." in capsys.readouterr().out
