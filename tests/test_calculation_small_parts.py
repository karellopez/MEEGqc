"""Small parts of the calculation the larger tests do not reach (no data
needed): settings the file states oddly, the GQI's parsing of its own
tables, plugin components as tables, the machine's memory, a channel
object's words and figures."""
from __future__ import annotations

import sys
import types
import warnings
from types import SimpleNamespace

import pandas as pd
import plotly.graph_objects as go
import pytest

from meg_qc.calculation import resource_budget, settings_reading
from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc.calculation.objects import QC_channel, QC_derivative
from meg_qc.calculation.references import component_tables


def _section(text, name="GENERAL"):
    config = settings_reading._SettingsFile()
    config.read_string(f"[{name}]\n{text}")
    return config[name]


def test_a_switch_must_be_true_or_false():
    assert settings_reading._switch(_section("Drift ="), "Drift", True) is True
    assert settings_reading._switch(_section("Drift = no"), "Drift", True) is False
    with pytest.raises(settings_reading.SettingError, match=r"\[GENERAL\] Drift = maybe: it must be True or False"):
        settings_reading._switch(_section("Drift = maybe"), "Drift", True)


@pytest.mark.parametrize("text, why", [
    ("freq_max = 0", "it must be a positive number of hertz"),
    ("drift_lvl = -1", "it must be zero or a positive number"),
])
def test_drift_settings_it_cannot_use(text, why):
    with pytest.raises(settings_reading.SettingError, match=why):
        settings_reading.drift_settings(_section(text, "Drift"))


@pytest.mark.parametrize("text, why", [
    ("robust_max_iterations = 2.5", "it must be a whole number"),
    ("robust_correlation_threshold = -0.1", "it must be a positive number"),
])
def test_robust_settings_it_cannot_use(text, why):
    with pytest.raises(settings_reading.SettingError, match=why):
        settings_reading._robust_settings(_section(text, "EEG"))


def test_gqi_weights_of_zero_are_left_as_zero():
    section = _section("bad_ch_weight = 0\ncorrelation_weight = 0\nmuscle_weight = 0\npsd_noise_weight = 0\n"
                       + "".join(f"{k}_start = 1\n{k}_end = 2\n" for k in ("bad_ch", "correlation", "muscle",
                                                                          "psd_noise")), "GlobalQualityIndex")
    out = settings_reading._gqi_params(section)
    assert [out[k]["weight"] for k in ("ch", "corr", "mus", "psd")] == [0.0, 0.0, 0.0, 0.0]


def test_an_older_settings_file_states_its_general_settings_as_defaults(tmp_path):
    from pathlib import Path
    text = Path(settings_reading.__file__).parent.parent.joinpath("settings", "settings.ini").read_text()
    older = text.replace("[GENERAL]", "[DEFAULT]", 1)
    path = tmp_path / "older.ini"
    path.write_text(older)
    assert settings_reading.get_all_config_params(str(path))["default"]["m_or_g_chosen"] == ["mag", "grad", "eeg"]


def test_a_settings_snapshot_in_another_encoding_is_written_in_it(tmp_path, monkeypatch):
    path = tmp_path / "s.ini"
    path.write_bytes("[GENERAL]\nch_types = mag\n# Müller\n".encode("latin-1"))
    monkeypatch.setattr("locale.getpreferredencoding", lambda do_setlocale=True: "no-such-codec")
    out = settings_reading.settings_snapshot(str(path))
    assert "Müller".encode("latin-1") in out and out.startswith(b"[GENERAL]")


def test_an_analysis_not_there_yet_has_no_snapshot(tmp_path):
    assert settings_reading._newest_snapshot((str(tmp_path / "nothing"),)) is None


@pytest.mark.parametrize("value, parsed", [
    ("10 (5.0%)", (10.0, 5.0)), ("12.5%", (None, 12.5)), ("7", (7.0, None)), ("n/a", (None, None)), (3, (3, None)),
])
def test_the_gqi_reads_back_its_counts_and_percentages(value, parsed):
    assert gqi._parse_count_percent(value) == parsed


def test_the_gqi_reads_back_its_percentages_and_names_its_sensors():
    assert (gqi._parse_percent("10.5%"), gqi._parse_percent("x%"), gqi._parse_percent(2)) == (10.5, None, 2.0)
    assert gqi._sensor_key("OTHER SENSORS") == "other_sensors" and gqi._sensor_key("EEG CHANNELS") == "eeg"
    assert gqi.high_correlations_cell({"Sensor Type": "MAG"}) == ""
    assert gqi._safe_dataframe([1, 2]).empty and len(gqi._safe_dataframe({"a": 1, "b": 2})) == 1
    assert list(gqi._safe_dataframe({"a": [1, 2]})["a"]) == [1, 2]


def test_a_reference_source_its_table_cannot_tell_is_unknown(tmp_path, monkeypatch):
    table = tmp_path / "t.tsv"
    table.write_text("x\n")
    monkeypatch.setattr(gqi, "beside", lambda *a, **k: SimpleNamespace(path=table))
    monkeypatch.setattr(gqi, "read", lambda *a, **k: (_ for _ in ()).throw(KeyError("signal_source")))
    assert gqi.reference_source(None, "ECG", {}) == "unknown"


def test_plugin_components_become_one_table_each():
    refs = [SimpleNamespace(status="ok", details={"components": [{"component": 0, "p": 0.9}]}, source="megnet",
                            label="MEGnet"),
            SimpleNamespace(status="failed", details={"components": [{"component": 0}]}, source="x", label="X"),
            SimpleNamespace(status="ok", details=None, source="y", label="Y")]
    out = component_tables(refs)
    assert [s for s, _ in out] == ["megnet"] and list(out[0][1].columns) == ["source", "source_label", "component", "p"]


def test_the_machine_s_memory_is_measured_or_unknown(monkeypatch):
    assert resource_budget.memory_available_bytes() > 0 and resource_budget.memory_total_bytes() > 0
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(
        virtual_memory=lambda: (_ for _ in ()).throw(OSError("no"))))
    assert resource_budget.memory_available_bytes() is None and resource_budget.memory_total_bytes() is None


def test_a_channel_says_what_it_holds_and_a_derivative_draws_its_figure():
    ch = QC_channel(name="MEG0111", type="mag", lobe="Left Frontal", lobe_color="#123")
    ch.std_overall = 1.0
    assert repr(ch).startswith("MEG0111 (type: mag, lobe area: Left Frontal") and "std_overall" in repr(ch)
    fig = QC_derivative(go.Figure(), "Fig", "plotly", description_for_user="a figure")
    assert "plotly" in fig.convert_fig_to_html() and fig.convert_fig_to_html_add_description().endswith(
        "<p>a figure</p>")
    png = QC_derivative(SimpleNamespace(savefig=lambda f, format, dpi: f.write(b"\x89PNG")), "Img", "matplotlib")
    assert png.convert_fig_to_html().startswith("<img src='data:image/png;base64,iVBORw==")
    assert QC_derivative(pd.DataFrame(), "T", "df").convert_fig_to_html() is None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert QC_derivative(None, "E", "").convert_fig_to_html() is None
    assert "Empty content_type" in str(caught[0].message)
    assert "name: Fig" in repr(fig)
    timed = QC_channel(name="A", type="mag")
    timed.muscle, timed.muscle_time = [0.5, 0.7], [1.0, 2.0]
    assert list(timed.to_df().filter(like="Muscle_sec_").columns) == ["Muscle_sec_1.0", "Muscle_sec_2.0"]


def test_a_budget_without_candidates_memory_or_sizes_does_not_limit(monkeypatch):
    assert resource_budget.memory_budget([]) == (1, "no candidates")
    monkeypatch.setattr(resource_budget, "memory_available_bytes", lambda: None)
    assert resource_budget.usable_bytes() == (None, None)
    assert resource_budget.memory_budget(["a", "b"]) == (2, "memory unknown (psutil unavailable) - not limiting")
    monkeypatch.setattr(resource_budget, "memory_available_bytes", lambda: 64 * 2 ** 30)
    assert resource_budget.memory_budget(["a", "b"], sizes=[0, 0]) == (2, "sizes unknown - not limiting")
    monkeypatch.setattr(resource_budget, "memory_bytes", lambda path: {"a": 3 * 2 ** 30, "b": 0, "c": 2 ** 30}[path])
    assert resource_budget._sizes_largest_first(["a", "b", "c"], None) == [3 * 2 ** 30, 2 ** 30, 2 ** 30]                    # an unmeasurable one charged the median
