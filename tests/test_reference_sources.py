"""How the reports recognize and name a plugin's ECG/EOG reference."""
from __future__ import annotations


import pandas as pd
import pytest

from meg_qc.plotting import reference_sources as rs


@pytest.mark.parametrize("name, source", [
    ("sub-01_task-x_desc-ECGchannelmegnet_meg.tsv", "megnet"),
    ("sub-01_task-x_desc-EOGsmegnet_meg.tsv", "megnet"),
    ("sub-01_task-x_desc-ECGsanyplugin_meg.tsv", "anyplugin"),
    ("sub-01_task-x_desc-ECGchannel_meg.tsv", None),
    ("sub-01_task-x_desc-ECGs_meg.tsv", None),
    ("sub-01_task-x_desc-STDs_meg.tsv", None),
])
def test_the_plugin_source_of_a_file(name, source):
    assert rs.plugin_source_of_name(f"/some/folder/{name}") == source


def test_a_plugins_name_comes_from_its_table(tmp_path, found_file):
    f = tmp_path / "sub-01_desc-ECGchannelzz_meg.tsv"
    pd.DataFrame({"ECG": [1.0, 2.0], "signal_source": ["zz", None],
                  "signal_source_label": ["ZedZed", None]}).to_csv(f, sep="\t", index=False)
    assert rs.source_label("zz", found_file(f)) == "ZedZed"
    assert rs.source_label("unknownplugin") == "unknownplugin"


def test_sources_are_described(monkeypatch):
    rs.remember_label("megnet", "MEGnet")
    assert rs.describe_source("correlation_megnet") == "MEGnet synthetic component"
    assert rs.describe_source("recorded") == "recorded channel"
    assert rs.describe_source("n/a") == "n/a"


def test_the_contribution_counts_analyzed_and_replacing_references(monkeypatch):
    """MEGnet ran beside the recorded ECG on every recording (its default):
    the report said it "produced nothing usable"."""
    monkeypatch.setattr("meg_qc.plugins.registry.reference_providers", lambda: [])
    base = pd.DataFrame({
        "ecg_signal_source": ["recorded", "megnet", "recorded", "recorded"],
        "eog_signal_source": ["recorded", "recorded", "recorded", "n/a"],
        "plugin_references": ["megnet:MEGnet", "megnet:MEGnet", "megnet:MEGnet", ""]})
    html = rs.contribution_html(base, ("ecg_signal_source", "eog_signal_source"))
    assert "<strong>MEGnet contribution:</strong> its reference was analyzed for " \
           "<strong>3</strong> of 4 recordings (75%)" in html
    assert "replaced the recorded or reconstructed reference in <strong>1</strong>" in html
    nothing = base.assign(plugin_references="", ecg_signal_source="recorded")
    nothing_html = rs.contribution_html(nothing, ("ecg_signal_source",))
    assert nothing_html == ""                       # no plugin installed, none in the data


def test_without_the_record_only_replacements_are_claimed(monkeypatch):
    """Outputs made before plugin_references existed."""
    monkeypatch.setattr("meg_qc.plugins.registry.reference_providers", lambda: [])
    rs.remember_label("megnet", "MEGnet")
    base = pd.DataFrame({"ecg_signal_source": ["recorded", "megnet", "megnet", "n/a"]})
    html = rs.contribution_html(base, ("ecg_signal_source",))
    assert "replaced the recorded or reconstructed one in <strong>2</strong> of 4" in html
    assert "produced no reference" not in html


def test_an_installed_plugin_that_produced_nothing_says_so(monkeypatch):
    plugin = type("P", (), {"name": "megnet"})()
    monkeypatch.setattr("meg_qc.plugins.registry.reference_providers", lambda: [plugin])
    base = pd.DataFrame({"ecg_signal_source": ["recorded"], "plugin_references": [""]})
    assert "produced no reference here" in rs.contribution_html(base, ("ecg_signal_source",))


def test_a_recordings_plugin_references_come_from_its_descs():
    refs = rs.plugin_references_in(["ECGchannel", "ECGs", "ECGchannelmegnet", "EOGsmegnet"],
                                   lambda desc: "MEGnet")
    assert refs == {"megnet": "MEGnet"}
    assert rs.parse_plugin_references(rs.format_plugin_references(refs)) == refs


def test_a_per_channel_table_takes_the_name_of_its_reference(tmp_path, found_file):
    """desc-ECGs<plugin> has no name column: without the plugin installed its
    figures went to a second tab named after the plugin's id."""
    ref = tmp_path / "sub-01_task-x_desc-ECGchannelzq_meg.tsv"
    pd.DataFrame({"zq_ECG": [1.0], "signal_source": ["zq"],
                  "signal_source_label": ["ZedQ"]}).to_csv(ref, sep="\t", index=False)
    per_channel = tmp_path / "sub-01_task-x_desc-ECGszq_meg.tsv"
    per_channel.write_text("name\tcorr\nA\t0.5\n")
    assert rs.source_label("zq", found_file(per_channel)) == "ZedQ"


@pytest.mark.parametrize("value, key", [
    ("correlation_recorded", "recorded"), ("mean_threshold", "recorded"),
    ("reconstructed-bad", "mne_reconstructed"), ("correlation_reconstructed", "mne_reconstructed"),
    ("correlation_megnet", "megnet"), ("n/a", "")])
def test_old_method_names_are_the_calculations_own_sources(value, key):
    """Outputs before 2026-07 recorded the method; they are not plugins."""
    assert rs.source_key(value) == key
    assert (rs.plugin_source_of_value(value) is not None) == (key not in ("", "recorded", "mne_reconstructed"))


def test_a_source_is_named_by_its_installed_plugin_and_a_reconstruction_by_mne(monkeypatch):
    """A plugin source no table names takes the installed plugin's label (or its own name when the registry cannot
    be read); MNE's reconstruction and an empty table are said as such."""
    rs._KNOWN_LABELS.pop("someplugin", None)
    plugin = type("P", (), {"label": "Some Plugin"})()
    monkeypatch.setattr("meg_qc.plugins.registry.find", lambda name: plugin if name == "someplugin" else None)
    assert rs.source_label("someplugin") == "Some Plugin"
    assert rs.label_for("otherplugin") == "otherplugin"
    monkeypatch.setattr("meg_qc.plugins.registry.find", lambda name: 1 / 0)
    assert rs.source_label("someplugin") == "someplugin"
    assert rs.describe_source("mne_reconstructed") == "MNE reconstruction"
    rs.remember_label("someplugin", "Some Plugin")
    assert rs.describe_source("someplugin", short=True) == "Some Plugin synthetic"
    assert rs.contribution_html(pd.DataFrame(), ("ecg_signal_source",)) == ""
