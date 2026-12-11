"""Headless GUI tests (offscreen). Cover construction, the profile-mode controls,
and the settings-dialog gray-out system."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _clean_run_settings(qapp):
    """Start every test from default parallel (run/) settings. The store is the
    session's own (MEEGQC_SETTINGS_DIR, set in conftest.py), never the user's."""
    from meg_qc.miscellaneous.GUI.settings_store import settings_store
    s = settings_store("MEEGqc")
    s.remove("run")
    s.sync()
    yield
    s.remove("run")
    s.sync()


def test_tests_never_touch_the_users_preferences(qapp):
    """Every GUI store points into the session's folder, on every OS."""
    from meg_qc.miscellaneous.GUI.settings_store import settings_store
    folder = os.path.realpath(os.environ["MEEGQC_SETTINGS_DIR"])
    for app in ("MEEGqc", "MEEGqc_Viewer", "MEGqc", "MEGqc_Viewer"):
        path = os.path.realpath(settings_store(app).fileName())
        assert path.startswith(folder), path


@pytest.fixture
def main_window(qapp):
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    w = MainWindow()
    yield w
    w.close()


def test_window_constructs(main_window):
    assert main_window.isVisible() in (True, False)  # constructed without raising


def test_analysis_mode_options_are_canonical(main_window):
    cmb = main_window.cmb_analysis_mode
    data = [cmb.itemData(i) for i in range(cmb.count())]
    assert data == ["non-profile", "new-profile", "reuse-profile", "latest-profile"]


def test_non_profile_disables_profile_controls(main_window):
    w = main_window
    w._set_analysis_mode("non-profile")
    assert not w.edit_analysis_id.isEnabled()
    assert not w.btn_load_profiles.isEnabled()
    assert not w.btn_refresh_profiles.isEnabled()

    w._set_analysis_mode("reuse-profile")
    assert w.edit_analysis_id.isEnabled()
    assert w.btn_load_profiles.isEnabled()
    assert w.btn_refresh_profiles.isEnabled()


def test_collect_returns_canonical_mode(main_window):
    main_window._set_analysis_mode("new-profile")
    mode, analysis_id, cfg_policy, sub_policy = main_window._collect_analysis_profile_settings()
    assert mode == "new-profile"
    assert cfg_policy in ("provided", "latest_saved", "stop")
    assert sub_policy in ("skip", "rerun", "stop")


@pytest.fixture
def settings_dialog(qapp):
    import os.path as p
    import meg_qc
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    ini = p.join(p.dirname(meg_qc.__file__), "settings", "settings.ini")
    dlg = SettingsEditorDialog(ini, ini, "test")
    yield dlg
    dlg.close()


def test_ok_without_edits_keeps_every_number_as_written(settings_dialog):
    """The decimal boxes show 3 decimals; 1e-12 and 0.0001 were saved as 0."""
    import configparser
    original = configparser.ConfigParser()
    original.optionxform = str
    original.read(settings_dialog.defaults_path)
    saved = settings_dialog.to_config()
    changed = []
    for section in saved.sections():
        for key, value in saved[section].items():
            if section not in original or key not in original[section]:
                continue
            try:
                before = float(original[section][key])
            except ValueError:
                continue
            if float(value) != before:
                changed.append(f"[{section}] {key}: {original[section][key]} -> {value}")
    assert not changed, changed
    assert saved["GlobalQualityIndex"]["muscle_end"] == "0.0001"


def test_a_tiny_value_is_edited_as_written(settings_dialog):
    widget, kind = settings_dialog.widgets[("PTP_manual", "ptp_top_limit")]
    assert kind == "exact_float" and widget.text() == "1e-12"
    widget.setText("2.5e-13")
    assert settings_dialog.to_config()["PTP_manual"]["ptp_top_limit"] == "2.5e-13"
    widget.setText("1e-")              # half typed: the value it had is kept
    assert settings_dialog.to_config()["PTP_manual"]["ptp_top_limit"] == "1e-12"


def test_the_slope_and_correlation_settings_are_edited_with_their_descriptions(settings_dialog):
    """M3.4's settings: the aperiodic slope's method chosen from a list, its
    range, resolution and poor-fit limit and the correlation threshold as
    decimals, each with its settings.ini description on hover."""
    dlg = settings_dialog
    widget, kind = dlg.widgets[("PSD", "slope_method")]
    assert kind == "enum" and [widget.itemText(i) for i in range(widget.count())] == ["linear", "specparam"]
    assert widget.currentText() == "linear"
    for section, key, value in (("PSD", "slope_freq_min", 0.5), ("PSD", "slope_freq_max", 40.0),
                                ("PSD", "slope_step_size", 0.25), ("PSD", "slope_poor_r_squared", 0.5),
                                ("GlobalQualityIndex", "correlation_threshold", 0.8)):
        box, box_kind = dlg.widgets[(section, key)]
        assert box_kind == "float" and box.value() == value, key
        assert box.toolTip().startswith(f"{key} (float) - "), key
        assert dlg.labels[(section, key)].toolTip() == box.toolTip()
    widget.setCurrentText("specparam")
    dlg.widgets[("GlobalQualityIndex", "correlation_threshold")][0].setValue(0.7)
    saved = dlg.to_config()
    assert saved["PSD"]["slope_method"] == "specparam"
    assert saved["GlobalQualityIndex"]["correlation_threshold"] == "0.7"


def test_the_montage_list_offers_the_names_mne_recommends(settings_dialog):
    """[EEG] montage: auto and MNE's names, none MNE renamed (standard_1020,
    standard_1005; standard_1010 was never one of MNE's montages), each one
    MNE builds without a warning."""
    import warnings
    import mne
    from mne.channels import montage as mne_montage
    from meg_qc.miscellaneous.GUI import megqcGUI as G

    widget, kind = settings_dialog.widgets[("EEG", "montage")]
    offered = [widget.itemText(i) for i in range(widget.count())]
    assert kind == "enum" and offered == ["auto", *G._MONTAGES] and widget.currentText() == "auto"
    assert not {"standard_1020", "standard_1010", "standard_1005"} & set(offered)
    assert set(G._MONTAGES) <= set(mne.channels.get_builtin_montages())
    for name in G._MONTAGES:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mne.channels.make_standard_montage(name)
    # The names MNE renamed are MNE's own list.
    assert G._RENAMED_MONTAGES == mne_montage._DEPRECATED_STANDARD_MONTAGES


@pytest.mark.parametrize("stored, shown", [
    ("standard_1020", "colin27_1020"), ("standard_1005", "colin27_1005"),   # renamed: as MNE reads them
    ("biosemi128", "biosemi128"),
    ("easycap-M1", "easycap-M1"),          # one MNE knows and the list does not offer: kept
    ("standard_1010", "standard_1010"),    # never one of MNE's: kept as written (the calculation says it fails)
])
def test_a_stored_montage_is_shown_and_saved_as_mne_reads_it(qapp, tmp_path, stored, shown):
    import configparser
    import os.path as p
    import meg_qc
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    defaults = p.join(p.dirname(meg_qc.__file__), "settings", "settings.ini")
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read(defaults)
    cfg["EEG"]["montage"] = stored
    source = tmp_path / "settings.ini"
    with open(source, "w") as fh:
        cfg.write(fh)
    dlg = SettingsEditorDialog(str(source), defaults, "test")
    try:
        widget, _kind = dlg.widgets[("EEG", "montage")]
        assert widget.currentText() == shown
        assert [widget.itemText(i) for i in range(widget.count())].count(shown) == 1
        assert dlg.to_config()["EEG"]["montage"] == shown
    finally:
        dlg.close()


def test_the_eeg_reference_choices_and_typed_channel_names(settings_dialog):
    """[EEG] reference_method: the eight options (seven words, or channel
    names typed), bipolar_pairs its sets or pairs typed; the new keys shown
    with their descriptions (3.3c2n)."""
    from meg_qc.calculation.eeg_reference import METHODS, PAIR_SETS

    dlg = settings_dialog
    widget, kind = dlg.widgets[("EEG", "reference_method")]
    assert kind == "enum" and widget.isEditable()
    assert [widget.itemText(i) for i in range(widget.count())] == list(METHODS)
    assert widget.currentText() == "average"
    assert widget.toolTip().startswith("reference_method (str) - ")
    widget.setCurrentText("M1, M2")                        # typed, as for the montage a value not offered
    assert dlg.to_config()["EEG"]["reference_method"] == "M1, M2"
    pairs, pairs_kind = dlg.widgets[("EEG", "bipolar_pairs")]
    assert pairs_kind == "enum" and pairs.isEditable()
    assert [pairs.itemText(i) for i in range(pairs.count())] == list(PAIR_SETS)
    pairs.setCurrentText("Fp1-F7, F7-T7")
    assert dlg.to_config()["EEG"]["bipolar_pairs"] == "Fp1-F7, F7-T7"
    box, box_kind = dlg.widgets[("EEG", "robust_correlation_threshold")]
    assert box_kind == "float" and box.value() == 0.4 and "PREP's default: 0.4" in box.toolTip()
    flat, flat_kind = dlg.widgets[("EEG", "robust_flat_threshold")]
    assert flat_kind == "exact_float" and flat.text() == "1e-15"


@pytest.mark.parametrize("stored, shown", [("rest", "REST"), ("Average", "average"), ("Cz", "Cz")])
def test_a_stored_reference_is_shown_as_meegqc_reads_it(qapp, tmp_path, stored, shown):
    import configparser
    import os.path as p
    import meg_qc
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    defaults = p.join(p.dirname(meg_qc.__file__), "settings", "settings.ini")
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read(defaults)
    cfg["EEG"]["reference_method"] = stored
    source = tmp_path / "settings.ini"
    with open(source, "w") as fh:
        cfg.write(fh)
    dlg = SettingsEditorDialog(str(source), defaults, "test")
    try:
        widget, _kind = dlg.widgets[("EEG", "reference_method")]
        assert widget.currentText() == shown
        assert dlg.to_config()["EEG"]["reference_method"] == shown
    finally:
        dlg.close()


def test_the_drift_settings_are_gated_by_their_switch(settings_dialog, qapp):
    dlg = settings_dialog
    freq, kind = dlg.widgets[("Drift", "freq_max")]
    assert kind == "float" and freq.value() == 0.1
    assert dlg.widgets[("Filtering", "l_freq")][0].value() == 0.1
    drift = dlg.widgets[("GENERAL", "Drift")][0]
    assert drift.isChecked() and dlg.section_boxes["Drift"].isEnabled()
    drift.setChecked(False)
    qapp.processEvents()
    assert not dlg.section_boxes["Drift"].isEnabled()


def test_the_projectors_and_chpi_switches_with_their_descriptions(settings_dialog, qapp):
    """Step C: [GENERAL] apply_projectors (off) and [Filtering] remove_chpi
    (on), each a checkbox with its description; remove_chpi grays out with
    apply_filtering (the coils' sines are removed from filtered copies only),
    apply_projectors does not."""
    dlg = settings_dialog
    projectors, kind = dlg.widgets[("GENERAL", "apply_projectors")]
    assert kind == "bool" and not projectors.isChecked()
    assert projectors.toolTip().startswith("apply_projectors (bool) - The projectors (SSP)")
    chpi, chpi_kind = dlg.widgets[("Filtering", "remove_chpi")]
    assert chpi_kind == "bool" and chpi.isChecked() and chpi.isEnabled()
    assert "filter_chpi" in chpi.toolTip()
    dlg.widgets[("Filtering", "apply_filtering")][0].setChecked(False)
    qapp.processEvents()
    assert not chpi.isEnabled() and not dlg.labels[("Filtering", "remove_chpi")].isEnabled()
    assert projectors.isEnabled()
    projectors.setChecked(True)
    assert dlg.to_config()["GENERAL"]["apply_projectors"] == "True"


def test_the_gqi2_settings_are_edited_with_their_descriptions(settings_dialog):
    """M4a: [GlobalQualityIndex]'s GQI 2 settings: version and missing, each
    family's weight, each measure's two anchors (blank: the standard ones,
    edited as text so they can stay blank), the family measures' own
    settings; each with its settings.ini description on hover."""
    from meg_qc.calculation.gqi2.definitions import FAMILIES, MEASURE_SETTINGS, MEASURES
    dlg = settings_dialog
    version, kind = dlg.widgets[("GlobalQualityIndex", "version")]
    assert kind == "int" and version.value() == 1
    assert version.toolTip().startswith("version (int) - Which GQI the reports show as the GQI")
    assert dlg.widgets[("GlobalQualityIndex", "missing")][0].text() == "typical"
    for family in FAMILIES:
        box, _ = dlg.widgets[("GlobalQualityIndex", f"weight_{family}")]
        assert box.value() == 1 and box.toolTip().startswith(f"weight_{family} (float) - ")
    for measure in MEASURES:
        for end in ("good", "bad"):
            field, field_kind = dlg.widgets[("GlobalQualityIndex", f"{end}_{measure}")]
            assert field_kind == "text" and field.text() == ""
            assert field.toolTip().startswith(f"{end}_{measure} (float) - "), (end, measure)
    for key in MEASURE_SETTINGS:
        assert dlg.widgets[("GlobalQualityIndex", key)][0].toolTip().startswith(f"{key} (float) - "), key
    dlg.widgets[("GlobalQualityIndex", "bad_segments")][0].setText("25")
    version.setValue(2)
    saved = dlg.to_config()["GlobalQualityIndex"]
    assert saved["bad_segments"] == "25" and saved["version"] == "2" and saved["good_segments"] == ""


def test_metric_switch_grays_whole_section(settings_dialog, qapp):
    """Turning a [GENERAL] metric off grays that metric's whole section box."""
    dlg = settings_dialog
    std = dlg.widgets[("GENERAL", "STD")][0]
    std.setChecked(False)
    qapp.processEvents()
    assert not dlg.section_boxes["STD"].isEnabled()
    std.setChecked(True)
    qapp.processEvents()
    assert dlg.section_boxes["STD"].isEnabled()
    # Head defaults to False -> its section is grayed on open.
    assert not dlg.section_boxes["Head_movement"].isEnabled()


def test_compute_gqi_grays_rows_but_keeps_switch(settings_dialog, qapp):
    """compute_gqi=off grays the other GQI rows (widget + label) but the switch stays live."""
    dlg = settings_dialog
    gqi = dlg.widgets[("GlobalQualityIndex", "compute_gqi")][0]
    others = [k for (s, k) in dlg.widgets if s == "GlobalQualityIndex" and k != "compute_gqi"]
    gqi.setChecked(False)
    qapp.processEvents()
    assert gqi.isEnabled()
    for k in others:
        assert not dlg.widgets[("GlobalQualityIndex", k)][0].isEnabled()
        assert not dlg.labels[("GlobalQualityIndex", k)].isEnabled()


def test_njobs_default_is_safe_and_all_cores_toggles(main_window, qapp):
    """Calc/plot jobs default to 1 (not -1); the 'All cores' checkbox sets -1
    and restores the previous value when unticked."""
    w = main_window
    assert w.jobs.value() == 1
    assert w.plot_jobs.value() == 1
    assert not w.chk_all_cores.isChecked()

    # Use a value within the CPU-capped range: the spinbox max is os.cpu_count()
    # (few cores on CI runners), so a hard-coded 4 would clamp to the maximum.
    n = w.jobs.maximum()
    w.jobs.setValue(n)
    qapp.processEvents()
    w.chk_all_cores.setChecked(True)
    qapp.processEvents()
    assert w.jobs.value() == -1 and not w.jobs.isEnabled()
    w.chk_all_cores.setChecked(False)
    qapp.processEvents()
    assert w.jobs.value() == n and w.jobs.isEnabled()

    w.chk_plot_all_cores.setChecked(True)
    qapp.processEvents()
    assert w.plot_jobs.value() == -1 and not w.plot_jobs.isEnabled()
    w.chk_plot_all_cores.setChecked(False)
    qapp.processEvents()
    assert w.plot_jobs.value() == 1 and w.plot_jobs.isEnabled()


def test_reset_parallel_defaults_and_persistence(qapp):
    """Reset-defaults restores 1 core; the parallel settings persist across a
    fresh window."""
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    w = MainWindow()
    try:
        # Value within the CPU-capped range (spinbox max is os.cpu_count()).
        n = w.jobs.maximum()
        w.jobs.setValue(n)
        w.chk_plot_all_cores.setChecked(True)
        qapp.processEvents()
        w2 = MainWindow()  # restores from QSettings
        try:
            assert w2.jobs.value() == n
            assert w2.chk_plot_all_cores.isChecked() and w2.plot_jobs.value() == -1
            w2._reset_parallel_defaults()
            qapp.processEvents()
            assert w2.jobs.value() == 1 and not w2.chk_all_cores.isChecked()
            assert w2.plot_jobs.value() == 1 and not w2.chk_plot_all_cores.isChecked()
        finally:
            w2.close()
    finally:
        w.close()


def test_grayout_dims_label_not_just_field(settings_dialog, qapp):
    """The label dims alongside the field (the color fix)."""
    dlg = settings_dialog
    cmb = dlg.widgets[("Epoching", "epoching_strategy")][0]
    cmb.setCurrentText("fixed")
    qapp.processEvents()
    assert not dlg.widgets[("Epoching", "event_dur")][0].isEnabled()
    assert not dlg.labels[("Epoching", "event_dur")].isEnabled()
    assert dlg.widgets[("Epoching", "fixed_epoch_duration")][0].isEnabled()
    cmb.setCurrentText("events")
    qapp.processEvents()
    assert dlg.widgets[("Epoching", "event_dur")][0].isEnabled()
    assert not dlg.widgets[("Epoching", "fixed_epoch_duration")][0].isEnabled()


def test_every_setting_name_is_shown_whole(settings_dialog, qapp):
    """Long names (min_distance_between_different_muscle_events) were cut off
    by the section boxes; they now break after an underscore instead. A box
    could also be squeezed below what its form needs, which with Windows'
    Segoe UI cut allowed_range_of_peaks_stds: the dialog now opens wide enough
    for every column, and a narrower window scrolls sideways instead."""
    from PyQt6.QtWidgets import QScrollArea
    dlg = settings_dialog
    dlg.show()
    qapp.processEvents()
    assert not dlg.findChild(QScrollArea).horizontalScrollBar().isVisible()
    for width in (dlg.width(), 700):
        dlg.resize(width, 760)
        qapp.processEvents()
        cut = [k for k, lab in dlg.labels.items()
               if lab.width() < lab.sizeHint().width()
               or lab.height() < lab.sizeHint().height()]
        assert cut == [], width
    name = dlg.labels[("Muscle", "min_distance_between_different_muscle_events")]
    assert "\n" in name.text()
    assert name.text().replace("\n", "") == "min_distance_between_different_muscle_events"
    assert "\n" not in dlg.labels[("Epoching", "event_dur")].text()


def _editor_with(qapp, tmp_path, values):
    """The settings editor of a settings file with ``values`` ({(section, key): text}) over the package's."""
    import configparser
    import os.path as p
    import meg_qc
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    defaults = p.join(p.dirname(meg_qc.__file__), "settings", "settings.ini")
    cfg = configparser.ConfigParser()
    cfg.optionxform = str
    cfg.read(defaults)
    for (section, key), text in values.items():
        cfg[section][key] = text
    source = tmp_path / "settings.ini"
    with open(source, "w") as fh:
        cfg.write(fh)
    return SettingsEditorDialog(str(source), defaults, "test")


def test_a_setting_declared_float_takes_a_decimal_whatever_its_value(qapp, tmp_path):
    """3.3c5 R11 (the user: "the l_freq option in the gui does not let you put decimal"): a whole value of a setting
    the settings file declares float ("l_freq (int or float)", "weight_channels (float)", "height_multiplier(float)")
    got the integer box; each takes a decimal now, an int setting stays an integer box and a blank h_freq (no
    low-pass) is saved blank."""
    dlg = _editor_with(qapp, tmp_path, {("Filtering", "l_freq"): "1", ("GlobalQualityIndex", "weight_channels"): "1",
                                        ("ECG", "height_multiplier"): "1", ("STD", "std_lvl"): "1",
                                        ("Filtering", "h_freq"): ""})
    try:
        for key in (("Filtering", "l_freq"), ("GlobalQualityIndex", "weight_channels"), ("ECG", "height_multiplier")):
            box, kind = dlg.widgets[key]
            assert kind == "float" and box.decimals() == 3, key
            box.setValue(0.1)
            assert dlg.to_config()[key[0]][key[1]] == "0.1", key
        box, kind = dlg.widgets[("STD", "std_lvl")]
        assert kind == "int" and dlg.declared_type(("STD", "std_lvl")) == "int"
        assert dlg.to_config()["STD"]["std_lvl"] == "1"
        assert dlg.widgets[("Filtering", "h_freq")][1] == "text" and dlg.to_config()["Filtering"]["h_freq"] == ""
        assert [k for k, (_w, kind) in dlg.widgets.items() if kind == "int" and "float" in dlg.declared_type(k)] \
            == [], "every setting declared float takes a decimal"
    finally:
        dlg.close()


def test_decimals_use_a_point_whatever_the_system_language(qapp):
    """A German or Spanish system showed 0,900 for settings.ini's 0.9."""
    import os.path as p
    import meg_qc
    from PyQt6.QtCore import QLocale
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    ini = p.join(p.dirname(meg_qc.__file__), "settings", "settings.ini")
    before = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.German, QLocale.Country.Germany))
    try:
        dlg = SettingsEditorDialog(ini, ini, "test")
        try:
            shown = [w.text() for w, kind in dlg.widgets.values() if kind == "float"]
            assert shown and all("," not in t for t in shown), shown
            assert dlg.widgets[("Epoching", "epoch_tmax")][0].text() == "1.000"
        finally:
            dlg.close()
    finally:
        QLocale.setDefault(before)



# ── parallelism ──────────────────────────────────────────────────────────
# The old "Hungry jobs" checkbox is gone: parallelism is per recording, so
# --n_jobs already spreads one subject's runs across workers and there is
# nothing left to opt into.

def test_no_hungry_job_control_remains(main_window):
    assert not hasattr(main_window, "chk_hungry_job")


def test_calc_jobs_control_still_present(main_window):
    """--n_jobs is now the only parallelism control, so it must stay wired."""
    assert hasattr(main_window, "jobs")
    assert main_window.jobs.value() >= 1


# ── memory guard ─────────────────────────────────────────────────────────
# On by default, can be switched off, and how permissive it is comes from a
# level (Cautious / Balanced / Permissive) or three numbers; editing a number
# makes the level Custom. Both Run buttons pass the settings to the run.

def test_memory_guard_defaults_to_on_and_balanced(main_window):
    from meg_qc.calculation.resource_budget import level_values
    w = main_window
    assert w.chk_mem_guard.isChecked()
    assert w.mem_level.currentData() == "balanced"
    fraction, reserve, expansion = level_values("balanced")
    assert w.mem_fraction.value() == round(fraction * 100)
    assert w.mem_reserve.value() == pytest.approx(reserve)
    assert w.mem_expansion.value() == pytest.approx(expansion)
    assert w.mem_status.text().startswith("Now:")


def test_each_recording_needs_a_multiple_of_its_data_in_memory(main_window):
    """The expansion is a multiple of a recording's data in memory, above what
    every worker holds, as the guard computes it (3.4b; it was the file's size)."""
    from meg_qc.calculation.resource_budget import WORKER_GB
    w = main_window
    assert w.mem_expansion.suffix() == " × its data in memory"
    tip = w.mem_expansion.toolTip()
    assert f"{WORKER_GB:g} GB every worker needs" in tip and "8 bytes per sample" in tip and "file size" not in tip


def test_choosing_a_level_fills_in_its_numbers(main_window, qapp):
    from meg_qc.calculation.resource_budget import level_values
    w = main_window
    w.mem_level.setCurrentIndex(w.mem_level.findData("cautious"))
    qapp.processEvents()
    fraction, reserve, expansion = level_values("cautious")
    assert (w.mem_fraction.value(), w.mem_reserve.value(), w.mem_expansion.value()) == (
        round(fraction * 100), pytest.approx(reserve), pytest.approx(expansion))


def test_editing_a_number_makes_it_custom_and_back(main_window, qapp):
    w = main_window
    w.mem_fraction.setValue(70)
    qapp.processEvents()
    assert w.mem_level.currentData() == "custom"
    w.mem_fraction.setValue(50)
    qapp.processEvents()   # balanced's numbers again
    assert w.mem_level.currentData() == "balanced"


def test_switching_the_guard_off_grays_its_controls(main_window, qapp):
    w = main_window
    w.chk_mem_guard.setChecked(False)
    qapp.processEvents()
    for widget in (w.mem_level, w.mem_fraction, w.mem_reserve, w.mem_expansion):
        assert not widget.isEnabled()
    assert w.mem_status.text().startswith("Off:")
    w.chk_mem_guard.setChecked(True)
    qapp.processEvents()
    assert w.mem_level.isEnabled() and w.mem_status.text().startswith("Now:")


def test_memory_guard_settings_persist(qapp):
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    w = MainWindow()
    try:
        w.mem_reserve.setValue(1.5)
        w.mem_expansion.setValue(7.0)
        w.chk_mem_guard.setChecked(False)
        qapp.processEvents()
        w2 = MainWindow()
        try:
            assert not w2.chk_mem_guard.isChecked()
            assert w2.mem_level.currentData() == "custom"
            assert w2.mem_reserve.value() == pytest.approx(1.5)
            assert w2.mem_expansion.value() == pytest.approx(7.0)
            w2._reset_parallel_defaults()
            qapp.processEvents()
            assert w2.chk_mem_guard.isChecked()
            assert w2.mem_level.currentData() == "balanced"
        finally:
            w2.close()
    finally:
        w.close()


def test_a_saved_level_follows_the_machine(qapp, monkeypatch):
    """A named level is stored by name, so its reserve is recomputed where the
    GUI starts (a 64 GB machine keeps 8 GB free under Balanced, not 4)."""
    import meg_qc.calculation.resource_budget as rb
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    w = MainWindow()
    try:
        w.mem_level.setCurrentIndex(w.mem_level.findData("balanced"))
        qapp.processEvents()
        w._persist_parallel_options()
    finally:
        w.close()
    monkeypatch.setattr(rb, "memory_total_bytes", lambda: 64 * 1024 ** 3)
    w2 = MainWindow()
    try:
        assert w2.mem_level.currentData() == "balanced"
        assert w2.mem_reserve.value() == pytest.approx(8.0)
    finally:
        w2.close()


@pytest.mark.parametrize("button", ["start_calc", "start_all"])
def test_run_buttons_send_the_guard_settings(main_window, qapp, monkeypatch, button):
    """What the Run button hands to the worker process, without starting it."""
    import json
    from meg_qc.miscellaneous.GUI import megqcGUI
    sent = []
    monkeypatch.setattr(megqcGUI.Worker, "start",
                        lambda self: sent.append(json.loads(self._build_payload())))
    w = main_window
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: ["/data/ds"])
    w.jobs.setValue(min(4, w.jobs.maximum()))
    w.mem_level.setCurrentIndex(w.mem_level.findData("permissive"))
    w.mem_expansion.setValue(5.0)
    w.chk_mem_guard.setChecked(False)
    qapp.processEvents()
    getattr(w, button)()
    assert len(sent) == 1
    guard = {k: sent[0]["kwargs"][k] for k in
             ("memory_guard", "mem_fraction", "mem_reserve_gb", "assume_expansion")}
    assert guard == {"memory_guard": False, "mem_fraction": 0.8,
                     "mem_reserve_gb": w.mem_reserve.value(), "assume_expansion": 5.0}
    w.workers.clear()


# ── output layout (PR #144) ──────────────────────────────────────────────
# The literal layout needs an output folder, so the choice is only active when
# one is set, and every Run action passes it on.

def test_output_layout_needs_an_output_folder(main_window, qapp):
    w = main_window
    assert not w.output_layout.isEnabled() and w._output_layout() == "bids"
    w.derivatives_dir.setText("/tmp/meegqc_out")
    qapp.processEvents()
    assert w.output_layout.isEnabled()
    w.output_layout.setCurrentIndex(w.output_layout.findData("literal"))
    assert w._output_layout() == "literal"
    w.derivatives_dir.setText("")
    qapp.processEvents()
    assert not w.output_layout.isEnabled() and w._output_layout() == "bids"


@pytest.mark.parametrize("button", ["start_calc", "start_plot", "start_gqi", "start_all"])
def test_every_run_action_sends_the_output_layout(main_window, qapp, monkeypatch, tmp_path, button):
    import json
    from PyQt6.QtWidgets import QMessageBox
    from meg_qc.miscellaneous.GUI import megqcGUI
    sent, dialogs = [], []
    monkeypatch.setattr(megqcGUI.Worker, "start",
                        lambda self: sent.append(json.loads(self._build_payload())))
    for kind in ("warning", "critical", "information", "question"):
        # A modal box would wait forever offscreen; record it instead.
        monkeypatch.setattr(QMessageBox, kind, lambda *a, _k=kind: (
            dialogs.append((_k, a[1:3])), QMessageBox.StandardButton.Ok)[1])
    w = main_window
    ds = tmp_path / "ds"
    ds.mkdir()
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: [str(ds)])
    w._set_analysis_mode("non-profile")   # plotting a new profile needs an ID
    w.derivatives_dir.setText(str(tmp_path / "out"))
    w.output_layout.setCurrentIndex(w.output_layout.findData("literal"))
    qapp.processEvents()
    getattr(w, button)()
    assert len(sent) == 1, f"{button} did not start a worker; dialogs: {dialogs}"
    assert sent[0]["kwargs"]["output_layout"] == "literal"
    w.workers.clear()


@pytest.mark.parametrize("button", ["start_plot", "start_gqi"])
def test_a_new_profile_without_id_is_explained_with_the_menus_names(
        main_window, qapp, monkeypatch, tmp_path, button):
    from PyQt6.QtWidgets import QMessageBox
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: (
        shown.append(str(a[2])), QMessageBox.StandardButton.Ok)[1])
    w = main_window
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: [str(tmp_path)])
    w._set_analysis_mode("new-profile")
    w.edit_analysis_id.setText("")
    getattr(w, button)()
    assert len(shown) == 1
    labels = {w.cmb_analysis_mode.itemText(i) for i in range(w.cmb_analysis_mode.count())}
    for name in ("New profile", "Reuse profile", "Latest profile", "Non-profile (single run)"):
        assert name in labels and f'"{name}"' in shown[0]
    for old in ("'new'", "'reuse'", "'latest'", "'legacy'"):
        assert old not in shown[0]


def test_the_gui_keeps_dates_readable_whatever_the_system_language(main_window):
    """Qt switches the process to the system locale; MNE then cannot parse an
    English month in a CTF header ("Illegal date: 01-Jan-1925") on a machine
    whose time locale is, say, Spanish. The window puts LC_TIME back to "C"."""
    import locale
    import time
    assert locale.setlocale(locale.LC_TIME) == "C"
    assert time.strptime("01-Jan-1925", "%d-%b-%Y").tm_year == 1925


# ── macOS: the stale-accessibility message ─────────────────────────────────

@pytest.mark.parametrize(("message", "shown"), [
    ("Called attribute on invalid object:  2147484176", False),
    ("Called accessibilityRole on invalid object:  2147484185", False),
    ("Called attribute on a valid object", True),
    ("QWindowsWindow::setGeometry: Unable to set geometry", True),
    ("Some message about an invalid object", True),
])
def test_only_the_stale_accessibility_message_is_dropped(message, shown, capsys):
    """Programs that read windows (screen readers, window or menu-bar
    managers, desktop AI apps) ask Qt about widgets it has already deleted,
    such as a faded tooltip, and Qt prints one line per question. The user's
    terminal filled with them (2026-11-16); every other message must still
    reach it, with Qt's category prefix."""
    from types import SimpleNamespace
    from meg_qc.miscellaneous.GUI import megqcGUI

    megqcGUI._qt_message(None, SimpleNamespace(category="default"), message)
    assert (capsys.readouterr().err == message + "\n") is shown
    megqcGUI._qt_message(None, SimpleNamespace(category="qt.qpa.window"), "geometry")
    assert capsys.readouterr().err == "qt.qpa.window: geometry\n"


def test_the_message_filter_is_installed_on_macos_only(monkeypatch):
    from meg_qc.miscellaneous.GUI import megqcGUI
    import PyQt6.QtCore as qtcore

    installed = []
    monkeypatch.setattr(qtcore, "qInstallMessageHandler", lambda h: installed.append(h))
    monkeypatch.setattr(megqcGUI.sys, "platform", "linux")
    megqcGUI._quiet_stale_accessibility_messages()
    assert installed == []
    monkeypatch.setattr(megqcGUI.sys, "platform", "darwin")
    megqcGUI._quiet_stale_accessibility_messages()
    assert installed == [megqcGUI._qt_message]


def test_head_settings_are_editable_numbers(settings_dialog, qapp):
    """The [Head_movement] thresholds take decimals (2.5 mm), not whole numbers."""
    from PyQt6.QtWidgets import QDoubleSpinBox, QSpinBox
    dlg = settings_dialog
    for key in ("dist_limit_mm", "displacement_threshold_mm", "fd_threshold_mm", "fd_radius_mm",
                "chpi_step", "gof_limit", "min_fit_fraction"):
        assert isinstance(dlg.widgets[("Head_movement", key)][0], QDoubleSpinBox), key
    assert isinstance(dlg.widgets[("Head_movement", "probe_windows")][0], QSpinBox)


def test_megnet_combine_settings_follow_their_switch(qapp, tmp_path, monkeypatch):
    """max_components_per_class and probability_threshold act only with
    combine_components; the editor grays them out without it."""
    import meg_qc
    from pathlib import Path
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    from meg_qc.plugins import megnet
    ini = tmp_path / "settings.ini"
    base = (Path(meg_qc.__file__).parent / "settings" / "settings.ini").read_text(encoding="utf-8")
    ini.write_text(base + "\n" + megnet.plugin().default_settings, encoding="utf-8")
    dlg = SettingsEditorDialog(ini, ini, "test")
    try:
        if ("MEGNET", "combine_components") not in dlg.widgets:
            pytest.skip("the editor shows [MEGNET] only when MEGnet is installed")
        combine = dlg.widgets[("MEGNET", "combine_components")][0]
        assert not combine.isChecked()
        assert not dlg.widgets[("MEGNET", "probability_threshold")][0].isEnabled()
        combine.setChecked(True)
        qapp.processEvents()
        assert dlg.widgets[("MEGNET", "probability_threshold")][0].isEnabled()
        assert dlg.widgets[("MEGNET", "max_components_per_class")][0].isEnabled()
        assert ("MEGNET", "megnet_ecg_class") not in dlg.widgets
    finally:
        dlg.close()


def test_active_tasks_show_their_time_in_the_chosen_format(main_window):
    import time
    from meg_qc import timing
    w = main_window
    w.task_started_at = {"calc": time.time() - 65.2}
    w._refresh_elapsed_label()
    assert w.elapsed_label.text() == "Active tasks: calc 1 min 05 s"       # compact, the default
    timing.use_duration_format("fixed")
    w._refresh_elapsed_label()
    assert w.elapsed_label.text() == "Active tasks: calc 0 d 00 h 01 min 05 s"
    w.task_started_at = {}
    w._refresh_elapsed_label()
    assert w.elapsed_label.text() == "Active tasks: none"


def test_the_gui_settings_choose_how_every_command_writes_durations(main_window, qapp):
    """The choice is the preference every command reads (meg_qc.preferences),
    kept in the session's folder, and the window follows it at once."""
    import time
    from meg_qc import preferences, timing
    from meg_qc.miscellaneous.GUI.megqcGUI import GUISettingsDialog, MainWindow
    w = main_window
    dialog = GUISettingsDialog(w, themes=w.themes, active_theme="Ocean", cpu_count=1, total_gb=1.0,
                               duration_format=timing.current_duration_format())
    try:
        combo = dialog.duration_combo
        assert [combo.itemText(i) for i in range(combo.count())] == ["Compact (6 min 13 s)",
                                                                    "Fixed width (0 d 00 h 06 min 13 s)"]
        assert combo.currentData() == "compact" and combo.toolTip()
        combo.setCurrentIndex(combo.findData("fixed"))
        w._apply_gui_settings(dialog)
    finally:
        dialog.close()
    path = preferences.preferences_path()
    assert os.path.realpath(path).startswith(os.path.realpath(os.environ["MEEGQC_SETTINGS_DIR"]))
    assert timing.chosen_duration_format() == "fixed"          # what a command run in a terminal reads
    w.task_started_at = {"calc": time.time() - 65.2}
    w._refresh_elapsed_label()
    assert w.elapsed_label.text() == "Active tasks: calc 0 d 00 h 01 min 05 s"
    w.task_started_at = {}
    timing.use_duration_format("compact")
    other = MainWindow()                                       # the next start reads it too
    try:
        assert timing.current_duration_format() == "fixed"
    finally:
        other.close()


def test_a_preference_that_names_no_format_is_said_and_durations_stay_compact(qapp):
    from meg_qc import preferences, timing
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    preferences.write("display", "duration_format", "long")
    w = MainWindow()
    try:
        text = w.log_panel.visible_text()
        assert "'long'" in text and "is not a duration format" in text and "compact" in text
        assert timing.current_duration_format() == "compact"
    finally:
        w.close()


def test_a_running_task_does_not_widen_the_window(main_window, qapp):
    """The "Active tasks" label never sets the window's minimum width: it is
    the same idle and with a task running, whatever the task and its time,
    and a window at that width keeps its size."""
    import time
    w = main_window
    w.show()
    qapp.processEvents()
    idle_min = w.minimumSizeHint().width()
    w.resize(idle_min, w.height())
    qapp.processEvents()
    size = w.size()
    for key in ("calc", "plot", "gqi", "all"):
        w._start_task_timer(key)
        try:
            for seconds in (0.0, 373.2, 86399.0):
                w.task_started_at[key] = time.time() - seconds
                w._refresh_elapsed_label()
                qapp.processEvents()
                assert w.minimumSizeHint().width() == idle_min, w.elapsed_label.text()
                assert w.size() == size, w.elapsed_label.text()
        finally:
            w._stop_task_timer(key)
    qapp.processEvents()
    assert w.minimumSizeHint().width() == idle_min


def test_the_active_tasks_text_is_whole_with_room_and_elided_without(main_window, qapp):
    """Whole when the row has room (the window opens with room for the idle
    text), elided at the start when it has not, the whole text on hover."""
    import time
    w = main_window
    label = w.elapsed_label
    w.show()
    qapp.processEvents()
    assert label.shown_text() == "Active tasks: none"
    assert label.toolTip() == "Active tasks: none"

    w.resize(w.minimumSizeHint().width(), w.height())
    w.task_started_at = {"calc": time.time() - 373.2}
    w._refresh_elapsed_label()
    qapp.processEvents()
    text = "Active tasks: calc 6 min 13 s"
    assert label.text() == text and label.toolTip() == text
    assert label.width() < label.sizeHint().width()   # no room at the minimum width
    shown = label.shown_text()
    assert shown.startswith("…") and text.endswith(shown[1:])
    assert label.fontMetrics().horizontalAdvance(shown) <= label.contentsRect().width()

    w.resize(w.width() + label.sizeHint().width(), w.height())
    qapp.processEvents()
    assert label.shown_text() == text
    w.task_started_at = {}
    w._refresh_elapsed_label()


def test_eeg_typed_channels_are_chosen_from_a_list(settings_dialog, qapp):
    """[ECG]/[EOG] eeg_typed_channels: off, suggest (default) or use, never typed."""
    from PyQt6.QtWidgets import QComboBox
    for section in ("ECG", "EOG"):
        combo = settings_dialog.widgets[(section, "eeg_typed_channels")][0]
        assert isinstance(combo, QComboBox), section
        assert [combo.itemText(i) for i in range(combo.count())] == ["off", "suggest", "use"]
        assert combo.currentText() == "suggest"
    # The EOG settings that were never read are not offered any more.
    assert ("EOG", "allowed_range_of_peaks_stds") not in settings_dialog.widgets


# ── file layout (output_format, roadmap 2.5) ─────────────────────────────
# Chosen beside the output folder options, named so that it is not taken for
# the folder placement (output_layout); it is the calculation's choice, which
# the reports and the GQI then follow.

def _form_rows(form):
    from PyQt6.QtWidgets import QFormLayout
    rows = {}
    for row in range(form.rowCount()):
        label = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
        field = form.itemAt(row, QFormLayout.ItemRole.FieldRole)
        if label is not None and field is not None:
            rows[label.widget().text()] = field.widget()
    return rows


def test_the_file_layout_is_chosen_beside_the_output_folder_options(main_window, qapp):
    from PyQt6.QtCore import Qt
    from meg_qc.outputs import LAYOUTS
    w = main_window
    combo = w.output_format
    rows = _form_rows(combo.parentWidget().layout())
    assert rows["File layout:"] is combo and rows["Folder placement:"] is w.output_layout
    assert "Derivatives output:" in rows, "in the output folder's section"
    assert [combo.itemData(i) for i in range(combo.count())] == list(LAYOUTS) == ["meegqc", "bids"]
    assert [combo.itemText(i) for i in range(combo.count())] == ["MEEGqc (default)", "BIDS"]
    assert combo.currentData() == "meegqc" and w._output_format() == "meegqc"
    # One sentence on what each is, and on what the choice does.
    for i in range(combo.count()):
        tip = combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
        assert tip and tip.endswith(".") and tip.count(". ") == 0, tip
    assert "output_format" in combo.toolTip() and "never written in the other" in combo.toolTip()
    label = combo.parentWidget().layout().labelForField(combo)
    assert label.toolTip() == combo.toolTip()
    # Whether or not an output folder is set (unlike the folder placement).
    assert combo.isEnabled() and not w.output_layout.isEnabled()


@pytest.mark.parametrize("button", ["start_calc", "start_all"])
def test_choosing_bids_reaches_the_run_and_its_settings(main_window, qapp, monkeypatch, tmp_path, button):
    """What the Run button hands to the worker process, then that very call
    run here: the analysis is the BIDS layout's, and the settings snapshot
    the run keeps says so (the GUI's settings file says meegqc)."""
    import json
    from meg_qc.miscellaneous.GUI import megqcGUI
    from meg_qc.outputs import analysis_for, held, scan, select
    sent = []
    monkeypatch.setattr(megqcGUI.Worker, "start", lambda self: sent.append(
        (self.func, json.loads(self._build_payload()))))
    ds = tmp_path / "ds"
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.9.0"}')
    (ds / "sub-01" / "meg" / "sub-01_task-rest_meg.fif").write_bytes(b"not a FIF file" * 100)
    w = main_window
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: [str(ds)])
    w._set_analysis_mode("non-profile")
    getattr(w, button)()
    assert sent[-1][1]["kwargs"]["output_format"] == "meegqc"
    w.workers.clear()
    w.output_format.setCurrentIndex(w.output_format.findData("bids"))
    qapp.processEvents()
    getattr(w, button)()
    w.workers.clear()
    func, payload = sent[-1]
    assert payload["kwargs"]["output_format"] == "bids"
    if button == "start_all":
        return  # the same keyword; the calculation's path is the one below
    func(*payload["args"], **payload["kwargs"])
    assert held(ds / "derivatives" / "MEEGqc").layouts == {"bids"}
    (snapshot,) = select(scan(analysis_for(ds)), "used_settings")
    assert "\noutput_format = bids\n" in snapshot.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("button", ["start_plot", "start_gqi"])
def test_the_reports_and_the_gqi_follow_the_analysis_s_layout(main_window, qapp, monkeypatch, tmp_path, button):
    import json
    from meg_qc.miscellaneous.GUI import megqcGUI
    sent = []
    monkeypatch.setattr(megqcGUI.Worker, "start", lambda self: sent.append(json.loads(self._build_payload())))
    w = main_window
    ds = tmp_path / "ds"
    ds.mkdir()
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: [str(ds)])
    w._set_analysis_mode("non-profile")
    w.output_format.setCurrentIndex(w.output_format.findData("bids"))
    getattr(w, button)()
    assert len(sent) == 1 and "output_format" not in sent[0]["kwargs"]
    w.workers.clear()


def test_the_settings_editor_leaves_the_file_layout_to_the_window(qapp, tmp_path):
    """One control per choice: the editor does not show output_format, and
    keeps the file's value when it saves."""
    import configparser
    import meg_qc
    from meg_qc.miscellaneous.GUI.megqcGUI import SettingsEditorDialog
    defaults = Path(meg_qc.__file__).parent / "settings" / "settings.ini"
    source = tmp_path / "settings.ini"
    source.write_text(defaults.read_text(encoding="utf-8").replace("output_format = meegqc", "output_format = bids"),
                      encoding="utf-8")
    dialog = SettingsEditorDialog(source, defaults, "test")
    try:
        assert ("GENERAL", "output_format") not in dialog.widgets
        assert ("GENERAL", "data_crop_tmax") in dialog.widgets
        dialog._write_to_source()
    finally:
        dialog.close()
    saved = configparser.ConfigParser()
    saved.read(source)
    assert saved["GENERAL"]["output_format"] == "bids"


def test_no_gui_path_writes_outside_the_settings_dir_when_it_is_set(qapp, monkeypatch, tmp_path):
    """The runtime copies of the settings went to the user's configuration
    folder even in a test or scratch session (_runtime_config_dir ignored
    MEEGQC_SETTINGS_DIR), and the Linux folder move could touch ~/.config."""
    from PyQt6.QtCore import QStandardPaths
    from meg_qc.miscellaneous.GUI import megqcGUI
    from meg_qc import timing
    home, appconfig = tmp_path / "home", tmp_path / "appconfig"
    (home / ".config" / "MEGqc").mkdir(parents=True)          # a legacy folder to (not) move
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(megqcGUI.Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(QStandardPaths, "writableLocation", staticmethod(lambda *a: str(appconfig)))
    folder = Path(os.environ["MEEGQC_SETTINGS_DIR"])
    assert megqcGUI._runtime_config_dir() == folder / "runtime_configs"
    megqcGUI._migrate_legacy_megqc_state()
    w = megqcGUI.MainWindow()
    try:
        for path in (w._runtime_global_settings_path(), w._runtime_dataset_settings_path(str(tmp_path / "ds"))):
            w._ensure_runtime_settings_copy(path)
            dialog = megqcGUI.SettingsEditorDialog(path, w.default_settings_path, "test")
            dialog._write_to_source()
            dialog.close()
            assert path.parent == folder / "runtime_configs" and path.is_file()
        w._persist_parallel_options()
        w.apply_theme(next(iter(w.themes)))
        timing.save_duration_format("fixed")
    finally:
        w.close()
    assert sorted(p.relative_to(home).as_posix() for p in home.rglob("*")) == [".config", ".config/MEGqc"]
    assert not appconfig.exists()


def test_the_three_reports_of_decision_16_and_what_each_allows(main_window, qapp, monkeypatch):
    """3.3c3: the plotting tab's choices are the three reports (QA and QC in one at every level), named as the
    command line's flags; the dataset report of one dataset offers the GQI attempt, the table it opens on and the
    report path; the multi-dataset report needs two datasets; the parts tree shows the branches of the reports
    chosen."""
    from meg_qc.report.modes import LABELS
    w = main_window
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: ["/data/ds1"])
    assert [c.text() for c in (w.chk_subject_report, w.chk_dataset_report, w.chk_multi_report)] == list(
        LABELS.values())
    w._clear_plot_modes()
    w.chk_dataset_report.setChecked(True)
    w._update_plot_form_state()
    assert w.plot_input_tsv.isEnabled() and w.plot_attempt.isEnabled() and w.plot_output_report.isEnabled()
    tree = w.report_options_group
    assert [lv for lv, item in tree.levels.items() if not item.isHidden()] == ["dataset"]
    w.chk_subject_report.setChecked(True)
    w._update_plot_form_state()
    assert not w.plot_output_report.isEnabled() and w.plot_input_tsv.isEnabled()
    assert not w.chk_multi_report.isEnabled(), "one dataset: no multi-dataset report"
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: ["/data/ds1", "/data/ds2"])
    w._update_plot_form_state()
    assert w.chk_multi_report.isEnabled()
    w._clear_plot_modes()
    w._update_plot_form_state()
    assert not w.plot_input_tsv.isEnabled() and not w.plot_attempt.isEnabled()
    shown = [lv for lv, item in tree.levels.items() if not item.isHidden()]
    assert shown == ["subject"], "none chosen: the subject reports, as the command line builds them"

def _plot_run(w, monkeypatch, tmp_path, n=2):
    """``n`` dataset folders for ``w`` and the plotting runs it starts (their worker payloads)."""
    import json
    from meg_qc.miscellaneous.GUI import megqcGUI
    sent = []
    monkeypatch.setattr(megqcGUI.Worker, "start", lambda self: sent.append(json.loads(self._build_payload())))
    paths = []
    for i in range(n):
        (tmp_path / f"ds{i}").mkdir()
        paths.append(str(tmp_path / f"ds{i}"))
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: paths)
    w._set_analysis_mode("non-profile")
    return paths, sent


def test_a_multi_dataset_report_without_its_dataset_reports_asks_about_them_once(main_window, qapp, monkeypatch,
                                                                                tmp_path):
    """3.3c3 (D): the multi-dataset report alone: the dataset reports it links to are found and asked about once
    (missing_reports.ask_then), and the run builds them or not as answered; with the dataset reports chosen too the
    run starts at once and builds them."""
    from meg_qc.miscellaneous.GUI import megqcGUI
    w = main_window
    paths, sent = _plot_run(w, monkeypatch, tmp_path)
    asked = []
    monkeypatch.setattr(megqcGUI.missing_reports, "ask_then",
                        lambda parent, ds, deriv, layout, profile, start: (asked.append((ds, profile)), start(False)))
    w._set_plot_modes(False, False, True)
    w.start_plot()
    assert asked == [(paths, ("non-profile", None))]
    # run_plotting_dispatch's arguments: ..., subject, dataset, multi, all_reports, build_dataset_reports, mode, id
    assert sent[-1]["args"][6:11] == [False, False, True, False, False]
    w.workers.clear()
    w._set_plot_modes(False, True, True)
    w.start_plot()
    assert len(asked) == 1 and sent[-1]["args"][6:11] == [False, True, True, False, True]
    w.workers.clear()


def test_a_request_the_command_line_refuses_is_refused_with_its_sentence(main_window, qapp, monkeypatch, tmp_path):
    """A report path with the subject reports (the form grays the field; a path set anyway): refused in the command
    line's words, nothing started. The multi-dataset switch is unticked and grayed when one dataset is listed."""
    from meg_qc.miscellaneous.GUI import megqcGUI
    w = main_window
    paths, sent = _plot_run(w, monkeypatch, tmp_path)
    said = []
    monkeypatch.setattr(megqcGUI.QMessageBox, "warning", lambda *a: said.append(a[2]))
    w._set_plot_modes(True, False, False)
    w.plot_output_report.setText(str(tmp_path / "report.html"))
    w.start_plot()
    assert not sent and len(said) == 1 and "--output_report is not used by --subject-report" in said[0]
    monkeypatch.setattr(w, "_collect_dataset_paths", lambda: paths[:1])
    w.chk_multi_report.blockSignals(True)
    w.chk_multi_report.setChecked(True)
    w.chk_multi_report.blockSignals(False)
    w._update_plot_form_state()
    assert not w.chk_multi_report.isChecked() and not w.chk_multi_report.isEnabled()


def test_run_all_builds_every_report_when_none_is_ticked_and_shares_a_new_profile(main_window, qapp, monkeypatch,
                                                                                  tmp_path):
    """Run ALL with no report ticked builds every one (as run-meegqc --run-all); a new profile across datasets gets
    one shared id when none is given; a reused profile the datasets lack is refused."""
    import json
    from meg_qc.miscellaneous.GUI import megqcGUI
    w = main_window
    _paths, sent = _plot_run(w, monkeypatch, tmp_path)
    w._clear_plot_modes()
    w._set_analysis_mode("new-profile")
    w.edit_analysis_id.setText("")
    w.start_all()
    assert sent and w.edit_analysis_id.text(), "a shared id was given"
    assert w.edit_analysis_id.text() in json.dumps(sent[-1])
    args = sent[-1]["args"]   # run_all_dispatch's: ..., subject, dataset, multi, all_reports, build_dataset_reports, ...
    assert any(args[i:i + 5] == [True, True, True, False, True] for i in range(len(args))), args
    w.workers.clear()
    said = []
    monkeypatch.setattr(megqcGUI.QMessageBox, "warning", lambda *a: said.append(a[2]))
    monkeypatch.setattr(w, "_validate_analysis_selection", lambda *a, **k: True)
    w._set_analysis_mode("reuse-profile")
    w.edit_analysis_id.setText("20260101_000000")
    n = len(sent)
    w.start_all()
    assert len(sent) == n and said and "missing" in said[-1]
