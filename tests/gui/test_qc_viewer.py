"""The QC Viewer finds and reads MEEGqc's results through meg_qc.outputs
(MEEGQC_NEXT_ROUND_PLAN M2.2 step 8), offscreen: a split recording with
sessions (F5, F9), a session recording, a profile, the literal layout, an
external folder, an old Meg_QC folder; the recording opened is the one whose
annotations load (F10); "Load Annotations" with each kind of folder; nothing
found said in a sentence; the search off the GUI thread."""
import gc
import os
import threading
import time
import warnings

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytestmark = pytest.mark.gui

SPLIT = "sub-01_ses-1_task-rest_acq-x_run-1_proc-y_split-01"
FIRST = "sub-01_ses-1_task-rest_run-1"
SESSION_1 = "sub-02_ses-1_task-rest_run-1"
SESSION_2 = "sub-02_ses-2_task-rest_run-1"
#: The channel each recording's results flag as noisy: says whose results loaded.
CHANNEL = {SPLIT: "MEG0111", FIRST: "MEG0121", SESSION_1: "MEG0131", SESSION_2: "MEG0141"}


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def unexpected_dialogs(monkeypatch):
    """A modal dialog no test asked for would wait for a click forever: each
    is recorded and answered with Cancel instead, and the test fails at its
    end. A test that expects one replaces it with its own."""
    from PyQt6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    opened = []

    def box(parent, title, text, *args, **kwargs):
        opened.append(text)
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "information", staticmethod(box))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(box))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: opened.append(a[3]) or ("", False)))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: opened.append(a) or ""))
    yield opened
    assert opened == [], f"dialogs no test expected: {opened}"


def flush(qapp):
    from PyQt6.QtCore import QEvent
    for _ in range(5):
        qapp.processEvents()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


@pytest.fixture
def widgets(qapp):
    """Registers every widget a test makes; each is stopped, closed and
    deleted at the end (what qtbot.addWidget does: pytest-qt is not a
    dependency), so none is left for the garbage collector at teardown."""
    made = []
    yield made.append
    for w in made:
        if hasattr(w, "cleanup"):
            w.cleanup()
        elif hasattr(w, "stop_searches"):
            w.stop_searches()
        w.close()
        w.deleteLater()
    flush(qapp)


def wait_until(qapp, condition, timeout=30.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if condition():
            return
        time.sleep(0.005)
    raise AssertionError("timed out")


def searched(qapp, ts):
    wait_until(qapp, lambda: not ts._find_threads)
    flush(qapp)


# --------------------------------------------------------------------------- #
# Results on disk, written through the package in every placement
# --------------------------------------------------------------------------- #
def raw_file(dataset, stem, real=False):
    """The raw file of a recording in ``dataset`` (a real FIF when ``real``)."""
    from meg_qc.outputs import recording_from_raw
    rec = recording_from_raw(f"{stem}_meg.fif")
    folder = dataset / f"sub-{rec.subject}" / (f"ses-{rec.session}" if rec.session else "") / "meg"
    folder.mkdir(parents=True, exist_ok=True)
    (dataset / "dataset_description.json").write_text('{"Name": "ds", "BIDSVersion": "1.8.0"}')
    path = folder / f"{stem}_meg.fif"
    if real:
        import mne
        import numpy as np
        names = list(CHANNEL.values())
        info = mne.create_info(names, 100.0, ["mag"] * len(names))
        mne.io.RawArray(np.zeros((len(names), 200)), info, verbose="ERROR").save(
            path, overwrite=True, verbose="ERROR")
    else:
        path.touch()
    return path


def write_results(analysis, stem, stamp="Date20261126Time031334", channel=None):
    """A recording's SimpleMetrics (its channel flagged noisy by STD) and
    muscle table, and the analysis's settings snapshot of ``stamp``."""
    import pandas as pd
    from meg_qc.outputs import path_for, recording_from_raw, write
    rec = recording_from_raw(f"{stem}_meg.fif")
    channel = channel or CHANNEL[stem]
    metrics = {"STD": {"STD_all_time_series": {"mag": {"details": {"noisy_ch": {channel: 2.5}, "flat_ch": {}}}}}}
    write(analysis, "simple_metrics", metrics, recording=rec)
    muscle = pd.DataFrame({"data_times": [0.0, 1.0], "scores_muscle": [1.0, 9.0],
                           "high_scores_muscle_times": [1.0, None], "high_scores_muscle": [9.0, None]})
    write(analysis, "muscle", muscle, recording=rec)
    snapshot = path_for(analysis, "used_settings", stamp=stamp)
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    snapshot.write_text("[GLOBAL]\n")
    return analysis


def analysis(dataset, out=None, layout="bids", profile=None):
    from meg_qc.outputs import analysis_for
    mode = "new-profile" if profile else "non-profile"
    return analysis_for(dataset, out, layout, mode, profile, create=True, calculation=True)


def flagged(ts):
    return ts._annotation_mgr.get_flagged_channels("std_noisy")


@pytest.fixture
def viewer(qapp, widgets):
    from meg_qc.miscellaneous.GUI.qc_viewer.timeseries_widget import TimeSeriesWidget
    ts = TimeSeriesWidget()
    widgets(ts)
    return ts


# --------------------------------------------------------------------------- #
# Found in every placement
# --------------------------------------------------------------------------- #
def test_a_split_recording_with_acq_and_proc_in_a_session_is_found(qapp, viewer, tmp_path):
    """F5 and F9: ds005356's split-01, with every entity, in
    calculation/sub-X/ses-Y/meg/, named as one recording (no split, 14e)."""
    ds = tmp_path / "ds"
    raw = raw_file(ds, SPLIT)
    write_results(analysis(ds), SPLIT)
    write_results(analysis(ds), FIRST)
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SPLIT]}
    assert viewer._annot_checkboxes["std_noisy"].isEnabled()
    assert viewer._annot_checkboxes["muscle"].isEnabled()
    assert viewer._annot_status_label.text().startswith(
        f"Annotations of {SPLIT.replace('_split-01', '')} from the MEEGqc folder ")


def _write_1_2_0(ds, stem, channel):
    """A recording's results as MEEGqc 1.2.0 wrote them: the modality's folder
    first (calculation/meg/sub-X/ses-Y/), a split recording's names with its
    split-01."""
    from meg_qc.outputs import recording_from_raw
    rec = recording_from_raw(f"{stem}_meg.fif")
    folder = ds / "derivatives" / "MEEGqc" / "calculation" / "meg" / f"sub-{rec.subject}" / f"ses-{rec.session}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}_desc-SimpleMetrics_meg.json").write_text(
        '{"STD": {"STD_all_time_series": {"mag": {"details": {"noisy_ch": {"%s": 1.0}}}}}}' % channel)
    return folder


@pytest.mark.parametrize("part", ["split-01", "split-02"])
def test_1_2_0_s_results_of_a_split_recording_are_found_from_any_part(qapp, viewer, tmp_path, part):
    """1.2.0 put the modality first and kept split-01 in the names; either
    part of the raw recording opens them (MNE reads the parts as one)."""
    ds = tmp_path / "ds"
    _write_1_2_0(ds, SPLIT, "MEG0111")
    _write_1_2_0(ds, FIRST, "MEG0121")
    raw = raw_file(ds, SPLIT.replace("split-01", part))
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {"MEG0111"}


def test_load_annotations_takes_a_subject_folder_of_1_2_0(qapp, viewer, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QInputDialog
    ds = tmp_path / "ds"
    folder = _write_1_2_0(ds, SPLIT, "MEG0111").parent          # calculation/meg/sub-01
    _write_1_2_0(ds, FIRST, "MEG0121")
    raw = raw_file(ds, SPLIT)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(folder)))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: pytest.fail("asked to choose")))
    viewer.set_current_filepath(str(raw))
    viewer._load_annotations_dialog()
    searched(qapp, viewer)
    assert flagged(viewer) == {"MEG0111"}


def test_an_unreadable_simple_metrics_file_is_skipped_and_said(qapp, viewer, tmp_path):
    """One SimpleMetrics file that cannot be read failed the whole load
    (every other file of the recording was skipped with it), while each
    other loader skipped only its own file."""
    from meg_qc.outputs import path_for, recording_from_raw
    ds = tmp_path / "ds"
    raw = raw_file(ds, SPLIT)
    a = write_results(analysis(ds), SPLIT)
    broken = path_for(a, "simple_metrics", recording_from_raw(f"{SPLIT}_meg.fif"))
    broken.write_text('{"STD": {"STD_all_time_ser')  # a file cut short
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert viewer._annot_checkboxes["muscle"].isEnabled(), "the other files are read"
    assert not viewer._annot_checkboxes["std_noisy"].isEnabled()
    relpath = broken.relative_to(a.root).as_posix()
    assert viewer._annot_status_label.text().endswith(
        f"This file could not be read, so its annotations are left out: {relpath}.")


def test_a_recording_in_a_session_folder_is_found(qapp, viewer, tmp_path):
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_2)
    a = analysis(ds)
    for stem in (FIRST, SESSION_1, SESSION_2):
        write_results(a, stem)
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SESSION_2]}


def test_a_profile_is_found(qapp, viewer, tmp_path):
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds, profile="p1"), SESSION_1)
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SESSION_1]}
    assert "profile p1 in " in viewer._annot_status_label.text()


def test_the_literal_layout_is_found_in_the_folder_given(qapp, viewer, tmp_path):
    ds, out = tmp_path / "ds", tmp_path / "literal_out"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds, out, "literal", profile="lit"), SESSION_1)
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert viewer._annotations is None   # not told where
    viewer.set_external_annotation_paths([str(out)])
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SESSION_1]}


def test_an_external_bids_style_folder_is_found(qapp, viewer, tmp_path):
    ds, out = tmp_path / "ds", tmp_path / "external_out"
    raw = raw_file(ds, SESSION_1)
    a = write_results(analysis(ds, out, "bids", profile="p1"), SESSION_1)
    assert a.external_root == out / "ds"
    viewer.set_external_annotation_paths([str(out)])
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SESSION_1]}


def test_an_old_meg_qc_folder_with_old_names_is_read(qapp, viewer, tmp_path):
    """What 0.9.0 to 1.0.7 wrote: derivatives/Meg_QC, no session folder,
    desc names with underscores."""
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    folder = ds / "derivatives" / "Meg_QC" / "calculation" / "meg" / "sub-02"
    folder.mkdir(parents=True)
    (folder / f"{SESSION_1}_desc-SimpleMetrics_meg.json").write_text(
        '{"STD": {"STD_all_time_series": {"mag": {"details": {"noisy_ch": {"MEG0131": 1.0}}}}}}')
    (folder / f"{SESSION_1}_desc-Noisy_epochs_on_std_base_mag_meg.tsv").write_text(
        "\t0\t1\nMEG0111\tTrue\tFalse\n")
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SESSION_1]}
    matrix = viewer._annotation_mgr.get_epoch_matrix("noisy_std", "mag")
    assert matrix.channel_names == ["MEG0111"] and matrix.matrix.tolist() == [[True, False]]


def test_several_analyses_are_offered_by_what_they_are_newest_first(qapp, viewer, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QInputDialog
    ds, out = tmp_path / "ds", tmp_path / "out"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds), SESSION_1, "Date20261120Time090000", channel="MEG0111")
    write_results(analysis(ds, profile="p1"), SESSION_1, "Date20261126Time120000", channel="MEG0121")
    write_results(analysis(ds, out, "literal", profile="lit"), SESSION_1, "Date20261124Time080000",
                  channel="MEG0131")
    viewer.set_external_annotation_paths([str(out)])
    offered = []

    def choose(parent, title, label, items, current=0, editable=False):
        offered.append((label, list(items)))
        assert viewer._annot_status_label.text().endswith("choose the one to show.")
        return items[2], True

    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(choose))
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    [(label, items)] = offered
    assert "newest first" in label
    assert items[0].startswith("Profile p1 in ") and items[0].endswith("computed 2026-11-26 12:00")
    assert items[1].startswith("Profile lit in ") and (out / "MEEGqc").as_posix() in items[1]
    assert items[2].startswith("The MEEGqc folder ") and items[2].endswith("computed 2026-11-20 09:00")
    assert flagged(viewer) == {"MEG0111"}   # the one chosen


def test_cancelling_the_choice_loads_nothing_and_says_so(qapp, viewer, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QInputDialog
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds), SESSION_1)
    write_results(analysis(ds, profile="p1"), SESSION_1)
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: ("", False)))
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert viewer._annotations is None
    assert viewer._annot_status_label.text() == "No annotations were loaded: no results were chosen."


# --------------------------------------------------------------------------- #
# The automatic load is the recording opened (F10)
# --------------------------------------------------------------------------- #
def test_opening_a_recording_loads_its_own_annotations(qapp, widgets, tmp_path):
    from meg_qc.miscellaneous.GUI.qc_viewer.content_panel import ContentPanel
    ds = tmp_path / "ds"
    a = analysis(ds)
    for stem in (FIRST, SESSION_1, SESSION_2):   # sub-01 is the first recording of the first subject
        write_results(a, stem)
    raw = raw_file(ds, SESSION_2, real=True)
    panel = ContentPanel()
    widgets(panel)
    panel.load_file(str(raw))
    wait_until(qapp, lambda: panel._stack.currentIndex() == 2 and panel._current_raw is not None)
    panel._open_in_timeseries()
    ts = panel.get_timeseries_widget()
    wait_until(qapp, lambda: ts._annotations is not None and not ts._find_threads)
    assert panel._stack.currentIndex() == 3
    assert flagged(ts) == {CHANNEL[SESSION_2]}
    assert ts._annot_status_label.text().startswith(f"Annotations of {SESSION_2} ")


def test_the_ctf_check_reads_the_recording_opened_not_the_one_before(qapp, widgets, tmp_path, monkeypatch):
    """The panel told the viewer which file it opened only after giving it
    the data, so the viewer's CTF check (a ``.ds`` folder) read the previous
    recording's path: a CTF recording opened after a FIF one was not taken
    for CTF, and a FIF one opened after a CTF one was."""
    import mne
    import numpy as np
    from meg_qc.miscellaneous.GUI.qc_viewer.content_panel import ContentPanel

    class Raw(mne.io.RawArray):
        # Magnetometers only, no reference channels, no compensation grade:
        # only the path can say CTF.
        compensation_grade = None

    def read_raw(path, **kwargs):
        info = mne.create_info(["MEG0111", "MEG0121"], 100.0, ["mag", "mag"])
        return Raw(np.zeros((2, 200)), info, verbose="ERROR")

    monkeypatch.setattr(mne.io, "read_raw", read_raw)
    panel = ContentPanel()
    widgets(panel)
    ts = panel.get_timeseries_widget()
    fif, ctf = tmp_path / "sub-01_task-rest_meg.fif", tmp_path / "sub-01_task-rest_meg.ds"
    seen = []
    for path in (fif, ctf, fif):
        panel._current_file = str(path)
        panel._do_open_in_timeseries(str(path))
        seen.append(ts._is_ctf)
        wait_until(qapp, lambda: not ts._find_threads)
    assert seen == [False, True, False]


# --------------------------------------------------------------------------- #
# "Load Annotations": each kind of folder
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("picked", ["subject", "session", "calculation", "meegqc", "profiles", "dataset"])
def test_load_annotations_takes_each_kind_of_folder(qapp, viewer, tmp_path, monkeypatch, picked):
    from PyQt6.QtWidgets import QFileDialog, QInputDialog
    ds = tmp_path / "ds"
    a = analysis(ds, profile="p1") if picked == "profiles" else analysis(ds)
    for stem in (FIRST, SESSION_1, SESSION_2):
        write_results(a, stem)
    raw = raw_file(ds, SESSION_2)
    calc = a.root / "calculation"
    folder = {"subject": calc / "sub-02", "session": calc / "sub-02" / "ses-2",
              "calculation": calc, "meegqc": a.root, "profiles": a.root.parent, "dataset": ds}[picked]
    asked = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory",
                        staticmethod(lambda parent, caption, start="": asked.append((caption, start)) or str(folder)))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: pytest.fail("asked to choose")))
    viewer.set_current_filepath(str(raw))
    viewer._load_annotations_dialog()
    searched(qapp, viewer)
    assert flagged(viewer) == {CHANNEL[SESSION_2]}   # the open recording, found by the scan
    [(caption, _start)] = asked
    for words in ("subject folder (sub-...)", "session folder (ses-...)", "the calculation folder",
                  "the MEEGqc folder"):
        assert words in caption and words in viewer.btn_load_annot.toolTip()


def test_load_annotations_offers_the_recordings_of_a_folder_when_none_is_open(qapp, viewer, tmp_path,
                                                                              monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QInputDialog
    ds = tmp_path / "ds"
    a = analysis(ds)
    for stem in (FIRST, SESSION_1, SESSION_2):   # sub-01's is outside the folder picked
        write_results(a, stem)
    offered = []

    def choose(parent, title, label, items, current=0, editable=False):
        offered.append(list(items))
        return items[1], True

    subject = str(a.root / "calculation" / "sub-02")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *args, **kw: subject))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(choose))
    viewer._load_annotations_dialog()
    searched(qapp, viewer)
    [items] = offered
    assert [i.split(":")[0] for i in items] == [SESSION_1, SESSION_2]
    assert flagged(viewer) == {CHANNEL[SESSION_2]}


# --------------------------------------------------------------------------- #
# Nothing found is said in a sentence
# --------------------------------------------------------------------------- #
def test_nothing_found_is_said_in_a_sentence(qapp, viewer, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog, QMessageBox
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    messages = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda p, t, text, *a: messages.append(text)))

    viewer.find_annotations(str(raw))   # automatic: said where the annotations appear, no message
    searched(qapp, viewer)
    text = viewer._annot_status_label.text()
    assert text == (f"No MEEGqc results were found for {SESSION_1}: its dataset has no MEEGqc folder with "
                    "a calculation, and no folder added with Set External Path holds one.")
    assert viewer._annot_status_row.isVisibleTo(viewer) and messages == []

    write_results(analysis(ds), FIRST)
    viewer.find_annotations(str(raw), asked=True)   # clicked: also a message
    searched(qapp, viewer)
    assert messages == [f"No MEEGqc results were found for {SESSION_1} in the MEEGqc analysis folder searched."]

    empty = tmp_path / "nothing_here"
    empty.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(empty)))
    viewer._load_annotations_dialog()
    searched(qapp, viewer)
    assert messages[-1] == (f"No MEEGqc results were found in {empty.as_posix()}. Pick a subject folder "
                            "(sub-...), a session folder (ses-...), the calculation folder or the MEEGqc "
                            "folder of a MEEGqc analysis.")
    assert viewer._annotations is None
    for message in messages:
        assert message.endswith(".") and "\n" not in message


def test_a_file_not_named_as_a_recording_is_said_so(qapp, viewer, tmp_path):
    odd = tmp_path / "my_recording.fif"
    odd.touch()
    viewer.find_annotations(str(odd))
    assert viewer._find_threads == []
    assert viewer._annot_status_label.text().startswith("my_recording.fif is not named as a BIDS recording")


# --------------------------------------------------------------------------- #
# Off the GUI thread, shown where the annotations appear
# --------------------------------------------------------------------------- #
def test_the_search_runs_off_the_gui_thread_and_shows_where_annotations_appear(qapp, viewer, tmp_path,
                                                                             monkeypatch):
    from PyQt6.QtCore import QTimer
    from meg_qc.miscellaneous.GUI.qc_viewer import timeseries_widget as tw
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds), SESSION_1)
    real, threads = tw.analyses_near, []

    def slow(raw_file, extra=()):
        threads.append(threading.get_ident())
        time.sleep(0.8)
        return real(raw_file, extra)

    monkeypatch.setattr(tw, "analyses_near", slow)
    ticks = []
    timer = QTimer()
    timer.setInterval(20)
    timer.timeout.connect(lambda: ticks.append(time.monotonic()))
    timer.start()
    started = time.monotonic()
    viewer.find_annotations(str(raw))
    assert time.monotonic() - started < 0.3   # the call returns at once
    assert not viewer._annot_busy.isHidden() and not viewer._annot_status_row.isHidden()
    assert viewer._annot_status_label.text() == f"Looking for the MEEGqc results of {SESSION_1}..."
    assert not viewer.btn_scan_annot.isEnabled()
    searched(qapp, viewer)
    timer.stop()
    assert threads and threads[0] != threading.get_ident()
    gaps = [b - a for a, b in zip(ticks, ticks[1:])]
    assert len(ticks) >= 20 and max(gaps) < 0.25
    assert viewer._annot_busy.isHidden() and viewer.btn_scan_annot.isEnabled()
    assert flagged(viewer) == {CHANNEL[SESSION_1]}


def test_a_search_another_recording_replaced_is_dropped(qapp, viewer, tmp_path, monkeypatch):
    from meg_qc.miscellaneous.GUI.qc_viewer import timeseries_widget as tw
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds), SESSION_1)
    release = threading.Event()
    real = tw.analyses_near

    def held(raw_file, extra=()):
        release.wait(10)
        return real(raw_file, extra)

    monkeypatch.setattr(tw, "analyses_near", held)
    viewer.find_annotations(str(raw))
    viewer.unload_data()   # the viewer moves on to another recording
    release.set()
    searched(qapp, viewer)
    assert viewer._annotations is None and viewer._annot_status_label.text() == ""


def test_the_main_window_hands_its_output_folder_to_the_viewer(qapp, widgets, tmp_path):
    """The output folder given to the calculation is searched for results."""
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    win = MainWindow()
    widgets(win)
    win.derivatives_dir.setText(str(tmp_path))
    win._open_qc_viewer()
    viewer = win._qc_viewer_window
    widgets(viewer)
    ts = viewer._content_panel.get_timeseries_widget()
    assert ts._external_annot_paths == [str(tmp_path)]


def _port_free(port: int) -> bool:
    """Nothing listens on ``port`` (connections just closed may still wait
    on it, hence SO_REUSEADDR, which no listening socket gives way to)."""
    import socket
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _answers(port: int) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/report.html", timeout=2) as reply:
            return reply.status == 200
    except OSError:
        return False


def test_the_main_window_brings_its_viewer_back_and_a_closed_one_has_stopped_its_server(
        qapp, widgets, tmp_path):
    """Each click made a new QC Viewer window and dropped the open one, which
    was then deleted without its close event: its web view and the local
    HTTP server of a large report were left running. The open window is now
    brought to the front; a window that goes has closed, and its server has
    stopped and let go of its port."""
    from PyQt6 import sip
    from meg_qc.miscellaneous.GUI.megqcGUI import MainWindow
    from meg_qc.miscellaneous.GUI.qc_viewer import content_panel as cp
    win = MainWindow()
    widgets(win)
    win._open_qc_viewer()
    first = win._qc_viewer_window
    try:
        flush(qapp)
        report = tmp_path / "report.html"
        report.write_text("<html><body>report</body></html>")
        url = cp._LocalHTTPServer.serve(str(report))
        port = int(url.rsplit(":", 1)[1].split("/")[0])
        assert _answers(port)
        win._open_qc_viewer()
        flush(qapp)
        assert win._qc_viewer_window is first and not sip.isdeleted(first) and first.isVisible()
        assert _answers(port), "the open viewer still shows its report"
        served = cp._LocalHTTPServer._thread
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always", ResourceWarning)
            first.close()
            flush(qapp)
            served.join(5)
            del served
            gc.collect()
        assert cp._LocalHTTPServer._instance is None and not _answers(port)
        assert _port_free(port), "the server let go of its port"
        # Closed, not left for the garbage collector to close (which says so).
        assert not [w for w in warned if "socket" in str(w.message)], [str(w.message) for w in warned]
        win._open_qc_viewer()
        second = win._qc_viewer_window
        widgets(second)
        flush(qapp)
        assert second is not first and sip.isdeleted(first)
    finally:
        if not sip.isdeleted(first):
            first.close()
            first.deleteLater()
            flush(qapp)
        cp._LocalHTTPServer.shutdown()


def test_a_viewer_deleted_while_it_searches_keeps_the_search_until_it_ends(qapp, tmp_path, monkeypatch):
    """A viewer window can be deleted without being closed first (when
    nothing refers to it any more, or the application quits), perhaps while
    its search runs. A QThread object destroyed while its thread runs aborts
    the process, so the search's thread is held apart from the viewer until
    it has ended, then let go."""
    from PyQt6 import sip
    from meg_qc.miscellaneous.GUI.qc_viewer import timeseries_widget as tw
    from meg_qc.miscellaneous.GUI.qc_viewer.viewer_window import QCViewerWindow
    ds = tmp_path / "ds"
    raw = raw_file(ds, SESSION_1)
    write_results(analysis(ds), SESSION_1)
    release = threading.Event()
    real = tw.analyses_near
    monkeypatch.setattr(tw, "analyses_near", lambda *a: release.wait(10) and real(*a))
    window = QCViewerWindow()
    window.show()
    flush(qapp)
    ts = window._content_panel.get_timeseries_widget()
    ts.find_annotations(str(raw))
    [thread] = ts._find_threads
    sip.delete(window)   # replaced while open: deleted without being closed
    flush(qapp)
    assert sip.isdeleted(ts)
    assert thread in tw._RUNNING_SEARCHES and thread.isRunning()
    release.set()

    def ended():
        tw._sweep_searches()
        return thread not in tw._RUNNING_SEARCHES

    wait_until(qapp, ended)
    assert thread.isFinished()
    flush(qapp)


# --------------------------------------------------------------------------- #
# A recording without a stimulus channel has no stimulus file (roadmap 2.3a)
# --------------------------------------------------------------------------- #
def test_a_recording_without_a_stimulus_file_loads_its_annotations(qapp, viewer, tmp_path):
    """The calculation writes no stimulus table for a recording without a
    stimulus channel (up to 1.2.0 a one-byte file): the viewer loads the
    rest, its events from the event summary, and says nothing of it."""
    from meg_qc.outputs import recording_from_raw, write
    ds = tmp_path / "ds"
    raw = raw_file(ds, FIRST)
    a = write_results(analysis(ds), FIRST)
    write(a, "event_summary", {"bids_events_info": {"event_onsets_s": [1.5, 4.0], "event_ids": [2, 3],
                                                    "id_to_trial_type": {"2": "go", "3": "stop"}}},
          recording=recording_from_raw(f"{FIRST}_meg.fif"))
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    annotations = viewer._annotation_mgr.annotations
    assert annotations.stim_channels == []
    assert annotations.events == []
    assert annotations.bids_event_onsets == [1.5, 4.0] and annotations.bids_event_ids == [2, 3]
    assert flagged(viewer) == {CHANNEL[FIRST]}
    assert viewer._annot_status_label.text().startswith(f"Annotations of {FIRST} ")
    assert "could not be read" not in viewer._annot_status_label.text()


@pytest.mark.parametrize("content", [b"\n", b"\r\n", b""], ids=["one byte", "a Windows line end", "empty"])
def test_the_one_byte_stimulus_file_of_1_2_0_is_no_stimulus_channel_not_an_unreadable_file(
        qapp, viewer, tmp_path, content):
    """MEEGqc up to 1.2.0 wrote a one-byte stimulus table (a line end) for a
    recording without a stimulus channel (2.3a item (c)): the viewer said that
    file "could not be read". An empty stimulus table is no stimulus channel."""
    from meg_qc.outputs import path_for, recording_from_raw
    ds = tmp_path / "ds"
    raw = raw_file(ds, FIRST)
    a = write_results(analysis(ds), FIRST)
    stimulus = path_for(a, "stimulus", recording_from_raw(f"{FIRST}_meg.fif"))
    stimulus.write_bytes(content)
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    annotations = viewer._annotation_mgr.annotations
    assert annotations.unreadable == []
    assert annotations.stim_channels == [] and annotations.events == []
    assert flagged(viewer) == {CHANNEL[FIRST]}
    assert "could not be read" not in viewer._annot_status_label.text()


def test_a_stimulus_table_that_cannot_be_read_is_still_said(qapp, viewer, tmp_path):
    """What is not an empty table and cannot be read is still named."""
    from meg_qc.outputs import path_for, recording_from_raw
    ds = tmp_path / "ds"
    raw = raw_file(ds, FIRST)
    a = write_results(analysis(ds), FIRST)
    stimulus = path_for(a, "stimulus", recording_from_raw(f"{FIRST}_meg.fif"))
    stimulus.write_bytes(b"\xff\xfe\x00garbage\t\"unclosed\n1\t2\t3\n")
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    assert [f.relpath for f in viewer._annotation_mgr.annotations.unreadable] == [
        stimulus.relative_to(a.root).as_posix()]
    assert "could not be read" in viewer._annot_status_label.text()


def test_a_recording_with_a_stimulus_table_still_shows_its_channels(qapp, viewer, tmp_path):
    import pandas as pd
    from meg_qc.outputs import recording_from_raw, write
    ds = tmp_path / "ds"
    raw = raw_file(ds, FIRST)
    a = write_results(analysis(ds), FIRST)
    write(a, "stimulus", pd.DataFrame({"STI101": [0.0, 5.0, 5.0, 0.0], "time": [0.0, 0.5, 1.0, 1.5]}),
          recording=recording_from_raw(f"{FIRST}_meg.fif"))
    viewer.find_annotations(str(raw))
    searched(qapp, viewer)
    annotations = viewer._annotation_mgr.annotations
    assert annotations.stim_channels == ["STI101"]
    assert [(e.time, e.event_id) for e in annotations.events] == [(0.5, 5)]


def test_a_subject_s_metric_logs_of_either_name_are_listed_and_opened(qapp, widgets, tmp_path):
    """An EEG subject's metric log is named by its modality since 3.3c5 and was named _meg before: the file
    list shows both names (it lists by extension) and the content panel opens each as JSON."""
    from meg_qc.miscellaneous.GUI.qc_viewer.content_panel import ContentPanel
    from meg_qc.miscellaneous.GUI.qc_viewer.file_panel import FilePanel
    from meg_qc.outputs import Analysis, write
    root = tmp_path / "MEEGqc"
    today = write(Analysis(root=root, source=root, dataset=tmp_path), "metric_log", {"subject": "02", "metrics": []},
                  subject="02", modality="eeg")
    old = today.parent.parent.parent / "sub-01" / "eeg" / "sub-01_desc-MetricLog_meg.json"
    old.parent.mkdir(parents=True)
    old.write_text('{"subject": "01", "metrics": []}')
    files, content = FilePanel(initial_dir=str(root)), ContentPanel()
    widgets(files)
    widgets(content)
    for path in (old, today):
        files.set_root_directory(str(path.parent))
        index = files.model.index(str(path.parent))
        wait_until(qapp, lambda: files.model.rowCount(index) > 0)
        listed = [files.model.index(i, 0, index).data() for i in range(files.model.rowCount(index))]
        assert listed == [path.name]
        content.load_file(str(path))
        assert content._stack.currentIndex() == 4 and f'"subject": "{path.name[4:6]}"' in content._text_edit.toPlainText()
