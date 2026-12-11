"""Durations in two formats, elapsed spans at every level, and the timings a
run's log ends with."""
import csv
import math
import re

import pytest

from meg_qc import logs, preferences
from meg_qc import timing
from meg_qc.outputs import Analysis, columns
from meg_qc.timing import Span, format_duration


def _analysis(root):
    return Analysis(root=root, source=root, dataset=root.parent)


# --------------------------------------------------------------------------- #
# The two formats
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("seconds, text", [
    (0, "0.0 s"),
    (0.04, "0.0 s"),
    (0.05, "0.1 s"),
    (0.4, "0.4 s"),
    (2.6, "2.6 s"),
    (9.94, "9.9 s"),
    (9.96, "10 s"),                     # rounds up to ten seconds: whole seconds
    (10, "10 s"),
    (10.4, "10 s"),
    (10.5, "11 s"),
    (42, "42 s"),
    (59.6, "1 min 00 s"),
    (373.2, "6 min 13 s"),
    (3599.5, "1 h 00 min 00 s"),
    (2 * 3600 + 5 * 60 + 3, "2 h 05 min 03 s"),
    (86400, "1 d 00 h 00 min 00 s"),
    (86400 + 3 * 3600 + 12, "1 d 03 h 00 min 12 s"),
    (12 * 86400 + 59, "12 d 00 h 00 min 59 s"),
    (-4, "0.0 s"),
])
def test_a_compact_duration_shows_only_the_units_it_needs(seconds, text):
    assert format_duration(seconds, "compact") == text


@pytest.mark.parametrize("seconds, text", [
    (0, "0 d 00 h 00 min 00.0 s"),
    (0.04, "0 d 00 h 00 min 00.0 s"),
    (0.4, "0 d 00 h 00 min 00.4 s"),
    (2.6, "0 d 00 h 00 min 02.6 s"),
    (9.94, "0 d 00 h 00 min 09.9 s"),
    (9.96, "0 d 00 h 00 min 10 s"),
    (10, "0 d 00 h 00 min 10 s"),
    (59.6, "0 d 00 h 01 min 00 s"),
    (373.2, "0 d 00 h 06 min 13 s"),
    (3599.5, "0 d 01 h 00 min 00 s"),
    (25 * 3600 + 61, "1 d 01 h 01 min 01 s"),
    (-4, "0 d 00 h 00 min 00.0 s"),
])
def test_a_fixed_duration_is_written_with_every_unit(seconds, text):
    assert format_duration(seconds, "fixed") == text


@pytest.mark.parametrize("style", timing.DURATION_FORMATS)
@pytest.mark.parametrize("value", [None, math.nan, math.inf, "soon"])
def test_a_duration_that_is_not_a_number_reads_n_a(value, style):
    assert format_duration(value, style) == "n/a"


def test_fixed_durations_line_up_from_ten_seconds_on():
    widths = {len(format_duration(s, "fixed")) for s in (10, 61, 3599, 3600, 86399, 9 * 86400)}
    assert widths == {len("0 d 00 h 00 min 00 s")}
    # Under ten seconds the decimal adds two characters, the units stay in place.
    assert {len(format_duration(s, "fixed")) for s in (0, 0.4, 9.94)} == {len("0 d 00 h 00 min 00.0 s")}


@pytest.mark.parametrize("style", timing.DURATION_FORMATS)
def test_only_durations_under_ten_seconds_have_a_decimal(style):
    for tenths in range(0, 200):
        text = format_duration(tenths / 10, style)
        assert ("." in text) == (tenths < 100), text


def test_durations_are_compact_by_default():
    assert timing.DURATION_FORMATS[0] == timing.DEFAULT_DURATION_FORMAT == "compact"
    assert timing.current_duration_format() == "compact"
    assert timing.chosen_duration_format() == "compact"      # no preferences file
    assert format_duration(373.2) == "6 min 13 s"


def test_a_format_that_is_not_one_is_refused_with_the_accepted_ones():
    with pytest.raises(ValueError, match=r"'long'.*not a duration format.*compact \(6 min 13 s.*fixed "
                                         r"\(0 d 00 h 06 min 13 s\)"):
        format_duration(5, "long")
    with pytest.raises(ValueError):
        timing.use_duration_format("")
    assert timing.duration_format_named(" Fixed ") == "fixed"


def test_the_preference_chooses_the_format_of_every_duration(tmp_path):
    path = timing.save_duration_format("fixed")
    assert path == preferences.preferences_path()
    assert path.parent == preferences.preferences_path().parent
    assert "duration_format = fixed" in path.read_text(encoding="utf-8")
    assert format_duration(373.2) == "0 d 00 h 06 min 13 s"   # this process follows at once
    timing.use_duration_format("compact")
    assert format_duration(373.2) == "6 min 13 s"
    assert timing.use_duration_format() == "fixed"            # a command reads the file
    assert format_duration(373.2) == "0 d 00 h 06 min 13 s"
    assert timing.chosen_duration_format() == "fixed"


def test_an_unknown_preference_is_refused_naming_the_file_and_the_accepted_ones():
    preferences.write("display", "duration_format", "long")
    path = preferences.preferences_path()
    with pytest.raises(ValueError) as caught:
        timing.use_duration_format()
    text = str(caught.value)
    assert "'long'" in text and str(path) in text and "compact" in text and "fixed" in text
    assert timing.current_duration_format() == "compact"       # nothing changed


def test_a_preferences_file_that_cannot_be_read_is_said():
    path = preferences.preferences_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("no section here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be read"):
        timing.chosen_duration_format()


def test_saving_a_preference_keeps_the_others(tmp_path):
    path = tmp_path / "preferences.ini"
    preferences.write("other", "thing", "kept", path=path)
    timing.save_duration_format("fixed", path=path)
    assert preferences.read("other", "thing", path=path) == "kept"
    assert timing.chosen_duration_format(path) == "fixed"


@pytest.mark.parametrize("platform_name, environ, expected", [
    ("darwin", {}, "/h/Library/Application Support/MEEGqc/preferences.ini"),
    ("win32", {"APPDATA": "/h/Roaming"}, "/h/Roaming/MEEGqc/preferences.ini"),
    ("win32", {}, "/h/AppData/Roaming/MEEGqc/preferences.ini"),
    ("linux", {"XDG_CONFIG_HOME": "/x"}, "/x/MEEGqc/preferences.ini"),
    ("linux", {}, "/h/.config/MEEGqc/preferences.ini"),
    ("linux", {"MEEGQC_SETTINGS_DIR": "/scratch"}, "/scratch/preferences.ini"),
])
def test_the_preferences_file_is_in_the_users_configuration(platform_name, environ, expected):
    from pathlib import Path
    got = preferences.preferences_path(platform_name, environ, home=Path("/h"))
    assert got.as_posix() == expected


def test_a_worker_writes_its_durations_as_the_run_that_started_it(monkeypatch, tmp_path, capsys):
    from meg_qc.calculation import meg_qc_pipeline as pipe

    def done(*, timer, **kw):
        return {"status": "ok", "sub": "01", "recording": "r", "file": "r", "errors": []}

    monkeypatch.setattr(pipe, "process_one_recording", done)
    out = pipe.process_one_recording_safe(
        duration_format="fixed", sub="01", data_file="/d/sub-01_task-rest_meg.fif",
        analysis=_analysis(tmp_path), all_qc_params={}, internal_qc_params={})
    assert "sub-01_task-rest_meg took 0 d 00 h 00 min 00.0 s." in capsys.readouterr().out
    assert out["span"]["started"] <= out["span"]["ended"]


def test_a_subject_reports_worker_writes_its_durations_as_the_run_that_started_it(monkeypatch, capsys):
    from meg_qc.report import build

    monkeypatch.setattr(build, "subject_reports", lambda **kw: None)
    out = build._timed("01", duration_format="fixed")
    assert "Report for sub-01 took 0 d 00 h 00 min 00.0 s." in capsys.readouterr().out
    assert out["span"]["started"] <= out["span"]["ended"] and out["timings"][0]["stage"] == "report"


def test_a_command_refuses_an_unknown_preference_before_it_starts(tmp_path, capsys):
    from meg_qc.test import run_summarize

    preferences.write("display", "duration_format", "long")
    with pytest.raises(SystemExit) as stopped:
        run_summarize([str(tmp_path)])
    assert stopped.value.code == 2
    assert "is not a duration format: the accepted ones are compact" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Spans
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("parts, span, busy", [
    ([(0, 10), (5, 15)], (0, 15), 15),            # overlapping (two workers): 15 s, not 20
    ([(0, 10), (2, 3)], (0, 10), 10),             # nested
    ([(0, 5), (5, 8)], (0, 8), 8),                # one after the other
    ([(0, 2), (10, 12)], (0, 12), 4),             # a gap between them
    ([(10, 12), (0, 2), (1, 11)], (0, 12), 12),   # out of order, chained
])
def test_a_span_runs_from_the_first_start_to_the_last_end(parts, span, busy):
    spans = [Span(a, b) for a, b in parts]
    whole = timing.span_of(spans)
    assert (whole.started, whole.ended) == span
    assert whole.seconds == span[1] - span[0]
    assert timing.covered(spans) == busy


def test_no_parts_have_no_span():
    assert timing.span_of([]) is None and timing.covered([]) == 0.0


def _result(sub, name, start, stages, process):
    rows, t = [], start
    for stage, seconds in stages:
        rows.append({"stage": stage, "started": t, "seconds": seconds})
        t += seconds
    return {"sub": sub, "recording": name, "process": process, "timings": rows,
            "span": {"started": start, "ended": t}}


def _results():
    """Three recordings of two subjects on two workers (synthetic clock):
    sub-01's two ran one after the other in process 1, sub-02's beside them
    in process 2."""
    return [
        _result("01", "sub-01_task-rest_meg.fif", 1000.0, [("initial_processing", 12.0), ("STD", 3.0), ("ECG", 40.0)], 1),
        _result("01", "sub-01_task-noise_meg.fif", 1055.0, [("initial_processing", 5.0), ("STD", 1.0)], 1),
        _result("02", "sub-02_task-rest_meg.fif", 1000.0, [("initial_processing", 20.0), ("ECG", 90.0), ("write", 2.0)], 2),
        None,
    ]


def _report_results():
    """Two subjects' reports, one stage each (and the timer's own time)."""
    return [{"sub": "01", "recording": "", "process": 1, "span": {"started": 0, "ended": 3},
             "timings": [{"stage": "report", "started": 0, "seconds": 3}, {"stage": "other", "started": 0,
                                                                              "seconds": 0.0}]},
            {"sub": "02", "recording": "", "process": 2, "span": {"started": 0, "ended": 5},
             "timings": [{"stage": "report", "started": 0, "seconds": 5}]}]


_PHASES = [timing.Phase("setup", 990.0, 10.0), timing.Phase("computing", 1000.0, 112.0)]


def _timings(**kwargs):
    return timing.timings_of(timing.units_from_results(_results()), span=Span(990.0, 1120.0), name="ds_meg",
                             phases=_PHASES, process=7, **kwargs)


def test_a_runs_results_become_its_units_with_their_stages():
    units = timing.units_from_results(_results())
    assert [u["name"] for u in units] == ["sub-01_task-rest_meg", "sub-01_task-noise_meg", "sub-02_task-rest_meg"]
    first = units[0]
    assert (first["level"], first["subject"], first["span"], first["summed_seconds"], first["process"]) == (
        "recording", "sub-01", Span(1000.0, 1055.0), 55.0, 1)
    assert first["stages"][1] == {"level": "recording", "name": "sub-01_task-rest_meg", "stage_id": "STD",
                                  "started": 1012.0, "ended": 1015.0, "elapsed_seconds": 3.0, "process": 1}
    # A subject's report names no recording: the unit is the subject's.
    report = timing.units_from_results(_report_results())[0]
    assert (report["level"], report["name"]) == ("subject", "sub-01")


def test_each_level_has_its_span_its_parts_and_its_summed_time():
    levels = _timings().levels
    # Top down, each subject followed by its recordings.
    assert [(r["level"], r["name"]) for r in levels] == [
        ("dataset", "ds_meg"), ("subject", "sub-01"), ("recording", "sub-01_task-rest_meg"),
        ("recording", "sub-01_task-noise_meg"), ("subject", "sub-02"), ("recording", "sub-02_task-rest_meg")]
    dataset, sub01, rest, noise, sub02, _ = levels
    # 130 s on the clock; the recordings' 173 s added up plus the 18 s the
    # dataset spent outside them (130 - 112 while one of them ran).
    assert (dataset["elapsed_seconds"], dataset["parts"]) == (130.0, "3 recordings")
    assert dataset["summed_seconds"] == pytest.approx(173.0 + 18.0)
    # sub-01: from its first recording's start to its last one's end, its
    # recordings' times added up.
    assert (sub01["started"], sub01["ended"], sub01["elapsed_seconds"], sub01["parts"]) == (1000.0, 1061.0, 61.0,
                                                                                            "2 recordings")
    assert sub01["summed_seconds"] == pytest.approx(61.0)
    assert (rest["parts"], noise["parts"], sub02["parts"]) == ("3 stages", "2 stages", "1 recording")
    assert (sub02["elapsed_seconds"], sub02["summed_seconds"]) == (112.0, pytest.approx(112.0))
    assert dataset["elapsed_seconds"] < dataset["summed_seconds"]


def test_every_level_has_a_value_in_every_column():
    for row in _timings().levels:
        for column in ("level", "name", "parts", "started", "ended", "elapsed_seconds", "summed_seconds"):
            assert row[column] not in (None, ""), (row["level"], column)


def test_the_stages_are_the_datasets_own_then_every_recordings_in_order():
    stages = _timings().stages
    assert [(s["level"], s["name"], s["stage_id"]) for s in stages[:3]] == [
        ("dataset", "ds_meg", "setup"), ("dataset", "ds_meg", "computing"),
        ("recording", "sub-01_task-rest_meg", "initial_processing")]
    assert len(stages) == 2 + 8
    assert {s["process"] for s in stages[:2]} == {7}          # the run's own
    assert {s["process"] for s in stages if s["name"] == "sub-02_task-rest_meg"} == {2}
    assert stages[1]["ended"] == 1112.0


def test_a_subjects_gap_is_not_its_work():
    gap = [_result("01", "a.fif", 0, [("STD", 10)], 1), _result("01", "b.fif", 50, [("STD", 10)], 1)]
    levels = timing.timings_of(timing.units_from_results(gap), span=Span(0, 60), name="ds").levels
    subject = next(r for r in levels if r["level"] == "subject")
    assert (subject["elapsed_seconds"], subject["summed_seconds"]) == (60, 20)
    # The dataset's own time is the 40 s when no recording ran.
    assert levels[0]["summed_seconds"] == pytest.approx(20 + 40)


def test_a_level_that_timed_nothing_is_made_of_what_it_made():
    (row,) = timing.timings_of([], span=Span(0, 5), name="ds_a, ds_b", level="datasets", made="1 report").levels
    assert (row["level"], row["name"], row["parts"]) == ("datasets", "ds_a, ds_b", "1 report")
    # All its time is its own: summed as elapsed, never left empty.
    assert row["elapsed_seconds"] == row["summed_seconds"] == 5
    (row,) = timing.timings_of([], span=Span(0, 4), name="ds").levels
    assert (row["parts"], row["summed_seconds"]) == ("0 recordings", 4)


def test_subjects_reports_are_made_of_one_report_and_list_no_stages():
    timings = timing.timings_of(timing.units_from_results(_report_results()), span=Span(0, 6), name="ds",
                                unit="report")
    assert [(r["level"], r["name"], r["parts"]) for r in timings.levels] == [
        ("dataset", "ds", "2 reports"), ("subject", "sub-01", "1 report"), ("subject", "sub-02", "1 report")]
    assert timings.stages == ()


def test_a_run_over_parts_one_after_the_other():
    run = timing.Run(3, name="Calculation")
    run.started = 100.0
    run.add("ds_a", Span(101.0, 141.0), 70.0, "4 recordings")       # two workers: 70 s of work in 40 s
    assert not run.last
    run.add("ds_b", Span(142.0, 152.0), 10.0, "1 GQI attempt")
    run.add("ds_c", Span(160.0, 170.0), 10.0, "1 recording")
    assert run.last
    row = run.row()
    assert (row["level"], row["name"], row["parts"], row["started"], row["ended"], row["elapsed_seconds"]) == (
        "run", "Calculation", "3 datasets", 100.0, 170.0, 70.0)
    # 70 + 10 + 10 of the parts, and the 10 s of the run outside them.
    assert row["summed_seconds"] == pytest.approx(100.0)
    assert "elapsed 1 min 10 s" in run.sentence() and "1 min 40 s of work added up" in run.sentence()


def test_a_run_of_one_part_records_no_run():
    run = timing.Run(1)
    run.add("ds_a", Span(0, 1), 1.0, "1 recording")
    assert not run.last


def test_laps_time_the_phases_one_after_the_other():
    import time
    laps = timing.Laps()
    time.sleep(0.05)
    laps.lap("setup")
    laps.lap("computing")
    assert [p.name for p in laps.phases] == ["setup", "computing"]
    assert sum(p.seconds for p in laps.phases) <= laps.elapsed()
    assert laps.phases[0].started == laps.started and laps.phases[0].seconds >= 0.05
    # Each phase starts when the one before it ended (epoch seconds: compare absolutely).
    assert laps.phases[1].started == pytest.approx(laps.started + laps.phases[0].seconds, abs=1e-3)
    span = laps.span()
    assert span.started == laps.started and span.seconds >= sum(p.seconds for p in laps.phases)


# --------------------------------------------------------------------------- #
# Timing stages
# --------------------------------------------------------------------------- #

def test_a_stage_is_timed_even_when_it_fails():
    timer = timing.StageTimer()
    with timer.stage("STD") as stage:
        pass
    with pytest.raises(RuntimeError):
        with timer.stage("PSD"):
            raise RuntimeError("boom")
    assert [s.name for s in timer.stages] == ["STD", "PSD"]
    assert stage.seconds >= 0


def test_the_stages_add_up_to_the_recordings_time():
    timer = timing.StageTimer()
    with timer.stage("STD"):
        sum(range(10000))
    records = timer.records()
    total = sum(r["seconds"] for r in records)
    assert total == pytest.approx(timer.elapsed(), abs=0.05)
    assert {r["stage"] for r in records} <= {"STD", "other"}
    span = timer.span()
    assert span["started"] == timer.started and span["ended"] - span["started"] == pytest.approx(total, abs=0.05)


def test_work_done_inside_a_stage_on_its_behalf_is_its_own_stage():
    timer = timing.StageTimer()
    with timer.stage("ECG") as stage:
        pass
    stage.seconds = 70.0                      # MEGnet's 60 s were spent inside it
    timer.carve_out(stage, "references", 60.0, started=123.0)
    assert stage.seconds == pytest.approx(10.0)
    assert (timer.stages[-1].name, timer.stages[-1].seconds) == ("references", 60.0)
    timer.carve_out(stage, "references", 99.0, started=0.0)   # never more than the stage held
    assert stage.seconds == 0.0


@pytest.mark.parametrize("name, label", [
    ("/d/sub-01/meg/sub-01_task-rest_meg.fif", "sub-01_task-rest_meg"),
    ("/d/sub-01/meg/sub-01_task-rest_meg.ds/", "sub-01_task-rest_meg"),
    ("sub-01_task-rest_eeg.vhdr", "sub-01_task-rest_eeg"),
    ("sub-01_task-rest_meg.fif.gz", "sub-01_task-rest_meg"),
    ("sub-01_task-rest_meg.con", "sub-01_task-rest_meg"),
    ("notes", "notes"),
])
def test_a_recording_is_named_without_its_extension(name, label):
    assert logs.recording_label(name) == label


# --------------------------------------------------------------------------- #
# The two timings files
# --------------------------------------------------------------------------- #

def test_every_column_of_both_timings_files_is_described_in_order():
    assert tuple(columns.COLUMNS["timings"]) == timing.TIMINGS_COLUMNS
    assert tuple(columns.COLUMNS["stage_timings"]) == timing.STAGE_TIMINGS_COLUMNS
    # Each number of seconds has its duration beside it.
    for header in (timing.TIMINGS_COLUMNS, timing.STAGE_TIMINGS_COLUMNS):
        for i, column in enumerate(header):
            if column.endswith("_seconds"):
                assert header[i + 1] == column[:-len("_seconds")]


def test_the_stage_descriptions_name_every_stage():
    described = columns.COLUMNS["stage_timings"]
    for labels in (timing.PHASE_LABELS, timing.STAGE_LABELS):
        for stage_id, label in labels.items():
            if stage_id == "report":
                continue  # a subject's report: its stages are not listed
            assert label in described["stage"], label
            assert stage_id in described["stage_id"], stage_id


def _written(path, data: bytes):
    """``data`` (a timings file's bytes) written to ``path``, as meg_qc.outputs writes them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _header(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return tuple(next(csv.reader(fh, delimiter="\t")))


_ISO = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}"


def test_the_timings_file_fills_every_column_of_every_level(tmp_path):
    path = _written(tmp_path / "logs" / "run_timings.tsv", timing.timings_tsv(_timings().levels))
    assert _header(path) == timing.TIMINGS_COLUMNS
    table = _read(path)
    assert [r["level"] for r in table] == ["dataset", "subject", "recording", "recording", "subject", "recording"]
    for row in table:
        assert all(value not in ("", "n/a") for value in row.values()), row
        assert re.fullmatch(_ISO, row["started"]) and re.fullmatch(_ISO, row["ended"])
    dataset = table[0]
    assert (dataset["name"], dataset["parts"]) == ("ds_meg", "3 recordings")
    assert (dataset["elapsed_seconds"], dataset["elapsed"]) == ("130.000", "2 min 10 s")
    assert (dataset["summed_seconds"], dataset["summed"]) == ("191.000", "3 min 11 s")
    noise = table[3]
    assert (noise["name"], noise["parts"], noise["elapsed"]) == ("sub-01_task-noise_meg", "2 stages", "6.0 s")


def test_the_stages_file_fills_every_column_of_every_stage(tmp_path):
    path = _written(tmp_path / "logs" / "run_stages.tsv", timing.stage_timings_tsv(_timings().stages))
    assert _header(path) == timing.STAGE_TIMINGS_COLUMNS
    table = _read(path)
    for row in table:
        assert all(value not in ("", "n/a") for value in row.values()), row
    setup, computing, first = table[:3]
    assert (setup["level"], setup["name"], setup["stage"], setup["stage_id"], setup["process"]) == (
        "dataset", "ds_meg", "Settings and the list of recordings", "setup", "7")
    assert (computing["elapsed_seconds"], computing["elapsed"]) == ("112.000", "1 min 52 s")
    assert (first["level"], first["name"], first["stage"], first["stage_id"], first["elapsed"], first["process"]) == (
        "recording", "sub-01_task-rest_meg", "Initial processing", "initial_processing", "12 s", "1")
    assert table[3]["stage"] == "STD" and table[3]["elapsed"] == "3.0 s"


def test_the_durations_in_the_files_follow_the_chosen_format(tmp_path):
    timing.use_duration_format("fixed")
    path = _written(tmp_path / "t.tsv", timing.timings_tsv(_timings().levels))
    dataset = _read(path)[0]
    assert (dataset["elapsed"], dataset["summed"]) == ("0 d 00 h 02 min 10 s", "0 d 00 h 03 min 11 s")
    stage = _read(_written(tmp_path / "s.tsv", timing.stage_timings_tsv(_timings().stages)))[3]
    assert stage["elapsed"] == "0 d 00 h 00 min 03.0 s"


def test_the_timings_files_sit_beside_the_log(tmp_path, capsys):
    log_file = logs.LogFile(tmp_path / "logs" / "2026-11-25_101500_calculation.log",
                            run="2026-11-25_101500_calculation")
    path = timing.end_log_with_timings(_analysis(tmp_path), log_file, timing.units_from_results(_results()),
                                       span=Span(990.0, 1120.0), name="ds", phases=_PHASES)
    log_file.close()
    assert path == tmp_path / "logs" / "2026-11-25_101500_calculation_timings.tsv"
    stages = tmp_path / "logs" / "2026-11-25_101500_calculation_stages.tsv"
    assert _header(stages) == timing.STAGE_TIMINGS_COLUMNS and len(_read(stages)) == 2 + 8
    assert f"Timings written to {path} and {stages.name}" in capsys.readouterr().out


def test_a_log_with_nothing_computed_still_records_its_own_span(tmp_path):
    log_file = logs.LogFile(tmp_path / "logs" / "x.log", run="x")
    path = timing.end_log_with_timings(_analysis(tmp_path), log_file, [], span=Span(0.0, 4.0), name="ds")
    log_file.close()
    (row,) = _read(path)
    assert (row["level"], row["name"], row["parts"]) == ("dataset", "ds", "0 recordings")
    assert (row["elapsed_seconds"], row["summed_seconds"], row["summed"]) == ("4.000", "4.000", "4.0 s")
    # Nothing was timed in stages: no stages file.
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == ["x.log", "x_timings.tsv"]
    text = (tmp_path / "logs" / "x.log").read_text(encoding="utf-8")
    assert "every level in x_timings.tsv)" in text and "every stage" not in text


def test_the_last_log_of_a_run_records_the_whole_run(tmp_path):
    run = timing.Run(2)
    run.started = 100.0
    first = logs.LogFile(tmp_path / "a" / "logs" / "a.log", run="a")
    path_a = timing.end_log_with_timings(_analysis(tmp_path / "a"), first, [], span=Span(101.0, 130.0),
                                         name="ds_a", run=run)
    first.close()
    second = logs.LogFile(tmp_path / "b" / "logs" / "b.log", run="b")
    path_b = timing.end_log_with_timings(_analysis(tmp_path / "b"), second, timing.units_from_results(_results()),
                                         span=Span(990.0 + 141.0, 1120.0 + 141.0), name="ds_b", run=run)
    second.close()
    assert [r["level"] for r in _read(path_a)] == ["dataset"]
    table = _read(path_b)
    assert [r["level"] for r in table[:2]] == ["run", "dataset"]
    assert (table[0]["name"], table[0]["parts"], table[0]["elapsed_seconds"]) == ("Calculation", "2 datasets",
                                                                                  f"{1261.0 - 100.0:.3f}")
    text = (tmp_path / "b" / "logs" / "b.log").read_text(encoding="utf-8")
    assert "The run's 2 datasets" in text and "ds_a" in text and "0 recordings" in text
    assert re.search(r"^  Run +Calculation +2 datasets ", text, re.M)


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #

def _table(style=None, **kwargs):
    if style:
        timing.use_duration_format(style)
    return timing.timing_table(_timings(), workers=2, **kwargs)


def test_the_table_shows_the_files_rows_in_the_same_words():
    lines = _table(files=["x_timings.tsv", "x_stages.tsv"])
    text = "\n".join(lines)
    assert lines[0] == "Timings (every level in x_timings.tsv; every stage in x_stages.tsv)"
    assert lines[2:4] == list(timing.KEY)
    head = next(line for line in lines if line.lstrip().startswith("Level"))
    assert head.split() == ["Level", "Name", "Parts", "Started", "Ended", "Elapsed", "Summed"]
    # Every row of the levels file, in its order, with its level, name and parts.
    start = lines.index(head) + 1
    block = lines[start:start + len(_timings().levels)]
    for line, row in zip(block, _timings().levels):
        assert line.split()[:2] == [timing.LEVEL_LABELS[row["level"]], row["name"]], line
        assert row["parts"] in line
    dataset, sub01 = block[0], block[1]
    assert "2 min 10 s" in dataset and "3 min 11 s" in dataset
    assert "1 min 01 s" in sub01 and "2 recordings" in sub01
    # The hierarchy is drawn: a subject below its dataset, a recording below its subject.
    assert sub01.index("Subject") > dataset.index("Dataset") and block[2].index("Recording") > sub01.index("Subject")
    # 173 s of recording time while at least one of them ran for 112 s.
    assert "2 workers: 3 recordings took 2 min 53 s added up and 1 min 52 s on the clock" in text
    assert "1.5 at a time on average" in text
    assert "Stages of the dataset" in text and "Settings and the list of recordings" in text
    assert "Stages of the recordings, added up over 3 recordings" in text
    for label in ("Initial processing", "STD", "ECG", "Writing results"):
        assert label in text
    slowest = text[text.index("Slowest recordings"):]
    # The slowest first, with its longest stage.
    assert slowest.index("sub-02_task-rest_meg") < slowest.index("sub-01_task-rest_meg")
    assert "ECG, 1 min 30 s" in slowest


def test_the_table_follows_the_chosen_format():
    text = "\n".join(_table("fixed"))
    assert "0 d 00 h 02 min 10 s" in text and "ECG, 0 d 00 h 01 min 30 s" in text
    assert "ECG, 1 min 30 s" not in text
    assert "ECG, 1 min 30 s" in "\n".join(_table("compact"))


def _block(lines, title, columns):
    """The header and rows of the table that starts at ``title``: a header
    line naming ``columns``, or the title line above one."""
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith(title))
    if not all(column in lines[start] for column in columns):
        start += 1
    block = lines[start:]
    return block[:block.index("")] if "" in block else block


@pytest.mark.parametrize("style", timing.DURATION_FORMATS)
def test_the_tables_durations_line_up_on_the_right(style):
    lines = _table(style)
    for title, durations in (("Level", ("Elapsed", "Summed")),
                             ("Stages of the dataset", ("Elapsed",)),
                             ("Stages of the recordings", ("Summed", "Mean per recording")),
                             ("Slowest recordings", ("Elapsed",))):
        block = _block(lines, title, durations)
        assert len(block) > 1, title
        for column in durations:
            end = block[0].index(column) + len(column)
            # Every duration of the column ends where its title ends.
            assert {line[end - 1] for line in block[1:]} == {"s"}, (title, column, block)


def test_reports_are_counted_as_reports():
    timings = timing.timings_of(timing.units_from_results(_report_results()), span=Span(0, 6), name="ds",
                                unit="report")
    text = "\n".join(timing.timing_table(timings, unit="report"))
    assert "2 reports took 8.0 s added up and 5.0 s on the clock" in text and "Slowest reports" in text
    # One stage per report: no stage breakdown, no longest stage.
    assert "Stages of the recordings" not in text and "Longest stage" not in text


def test_other_is_the_last_stage():
    results = [_result("01", "sub-01_task-rest_meg.fif", 0.0, [("other", 1.0), ("report", 1.0), ("STD", 1.0)], 1)]
    timings = timing.timings_of(timing.units_from_results(results), span=Span(0, 3), name="ds")
    names = [line.split("   ")[0].strip() for line in timing.timing_table(timings)]
    assert names.index("STD") < names.index("Report") < names.index("Other (setup, cleanup)")


def test_a_log_ends_with_the_table_and_its_files(tmp_path, capsys):
    with logs.run_log(_analysis(tmp_path), "calculation") as log_file:
        path = timing.end_log_with_timings(_analysis(tmp_path), log_file, timing.units_from_results(_results()),
                                           span=Span(990.0, 1120.0), name="ds", workers=2)
    text = log_file.path.read_text(encoding="utf-8")
    assert path is not None and path.is_file()
    assert path.name in text and path.name.replace("_timings", "_stages") in text and "Slowest recordings" in text
    # The table comes before the line that closes the log.
    assert text.index("Slowest recordings") < text.index("Finished ")
    assert "Timings written to" in capsys.readouterr().out


def test_a_recording_returns_its_timings_even_when_it_crashes(monkeypatch, tmp_path):
    from meg_qc.calculation import meg_qc_pipeline as pipe

    def crash(*, timer, **kw):
        with timer.stage("initial_processing"):
            pass
        raise RuntimeError("worker exploded")

    monkeypatch.setattr(pipe, "process_one_recording", crash)
    out = pipe.process_one_recording_safe(
        sub="01", data_file="/d/sub-01_task-rest_meg.fif", analysis=_analysis(tmp_path),
        all_qc_params={}, internal_qc_params={})
    assert out["status"] == "failed"
    assert [t["stage"] for t in out["timings"]][0] == "initial_processing"
    assert out["process"] > 0
    assert out["span"]["started"] <= out["span"]["ended"]


_QT_BLOCKED = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("PyQt6", "PyQt5", "PySide6", "PySide2"):
            raise ImportError("blocked by the test: " + name)
        return None
sys.meta_path.insert(0, _Block())
from meg_qc import preferences, timing
print(timing.use_duration_format(), sorted(m for m in sys.modules if m.split(".")[0] in ("PyQt6", "PyQt5")))
"""


def test_the_command_line_reads_the_preference_without_qt(tmp_path):
    """The calculation, the reports and their workers read the duration
    format with no Qt: the GUI's own stores (QSettings) are not where it is."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    folder = tmp_path / "settings"
    preferences.write("display", "duration_format", "fixed", path=folder / preferences.FILE_NAME)
    env = dict(os.environ, MEEGQC_SETTINGS_DIR=str(folder))
    done = subprocess.run([sys.executable, "-c", _QT_BLOCKED], capture_output=True, text=True, env=env,
                          cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "fixed []"


# --------------------------------------------------------------------------- #
# A command's run over several datasets and reports
# --------------------------------------------------------------------------- #

def _empty_dataset(root, name, calculated=False):
    import json
    ds = root / name
    (ds / "sub-01" / "meg").mkdir(parents=True)
    (ds / "dataset_description.json").write_text(json.dumps({"Name": name, "BIDSVersion": "1.9.0"}))
    if calculated:
        calc = ds / "derivatives" / "MEEGqc" / "calculation" / "sub-01" / "meg"
        calc.mkdir(parents=True)
        (calc / "sub-01_task-rest_desc-STDs_meg.tsv").write_text("x\n1\n")
    return ds


def _timings_of(ds, kind="timings"):
    from meg_qc.outputs import scan, select
    root = ds / "derivatives" / "MEEGqc"
    found = select(scan(Analysis(root=root, source=root, dataset=ds)), kind)
    return {f.param("run_log").split("_", 2)[2]: _read(f.path) for f in found}


def test_a_calculation_of_two_datasets_records_the_whole_run_in_the_last_log(tmp_path):
    from pathlib import Path

    import meg_qc
    from meg_qc.test import run_calculation_dispatch

    settings = Path(meg_qc.__file__).parent / "settings"
    first, second = _empty_dataset(tmp_path, "ds_a"), _empty_dataset(tmp_path, "ds_b")
    log = []
    run_calculation_dispatch([str(first), str(second)], str(settings / "settings.ini"),
                             str(settings / "settings_internal.ini"), logger=log.append)
    (rows_a,) = _timings_of(first).values()
    (rows_b,) = _timings_of(second).values()
    # Nothing to compute in either: each dataset is made of 0 recordings.
    assert [(r["level"], r["name"], r["parts"]) for r in rows_a] == [("dataset", "ds_a", "0 recordings")]
    assert [(r["level"], r["name"], r["parts"]) for r in rows_b] == [("run", "Calculation", "2 datasets"),
                                                                     ("dataset", "ds_b", "0 recordings")]
    assert rows_b[0]["started"] < rows_a[0]["started"] and rows_b[0]["ended"] == rows_b[1]["ended"]
    # The dataset's own stages, in the stages file beside each.
    (stages_a,) = _timings_of(first, "stage_timings").values()
    assert {r["level"] for r in stages_a} == {"dataset"} and stages_a[-1]["stage_id"] == "finish"
    assert any(line.startswith("[Calculation] All datasets finished: elapsed ") for line in log), log


def test_a_report_run_records_every_step_and_the_whole_run_in_its_last_log(tmp_path, monkeypatch):
    from meg_qc.test import run_plotting_dispatch

    first, second = _empty_dataset(tmp_path, "ds_a", True), _empty_dataset(tmp_path, "ds_b", True)

    def subject_reports(ds, **kw):
        return timing.units_from_results([{"sub": "01", "recording": "", "process": 1,
                                           "span": {"started": 0.0, "ended": 2.0},
                                           "timings": [{"stage": "report", "started": 0.0, "seconds": 2.0}]}])

    monkeypatch.setattr("meg_qc.report.build.make_subject_reports", subject_reports)
    monkeypatch.setattr("meg_qc.report.dataset_build.make_dataset_reports", lambda *a, **kw: None)
    monkeypatch.setattr("meg_qc.report.multi_build.make_multi_dataset_reports", lambda *a, **kw: None)
    log = []
    run_plotting_dispatch([str(first), str(second)], all_reports=True, logger=log.append)
    first_logs, second_logs = _timings_of(first), _timings_of(second)
    # Subject reports and the one dataset report (QA and QC) for each, the one multi-dataset report (QA and QC) in
    # the first dataset's logs: five steps.
    assert sorted(first_logs) == ["plotting-dataset", "plotting-multi", "plotting-subject"]
    assert sorted(second_logs) == ["plotting-dataset", "plotting-subject"]
    assert [(r["level"], r["name"], r["parts"]) for r in first_logs["plotting-subject"]] == [
        ("dataset", "ds_a", "1 report"), ("subject", "sub-01", "1 report")]
    assert [(r["level"], r["parts"]) for r in first_logs["plotting-dataset"]] == [("dataset", "1 report")]
    last = first_logs["plotting-multi"]
    assert [(r["level"], r["name"], r["parts"]) for r in last] == [("run", "Reports", "5 steps"),
                                                                    ("datasets", "ds_a, ds_b", "1 report")]
    others = [rows for kind, rows in list(first_logs.items()) + list(second_logs.items()) if rows is not last]
    assert all(r["level"] != "run" for rows in others for r in rows)
    # A report's one stage is no breakdown: no stages file.
    assert _timings_of(first, "stage_timings") == {} == _timings_of(second, "stage_timings")
    assert any(line.startswith("[Plotting] All reports finished: elapsed ") for line in log), log


def test_a_gqi_run_of_two_datasets_records_the_whole_run_in_the_last_log(tmp_path, monkeypatch):
    from pathlib import Path

    import meg_qc
    from meg_qc.test import run_gqi_dispatch

    monkeypatch.setattr("meg_qc.calculation.metrics.summary_report_GQI.generate_gqi_summary", lambda *a: None)
    first, second = _empty_dataset(tmp_path, "ds_a", True), _empty_dataset(tmp_path, "ds_b", True)
    log = []
    run_gqi_dispatch([str(first), str(second)], str(Path(meg_qc.__file__).parent / "settings" / "settings.ini"),
                     logger=log.append)
    assert [(r["level"], r["parts"]) for r in _timings_of(first)["gqi"]] == [("dataset", "1 GQI attempt")]
    assert [(r["level"], r["name"], r["parts"]) for r in _timings_of(second)["gqi"]] == [
        ("run", "Global Quality Index", "2 datasets"), ("dataset", "ds_b", "1 GQI attempt")]
    assert any(line.startswith("[GQI] All datasets finished: elapsed ") for line in log), log


def test_a_unit_whose_stages_have_no_start_spans_its_summed_time_from_zero():
    (unit,) = timing.units_from_results([None, {}, {"recording": "", "timings": []},
                                        {"file": "/d/sub-01_task-x_meg.fif", "process": 3,
                                         "timings": [{"stage": "STD", "seconds": 2.0}, {"stage": "PSD"}]}])
    assert (unit["level"], unit["name"], unit["subject"]) == ("recording", "sub-01_task-x_meg", "")
    assert (unit["span"], unit["summed_seconds"]) == (Span(0.0, 2.0), 2.0)
    assert [(s["started"], s["ended"], s["elapsed_seconds"]) for s in unit["stages"]] == [(None, None, 2.0),
                                                                                          (None, None, 0.0)]


def test_a_recording_without_a_subject_has_no_subject_level_and_unknown_times_read_n_a(tmp_path):
    units = timing.units_from_results([{"recording": "rec_meg", "process": 1,
                                        "timings": [{"stage": "STD", "started": None, "seconds": 1.0}]}])
    timings = timing.timings_of(units, span=Span(0.0, 1.0), name="ds", phases=[timing.Phase("setup", None, 1.0)])
    assert [row["level"] for row in timings.levels] == ["dataset", "recording"]
    setup, stage = _read(_written(tmp_path / "s.tsv", timing.stage_timings_tsv(timings.stages)))
    assert (setup["stage_id"], setup["started"], stage["started"], stage["ended"]) == ("setup", "n/a", "n/a", "n/a")
    (line,) = [x for x in timing.timing_table(timings, files=["t.tsv"]) if "Settings and the list" in x]
    assert line.split()[-4:] == ["n/a", "n/a", "1.0", "s"]
