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
    (0, "0 s"),
    (0.4, "0 s"),
    (0.5, "1 s"),
    (42, "42 s"),
    (59.6, "1 min 00 s"),
    (373.2, "6 min 13 s"),
    (3599.5, "1 h 00 min 00 s"),
    (2 * 3600 + 5 * 60 + 3, "2 h 05 min 03 s"),
    (86400, "1 d 00 h 00 min 00 s"),
    (86400 + 3 * 3600 + 12, "1 d 03 h 00 min 12 s"),
    (12 * 86400 + 59, "12 d 00 h 00 min 59 s"),
    (-4, "0 s"),
])
def test_a_compact_duration_shows_only_the_units_it_needs(seconds, text):
    assert format_duration(seconds, "compact") == text


@pytest.mark.parametrize("seconds, text", [
    (0, "0 d 00 h 00 min 00 s"),
    (0.4, "0 d 00 h 00 min 00 s"),
    (0.5, "0 d 00 h 00 min 01 s"),
    (59.6, "0 d 00 h 01 min 00 s"),
    (373.2, "0 d 00 h 06 min 13 s"),
    (3599.5, "0 d 01 h 00 min 00 s"),
    (25 * 3600 + 61, "1 d 01 h 01 min 01 s"),
    (-4, "0 d 00 h 00 min 00 s"),
])
def test_a_fixed_duration_is_written_with_every_unit(seconds, text):
    assert format_duration(seconds, "fixed") == text


@pytest.mark.parametrize("style", timing.DURATION_FORMATS)
@pytest.mark.parametrize("value", [None, math.nan, math.inf, "soon"])
def test_a_duration_that_is_not_a_number_reads_n_a(value, style):
    assert format_duration(value, style) == "n/a"


def test_fixed_durations_under_ten_days_line_up():
    widths = {len(format_duration(s, "fixed")) for s in (0, 1, 61, 3599, 3600, 86399, 9 * 86400)}
    assert widths == {len("0 d 00 h 00 min 00 s")}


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
    assert "sub-01_task-rest_meg took 0 d 00 h 00 min 00 s." in capsys.readouterr().out
    assert out["span"]["started"] <= out["span"]["ended"]


def test_a_subject_reports_worker_writes_its_durations_as_the_run_that_started_it(monkeypatch, capsys):
    from meg_qc.plotting import meg_qc_plots

    monkeypatch.setattr(meg_qc_plots, "process_subject", lambda **kw: None)
    out = meg_qc_plots._timed_subject_report("01", duration_format="fixed")
    assert "Report for sub-01 took 0 d 00 h 00 min 00 s." in capsys.readouterr().out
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


def _results():
    """Three recordings of two subjects on two workers (synthetic clock):
    sub-01's two ran one after the other in process 1, sub-02's beside them
    in process 2."""
    def result(sub, name, start, stages, process):
        rows, t = [], start
        for stage, seconds in stages:
            rows.append({"stage": stage, "started": t, "seconds": seconds})
            t += seconds
        return {"sub": sub, "recording": name, "process": process, "timings": rows,
                "span": {"started": start, "ended": t}}
    return [
        result("01", "sub-01_task-rest_meg.fif", 1000.0, [("initial_processing", 12.0), ("STD", 3.0), ("ECG", 40.0)], 1),
        result("01", "sub-01_task-noise_meg.fif", 1055.0, [("initial_processing", 5.0), ("STD", 1.0)], 1),
        result("02", "sub-02_task-rest_meg.fif", 1000.0, [("initial_processing", 20.0), ("ECG", 90.0), ("write", 2.0)], 2),
        None,
    ]


def test_a_runs_results_become_a_row_per_recording_then_its_stages():
    rows = timing.rows_from_results(_results())
    assert len(rows) == 3 + 8
    assert rows[0] == {"level": "recording", "subject": "sub-01", "recording": "sub-01_task-rest_meg", "stage": "",
                       "started": 1000.0, "ended": 1055.0, "seconds": 55.0, "summed_seconds": 55.0, "parts": 3,
                       "process": 1}
    assert rows[1] == {"level": "stage", "subject": "sub-01", "recording": "sub-01_task-rest_meg",
                       "stage": "initial_processing", "started": 1000.0, "ended": 1012.0, "seconds": 12.0,
                       "process": 1}


def test_each_level_has_its_span_and_its_summed_time():
    rows = timing.level_rows(timing.rows_from_results(_results()), span=Span(990.0, 1120.0),
                             phases=[timing.Phase("setup", 990.0, 10.0), timing.Phase("computing", 1000.0, 112.0)])
    levels = [r["level"] for r in rows]
    assert levels[:5] == ["dataset", "phase", "phase", "subject", "subject"]
    dataset = rows[0]
    # 130 s on the clock; the recordings' 173 s added up plus the 18 s the
    # dataset spent outside them (130 - 112 while one of them ran).
    assert dataset["seconds"] == 130.0
    assert dataset["summed_seconds"] == pytest.approx(173.0 + 18.0)
    assert dataset["parts"] == 3
    sub01, sub02 = rows[3], rows[4]
    # sub-01: from its first recording's start to its last one's end, its
    # recordings' times added up.
    assert (sub01["subject"], sub01["started"], sub01["ended"], sub01["seconds"]) == ("sub-01", 1000.0, 1061.0, 61.0)
    assert sub01["summed_seconds"] == pytest.approx(61.0) and sub01["parts"] == 2
    assert (sub02["seconds"], sub02["summed_seconds"]) == (112.0, pytest.approx(112.0))
    assert dataset["seconds"] < dataset["summed_seconds"]


def test_a_subjects_gap_is_not_its_work():
    gap = [{"sub": "01", "recording": "a.fif", "process": 1, "span": {"started": 0, "ended": 10},
            "timings": [{"stage": "STD", "started": 0, "seconds": 10}]},
           {"sub": "01", "recording": "b.fif", "process": 1, "span": {"started": 50, "ended": 60},
            "timings": [{"stage": "STD", "started": 50, "seconds": 10}]}]
    rows = timing.level_rows(timing.rows_from_results(gap), span=Span(0, 60))
    subject = next(r for r in rows if r["level"] == "subject")
    assert (subject["seconds"], subject["summed_seconds"]) == (60, 20)
    # The dataset's own time is the 40 s when no recording ran.
    assert rows[0]["summed_seconds"] == pytest.approx(20 + 40)


def test_a_level_without_timed_parts_has_no_summed_time():
    (row,) = timing.level_rows([], span=Span(0, 5), level="datasets")
    assert (row["level"], row["seconds"], row["summed_seconds"], row["parts"]) == ("datasets", 5, None, None)


def test_a_run_over_parts_one_after_the_other():
    run = timing.Run(3)
    run.started = 100.0
    run.add("ds_a", Span(101.0, 141.0), 70.0)       # two workers: 70 s of work in 40 s
    assert not run.last
    run.add("ds_b", Span(142.0, 152.0), None)       # parts not timed: its elapsed
    run.add("ds_c", Span(160.0, 170.0), 10.0)
    assert run.last
    row = run.row()
    assert (row["level"], row["started"], row["ended"], row["seconds"], row["parts"]) == ("run", 100.0, 170.0,
                                                                                          70.0, 3)
    # 70 + 10 + 10 of the parts, and the 10 s of the run outside them.
    assert row["summed_seconds"] == pytest.approx(100.0)
    assert "elapsed 1 min 10 s" in run.sentence() and "1 min 40 s of work added up" in run.sentence()


def test_a_run_of_one_part_records_no_run():
    run = timing.Run(1)
    run.add("ds_a", Span(0, 1), 1.0)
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
# The timings file
# --------------------------------------------------------------------------- #

def test_every_column_of_the_timings_file_is_described_in_order():
    assert tuple(columns.COLUMNS["timings"]) == timing.TIMINGS_COLUMNS
    # The six columns M1 wrote keep their names and places.
    assert timing.TIMINGS_COLUMNS[:6] == ("subject", "recording", "stage", "started", "seconds", "process")


def _read(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def test_the_timings_file_holds_every_level_with_its_span_and_summed_time(tmp_path):
    rows = timing.level_rows(timing.rows_from_results(_results()), span=Span(990.0, 1120.0), process=7,
                             phases=[timing.Phase("setup", 990.0, 10.0)])
    path = timing.write_timings(tmp_path / "logs" / "run_timings.tsv", rows)
    with open(path, encoding="utf-8", newline="") as fh:
        assert tuple(next(csv.reader(fh, delimiter="\t"))) == timing.TIMINGS_COLUMNS
    table = _read(path)
    assert [r["level"] for r in table[:5]] == ["dataset", "phase", "subject", "subject", "recording"]
    dataset = table[0]
    assert (dataset["subject"], dataset["recording"], dataset["stage"], dataset["process"]) == ("n/a",) * 3 + ("7",)
    assert (dataset["seconds"], dataset["summed_seconds"], dataset["parts"]) == ("130.000", "191.000", "3")
    for key in ("started", "ended"):
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}", dataset[key])
    assert table[1]["stage"] == "setup" and table[1]["summed_seconds"] == "n/a"
    stage = next(r for r in table if r["level"] == "stage")
    assert (stage["stage"], stage["seconds"], stage["summed_seconds"], stage["parts"]) == ("initial_processing",
                                                                                        "12.000", "n/a", "n/a")
    assert len(table) == len(rows)


def test_the_timings_file_sits_beside_the_log(tmp_path):
    log_file = logs.LogFile(tmp_path / "logs" / "2026-11-25_101500_calculation.log",
                            run="2026-11-25_101500_calculation")
    path = timing.end_log_with_timings(_analysis(tmp_path), log_file, timing.rows_from_results(_results()),
                                       span=Span(990.0, 1120.0), name="ds")
    log_file.close()
    assert path == tmp_path / "logs" / "2026-11-25_101500_calculation_timings.tsv"


def test_a_log_with_nothing_computed_still_records_its_own_span(tmp_path):
    log_file = logs.LogFile(tmp_path / "logs" / "x.log", run="x")
    path = timing.end_log_with_timings(_analysis(tmp_path), log_file, [], span=Span(0.0, 4.0), name="ds")
    log_file.close()
    (row,) = _read(path)
    assert (row["level"], row["seconds"], row["summed_seconds"], row["parts"]) == ("dataset", "4.000", "n/a", "n/a")
    assert "every level:" in (tmp_path / "logs" / "x.log").read_text(encoding="utf-8")


def test_the_last_log_of_a_run_records_the_whole_run(tmp_path):
    run = timing.Run(2)
    run.started = 100.0
    first = logs.LogFile(tmp_path / "a" / "logs" / "a.log", run="a")
    path_a = timing.end_log_with_timings(_analysis(tmp_path / "a"), first, [], span=Span(101.0, 130.0),
                                         name="ds_a", run=run)
    first.close()
    second = logs.LogFile(tmp_path / "b" / "logs" / "b.log", run="b")
    path_b = timing.end_log_with_timings(_analysis(tmp_path / "b"), second, timing.rows_from_results(_results()),
                                         span=Span(990.0 + 141.0, 1120.0 + 141.0), name="ds_b", run=run)
    second.close()
    assert [r["level"] for r in _read(path_a)] == ["dataset"]
    table = _read(path_b)
    assert [r["level"] for r in table[:2]] == ["run", "dataset"]
    assert (table[0]["seconds"], table[0]["parts"]) == (f"{1261.0 - 100.0:.3f}", "2")
    text = (tmp_path / "b" / "logs" / "b.log").read_text(encoding="utf-8")
    assert "Run over 2 datasets" in text and "The whole run" in text and "ds_a" in text


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #

def _table(style=None, **kwargs):
    if style:
        timing.use_duration_format(style)
    rows = timing.level_rows(timing.rows_from_results(_results()), span=Span(990.0, 1120.0),
                             phases=[timing.Phase("setup", 990.0, 10.0), timing.Phase("computing", 1000.0, 112.0)])
    return timing.timing_table(rows, name="ds_meg", workers=2, **kwargs)


def test_the_table_says_how_long_each_level_took_and_where_the_time_went():
    lines = _table(detail_file="x_timings.tsv")
    text = "\n".join(lines)
    assert lines[0] == "Timings (every level, recording and stage: x_timings.tsv)"
    head = next(line for line in lines if line.lstrip().startswith("Level"))
    for column in ("Name", "Started", "Ended", "Elapsed", "Summed", "Parts"):
        assert column in head
    dataset = next(line for line in lines if line.lstrip().startswith("Dataset"))
    assert "ds_meg" in dataset and "2 min 10 s" in dataset and "3 min 11 s" in dataset and "3 recordings" in dataset
    sub01 = next(line for line in lines if line.lstrip().startswith("Subject") and "sub-01" in line)
    assert "1 min 01 s" in sub01 and "2 recordings" in sub01
    # 173 s of recording time while at least one of them ran for 112 s.
    assert "2 workers: 3 recordings took 2 min 53 s added up and 1 min 52 s on the clock" in text
    assert "1.5 at a time on average" in text
    assert "Settings and the list of recordings" in text and "Computing the recordings" in text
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


@pytest.mark.parametrize("style", timing.DURATION_FORMATS)
def test_the_tables_durations_line_up_on_the_right(style):
    lines = _table(style)
    for title, durations in (("Level", ("Elapsed", "Summed")), ("Stage", ("Summed", "Mean per recording")),
                             ("Phase", ("Elapsed",)), ("Slowest recordings", ("Elapsed",))):
        start = next(i for i, line in enumerate(lines) if line.lstrip().startswith(title))
        block = lines[start:]
        block = block[:block.index("")] if "" in block else block
        assert len(block) > 1, title
        for column in durations:
            end = block[0].index(column) + len(column)
            # Every duration of the column ends where its title ends.
            assert {line[end - 1] for line in block[1:]} == {"s"}, (title, column, block)


def test_reports_are_counted_as_reports():
    results = [{"sub": "01", "recording": "", "process": 1, "span": {"started": 0, "ended": 3},
                "timings": [{"stage": "report", "started": 0, "seconds": 3}]},
               {"sub": "02", "recording": "", "process": 2, "span": {"started": 0, "ended": 5},
                "timings": [{"stage": "report", "started": 0, "seconds": 5}]}]
    rows = timing.level_rows(timing.rows_from_results(results), span=Span(0, 6))
    assert [r["level"] for r in rows if r["level"] != "stage"] == ["dataset", "subject", "subject"]
    text = "\n".join(timing.timing_table(rows, name="ds", unit="report"))
    assert "2 reports took 8 s added up and 5 s on the clock" in text and "Slowest reports" in text
    # One stage per report: no stage breakdown, no longest stage.
    assert "Mean per report" not in text and "Longest stage" not in text


def test_other_is_the_last_stage():
    rows = timing.rows_from_results(_results())
    rows.append({"level": "stage", "subject": "sub-01", "recording": "sub-01_task-rest_meg", "stage": "other",
                 "seconds": 1.0})
    rows.append({"level": "stage", "subject": "sub-01", "recording": "sub-01_task-rest_meg", "stage": "report",
                 "seconds": 1.0})
    lines = timing.timing_table(timing.level_rows(rows, span=Span(990.0, 1120.0)))
    names = [line.split("   ")[0].strip() for line in lines]
    assert names.index("Report") < names.index("Other (setup, cleanup)")


def test_a_log_ends_with_the_table_and_its_file(tmp_path, capsys):
    with logs.run_log(_analysis(tmp_path), "calculation") as log_file:
        path = timing.end_log_with_timings(_analysis(tmp_path), log_file, timing.rows_from_results(_results()),
                                           span=Span(990.0, 1120.0), name="ds", workers=2)
    text = log_file.path.read_text(encoding="utf-8")
    assert path is not None and path.is_file()
    assert path.name in text and "Slowest recordings" in text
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


def _timings_of(ds):
    from meg_qc.outputs import scan, select
    root = ds / "derivatives" / "MEEGqc"
    found = select(scan(Analysis(root=root, source=root, dataset=ds)), "timings")
    return {f.path.name.split("_", 2)[2].replace("_timings.tsv", ""): _read(f.path) for f in found}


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
    assert [r["level"] for r in rows_a] == ["dataset"] + ["phase"] * (len(rows_a) - 1)
    assert rows_b[0]["level"] == "run" and rows_b[0]["parts"] == "2"
    assert rows_b[0]["started"] < rows_a[0]["started"] and rows_b[0]["ended"] == rows_b[1]["ended"]
    assert any(line.startswith("[Calculation] All datasets finished: elapsed ") for line in log), log


def test_a_report_run_records_every_report_and_the_whole_run_in_its_last_log(tmp_path, monkeypatch):
    from meg_qc.test import run_plotting_dispatch

    first, second = _empty_dataset(tmp_path, "ds_a", True), _empty_dataset(tmp_path, "ds_b", True)

    def subject_reports(ds, **kw):
        return timing.rows_from_results([{"sub": "01", "recording": "", "process": 1,
                                          "span": {"started": 0.0, "ended": 2.0},
                                          "timings": [{"stage": "report", "started": 0.0, "seconds": 2.0}]}])

    monkeypatch.setattr("meg_qc.plotting.meg_qc_plots.make_plots_meg_qc", subject_reports)
    for name in ("meg_qc_dataset_plots.make_dataset_plots_meg_qc",
                 "meg_qc_multi_dataset_plots.make_multi_dataset_plots_meg_qc",
                 "meg_qc_dataset_qc_plots.make_dataset_qc_plots_meg_qc",
                 "meg_qc_dataset_qc_plots.make_dataset_qc_plots_multi_meg_qc"):
        monkeypatch.setattr(f"meg_qc.plotting.{name}", lambda *a, **kw: None)
    log = []
    run_plotting_dispatch([str(first), str(second)], all_modes=True, logger=log.append)
    first_logs, second_logs = _timings_of(first), _timings_of(second)
    # Subject reports, dataset QA and QC reports for each, the two
    # multi-dataset reports in the first dataset's logs: eight reports.
    assert sorted(first_logs) == ["plotting-dataset", "plotting-multi", "plotting-qc", "plotting-qc-multi",
                                  "plotting-subject"]
    assert sorted(second_logs) == ["plotting-dataset", "plotting-qc", "plotting-subject"]
    assert [r["level"] for r in first_logs["plotting-subject"][:3]] == ["dataset", "subject", "stage"]
    assert first_logs["plotting-multi"][0]["level"] == "datasets"
    last = first_logs["plotting-qc-multi"]
    assert [r["level"] for r in last] == ["run", "datasets"] and last[0]["parts"] == "8"
    others = [rows for kind, rows in list(first_logs.items()) + list(second_logs.items()) if rows is not last]
    assert all(r["level"] != "run" for rows in others for r in rows)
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
    assert [r["level"] for r in _timings_of(first)["gqi"]] == ["dataset"]
    assert [r["level"] for r in _timings_of(second)["gqi"]] == ["run", "dataset"]
    assert any(line.startswith("[GQI] All datasets finished: elapsed ") for line in log), log
