"""Durations at a fixed width, and the timings a run's log ends with."""
import csv
import math
import re

import pytest

from meg_qc import logs
from meg_qc import timing
from meg_qc.outputs import Analysis
from meg_qc.timing import format_duration


def _analysis(root):
    return Analysis(root=root, source=root, dataset=root.parent)


@pytest.mark.parametrize("seconds, text", [
    (0, "0 d 00 h 00 min 00 s"),
    (0.49, "0 d 00 h 00 min 00 s"),
    (0.5, "0 d 00 h 00 min 01 s"),
    (59.6, "0 d 00 h 01 min 00 s"),
    (373.2, "0 d 00 h 06 min 13 s"),
    (3600, "0 d 01 h 00 min 00 s"),
    (25 * 3600 + 61, "1 d 01 h 01 min 01 s"),
    (-4, "0 d 00 h 00 min 00 s"),
])
def test_a_duration_is_written_with_every_unit(seconds, text):
    assert format_duration(seconds) == text


@pytest.mark.parametrize("value", [None, math.nan, math.inf, "soon"])
def test_a_duration_that_is_not_a_number_reads_n_a(value):
    assert format_duration(value) == "n/a"


def test_durations_under_ten_days_line_up():
    widths = {len(format_duration(s)) for s in (0, 1, 61, 3599, 3600, 86399, 9 * 86400)}
    assert widths == {len("0 d 00 h 00 min 00 s")}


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


def test_laps_time_the_phases_one_after_the_other():
    laps = timing.Laps()
    laps.lap("first")
    laps.lap("second")
    assert [label for label, _ in laps.phases] == ["first", "second"]
    assert sum(sec for _, sec in laps.phases) <= laps.elapsed()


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


def _results():
    def result(sub, name, stages):
        return {"sub": sub, "recording": name, "process": 4242,
                "timings": [{"stage": s, "started": 1764064800.0, "seconds": sec} for s, sec in stages]}
    return [
        result("01", "sub-01_task-rest_meg.fif", [("initial_processing", 12.0), ("STD", 3.0), ("ECG", 40.0)]),
        result("01", "sub-01_task-noise_meg.fif", [("initial_processing", 5.0), ("STD", 1.0)]),
        result("02", "sub-02_task-rest_meg.fif", [("initial_processing", 20.0), ("ECG", 90.0), ("write", 2.0)]),
        None,
    ]


def test_a_runs_results_become_one_row_per_recording_and_stage():
    rows = timing.rows_from_results(_results())
    assert len(rows) == 8
    assert rows[0] == {"subject": "sub-01", "recording": "sub-01_task-rest_meg",
                       "stage": "initial_processing", "started": 1764064800.0,
                       "seconds": 12.0, "process": 4242}


def test_the_timings_file_is_tab_separated_with_its_columns(tmp_path):
    rows = timing.rows_from_results(_results())
    path = timing.write_timings(tmp_path / "logs" / "run_timings.tsv", rows)
    with open(path, encoding="utf-8", newline="") as fh:
        table = list(csv.reader(fh, delimiter="\t"))
    assert tuple(table[0]) == timing.TIMINGS_COLUMNS
    assert table[1][4] == "12.000"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}", table[1][3])
    assert len(table) == 1 + len(rows)


def test_the_timings_file_sits_beside_the_log(tmp_path):
    log_file = logs.LogFile(tmp_path / "logs" / "2026-11-25_101500_calculation.log",
                            run="2026-11-25_101500_calculation")
    path = timing.end_log_with_timings(_analysis(tmp_path), log_file, timing.rows_from_results(_results()),
                                       wall_seconds=1.0)
    log_file.close()
    assert path == tmp_path / "logs" / "2026-11-25_101500_calculation_timings.tsv"


def test_the_table_says_where_the_time_went():
    rows = timing.rows_from_results(_results())
    lines = timing.timing_table(rows, wall_seconds=100.0, workers=2,
                                phases=[("Computing the recordings", 95.0)], detail_file="x_timings.tsv")
    text = "\n".join(lines)
    assert lines[0] == "Timings (every recording and stage: x_timings.tsv)"
    assert "Wall time" in text and "2 worker(s)" in text
    # 173 s of recording time in 100 s of wall time.
    assert "0 d 00 h 02 min 53 s" in text and "1.7 at a time on average" in text
    assert "Computing the recordings" in text
    for label in ("Initial processing", "STD", "ECG", "Writing results"):
        assert label in text
    assert "sub-01" in text and "sub-02" in text
    slowest = text[text.index("Slowest recordings"):]
    # The slowest first, with its longest stage.
    assert slowest.index("sub-02_task-rest_meg") < slowest.index("sub-01_task-rest_meg")
    assert "ECG, 0 d 00 h 01 min 30 s" in slowest


def test_the_tables_columns_line_up():
    rows = timing.rows_from_results(_results())
    lines = timing.timing_table(rows, wall_seconds=100.0, workers=2)
    stage_block = lines[lines.index(next(line for line in lines if line.lstrip().startswith("Stage"))):]
    stage_block = stage_block[:stage_block.index("")]
    starts = {line.index(" d ") for line in stage_block[1:]}
    assert len(starts) == 1, stage_block


def test_reports_are_counted_as_reports():
    results = [{"sub": "01", "recording": "", "process": 1, "timings": [{"stage": "report", "started": 0, "seconds": 3}]},
               {"sub": "02", "recording": "", "process": 1, "timings": [{"stage": "report", "started": 0, "seconds": 5}]}]
    text = "\n".join(timing.timing_table(timing.rows_from_results(results), wall_seconds=6, unit="report"))
    assert "Reports, summed" in text and "Slowest reports" in text
    # One stage per report: no stage breakdown, no longest stage.
    assert "Mean per report" not in text and "Longest stage" not in text


def test_other_is_the_last_stage():
    rows = timing.rows_from_results(_results())
    rows.append({"subject": "sub-01", "recording": "sub-01_task-rest_meg", "stage": "other", "seconds": 1.0})
    rows.append({"subject": "sub-01", "recording": "sub-01_task-rest_meg", "stage": "report", "seconds": 1.0})
    lines = timing.timing_table(rows, wall_seconds=100.0)
    names = [line.split("   ")[0].strip() for line in lines]
    assert names.index("Report") < names.index("Other (setup, cleanup)")


def test_a_log_ends_with_the_table_and_its_file(tmp_path, capsys):
    with logs.run_log(_analysis(tmp_path), "calculation") as log_file:
        path = timing.end_log_with_timings(_analysis(tmp_path), log_file, timing.rows_from_results(_results()),
                                           wall_seconds=100.0, workers=2)
    text = log_file.path.read_text(encoding="utf-8")
    assert path is not None and path.is_file()
    assert path.name in text and "Slowest recordings" in text
    # The table comes before the line that closes the log.
    assert text.index("Slowest recordings") < text.index("Finished ")
    assert "Timings by recording and stage written to" in capsys.readouterr().out


def test_nothing_timed_writes_no_file(tmp_path):
    log_file = logs.LogFile(tmp_path / "logs" / "x.log")
    assert timing.end_log_with_timings(_analysis(tmp_path), log_file, [], wall_seconds=1.0) is None
    log_file.close()
    assert not (tmp_path / "logs" / "x_timings.tsv").exists()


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
