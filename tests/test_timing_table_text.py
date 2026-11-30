"""The exact text of the timings table a run's log ends with
(:func:`meg_qc.timing.timing_table`), line for line, in every form it takes.

The golden runs compare run logs for presence only, so these lines are what
holds the table's words, columns and order. Times are local times of fixed
days, so the clock reads the same in every time zone."""
import datetime as dt

import pytest

from meg_qc import timing
from meg_qc.timing import Phase, Run, Span, Timings


def _at(day, hour, minute, second=0.0):
    """Seconds since the epoch of 2026-11-<day> <hour>:<minute> local time,
    plus ``second``."""
    return dt.datetime(2026, 11, day, hour, minute).timestamp() + second


def _result(sub, name, start, stages, process):
    """What one worker returns for a recording (or, without a name, for a
    subject's report): its stages one after the other from ``start``."""
    rows, t = [], start
    for stage, seconds in stages:
        rows.append({"stage": stage, "started": t, "seconds": seconds})
        t += seconds
    return {"sub": sub, "recording": name, "process": process, "timings": rows,
            "span": {"started": start, "ended": t}}


def _calculation():
    """Three recordings of two subjects on two workers, with a stage MEEGqc
    does not know and the time outside every stage, and the dataset's own
    phases."""
    t0 = _at(30, 10, 0)
    results = [
        _result("01", "sub-01_task-rest_meg.fif", t0 + 10,
                [("initial_processing", 12.0), ("STD", 3.25), ("plugin_x", 4.0), ("ECG", 40.0), ("other", 0.5)], 1),
        _result("01", "sub-01_task-noise_meg.fif", t0 + 70, [("initial_processing", 5.0), ("STD", 1.0)], 1),
        _result("02", "sub-02_task-rest_meg.fif", t0 + 10,
                [("initial_processing", 20.0), ("ECG", 90.0), ("write", 2.0)], 2),
        None,
    ]
    phases = [Phase("setup", t0, 10.0), Phase("computing", t0 + 10, 112.0), Phase("gqi_tables", t0 + 122, 3.5)]
    return timing.timings_of(timing.units_from_results(results), span=Span(t0, t0 + 130), name="ds_meg",
                             phases=phases, process=7)


def _many():
    """Seven recordings of one subject (more than the table names as the
    slowest), the slowest with no stage but the time outside every stage."""
    t0 = _at(30, 9, 0)
    results = [_result("01", f"sub-01_run-{i}_meg.fif", t0 + 60 * i,
                       [("initial_processing", 1.0 + i), ("PSD", 2.0 * i)], 1) for i in range(1, 7)]
    results.append(_result("01", "sub-01_run-7_meg.fif", t0 + 600, [("other", 30.0)], 1))
    return timing.timings_of(timing.units_from_results(results), span=Span(t0, t0 + 700), name="ds_many")


def _reports():
    """Two subjects' reports, one stage each, and a step of the run's own
    that MEEGqc has no words for."""
    t0 = _at(30, 14, 30)
    results = [_result("01", "", t0, [("report", 3.0), ("other", 0.0)], 1),
               _result("02", "", t0, [("report", 5.0)], 2)]
    return timing.timings_of(timing.units_from_results(results), span=Span(t0, t0 + 6), name="ds",
                             unit="report", phases=[Phase("setup", t0, 0.5), Phase("rendering", t0 + 0.5, 5.5)])


def _overnight_run():
    """A run of two datasets whose second ends after midnight: the clock
    shows the date."""
    run = Run(2, noun="dataset", name="Calculation")
    run.started = _at(29, 23, 50)
    run.add("ds_a", Span(_at(29, 23, 50), _at(29, 23, 58)), 470.0, "1 recording")
    run.add("ds_b", Span(_at(29, 23, 58), _at(30, 0, 9)), 640.0, "2 recordings")
    t0 = _at(29, 23, 58)
    results = [_result("01", "sub-01_task-a_meg.fif", t0 + 5, [("PSD", 400.0)], 1),
               _result("02", "sub-02_task-a_meg.fif", t0 + 5, [("PSD", 240.0)], 2)]
    timings = timing.timings_of(timing.units_from_results(results), span=Span(t0, _at(30, 0, 9)), name="ds_b",
                                level="datasets", phases=[Phase("finish", t0 + 650, 10.0)])
    return Timings((run.row(),) + timings.levels, timings.stages), run


def _idle():
    """One recording that took no time at all: nothing ran on the clock."""
    t0 = _at(30, 8, 0)
    results = [_result("01", "sub-01_task-rest_meg.fif", t0, [("STD", 0.0)], 1)]
    return timing.timings_of(timing.units_from_results(results), span=Span(t0, t0), name="ds_idle")


def _nothing():
    """A dataset where nothing was computed."""
    t0 = _at(30, 7, 0)
    return timing.timings_of([], span=Span(t0, t0 + 1.5), name="ds_empty", made="1 report")


def _empty():
    """Timings with no level and no stage at all."""
    return Timings((), ())


def _unknown_level():
    """A level the table has no word for."""
    t0 = _at(30, 7, 0)
    return Timings(({"level": "session", "name": "ses-1", "parts": "1 recording", "started": t0, "ended": t0 + 1,
                     "elapsed_seconds": 1.0, "summed_seconds": 1.0},), ())


def _no_parts():
    """A run given with no part yet: the table lists no run."""
    return _nothing(), Run(3)


#: Each case: (what it times, the table's keyword arguments, the duration format).
CASES = {
    "calculation": (_calculation, {"workers": 2, "files": ["x_timings.tsv", "x_stages.tsv"]}, "compact"),
    "calculation_fixed": (_calculation, {"workers": 2, "files": ["x_timings.tsv", "x_stages.tsv"]}, "fixed"),
    "one_worker_one_file": (_calculation, {"workers": 1, "files": ["x_timings.tsv"]}, "compact"),
    "many": (_many, {"workers": 4}, "compact"),
    "reports": (_reports, {"unit": "report", "files": ["r_timings.tsv", "r_stages.tsv"]}, "compact"),
    "overnight_run": (_overnight_run, {"workers": 2}, "compact"),
    "idle": (_idle, {}, "compact"),
    "nothing": (_nothing, {"files": ["n_timings.tsv"]}, "compact"),
    "nothing_run_without_parts": (_no_parts, {}, "compact"),
    "empty": (_empty, {}, "compact"),
    "unknown_level": (_unknown_level, {}, "compact"),
}


#: The table of each case, as the code wrote it before its split (2026-11-30).
EXPECTED = {
    'calculation': [
        'Timings (every level in x_timings.tsv; every stage in x_stages.tsv)',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level           Name                    Parts          Started    Ended         Elapsed       Summed',
        '  Dataset         ds_meg                  3 recordings   10:00:00   10:02:10   2 min 10 s   3 min 16 s',
        '    Subject       sub-01                  2 recordings   10:00:10   10:01:16   1 min 06 s   1 min 06 s',
        '      Recording   sub-01_task-rest_meg    5 stages       10:00:10   10:01:09   1 min 00 s   1 min 00 s',
        '      Recording   sub-01_task-noise_meg   2 stages       10:01:10   10:01:16        6.0 s        6.0 s',
        '    Subject       sub-02                  1 recording    10:00:10   10:02:02   1 min 52 s   1 min 52 s',
        '      Recording   sub-02_task-rest_meg    3 stages       10:00:10   10:02:02   1 min 52 s   1 min 52 s',
        '',
        '  2 workers: 3 recordings took 2 min 58 s added up and 1 min 52 s on the clock, 1.6 at a time on average.',
        '',
        '  Stages of the dataset',
        '  Stage                                 Started    Ended         Elapsed',
        '  Settings and the list of recordings   10:00:00   10:00:10         10 s',
        '  Computing the recordings              10:00:10   10:02:02   1 min 52 s',
        '  Global Quality Index tables           10:02:02   10:02:05        3.5 s',
        '',
        '  Stages of the recordings, added up over 3 recordings',
        '  Stage                        Summed   Mean per recording   Recordings   Share',
        '  Initial processing             37 s                 12 s            3    21 %',
        '  STD                           4.3 s                2.1 s            2     2 %',
        '  ECG                      2 min 10 s           1 min 05 s            2    73 %',
        '  Writing results               2.0 s                2.0 s            1     1 %',
        '  plugin_x                      4.0 s                4.0 s            1     2 %',
        '  Other (setup, cleanup)        0.5 s                0.5 s            1     0 %',
        '',
        '  Slowest recordings      Started       Elapsed   Longest stage',
        '  sub-02_task-rest_meg    10:00:10   1 min 52 s   ECG, 1 min 30 s',
        '  sub-01_task-rest_meg    10:00:10   1 min 00 s   ECG, 40 s',
        '  sub-01_task-noise_meg   10:01:10        6.0 s   Initial processing, 5.0 s',
    ],
    'calculation_fixed': [
        'Timings (every level in x_timings.tsv; every stage in x_stages.tsv)',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level           Name                    Parts          Started    Ended                     Elapsed                   Summed',
        '  Dataset         ds_meg                  3 recordings   10:00:00   10:02:10     0 d 00 h 02 min 10 s     0 d 00 h 03 min 16 s',
        '    Subject       sub-01                  2 recordings   10:00:10   10:01:16     0 d 00 h 01 min 06 s     0 d 00 h 01 min 06 s',
        '      Recording   sub-01_task-rest_meg    5 stages       10:00:10   10:01:09     0 d 00 h 01 min 00 s     0 d 00 h 01 min 00 s',
        '      Recording   sub-01_task-noise_meg   2 stages       10:01:10   10:01:16   0 d 00 h 00 min 06.0 s   0 d 00 h 00 min 06.0 s',
        '    Subject       sub-02                  1 recording    10:00:10   10:02:02     0 d 00 h 01 min 52 s     0 d 00 h 01 min 52 s',
        '      Recording   sub-02_task-rest_meg    3 stages       10:00:10   10:02:02     0 d 00 h 01 min 52 s     0 d 00 h 01 min 52 s',
        '',
        '  2 workers: 3 recordings took 0 d 00 h 02 min 58 s added up and 0 d 00 h 01 min 52 s on the clock, 1.6 at a time on average.',
        '',
        '  Stages of the dataset',
        '  Stage                                 Started    Ended                     Elapsed',
        '  Settings and the list of recordings   10:00:00   10:00:10     0 d 00 h 00 min 10 s',
        '  Computing the recordings              10:00:10   10:02:02     0 d 00 h 01 min 52 s',
        '  Global Quality Index tables           10:02:02   10:02:05   0 d 00 h 00 min 03.5 s',
        '',
        '  Stages of the recordings, added up over 3 recordings',
        '  Stage                                    Summed       Mean per recording   Recordings   Share',
        '  Initial processing         0 d 00 h 00 min 37 s     0 d 00 h 00 min 12 s            3    21 %',
        '  STD                      0 d 00 h 00 min 04.3 s   0 d 00 h 00 min 02.1 s            2     2 %',
        '  ECG                        0 d 00 h 02 min 10 s     0 d 00 h 01 min 05 s            2    73 %',
        '  Writing results          0 d 00 h 00 min 02.0 s   0 d 00 h 00 min 02.0 s            1     1 %',
        '  plugin_x                 0 d 00 h 00 min 04.0 s   0 d 00 h 00 min 04.0 s            1     2 %',
        '  Other (setup, cleanup)   0 d 00 h 00 min 00.5 s   0 d 00 h 00 min 00.5 s            1     0 %',
        '',
        '  Slowest recordings      Started                   Elapsed   Longest stage',
        '  sub-02_task-rest_meg    10:00:10     0 d 00 h 01 min 52 s   ECG, 0 d 00 h 01 min 30 s',
        '  sub-01_task-rest_meg    10:00:10     0 d 00 h 01 min 00 s   ECG, 0 d 00 h 00 min 40 s',
        '  sub-01_task-noise_meg   10:01:10   0 d 00 h 00 min 06.0 s   Initial processing, 0 d 00 h 00 min 05.0 s',
    ],
    'one_worker_one_file': [
        'Timings (every level in x_timings.tsv)',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level           Name                    Parts          Started    Ended         Elapsed       Summed',
        '  Dataset         ds_meg                  3 recordings   10:00:00   10:02:10   2 min 10 s   3 min 16 s',
        '    Subject       sub-01                  2 recordings   10:00:10   10:01:16   1 min 06 s   1 min 06 s',
        '      Recording   sub-01_task-rest_meg    5 stages       10:00:10   10:01:09   1 min 00 s   1 min 00 s',
        '      Recording   sub-01_task-noise_meg   2 stages       10:01:10   10:01:16        6.0 s        6.0 s',
        '    Subject       sub-02                  1 recording    10:00:10   10:02:02   1 min 52 s   1 min 52 s',
        '      Recording   sub-02_task-rest_meg    3 stages       10:00:10   10:02:02   1 min 52 s   1 min 52 s',
        '',
        '  1 worker: 3 recordings took 2 min 58 s added up and 1 min 52 s on the clock, 1.6 at a time on average.',
        '',
        '  Stages of the dataset',
        '  Stage                                 Started    Ended         Elapsed',
        '  Settings and the list of recordings   10:00:00   10:00:10         10 s',
        '  Computing the recordings              10:00:10   10:02:02   1 min 52 s',
        '  Global Quality Index tables           10:02:02   10:02:05        3.5 s',
        '',
        '  Stages of the recordings, added up over 3 recordings',
        '  Stage                        Summed   Mean per recording   Recordings   Share',
        '  Initial processing             37 s                 12 s            3    21 %',
        '  STD                           4.3 s                2.1 s            2     2 %',
        '  ECG                      2 min 10 s           1 min 05 s            2    73 %',
        '  Writing results               2.0 s                2.0 s            1     1 %',
        '  plugin_x                      4.0 s                4.0 s            1     2 %',
        '  Other (setup, cleanup)        0.5 s                0.5 s            1     0 %',
        '',
        '  Slowest recordings      Started       Elapsed   Longest stage',
        '  sub-02_task-rest_meg    10:00:10   1 min 52 s   ECG, 1 min 30 s',
        '  sub-01_task-rest_meg    10:00:10   1 min 00 s   ECG, 40 s',
        '  sub-01_task-noise_meg   10:01:10        6.0 s   Initial processing, 5.0 s',
    ],
    'many': [
        'Timings',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level           Name               Parts          Started    Ended          Elapsed        Summed',
        '  Dataset         ds_many            7 recordings   09:00:00   09:11:40   11 min 40 s   11 min 40 s',
        '    Subject       sub-01             7 recordings   09:01:00   09:10:30    9 min 30 s    1 min 39 s',
        '      Recording   sub-01_run-1_meg   2 stages       09:01:00   09:01:04         4.0 s         4.0 s',
        '      Recording   sub-01_run-2_meg   2 stages       09:02:00   09:02:07         7.0 s         7.0 s',
        '      Recording   sub-01_run-3_meg   2 stages       09:03:00   09:03:10          10 s          10 s',
        '      Recording   sub-01_run-4_meg   2 stages       09:04:00   09:04:13          13 s          13 s',
        '      Recording   sub-01_run-5_meg   2 stages       09:05:00   09:05:16          16 s          16 s',
        '      Recording   sub-01_run-6_meg   2 stages       09:06:00   09:06:19          19 s          19 s',
        '      Recording   sub-01_run-7_meg   1 stage        09:10:00   09:10:30          30 s          30 s',
        '',
        '  4 workers: 7 recordings took 1 min 39 s added up and 1 min 39 s on the clock, 1.0 at a time on average.',
        '',
        '  Stages of the recordings, added up over 7 recordings',
        '  Stage                    Summed   Mean per recording   Recordings   Share',
        '  Initial processing         27 s                4.5 s            6    27 %',
        '  PSD                        42 s                7.0 s            6    42 %',
        '  Other (setup, cleanup)     30 s                 30 s            1    30 %',
        '',
        '  Slowest recordings   Started    Elapsed   Longest stage',
        '  sub-01_run-7_meg     09:10:00      30 s',
        '  sub-01_run-6_meg     09:06:00      19 s   PSD, 12 s',
        '  sub-01_run-5_meg     09:05:00      16 s   PSD, 10 s',
        '  sub-01_run-4_meg     09:04:00      13 s   PSD, 8.0 s',
        '  sub-01_run-3_meg     09:03:00      10 s   PSD, 6.0 s',
    ],
    'reports': [
        'Timings (every level in r_timings.tsv; every stage in r_stages.tsv)',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level       Name     Parts       Started    Ended      Elapsed   Summed',
        '  Dataset     ds       2 reports   14:30:00   14:30:06     6.0 s    9.0 s',
        '    Subject   sub-01   1 report    14:30:00   14:30:03     3.0 s    3.0 s',
        '    Subject   sub-02   1 report    14:30:00   14:30:05     5.0 s    5.0 s',
        '',
        '  2 reports took 8.0 s added up and 5.0 s on the clock, 1.6 at a time on average.',
        '',
        '  Stages of the dataset',
        '  Stage                                 Started    Ended      Elapsed',
        '  Settings and the list of recordings   14:30:00   14:30:00     0.5 s',
        '  rendering                             14:30:00   14:30:06     5.5 s',
        '',
        '  Slowest reports   Started    Elapsed',
        '  sub-02            14:30:00     5.0 s',
        '  sub-01            14:30:00     3.0 s',
    ],
    'overnight_run': [
        'Timings',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level           Name                Parts          Started               Ended                     Elapsed        Summed',
        '  Run             Calculation         2 datasets     2026-11-29 23:50:00   2026-11-30 00:09:00   19 min 00 s   18 min 30 s',
        '  Datasets        ds_b                2 recordings   2026-11-29 23:58:00   2026-11-30 00:09:00   11 min 00 s   15 min 00 s',
        '    Subject       sub-01              1 recording    2026-11-29 23:58:05   2026-11-30 00:04:45    6 min 40 s    6 min 40 s',
        '      Recording   sub-01_task-a_meg   1 stage        2026-11-29 23:58:05   2026-11-30 00:04:45    6 min 40 s    6 min 40 s',
        '    Subject       sub-02              1 recording    2026-11-29 23:58:05   2026-11-30 00:02:05    4 min 00 s    4 min 00 s',
        '      Recording   sub-02_task-a_meg   1 stage        2026-11-29 23:58:05   2026-11-30 00:02:05    4 min 00 s    4 min 00 s',
        '',
        "  The run's 2 datasets",
        '  Name   Parts          Started               Ended                     Elapsed        Summed',
        '  ds_a   1 recording    2026-11-29 23:50:00   2026-11-29 23:58:00    8 min 00 s    7 min 50 s',
        '  ds_b   2 recordings   2026-11-29 23:58:00   2026-11-30 00:09:00   11 min 00 s   10 min 40 s',
        '',
        '  2 workers: 2 recordings took 10 min 40 s added up and 6 min 40 s on the clock, 1.6 at a time on average.',
        '',
        '  Stages of the dataset',
        '  Stage                             Started               Ended                 Elapsed',
        '  Description and temporary files   2026-11-30 00:08:50   2026-11-30 00:09:00      10 s',
        '',
        '  Stages of the recordings, added up over 2 recordings',
        '  Stage        Summed   Mean per recording   Recordings   Share',
        '  PSD     10 min 40 s           5 min 20 s            2   100 %',
        '',
        '  Slowest recordings   Started                  Elapsed   Longest stage',
        '  sub-01_task-a_meg    2026-11-29 23:58:05   6 min 40 s   PSD, 6 min 40 s',
        '  sub-02_task-a_meg    2026-11-29 23:58:05   4 min 00 s   PSD, 4 min 00 s',
    ],
    'idle': [
        'Timings',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level           Name                   Parts         Started    Ended      Elapsed   Summed',
        '  Dataset         ds_idle                1 recording   08:00:00   08:00:00     0.0 s    0.0 s',
        '    Subject       sub-01                 1 recording   08:00:00   08:00:00     0.0 s    0.0 s',
        '      Recording   sub-01_task-rest_meg   1 stage       08:00:00   08:00:00     0.0 s    0.0 s',
        '',
        '  1 recording took 0.0 s added up and 0.0 s on the clock, 0.0 at a time on average.',
        '',
        '  Stages of the recordings, added up over 1 recording',
        '  Stage   Summed   Mean per recording   Recordings   Share',
        '  STD      0.0 s                0.0 s            1     0 %',
    ],
    'nothing': [
        'Timings (every level in n_timings.tsv)',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level     Name       Parts      Started    Ended      Elapsed   Summed',
        '  Dataset   ds_empty   1 report   07:00:00   07:00:01     1.5 s    1.5 s',
    ],
    'nothing_run_without_parts': [
        'Timings',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level     Name       Parts      Started    Ended      Elapsed   Summed',
        '  Dataset   ds_empty   1 report   07:00:00   07:00:01     1.5 s    1.5 s',
    ],
    'empty': [
        'Timings',
        '',
        '  Parts: what it is made of. Elapsed: on the clock, from its first start to its last end.',
        '  Summed: the times of its parts added up, what the work would take one part after another.',
        '',
        '  Level   Name   Parts   Started   Ended   Elapsed   Summed',
    ],
}


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_the_table_reads_exactly_as_before(case):
    build, kwargs, style = CASES[case]
    timing.use_duration_format(style)
    built = build()
    if isinstance(built, tuple):
        built, run = built
        kwargs = dict(kwargs, run=run)
    assert timing.timing_table(built, **kwargs) == EXPECTED[case]


def test_a_level_without_a_word_is_refused_by_its_name():
    build, kwargs, style = CASES["unknown_level"]
    with pytest.raises(KeyError, match="session"):
        timing.timing_table(build(), **kwargs)


def test_every_case_is_pinned():
    assert set(CASES) == set(EXPECTED) | {"unknown_level"}
