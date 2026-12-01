"""How a subject's report is put together
(:func:`meg_qc.plotting.meg_qc_plots.process_subject`): which files of which
recording go into which tab, what each metric's line of the metric log says,
which reports are written for which modality, and what is printed, in every
branch it has.

The figures are not drawn: the steps that read the files and build the page
are recorded stand-ins, so what is pinned is what the function hands them
and writes. The expected values are what the function did before it was
split into small functions (2026-11-30); the metric log's time is masked."""
import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from meg_qc.outputs import Analysis
from meg_qc.outputs.names import Recording
from meg_qc.plotting import meg_qc_plots as plots
from meg_qc.plotting.report_options import ReportOptions


def _recording(stem, modality):
    pairs = tuple(tuple(part.split("-", 1)) for part in stem.split("_"))
    return Recording(pairs, modality)


def _found(stem, modality, desc):
    """A file of a recording as the report is handed it (only its name and
    recording are read here)."""
    return SimpleNamespace(path=Path(f"{stem}_desc-{desc}_{modality}.tsv"), recording=_recording(stem, modality))


def _derivs(spec):
    """``(stem, modality, metric, desc)`` -> the report's inputs."""
    return [plots.Deriv_to_plot(found=_found(stem, mod, desc), metric=metric) for stem, mod, metric, desc in spec]


def _figure(name):
    return SimpleNamespace(name=name, description_for_user="")


class Recorder:
    """The steps process_subject calls, recorded; what each metric's
    derivatives and notes are comes from ``built`` (``(stem, metric)`` ->
    (figure names, notes by section) or an exception)."""

    def __init__(self, tmp_path, built, head_notes=(), fail_report=False):
        self.tmp = str(tmp_path)
        self.built = built
        self.head_notes = set(head_notes)
        self.fail_report = fail_report
        self.calls = []
        #: The report options each step was given (3.1e): (step, the option's value).
        self.options = []

    def install(self, monkeypatch):
        monkeypatch.setattr(plots, "_build_metric_derivatives", self.build)
        monkeypatch.setattr(plots, "_collect_run_sensor_derivatives", self.sensors)
        monkeypatch.setattr(plots, "_safe_load_raw_info_html", self.raw_info)
        monkeypatch.setattr(plots, "_report_string", self.report_string)
        monkeypatch.setattr(plots, "_build_subject_report_html", self.page)
        monkeypatch.setattr(plots, "write", self.write)

    @staticmethod
    def name(found):
        return None if found is None else found.path.name

    def build(self, metric, sources, report_texts, plot_settings, include_sensor_plots=True, stimulus_events=False):
        self.options.append(("build", stimulus_events))
        stem = sources[0].recording.stem if sources else self.name(report_texts).split("_desc-")[0]
        self.calls.append(["build", metric, [self.name(s) for s in sources], self.name(report_texts),
                           plot_settings, include_sensor_plots])
        outcome = self.built.get((stem, metric), ([f"{metric} figure"], {}))
        if isinstance(outcome, Exception):
            raise outcome
        names, notes = outcome
        section = plots._metric_to_report_section(metric)
        return {section: [_figure(n) for n in names]} if names else {}, notes

    def sensors(self, derivs):
        names = sorted(d.found.path.name for d in derivs)
        self.calls.append(["sensors", names])
        return [_figure(f"Sensors of {derivs[0].raw_entity_name}")], [derivs[0].found]

    def raw_info(self, raw_info):
        return f"<p>{self.name(raw_info)}</p>"

    def report_string(self, report_texts, section):
        self.calls.append(["report_string", self.name(report_texts), section])
        stem = self.name(report_texts).split("_desc-")[0] if report_texts is not None else None
        return "No head positions." if stem in self.head_notes else ""

    def page(self, **kwargs):
        self.options.append(("page", kwargs.pop("values_once")))
        self.calls.append(["page", _canonical(kwargs)])
        if self.fail_report:
            raise OSError("the page could not be built")
        return f"<html>{kwargs['subject']}</html>"

    def write(self, analysis, kind, payload, **values):
        if isinstance(payload, dict):
            payload = dict(payload, generated="<generated>")
        elif isinstance(payload, str):
            payload = re.sub(r"Generated: .*", "Generated: <generated>", payload)
        self.calls.append(["write", kind, payload, values])
        return Path(self.tmp) / kind


def _canonical(value):
    """The page's inputs as plain lists, names and strings, in their order."""
    if isinstance(value, SimpleNamespace) and hasattr(value, "recording"):
        return value.path.name
    if isinstance(value, SimpleNamespace):
        return ["figure", value.name]
    if isinstance(value, dict):
        return [type(value).__name__, [[k, _canonical(v)] for k, v in value.items()]]
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


#: (stem, modality, metric, desc) of every file a case hands the report.
_MEG_REST = [
    ("sub-01_task-rest", "meg", "RawInfo", "RawInfo"),
    ("sub-01_task-rest", "meg", "ReportStrings", "ReportStrings"),
    ("sub-01_task-rest", "meg", "SimpleMetrics", "SimpleMetrics"),
    ("sub-01_task-rest", "meg", "STDs", "STDs"),
    ("sub-01_task-rest", "meg", "PtPsManual", "PtPsManual"),
    ("sub-01_task-rest", "meg", "PSDs", "PSDs"),
    ("sub-01_task-rest", "meg", "PSDs", "PSDnoiseMag"),
    ("sub-01_task-rest", "meg", "ECGs", "ECGs"),
    ("sub-01_task-rest", "meg", "EOGs", "EOGs"),
    ("sub-01_task-rest", "meg", "Muscle", "Muscle"),
    ("sub-01_task-rest", "meg", "Head", "HeadMotion"),
    ("sub-01_task-rest", "meg", "stimulus", "stimulus"),
    ("sub-01_task-rest", "meg", "EventSummary", "EventSummary"),
    ("sub-01_task-rest", "meg", "Unplotted", "Unplotted"),
]
_MEG_NOISE = [
    ("sub-01_task-noise_run-1", "meg", "ReportStrings", "ReportStrings"),
    ("sub-01_task-noise_run-1", "meg", "STDs", "STDs"),
    ("sub-01_task-noise_run-1", "meg", "PSDs", "PSDs"),
    ("sub-01_task-noise_run-1", "meg", "ECGs", "ECGs"),
    ("sub-01_task-noise_run-1", "meg", "EOGs", "EOGs"),
]
_EEG_REST = [
    ("sub-01_task-oddball", "eeg", "RawInfo", "RawInfo"),
    ("sub-01_task-oddball", "eeg", "STDs", "STDs"),
    ("sub-01_task-oddball", "eeg", "PtPsManual", "PtPsManual"),
]
_OTHER_SUBJECT = [("sub-02_task-rest", "meg", "STDs", "STDs")]

METRICS = ["STDs", "PtPsManual", "PSDs", "ECGs", "EOGs", "Muscle", "Head", "Unplotted", "stimulus",
           "EventSummary", "RawInfo", "ReportStrings", "SimpleMetrics"]

_LONG = ("Line one of a long note<br>with <b>markup</b>\nand a second line, " + "x" * 160
         + " the end beyond two hundred characters")

#: What a metric's derivatives build into, by (recording, metric).
_BUILT = {
    ("sub-01_task-rest", "STDs"): (["STD mag", "STD grad", "STD eeg"], {"STD": "STD note."}),
    ("sub-01_task-rest", "PSDs"): (["PSD mag"], {"PSD": _LONG}),
    ("sub-01_task-rest", "ECGs"): (["ECG grad"], {"ECG": "The ECG channel did not pass the shape check."}),
    ("sub-01_task-rest", "EOGs"): ([], {"EOG": "No EOG channel: not detected."}),
    ("sub-01_task-rest", "Muscle"): ([], {}),
    ("sub-01_task-rest", "stimulus"): (["Stimulus channels"], {"STIMULUS": "Stimulus note."}),
    ("sub-01_task-rest", "EventSummary"): (["Event summary"], {"STIMULUS": "Events note."}),
    ("sub-01_task-noise_run-1", "PSDs"): ([], {}),
    ("sub-01_task-noise_run-1", "ECGs"): ValueError("the ECG table has no rows"),
    ("sub-01_task-noise_run-1", "EOGs"): (["EOG mag"], {"EOG": "Muscle is TOO NOISY here"}),
    ("sub-01_task-noise_run-1", "Head"): ([], {"HEAD": "No head positions."}),
    ("sub-01_task-oddball", "STDs"): (["STD eeg"], {"STD": "STD note."}),
    ("sub-01_task-oddball", "PtPsManual"): (["PtP electrode map"], {}),
}


def _meg_and_eeg(tmp_path):
    """Two MEG recordings (one with EEG channels) and an EEG recording of
    subject 01, beside a file of subject 02: every status of the metric log,
    the stimulus and event summary in one tab, Head with only its note."""
    return (_derivs(_MEG_REST + _MEG_NOISE + _EEG_REST + _OTHER_SUBJECT),
            Recorder(tmp_path, _BUILT, head_notes=("sub-01_task-noise_run-1",)))


def _meg_only(tmp_path):
    """One MEG recording without EEG channels: one MEG report, no note."""
    built = {("sub-01_task-rest", "STDs"): (["STD mag"], {"STD": "STD note."})}
    spec = [s for s in _MEG_REST if s[2] in ("ReportStrings", "STDs", "RawInfo")]
    return _derivs(spec), Recorder(tmp_path, built)


def _one_name_two_modalities(tmp_path):
    """A MEG and an EEG recording with the same name: one run, read as MEG."""
    spec = [("sub-01_task-rest", "eeg", "STDs", "STDs"), ("sub-01_task-rest", "meg", "PSDs", "PSDs")]
    return _derivs(spec), Recorder(tmp_path, {})


def _neither_modality(tmp_path):
    """A recording of neither modality: one report without a modality folder."""
    spec = [("sub-01_task-rest", "ieeg", "STDs", "STDs"), ("sub-01_task-rest", "ieeg", "ReportStrings",
                                                           "ReportStrings")]
    return _derivs(spec), Recorder(tmp_path, {})


def _nothing(tmp_path):
    """No file of the subject: an empty report without a modality folder."""
    return _derivs(_OTHER_SUBJECT), Recorder(tmp_path, {})


def _page_fails(tmp_path):
    """The page cannot be built: the error stops the subject, no log is
    written."""
    return _derivs(_MEG_REST[:4]), Recorder(tmp_path, {}, fail_report=True)


CASES = {
    "meg_and_eeg": _meg_and_eeg,
    "meg_only": _meg_only,
    "one_name_two_modalities": _one_name_two_modalities,
    "neither_modality": _neither_modality,
    "nothing": _nothing,
    "page_fails": _page_fails,
}


def run_case(case, tmp_path, monkeypatch, capsys):
    derivs, recorder = CASES[case](tmp_path)
    recorder.install(monkeypatch)
    analysis = Analysis(root=tmp_path / "MEEGqc", source=tmp_path / "MEEGqc", dataset=tmp_path)
    given = copy.deepcopy(derivs)
    try:
        returned = plots.process_subject(
            sub="01", derivs_to_plot=derivs, metrics=METRICS, plot_settings={"m_or_g": ["mag", "grad", "eeg"]},
            analysis=analysis, dataset_name="ds", gqi_tables=(_found("sub-01_task-rest", "meg", "GQI"),),
            settings_snapshot=_found("sub-01_task-rest", "meg", "UsedSettings"))
        raised = None
    except Exception as exc:
        returned, raised = None, f"{type(exc).__name__}: {exc}"
    assert derivs == given
    out = capsys.readouterr().out.replace(str(tmp_path), "<tmp>").replace("\\", "/")
    calls = json.loads(json.dumps(recorder.calls, default=str))
    return {"stdout": out.splitlines(), "calls": calls, "returned": returned, "raised": raised}


#: What each case handed, wrote and printed, as the code did it before its split (2026-11-30).
EXPECTED = {
    'meg_and_eeg': {'stdout': ['___MEGqc___: Failed to build derivatives for sub-01 / noise (run-1) / ECGs: the ECG table has no '
                'rows',
                '___MEGqc___: sub-01 metric log: 10 OK, 3 warnings, 1 errors, 2 skipped -> '
                '<tmp>/MEEGqc/reports/sub-01/meg, <tmp>/MEEGqc/reports/sub-01/eeg'],
     'calls': [['sensors',
                ['sub-01_task-noise_run-1_desc-ECGs_meg.tsv',
                 'sub-01_task-noise_run-1_desc-EOGs_meg.tsv',
                 'sub-01_task-noise_run-1_desc-PSDs_meg.tsv',
                 'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv',
                 'sub-01_task-noise_run-1_desc-STDs_meg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-noise_run-1_desc-STDs_meg.tsv'],
                'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'PSDs',
                ['sub-01_task-noise_run-1_desc-PSDs_meg.tsv'],
                'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'ECGs',
                ['sub-01_task-noise_run-1_desc-ECGs_meg.tsv'],
                'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'EOGs',
                ['sub-01_task-noise_run-1_desc-EOGs_meg.tsv'],
                'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['report_string', 'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv', 'HEAD'],
               ['build',
                'Head',
                [],
                'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['sensors',
                ['sub-01_task-oddball_desc-PtPsManual_eeg.tsv',
                 'sub-01_task-oddball_desc-RawInfo_eeg.tsv',
                 'sub-01_task-oddball_desc-STDs_eeg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-oddball_desc-STDs_eeg.tsv'],
                None,
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'PtPsManual',
                ['sub-01_task-oddball_desc-PtPsManual_eeg.tsv'],
                None,
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['report_string', None, 'HEAD'],
               ['sensors',
                ['sub-01_task-rest_desc-ECGs_meg.tsv',
                 'sub-01_task-rest_desc-EOGs_meg.tsv',
                 'sub-01_task-rest_desc-EventSummary_meg.tsv',
                 'sub-01_task-rest_desc-HeadMotion_meg.tsv',
                 'sub-01_task-rest_desc-Muscle_meg.tsv',
                 'sub-01_task-rest_desc-PSDnoiseMag_meg.tsv',
                 'sub-01_task-rest_desc-PSDs_meg.tsv',
                 'sub-01_task-rest_desc-PtPsManual_meg.tsv',
                 'sub-01_task-rest_desc-RawInfo_meg.tsv',
                 'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                 'sub-01_task-rest_desc-STDs_meg.tsv',
                 'sub-01_task-rest_desc-SimpleMetrics_meg.tsv',
                 'sub-01_task-rest_desc-Unplotted_meg.tsv',
                 'sub-01_task-rest_desc-stimulus_meg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-rest_desc-STDs_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'PtPsManual',
                ['sub-01_task-rest_desc-PtPsManual_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'PSDs',
                ['sub-01_task-rest_desc-PSDs_meg.tsv', 'sub-01_task-rest_desc-PSDnoiseMag_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'ECGs',
                ['sub-01_task-rest_desc-ECGs_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'EOGs',
                ['sub-01_task-rest_desc-EOGs_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'Muscle',
                ['sub-01_task-rest_desc-Muscle_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'Head',
                ['sub-01_task-rest_desc-HeadMotion_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'Unplotted',
                ['sub-01_task-rest_desc-Unplotted_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'stimulus',
                ['sub-01_task-rest_desc-stimulus_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'EventSummary',
                ['sub-01_task-rest_desc-EventSummary_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload',
                   ['defaultdict',
                    [['STDs',
                      [['dict',
                        [['run_label', 'noise (run-1)'],
                         ['derivatives', [['figure', 'STDs figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-noise_run-1_desc-STDs_meg.tsv']]]],
                       ['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'STD mag'], ['figure', 'STD grad'], ['figure', 'STD eeg']]],
                         ['metric_note', 'STD note.'],
                         ['sources', ['sub-01_task-rest_desc-STDs_meg.tsv']]]]]],
                     ['EOGs',
                      [['dict',
                        [['run_label', 'noise (run-1)'],
                         ['derivatives', [['figure', 'EOG mag']]],
                         ['metric_note', 'Muscle is TOO NOISY here'],
                         ['sources', ['sub-01_task-noise_run-1_desc-EOGs_meg.tsv']]]],
                       ['dict',
                        [['run_label', 'rest'],
                         ['derivatives', []],
                         ['metric_note', 'No EOG channel: not detected.'],
                         ['sources', ['sub-01_task-rest_desc-EOGs_meg.tsv']]]]]],
                     ['Head',
                      [['dict',
                        [['run_label', 'noise (run-1)'],
                         ['derivatives', []],
                         ['metric_note', 'No head positions.'],
                         ['sources', []]]],
                       ['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'Head figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-rest_desc-HeadMotion_meg.tsv']]]]]],
                     ['PtPsManual',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'PtPsManual figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-rest_desc-PtPsManual_meg.tsv']]]]]],
                     ['PSDs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'PSD mag']]],
                         ['metric_note',
                          'Line one of a long note<br>with <b>markup</b>\n'
                          'and a second line, '
                          'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx '
                          'the end beyond two hundred characters'],
                         ['sources',
                          ['sub-01_task-rest_desc-PSDs_meg.tsv', 'sub-01_task-rest_desc-PSDnoiseMag_meg.tsv']]]]]],
                     ['ECGs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'ECG grad']]],
                         ['metric_note', 'The ECG channel did not pass the shape check.'],
                         ['sources', ['sub-01_task-rest_desc-ECGs_meg.tsv']]]]]],
                     ['stimulus',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'Event summary'], ['figure', 'Stimulus channels']]],
                         ['metric_note', 'Events note.Stimulus note.'],
                         ['sources',
                          ['sub-01_task-rest_desc-stimulus_meg.tsv',
                           'sub-01_task-rest_desc-EventSummary_meg.tsv']]]]]]]]],
                  ['overview_payload',
                   [['dict',
                     [['run_label', 'noise (run-1)'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-noise_run-1']]],
                      ['sources', ['sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv']]]],
                    ['dict',
                     [['run_label', 'rest'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-rest']]],
                      ['sources', ['sub-01_task-rest_desc-RawInfo_meg.tsv']]]]]],
                  ['summary_payload',
                   [['dict',
                     [['run_label', 'noise (run-1)'],
                      ['raw_info', None],
                      ['raw_info_html', '<p>None</p>'],
                      ['report_texts', 'sub-01_task-noise_run-1_desc-ReportStrings_meg.tsv'],
                      ['simple_metrics', None],
                      ['sources',
                       ['sub-01_task-noise_run-1_desc-STDs_meg.tsv',
                        'sub-01_task-noise_run-1_desc-PSDs_meg.tsv',
                        'sub-01_task-noise_run-1_desc-ECGs_meg.tsv',
                        'sub-01_task-noise_run-1_desc-EOGs_meg.tsv']]]],
                    ['dict',
                     [['run_label', 'rest'],
                      ['raw_info', 'sub-01_task-rest_desc-RawInfo_meg.tsv'],
                      ['raw_info_html', '<p>sub-01_task-rest_desc-RawInfo_meg.tsv</p>'],
                      ['report_texts', 'sub-01_task-rest_desc-ReportStrings_meg.tsv'],
                      ['simple_metrics', 'sub-01_task-rest_desc-SimpleMetrics_meg.tsv'],
                      ['sources',
                       ['sub-01_task-rest_desc-STDs_meg.tsv',
                        'sub-01_task-rest_desc-PtPsManual_meg.tsv',
                        'sub-01_task-rest_desc-PSDs_meg.tsv',
                        'sub-01_task-rest_desc-PSDnoiseMag_meg.tsv',
                        'sub-01_task-rest_desc-ECGs_meg.tsv',
                        'sub-01_task-rest_desc-EOGs_meg.tsv',
                        'sub-01_task-rest_desc-Muscle_meg.tsv',
                        'sub-01_task-rest_desc-HeadMotion_meg.tsv',
                        'sub-01_task-rest_desc-stimulus_meg.tsv',
                        'sub-01_task-rest_desc-EventSummary_meg.tsv',
                        'sub-01_task-rest_desc-Unplotted_meg.tsv']]]]]],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv'],
                  ['embedded_eeg_note', True]]]],
               ['write', 'subject_report', '<html>01</html>', {'subject': '01', 'modality': 'meg'}],
               ['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload',
                   ['defaultdict',
                    [['STDs',
                      [['dict',
                        [['run_label', 'oddball'],
                         ['derivatives', [['figure', 'STD eeg']]],
                         ['metric_note', 'STD note.'],
                         ['sources', ['sub-01_task-oddball_desc-STDs_eeg.tsv']]]]]],
                     ['PtPsManual',
                      [['dict',
                        [['run_label', 'oddball'],
                         ['derivatives', [['figure', 'PtP electrode map']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-oddball_desc-PtPsManual_eeg.tsv']]]]]]]]],
                  ['overview_payload',
                   [['dict',
                     [['run_label', 'oddball'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-oddball']]],
                      ['sources', ['sub-01_task-oddball_desc-RawInfo_eeg.tsv']]]]]],
                  ['summary_payload',
                   [['dict',
                     [['run_label', 'oddball'],
                      ['raw_info', 'sub-01_task-oddball_desc-RawInfo_eeg.tsv'],
                      ['raw_info_html', '<p>sub-01_task-oddball_desc-RawInfo_eeg.tsv</p>'],
                      ['report_texts', None],
                      ['simple_metrics', None],
                      ['sources',
                       ['sub-01_task-oddball_desc-STDs_eeg.tsv',
                        'sub-01_task-oddball_desc-PtPsManual_eeg.tsv']]]]]],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv']]]],
               ['write', 'subject_report', '<html>01</html>', {'subject': '01', 'modality': 'eeg'}],
               ['write',
                'metric_log',
                {'subject': '01',
                 'generated': '<generated>',
                 'modalities_detected': {'meg': True, 'eeg': True},
                 'metrics': [{'run': 'noise (run-1)',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': ''},
                             {'run': 'noise (run-1)',
                              'metric': 'PSDs',
                              'status': 'SKIPPED',
                              'message': 'No derivatives or metric notes produced.'},
                             {'run': 'noise (run-1)',
                              'metric': 'ECGs',
                              'status': 'ERROR',
                              'message': 'the ECG table has no rows'},
                             {'run': 'noise (run-1)',
                              'metric': 'EOGs',
                              'status': 'WARNING',
                              'n_figures': 1,
                              'message': 'Muscle is TOO NOISY here'},
                             {'run': 'noise (run-1)',
                              'metric': 'Head',
                              'status': 'OK',
                              'n_figures': 0,
                              'message': 'No head positions.'},
                             {'run': 'oddball',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'STD note.'},
                             {'run': 'oddball',
                              'metric': 'PtPsManual',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': ''},
                             {'run': 'rest',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 3,
                              'message': 'STD note.'},
                             {'run': 'rest', 'metric': 'PtPsManual', 'status': 'OK', 'n_figures': 1, 'message': ''},
                             {'run': 'rest',
                              'metric': 'PSDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'Line one of a long note with markup and a second line, '
                                         'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'},
                             {'run': 'rest',
                              'metric': 'ECGs',
                              'status': 'WARNING',
                              'n_figures': 1,
                              'message': 'The ECG channel did not pass the shape check.'},
                             {'run': 'rest',
                              'metric': 'EOGs',
                              'status': 'WARNING',
                              'n_figures': 0,
                              'message': 'No EOG channel: not detected.'},
                             {'run': 'rest',
                              'metric': 'Muscle',
                              'status': 'SKIPPED',
                              'message': 'No derivatives or metric notes produced.'},
                             {'run': 'rest', 'metric': 'Head', 'status': 'OK', 'n_figures': 1, 'message': ''},
                             {'run': 'rest',
                              'metric': 'stimulus',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'Stimulus note.'},
                             {'run': 'rest',
                              'metric': 'EventSummary',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'Events note.'}],
                 'summary': {'ok': 10, 'warnings': 3, 'errors': 1, 'skipped': 2, 'total': 16}},
                {'subject': '01', 'modality': 'meg'}],
               ['write',
                'metric_log_text',
                'MEEGqc Metric Log -- sub-01\n'
                'Generated: <generated>\n'
                'Modalities: MEG=yes, EEG=yes\n'
                'Summary: 10 OK, 3 warnings, 1 errors, 2 skipped (16 total)\n'
                '\n'
                'Run                                      Metric           Status     Figs  Message\n'
                '------------------------------------------------------------------------------------------------------------------------\n'
                'noise (run-1)                            STDs             OK         1     \n'
                'noise (run-1)                            PSDs             SKIPPED          No derivatives or '
                'metric notes produced.\n'
                'noise (run-1)                            ECGs             ERROR            the ECG table has no '
                'rows\n'
                'noise (run-1)                            EOGs             WARNING    1     Muscle is TOO NOISY '
                'here\n'
                'noise (run-1)                            Head             OK         0     No head positions.\n'
                'oddball                                  STDs             OK         1     STD note.\n'
                'oddball                                  PtPsManual       OK         1     \n'
                'rest                                     STDs             OK         3     STD note.\n'
                'rest                                     PtPsManual       OK         1     \n'
                'rest                                     PSDs             OK         1     Line one of a long '
                'note with markup and a second line, xxxxxxxxxxxxxxxxxxxxxxxxx\n'
                'rest                                     ECGs             WARNING    1     The ECG channel did '
                'not pass the shape check.\n'
                'rest                                     EOGs             WARNING    0     No EOG channel: not '
                'detected.\n'
                'rest                                     Muscle           SKIPPED          No derivatives or '
                'metric notes produced.\n'
                'rest                                     Head             OK         1     \n'
                'rest                                     stimulus         OK         1     Stimulus note.\n'
                'rest                                     EventSummary     OK         1     Events note.\n',
                {'subject': '01', 'modality': 'meg'}],
               ['write',
                'metric_log',
                {'subject': '01',
                 'generated': '<generated>',
                 'modalities_detected': {'meg': True, 'eeg': True},
                 'metrics': [{'run': 'noise (run-1)',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': ''},
                             {'run': 'noise (run-1)',
                              'metric': 'PSDs',
                              'status': 'SKIPPED',
                              'message': 'No derivatives or metric notes produced.'},
                             {'run': 'noise (run-1)',
                              'metric': 'ECGs',
                              'status': 'ERROR',
                              'message': 'the ECG table has no rows'},
                             {'run': 'noise (run-1)',
                              'metric': 'EOGs',
                              'status': 'WARNING',
                              'n_figures': 1,
                              'message': 'Muscle is TOO NOISY here'},
                             {'run': 'noise (run-1)',
                              'metric': 'Head',
                              'status': 'OK',
                              'n_figures': 0,
                              'message': 'No head positions.'},
                             {'run': 'oddball',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'STD note.'},
                             {'run': 'oddball',
                              'metric': 'PtPsManual',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': ''},
                             {'run': 'rest',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 3,
                              'message': 'STD note.'},
                             {'run': 'rest', 'metric': 'PtPsManual', 'status': 'OK', 'n_figures': 1, 'message': ''},
                             {'run': 'rest',
                              'metric': 'PSDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'Line one of a long note with markup and a second line, '
                                         'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'},
                             {'run': 'rest',
                              'metric': 'ECGs',
                              'status': 'WARNING',
                              'n_figures': 1,
                              'message': 'The ECG channel did not pass the shape check.'},
                             {'run': 'rest',
                              'metric': 'EOGs',
                              'status': 'WARNING',
                              'n_figures': 0,
                              'message': 'No EOG channel: not detected.'},
                             {'run': 'rest',
                              'metric': 'Muscle',
                              'status': 'SKIPPED',
                              'message': 'No derivatives or metric notes produced.'},
                             {'run': 'rest', 'metric': 'Head', 'status': 'OK', 'n_figures': 1, 'message': ''},
                             {'run': 'rest',
                              'metric': 'stimulus',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'Stimulus note.'},
                             {'run': 'rest',
                              'metric': 'EventSummary',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'Events note.'}],
                 'summary': {'ok': 10, 'warnings': 3, 'errors': 1, 'skipped': 2, 'total': 16}},
                {'subject': '01', 'modality': 'eeg'}],
               ['write',
                'metric_log_text',
                'MEEGqc Metric Log -- sub-01\n'
                'Generated: <generated>\n'
                'Modalities: MEG=yes, EEG=yes\n'
                'Summary: 10 OK, 3 warnings, 1 errors, 2 skipped (16 total)\n'
                '\n'
                'Run                                      Metric           Status     Figs  Message\n'
                '------------------------------------------------------------------------------------------------------------------------\n'
                'noise (run-1)                            STDs             OK         1     \n'
                'noise (run-1)                            PSDs             SKIPPED          No derivatives or '
                'metric notes produced.\n'
                'noise (run-1)                            ECGs             ERROR            the ECG table has no '
                'rows\n'
                'noise (run-1)                            EOGs             WARNING    1     Muscle is TOO NOISY '
                'here\n'
                'noise (run-1)                            Head             OK         0     No head positions.\n'
                'oddball                                  STDs             OK         1     STD note.\n'
                'oddball                                  PtPsManual       OK         1     \n'
                'rest                                     STDs             OK         3     STD note.\n'
                'rest                                     PtPsManual       OK         1     \n'
                'rest                                     PSDs             OK         1     Line one of a long '
                'note with markup and a second line, xxxxxxxxxxxxxxxxxxxxxxxxx\n'
                'rest                                     ECGs             WARNING    1     The ECG channel did '
                'not pass the shape check.\n'
                'rest                                     EOGs             WARNING    0     No EOG channel: not '
                'detected.\n'
                'rest                                     Muscle           SKIPPED          No derivatives or '
                'metric notes produced.\n'
                'rest                                     Head             OK         1     \n'
                'rest                                     stimulus         OK         1     Stimulus note.\n'
                'rest                                     EventSummary     OK         1     Events note.\n',
                {'subject': '01', 'modality': 'eeg'}]],
     'returned': None,
     'raised': None},
    'meg_only': {'stdout': ['___MEGqc___: sub-01 metric log: 1 OK, 0 warnings, 0 errors, 0 skipped -> '
                '<tmp>/MEEGqc/reports/sub-01/meg'],
     'calls': [['sensors',
                ['sub-01_task-rest_desc-RawInfo_meg.tsv',
                 'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                 'sub-01_task-rest_desc-STDs_meg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-rest_desc-STDs_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['report_string', 'sub-01_task-rest_desc-ReportStrings_meg.tsv', 'HEAD'],
               ['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload',
                   ['defaultdict',
                    [['STDs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'STD mag']]],
                         ['metric_note', 'STD note.'],
                         ['sources', ['sub-01_task-rest_desc-STDs_meg.tsv']]]]]]]]],
                  ['overview_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-rest']]],
                      ['sources', ['sub-01_task-rest_desc-RawInfo_meg.tsv']]]]]],
                  ['summary_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['raw_info', 'sub-01_task-rest_desc-RawInfo_meg.tsv'],
                      ['raw_info_html', '<p>sub-01_task-rest_desc-RawInfo_meg.tsv</p>'],
                      ['report_texts', 'sub-01_task-rest_desc-ReportStrings_meg.tsv'],
                      ['simple_metrics', None],
                      ['sources', ['sub-01_task-rest_desc-STDs_meg.tsv']]]]]],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv'],
                  ['embedded_eeg_note', False]]]],
               ['write', 'subject_report', '<html>01</html>', {'subject': '01', 'modality': 'meg'}],
               ['write',
                'metric_log',
                {'subject': '01',
                 'generated': '<generated>',
                 'modalities_detected': {'meg': True, 'eeg': False},
                 'metrics': [{'run': 'rest',
                              'metric': 'STDs',
                              'status': 'OK',
                              'n_figures': 1,
                              'message': 'STD note.'}],
                 'summary': {'ok': 1, 'warnings': 0, 'errors': 0, 'skipped': 0, 'total': 1}},
                {'subject': '01', 'modality': 'meg'}],
               ['write',
                'metric_log_text',
                'MEEGqc Metric Log -- sub-01\n'
                'Generated: <generated>\n'
                'Modalities: MEG=yes, EEG=no\n'
                'Summary: 1 OK, 0 warnings, 0 errors, 0 skipped (1 total)\n'
                '\n'
                'Run                                      Metric           Status     Figs  Message\n'
                '------------------------------------------------------------------------------------------------------------------------\n'
                'rest                                     STDs             OK         1     STD note.\n',
                {'subject': '01', 'modality': 'meg'}]],
     'returned': None,
     'raised': None},
    'one_name_two_modalities': {'stdout': ['___MEGqc___: sub-01 metric log: 2 OK, 0 warnings, 0 errors, 0 skipped -> '
                '<tmp>/MEEGqc/reports/sub-01/meg'],
     'calls': [['sensors', ['sub-01_task-rest_desc-PSDs_meg.tsv', 'sub-01_task-rest_desc-STDs_eeg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-rest_desc-STDs_eeg.tsv'],
                None,
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['build',
                'PSDs',
                ['sub-01_task-rest_desc-PSDs_meg.tsv'],
                None,
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['report_string', None, 'HEAD'],
               ['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload',
                   ['defaultdict',
                    [['STDs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'STDs figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-rest_desc-STDs_eeg.tsv']]]]]],
                     ['PSDs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'PSDs figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-rest_desc-PSDs_meg.tsv']]]]]]]]],
                  ['overview_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-rest']]],
                      ['sources', ['sub-01_task-rest_desc-STDs_eeg.tsv']]]]]],
                  ['summary_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['raw_info', None],
                      ['raw_info_html', '<p>None</p>'],
                      ['report_texts', None],
                      ['simple_metrics', None],
                      ['sources', ['sub-01_task-rest_desc-STDs_eeg.tsv', 'sub-01_task-rest_desc-PSDs_meg.tsv']]]]]],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv'],
                  ['embedded_eeg_note', False]]]],
               ['write', 'subject_report', '<html>01</html>', {'subject': '01', 'modality': 'meg'}],
               ['write',
                'metric_log',
                {'subject': '01',
                 'generated': '<generated>',
                 'modalities_detected': {'meg': True, 'eeg': False},
                 'metrics': [{'run': 'rest', 'metric': 'STDs', 'status': 'OK', 'n_figures': 1, 'message': ''},
                             {'run': 'rest', 'metric': 'PSDs', 'status': 'OK', 'n_figures': 1, 'message': ''}],
                 'summary': {'ok': 2, 'warnings': 0, 'errors': 0, 'skipped': 0, 'total': 2}},
                {'subject': '01', 'modality': 'meg'}],
               ['write',
                'metric_log_text',
                'MEEGqc Metric Log -- sub-01\n'
                'Generated: <generated>\n'
                'Modalities: MEG=yes, EEG=no\n'
                'Summary: 2 OK, 0 warnings, 0 errors, 0 skipped (2 total)\n'
                '\n'
                'Run                                      Metric           Status     Figs  Message\n'
                '------------------------------------------------------------------------------------------------------------------------\n'
                'rest                                     STDs             OK         1     \n'
                'rest                                     PSDs             OK         1     \n',
                {'subject': '01', 'modality': 'meg'}]],
     'returned': None,
     'raised': None},
    'neither_modality': {'stdout': ['___MEGqc___: sub-01 metric log: 1 OK, 0 warnings, 0 errors, 0 skipped -> '
                '<tmp>/MEEGqc/reports/sub-01'],
     'calls': [['sensors', ['sub-01_task-rest_desc-ReportStrings_ieeg.tsv', 'sub-01_task-rest_desc-STDs_ieeg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-rest_desc-STDs_ieeg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_ieeg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['report_string', 'sub-01_task-rest_desc-ReportStrings_ieeg.tsv', 'HEAD'],
               ['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload',
                   ['defaultdict',
                    [['STDs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'STDs figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-rest_desc-STDs_ieeg.tsv']]]]]]]]],
                  ['overview_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-rest']]],
                      ['sources', ['sub-01_task-rest_desc-STDs_ieeg.tsv']]]]]],
                  ['summary_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['raw_info', None],
                      ['raw_info_html', '<p>None</p>'],
                      ['report_texts', 'sub-01_task-rest_desc-ReportStrings_ieeg.tsv'],
                      ['simple_metrics', None],
                      ['sources', ['sub-01_task-rest_desc-STDs_ieeg.tsv']]]]]],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv']]]],
               ['write', 'subject_report', '<html>01</html>', {'subject': '01', 'modality': ''}],
               ['write',
                'metric_log',
                {'subject': '01',
                 'generated': '<generated>',
                 'modalities_detected': {'meg': False, 'eeg': False},
                 'metrics': [{'run': 'rest', 'metric': 'STDs', 'status': 'OK', 'n_figures': 1, 'message': ''}],
                 'summary': {'ok': 1, 'warnings': 0, 'errors': 0, 'skipped': 0, 'total': 1}},
                {'subject': '01', 'modality': ''}],
               ['write',
                'metric_log_text',
                'MEEGqc Metric Log -- sub-01\n'
                'Generated: <generated>\n'
                'Modalities: MEG=no, EEG=no\n'
                'Summary: 1 OK, 0 warnings, 0 errors, 0 skipped (1 total)\n'
                '\n'
                'Run                                      Metric           Status     Figs  Message\n'
                '------------------------------------------------------------------------------------------------------------------------\n'
                'rest                                     STDs             OK         1     \n',
                {'subject': '01', 'modality': ''}]],
     'returned': None,
     'raised': None},
    'nothing': {'stdout': ['___MEGqc___: sub-01 metric log: 0 OK, 0 warnings, 0 errors, 0 skipped -> '
                '<tmp>/MEEGqc/reports/sub-01'],
     'calls': [['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload', ['defaultdict', []]],
                  ['overview_payload', []],
                  ['summary_payload', []],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv']]]],
               ['write', 'subject_report', '<html>01</html>', {'subject': '01', 'modality': ''}],
               ['write',
                'metric_log',
                {'subject': '01',
                 'generated': '<generated>',
                 'modalities_detected': {'meg': False, 'eeg': False},
                 'metrics': [],
                 'summary': {'ok': 0, 'warnings': 0, 'errors': 0, 'skipped': 0, 'total': 0}},
                {'subject': '01', 'modality': ''}],
               ['write',
                'metric_log_text',
                'MEEGqc Metric Log -- sub-01\n'
                'Generated: <generated>\n'
                'Modalities: MEG=no, EEG=no\n'
                'Summary: 0 OK, 0 warnings, 0 errors, 0 skipped (0 total)\n'
                '\n'
                'Run                                      Metric           Status     Figs  Message\n'
                '------------------------------------------------------------------------------------------------------------------------\n',
                {'subject': '01', 'modality': ''}]],
     'returned': None,
     'raised': None},
    'page_fails': {'stdout': [],
     'calls': [['sensors',
                ['sub-01_task-rest_desc-RawInfo_meg.tsv',
                 'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                 'sub-01_task-rest_desc-STDs_meg.tsv',
                 'sub-01_task-rest_desc-SimpleMetrics_meg.tsv']],
               ['build',
                'STDs',
                ['sub-01_task-rest_desc-STDs_meg.tsv'],
                'sub-01_task-rest_desc-ReportStrings_meg.tsv',
                {'m_or_g': ['mag', 'grad', 'eeg']},
                False],
               ['report_string', 'sub-01_task-rest_desc-ReportStrings_meg.tsv', 'HEAD'],
               ['page',
                ['dict',
                 [['subject', '01'],
                  ['dataset_name', 'ds'],
                  ['metrics_payload',
                   ['defaultdict',
                    [['STDs',
                      [['dict',
                        [['run_label', 'rest'],
                         ['derivatives', [['figure', 'STDs figure']]],
                         ['metric_note', ''],
                         ['sources', ['sub-01_task-rest_desc-STDs_meg.tsv']]]]]]]]],
                  ['overview_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['sensor_derivatives', [['figure', 'Sensors of sub-01_task-rest']]],
                      ['sources', ['sub-01_task-rest_desc-RawInfo_meg.tsv']]]]]],
                  ['summary_payload',
                   [['dict',
                     [['run_label', 'rest'],
                      ['raw_info', 'sub-01_task-rest_desc-RawInfo_meg.tsv'],
                      ['raw_info_html', '<p>sub-01_task-rest_desc-RawInfo_meg.tsv</p>'],
                      ['report_texts', 'sub-01_task-rest_desc-ReportStrings_meg.tsv'],
                      ['simple_metrics', 'sub-01_task-rest_desc-SimpleMetrics_meg.tsv'],
                      ['sources', ['sub-01_task-rest_desc-STDs_meg.tsv']]]]]],
                  ['gqi_tables', ['sub-01_task-rest_desc-GQI_meg.tsv']],
                  ['settings_snapshot', 'sub-01_task-rest_desc-UsedSettings_meg.tsv'],
                  ['embedded_eeg_note', False]]]]],
     'returned': None,
     'raised': 'OSError: the page could not be built'},
}


@pytest.mark.parametrize("case", list(EXPECTED))
def test_the_report_is_put_together_exactly_as_it_was(case, tmp_path, monkeypatch, capsys):
    got = run_case(case, tmp_path, monkeypatch, capsys)
    for part in EXPECTED[case]:
        assert got[part] == EXPECTED[case][part], part
    assert set(got) == set(EXPECTED[case])


def test_every_case_is_pinned():
    assert set(CASES) == set(EXPECTED)


@pytest.mark.parametrize("options", [None, ReportOptions(stimulus_events=True), ReportOptions(values_once=True),
                                     ReportOptions(stimulus_events=True, values_once=True)],
                         ids=["defaults", "stimulus as events", "values once", "both"])
def test_the_report_options_reach_the_figures_and_the_pages(options, tmp_path, monkeypatch, capsys):
    """M3.1e: process_subject hands ``stimulus_events`` to every metric's
    figures and ``values_once`` to every page it writes; nothing else of the
    report changes."""
    derivs, recorder = CASES["meg_and_eeg"](tmp_path)
    recorder.install(monkeypatch)
    analysis = Analysis(root=tmp_path / "MEEGqc", source=tmp_path / "MEEGqc", dataset=tmp_path)
    plots.process_subject(
        sub="01", derivs_to_plot=derivs, metrics=METRICS, plot_settings={"m_or_g": ["mag", "grad", "eeg"]},
        analysis=analysis, dataset_name="ds", gqi_tables=(_found("sub-01_task-rest", "meg", "GQI"),),
        settings_snapshot=_found("sub-01_task-rest", "meg", "UsedSettings"),
        **({} if options is None else {"report_options": options}))
    expected = options or ReportOptions()
    assert {value for step, value in recorder.options if step == "build"} == {expected.stimulus_events}
    assert [value for step, value in recorder.options if step == "page"] == [expected.values_once] * 2
    assert json.loads(json.dumps(recorder.calls, default=str)) == EXPECTED["meg_and_eeg"]["calls"]
