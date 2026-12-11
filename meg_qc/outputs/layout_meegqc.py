"""The MEEGqc layout: where today's version puts every kind, and how every
released version's files are read back.

Two functions and four names, the same in every layout
(:data:`meg_qc.outputs.files.LAYOUTS`): :func:`relpath` names the file of a
kind (POSIX, relative to the analysis folder ``<M>``), :func:`match` says
which kind a relative path is, for today's names and for every form a
released version wrote (``Matched.variant``: the generation,
:data:`meg_qc.outputs.kinds.GENERATIONS`); :data:`LAYOUT` is its name,
:data:`VARIANT` the form :func:`relpath` names, :data:`RESULTS_FOLDER` the
folder that holds the recordings' results, :data:`BIDS_DEFINED` the kinds
whose names follow a rule of BIDS, with the entities the rule allows for
each modality (in a ``.bidsignore`` only when a name carries another).

Today's form, relative to ``<M>`` (``<stem>``: the recording's entities,
without ``split``, :mod:`meg_qc.outputs.names`):

* a recording's results: ``calculation/sub-X/[ses-Y/]<mod>/<stem>_desc-<desc>_<mod><ext>``;
* the GQI: ``summary_reports/global_quality_index_<N>/sub-X/<stem>_desc-GlobalSummaryReportAttempt<N>_<mod>.json``,
  ``summary_reports/group_metrics/<mod>/desc-GlobalQualityIndexAttempt<N>_<mod>.tsv``,
  ``summary_reports/config/desc-GlobalQualityIndexAttempt<N>_settings.ini``;
* a dataset's summaries: ``calculation/desc-Dataset{Recordings,Channels,MuscleProfile}_<mod>.tsv``,
  ``calculation/[task-<task>_]desc-Dataset{STDs,PtPsManual}_<mod>.tsv``,
  ``calculation/desc-DatasetSummaryIndex_<mod>.json``;
* what each column of a kind of table holds: ``calculation/desc-<the table's desc>_<mod>.json``
  (BIDS applies it to every table of that name below);
* the reports (decision 16: one per level, QA and QC in one): a subject's
  ``reports/sub-X/<mod>/sub-X_desc-subjectReport_<mod>.html`` (and the metric logs beside it,
  ``sub-X_desc-MetricLog_<mod>.{json,txt}``); a dataset's at the top of ``reports/``, the modality only in the name
  (``reports/desc-datasetReport_<mod>.html``; the QC reports of each attempt,
  ``reports/desc-datasetQcReport[Attempt<N>]_<mod>.html``, are read, no longer written); the one
  across datasets in ``reports/multi-dataset/`` (``desc-multiDatasetReport<stamp>_<mod>.html``;
  ``desc-multiDatasetQcReport[Attempt<N>]<stamp>_<mod>.html`` read, no longer written);
* the run: ``config/desc-UsedSettings<stamp>_settings.{ini,json}``,
  ``logs/<started>_<run>[-<n>].log``, ``logs/<run log>/<stem>_<mod>.log``,
  ``logs/<run log>_timings.tsv``, ``logs/<run log>_stages.tsv``, ``.progress/sub-X.jsonl``,
  ``dataset_description.json``, ``profile_manifest.json``, ``excluded_subjects``,
  ``excluded_subjects_errors.json``;
* temporary: ``.tmp/sub-X/<stem>_<mod>_<step>.fif``,
  ``.tmp/plugins/recording_<hash>_raw.fif``, ``.tmp/<plugin>_cache/``.

Up to 1.2.0 (generation ``1.1.1``) the modality came before the subject
(``calculation/<mod>/sub-X/[ses-Y/]``, ``reports/<mod>/sub-X/``), a dataset's
reports and those across datasets were in ``reports/<mod>/``, and a split
recording's names kept its ``split-01``: :func:`match` reads those as the
same kinds and recordings, as it reads every older form.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Tuple

from . import kinds as K
from .kinds import (NotInLayout, compiled, fill, generation_of, kind_for_desc, kind_for_old_desc, table_for_desc,
                    values_of)
from .names import Matched, Recording, UnknownEntity, has_split, in_order, ordered, parse_name
from .formats import single_form, split_match

LAYOUT = "meegqc"
#: The form :func:`relpath` names: today's generation.
VARIANT = K.CURRENT
#: The folder every recording's results are in.
RESULTS_FOLDER = K.CALCULATION
#: Kinds whose names follow a rule of BIDS, with the entities the rule
#: allows for each modality (the BIDS layout's channels, events, physio and
#: motion files): none here.
BIDS_DEFINED: Mapping[str, Mapping[str, Tuple[str, ...]]] = {}


def _join(*parts: str) -> str:
    return "/".join(parts)


_SUBJECT_REPORTS = (_join(K.REPORTS, "sub-{subject}", "{modality}"), _join(K.REPORTS, "sub-{subject}"))
#: A subject's report folder up to 1.2.0: the modality first.
_OLD_SUBJECT_REPORTS = _join(K.REPORTS, "{modality}", "sub-{subject}")
#: Where the reports across datasets are.
_MULTI_DATASET_REPORTS = _join(K.REPORTS, K.MULTI_DATASET_REPORTS)
#: The folder of a dataset's reports and of those across datasets, 1.0.8 to
#: 1.2.0 (and up to step A of M2.4): the modality's.
_OLD_DATASET_REPORTS = _join(K.REPORTS, "{modality}")

#: Today's name of every kind outside a recording's calculation folder,
#: relative to the folder the kind lives in (``<M>``; the holder or the
#: external root for their descriptions, see files.path_for). ``{DESC}`` is
#: the kind's desc. A pair: (with a modality, without one).
PATHS: Dict[str, object] = {
    "gqi_recording": _join(K.SUMMARY_REPORTS, K.GQI_ATTEMPT_FOLDER, "sub-{sub}",
                           "{stem}_desc-{DESC}_{mod}.json"),
    "gqi2_recording": _join(K.SUMMARY_REPORTS, K.GQI_ATTEMPT_FOLDER, "sub-{sub}",
                            "{stem}_desc-{DESC}_{mod}.json"),
    "recording_log": _join(K.LOGS, "{run_log}", "{stem}_{mod}.log"),
    "subject_report": (_SUBJECT_REPORTS[0] + "/sub-{subject}_desc-{DESC}_{modality}.html",
                       _SUBJECT_REPORTS[1] + "/sub-{subject}_desc-{DESC}_meg.html"),
    # The metric logs named by their modality, as the reports beside them (_meg up to 3.3c5 whatever the
    # modality: OLD_PATHS); in a folder without a modality, _meg.
    "metric_log": (_SUBJECT_REPORTS[0] + "/sub-{subject}_desc-{DESC}_{modality}.json",
                   _SUBJECT_REPORTS[1] + "/sub-{subject}_desc-{DESC}_meg.json"),
    "metric_log_text": (_SUBJECT_REPORTS[0] + "/sub-{subject}_desc-{DESC}_{modality}.txt",
                        _SUBJECT_REPORTS[1] + "/sub-{subject}_desc-{DESC}_meg.txt"),
    "progress": _join(K.PROGRESS, "sub-{subject}.jsonl"),
    "gqi_table": _join(K.SUMMARY_REPORTS, K.GROUP_METRICS, "{modality}", "desc-{DESC}_{modality}.tsv"),
    "gqi2_table": _join(K.SUMMARY_REPORTS, K.GROUP_METRICS, "{modality}", "desc-{DESC}_{modality}.tsv"),
    "gqi_settings": _join(K.SUMMARY_REPORTS, K.CONFIG, "desc-{DESC}_settings.ini"),
    # A dataset's reports at the top of reports/, the modality only in the
    # name (dataset-level files carry no modality folder, plan 14g).
    "dataset_qa_report": _join(K.REPORTS, "desc-{DESC}_{modality}.html"),
    "dataset_qc_report": _join(K.REPORTS, "desc-{DESC}_{modality}.html"),
    # The dataset's summaries, at the top of the results folder (plan 13).
    "dataset_recordings": _join(K.CALCULATION, "desc-{DESC}_{modality}.tsv"),
    "dataset_channels": _join(K.CALCULATION, "desc-{DESC}_{modality}.tsv"),
    "dataset_muscle_profile": _join(K.CALCULATION, "desc-{DESC}_{modality}.tsv"),
    "dataset_matrix": _join(K.CALCULATION, "[task-{task}_]desc-{DESC}_{modality}.tsv"),
    "dataset_summary_index": _join(K.CALCULATION, "desc-{DESC}_{modality}.json"),
    # What each column of a kind of table holds, by the table's desc
    # (matched only for a desc of a table, see _match_column_descriptions).
    "column_descriptions": _join(K.CALCULATION, "desc-{table}_{modality}.json"),
    "description": K.DESCRIPTION_FILE,
    "holder_description": K.DESCRIPTION_FILE,
    "used_settings": _join(K.CONFIG, "desc-{DESC}_settings.ini"),
    "used_settings_recordings": _join(K.CONFIG, "desc-{DESC}_settings.json"),
    "profile_manifest": K.PROFILE_MANIFEST_FILE,
    "run_log": _join(K.LOGS, K.RUN_NAME + ".log"),
    "timings": _join(K.LOGS, "{run_log}_timings.tsv"),
    "stage_timings": _join(K.LOGS, "{run_log}_stages.tsv"),
    "excluded_subjects": K.EXCLUDED_SUBJECTS_FILE,
    "subject_errors": K.SUBJECT_ERRORS_FILE,
    "external_root_description": K.DESCRIPTION_FILE,
    # The reports across datasets belong to no dataset: a folder of their
    # own, never beside the subjects' folders.
    "multi_qa_report": _join(_MULTI_DATASET_REPORTS, "desc-{DESC}_{modality}.html"),
    "multi_qc_report": _join(_MULTI_DATASET_REPORTS, "desc-{DESC}_{modality}.html"),
    "temp_recording": _join(K.TEMPORARY, "sub-{sub}", "{stem}_{mod}_{step}.fif"),
    "temp_plugin_recording": _join(K.TEMPORARY, K.PLUGIN_RECORDINGS, "recording_{hash}_raw.fif"),
    "temp_plugin_cache": _join(K.TEMPORARY, K.PLUGIN_CACHE),
}

#: Kinds this layout does not write: what makes a folder a BIDS dataset
#: beyond its description and its column descriptions, and the files a BIDS
#: rule defines (kinds.BIDS_FILES), which the BIDS layout writes.
NOT_WRITTEN = {
    "readme": "the MEEGqc layout writes no README (the BIDS layout does)",
    "bidsignore": "the MEEGqc layout writes no .bidsignore (the BIDS layout does)",
    "holder_readme": "the MEEGqc layout writes no README (the BIDS layout does)",
    "holder_bidsignore": "the MEEGqc layout writes no .bidsignore (the BIDS layout does)",
    **{name: f"the MEEGqc layout writes no {name} (a file a BIDS rule defines: the BIDS layout writes it)"
       for name in K.BIDS_FILES},
}

#: The forms earlier versions wrote and today's does not, read by
#: :func:`match` only: (template, kind, generation, fixed values). Every
#: template is taken from the code of the release commits named beside it
#: (kinds.GENERATIONS lists them), but the first, which no release wrote.
OLD_PATHS: Tuple[Tuple[str, str, str, Mapping[str, str]], ...] = (
    # An EEG subject's metric logs named _meg in its eeg folder, M2.4 up to 3.3c5 (report.build.write_metric_log):
    # of today's generation, no release holds them; the reports' next build writes them by their modality.
    (_SUBJECT_REPORTS[0] + "/sub-{subject}_desc-MetricLog_meg.json", "metric_log", K.CURRENT, {}),
    (_SUBJECT_REPORTS[0] + "/sub-{subject}_desc-MetricLog_meg.txt", "metric_log_text", K.CURRENT, {}),
    # The GQI before 305d1f88 (summary_report_GQI.generate_gqi_summary at
    # 751ba29e, 12a387f6, dd42ece4, 43de63d5): "_attempt" names.
    (_join(K.SUMMARY_REPORTS, K.GQI_ATTEMPT_FOLDER, "sub-{sub}",
           "{stem}_desc-GlobalSummaryReport_attempt{attempt}_{mod}.json"), "gqi_recording", "0.9.0", {}),
    # dd42ece4 to 43de63d5: one table per modality.
    (_join(K.SUMMARY_REPORTS, K.GROUP_METRICS, "{modality}",
           "Global_Quality_Index_attempt_{attempt}_{modality}.tsv"), "gqi_table", "0.9.0", {}),
    # 751ba29e to 9f217b50: one table, MEG only.
    (_join(K.SUMMARY_REPORTS, K.GROUP_METRICS, "Global_Quality_Index_attempt_{attempt}.tsv"),
     "gqi_table", "0.7.0", {"modality": "meg"}),
    # 751ba29e only: the table drawn as a figure.
    (_join(K.SUMMARY_REPORTS, K.GROUP_METRICS, "Global_Quality_Index_attempt_{attempt}.png"),
     "gqi_figure", "0.6.1", {}),
    # 751ba29e to 43de63d5.
    (_join(K.SUMMARY_REPORTS, K.CONFIG, "global_quality_index_{attempt}.ini"), "gqi_settings", "0.9.0", {}),
    # The settings snapshot up to 9f217b50 had the suffix "meg"
    # (create_config_artifact, a66c6c50 to 9f217b50).
    (_join(K.CONFIG, "desc-UsedSettings{stamp}_meg.ini"), "used_settings", "0.7.0", {}),
    (_join(K.CONFIG, "desc-UsedSettings{stamp}_meg.json"), "used_settings_recordings", "0.7.0", {}),
    # A subject's reports and metric logs with the modality's folder first,
    # 1.0.8 to 1.2.0 (meg_qc_plots, e8d87520): today's names (the metric
    # logs since 0.9.0).
    (_OLD_SUBJECT_REPORTS + "/sub-{subject}_desc-subjectQaReport_{modality}.html", "subject_report",
     "1.1.1", {}),
    (_OLD_SUBJECT_REPORTS + "/sub-{subject}_desc-MetricLog_meg.json", "metric_log", "1.1.1", {}),
    (_OLD_SUBJECT_REPORTS + "/sub-{subject}_desc-MetricLog_meg.txt", "metric_log_text", "1.1.1", {}),
    # A dataset's reports and those across datasets in the modality's
    # folder, 1.0.8 to 1.2.0 (meg_qc_group_plots and its successors, e8d87520:
    # today's names).
    (_OLD_DATASET_REPORTS + "/desc-datasetQaReport_{modality}.html", "dataset_qa_report", "1.1.1", {}),
    (_OLD_DATASET_REPORTS + "/desc-datasetQcReport[Attempt{attempt}]_{modality}.html", "dataset_qc_report",
     "1.1.1", {}),
    (_OLD_DATASET_REPORTS + "/desc-multiDatasetQaReport{stamp}_{modality}.html", "multi_qa_report", "1.1.1", {}),
    (_OLD_DATASET_REPORTS + "/desc-multiDatasetQcReport[Attempt{attempt}]{stamp}_{modality}.html",
     "multi_qc_report", "1.1.1", {}),
    # Subject reports, 12a387f6 to 43de63d5 (meg_qc_plots.process_subject);
    # the folder without a modality is also 1.0.7's fallback.
    (_OLD_SUBJECT_REPORTS + "/sub-{subject}_desc-subject_qa_report_{modality}.html",
     "subject_report", "0.9.0", {}),
    (_SUBJECT_REPORTS[1] + "/sub-{subject}_desc-subject_qa_report_meg.html",
     "subject_report", "0.9.0", {"modality": ""}),
    # Dataset and multi-dataset reports, dd42ece4 to 43de63d5 (modality
    # folder; meg_qc_group_plots, meg_qc_group_qc_plots,
    # meg_qc_multi_sample_group_plots); a QC report of one attempt ends with
    # "_attempt_<N>".
    (_join(K.REPORTS, "{modality}", "QC_group_report_multi_{any}[_attempt_{attempt}]_{modality}.html"), "multi_qc_report",
     "0.9.0", {}),
    (_join(K.REPORTS, "{modality}", "QC_group_report_{any}[_attempt_{attempt}]_{modality}.html"), "dataset_qc_report",
     "0.9.0", {}),
    (_join(K.REPORTS, "{modality}", "QA_group_report_{any}_{modality}.html"), "dataset_qa_report",
     "0.9.0", {}),
    (_join(K.REPORTS, "{modality}", "QA_multi_sample_report_{any}_{modality}.html"), "multi_qa_report",
     "0.9.0", {}),
    # 12a387f6 to 9f217b50: no modality folder; MEG only (EEG came with the
    # modality folder in 0.9.0), so a dataset's report is the MEG one.
    (_join(K.REPORTS, "QC_group_report_multi_{any}[_attempt_{attempt}].html"), "multi_qc_report", "0.7.0",
     {"modality": "meg"}),
    (_join(K.REPORTS, "QC_group_report_{any}[_attempt_{attempt}].html"), "dataset_qc_report", "0.7.0",
     {"modality": "meg"}),
    (_join(K.REPORTS, "QA_group_report_{any}.html"), "dataset_qa_report", "0.7.0", {"modality": "meg"}),
    (_join(K.REPORTS, "QA_multi_sample_report_{any}.html"), "multi_qa_report", "0.7.0", {"modality": "meg"}),
    # Reports written per metric through ancpbids, a66c6c50 and 751ba29e
    # (meg_qc_plots.make_plots_meg_qc: desc = the metric, so one report per
    # metric of a recording: the released 0.6.4 run wrote seven).
    (_join(K.REPORTS, "sub-{sub}", "{stem}_desc-summary_qc_report_{mod}.html"), "summary_qc_report",
     "0.6.1", {}),
    (_join(K.REPORTS, "sub-{sub}", "{stem}_desc-{report}_{mod}.html"), "metric_report", "0.6.1", {}),
)

# Files a plugin's working folder holds.
_IN_PLUGIN_CACHE = _join(K.TEMPORARY, K.PLUGIN_CACHE, "{any}")


def _template(kind: K.Kind, values: Mapping[str, object]) -> str:
    path = PATHS[kind.name]
    if isinstance(path, tuple):
        path = path[0] if values.get("modality") else path[1]
    return path.replace("{DESC}", kind.desc or "")


def _need_recording(recording: Optional[Recording], kind: K.Kind) -> Recording:
    if recording is None:
        raise ValueError(f"{kind.name} is named after a recording: give recording=")
    return recording


def _recording_values(recording: Recording) -> Dict[str, str]:
    return {"sub": recording.subject, "ses": recording.session or "", "stem": recording.stem,
            "mod": recording.modality}


def relpath(kind, recording: Optional[Recording] = None, params: Optional[Mapping] = None) -> str:
    """Where ``kind`` goes, POSIX, relative to the folder it lives in."""
    k = K.kind(kind)
    values = {key: value for key, value in dict(params or {}).items() if value is not None}
    if k.until is not None:
        raise NotInLayout(f"{k.name} is not written since MEEGqc {k.until}")
    if k.name in NOT_WRITTEN:
        raise NotInLayout(NOT_WRITTEN[k.name])
    if k.name in K.IN_RECORDING_FOLDER:
        rec = _need_recording(recording, k)
        folder = [K.CALCULATION, f"sub-{rec.subject}"]
        if rec.session:
            folder.append(f"ses-{rec.session}")
        return _join(*folder, rec.modality, f"{rec.stem}_desc-{fill(k.desc, values)}_{rec.modality}{k.extension}")
    template = _template(k, values)
    if "{stem}" in template or "{sub}" in template:
        values.update(_recording_values(_need_recording(recording, k)))
    return fill(template, values)


# --------------------------------------------------------------------------- #
# Reading names back
# --------------------------------------------------------------------------- #
def _rules() -> Dict[str, List[Tuple[object, K.Kind, str, Mapping[str, str]]]]:
    """Every template :func:`match` tries, grouped by the path's first segment
    ("" for a file at the top), today's forms first."""
    rules: Dict[str, List] = {}

    def add(template, kind_name, variant, fixed):
        head = template.split("/", 1)[0] if "/" in template else ""
        rules.setdefault(head, []).append((compiled(template), K.kind(kind_name), variant, fixed))

    for name, path in PATHS.items():
        k = K.kind(name)
        if name in ("holder_description", "external_root_description"):
            continue  # outside <M>: the files of the holder and the external root
        if isinstance(path, tuple):
            add(path[0].replace("{DESC}", k.desc or ""), name, K.CURRENT, {})
            add(path[1].replace("{DESC}", k.desc or ""), name, K.CURRENT, {"modality": ""})
        else:
            add(path.replace("{DESC}", k.desc or ""), name, K.CURRENT, {})
    add(_IN_PLUGIN_CACHE, "temp_plugin_cache", K.CURRENT, {})
    for template, name, variant, fixed in OLD_PATHS:
        add(template, name, variant, fixed)
    return rules


_RULES = _rules()


def _recording_from(stem: str, modality: str) -> Tuple[Optional[Recording], bool]:
    """The recording a name's entities describe, or None when they are not a
    name MEEGqc writes (unknown entity, not in ENTITY_ORDER); and whether the
    name carries ``split`` (a name of 1.2.0 or earlier)."""
    pairs = [tuple(token.split("-", 1)) for token in stem.split("_")]
    try:
        rec = ordered(pairs, modality)
    except UnknownEntity:
        return None, False
    return (rec if in_order(pairs) else None), has_split(pairs)


def _older(variant: str, other: str) -> str:
    return min(variant, other, key=K.GENERATIONS.index)


def _calculation_variant(folders: List[str], rec: Recording, of_today: bool) -> Optional[str]:
    """The generation of a recording's results in ``calculation/<folders>/``
    (None for folders no version used): today's subject first, the modality
    first of 0.9.0 to 1.2.0, the subject alone up to 0.7.9."""
    subject = f"sub-{rec.subject}"
    session = [f"ses-{rec.session}"] if rec.session else []
    if folders == [subject, *session, rec.modality]:
        return K.CURRENT if of_today else None  # calculation/sub-X/[ses-Y/]<mod>/: today
    if folders == [subject]:
        return "0.7.0"  # calculation/sub-X/: up to 0.7.9
    if folders == [rec.modality, subject, *session] and session:
        return "1.1.1" if of_today else None  # calculation/<mod>/sub-X/ses-Y/: 1.1.1 to 1.2.0
    if folders == [rec.modality, subject]:
        if not of_today:
            return "0.9.0"  # underscore names: 0.9.0 to 1.0.7
        return "1.0.8" if rec.session else "1.1.1"  # a session without its folder: 1.0.8 to 1.1.0
    return None


def _match_calculation(parts: List[str]) -> Optional[Matched]:
    found = parse_name(parts[-1])
    if found is None or found.desc is None or found.suffix not in K.MODALITIES:
        return None
    current = kind_for_desc(found.desc)
    of_today = current is not None
    k, values = current if of_today else (kind_for_old_desc(found.desc) or (None, None))
    if k is None or found.extension != k.extension:
        return None
    try:
        rec = ordered(found.entities, found.suffix)
    except UnknownEntity:
        return None
    if not in_order(found.entities):
        return None
    variant = _calculation_variant(parts[1:-1], rec, of_today)
    if variant is None:
        return None
    if has_split(found.entities):
        if variant == K.CURRENT:
            return None  # today's form names no part of a recording
        variant = _older(variant, K.SPLIT_NAMES_UNTIL)
    if k.until is not None:
        variant = _older(variant, generation_of(k.until))
    return Matched(k.name, rec, tuple((p, values.get(p, "")) for p in k.params), LAYOUT, variant)


def _named_recording(values: Mapping[str, str], variant: str) -> Tuple[bool, Optional[Recording], str]:
    """The recording a name's values name, and the name's generation: True
    with None for a name without a recording's stem; False when its stem is
    no name MEEGqc writes, or names another subject than its folder; a name
    carrying ``split`` is of 1.2.0 or earlier."""
    stem = values.get("stem")
    if stem is None:
        return True, None, variant
    rec, split = _recording_from(stem, values["mod"])
    if rec is None or ("sub" in values and values["sub"] != rec.subject):
        return False, None, variant
    return True, rec, _older(variant, K.SPLIT_NAMES_UNTIL) if split else variant


def match(relpath: str) -> Optional[Matched]:
    """Which kind ``relpath`` (POSIX, relative to ``<M>``) is, in today's
    form or a released version's; None when no version wrote such a name.
    A split report's ``index.html`` is its report, in today's form
    (:mod:`meg_qc.outputs.split_reports`)."""
    if single_form(relpath) != relpath:
        return split_match(match(single_form(relpath)), K.CURRENT)
    parts = relpath.split("/")
    if parts[0] == K.CALCULATION and len(parts) > 2:
        return _match_calculation(parts)
    head = parts[0] if len(parts) > 1 else ""
    for regex, k, variant, fixed in _RULES.get(head, ()):
        found = regex.fullmatch(relpath)
        if not found:
            continue
        values = values_of(found)
        values.update(fixed)
        if k.name == "column_descriptions" and table_for_desc(values["table"]) is None:
            continue
        named, rec, variant = _named_recording(values, variant)
        if not named:
            continue
        if k.until is not None:
            variant = _older(variant, generation_of(k.until))
        return Matched(k.name, rec, tuple((p, values.get(p, "")) for p in k.params), LAYOUT, variant)
    return None
