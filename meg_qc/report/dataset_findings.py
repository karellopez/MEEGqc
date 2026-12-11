"""The dataset report's What to look at (M3.3c2): the subjects ranked (by the GQI by default with QC on, by any
measure or flag), every recording (or subject) by every measure, the epoch profiles of the recordings that stand
out, and each subject across the tasks.
"""
from __future__ import annotations

import warnings

import numpy as np

from meg_qc.report.dataset_measures import FAMILIES, unit_of
from meg_qc.report.dataset_reading import ALL_TASKS, FLAG_WORDS, FLAGS, Recording, flag_unit
from meg_qc.report.figures import groups as Gr
from meg_qc.report.figures.common import num
from meg_qc.report.markup import E, as_float, table
from meg_qc.report.page import Key, Page, Section

#: The measures the ranking and the recording map hold: (family, column, label, scale).
RANKED = (("std", "std_upper_tail", "STD, upper tail of the channels", 1.0),
          ("ptp", "ptp_upper_tail", "PtP, upper tail of the channels", 1.0),
          ("drift", "drift_median", "Drift, median of the channels", 1.0),
          ("psd", "mains_ratio", "Mains share of the spectrum", 100.0),
          ("psd", "aperiodic_exponent", "Aperiodic exponent", 1.0),
          ("ecg", "ecg_p95_abs_corr", "ECG: upper tail of |r|", 1.0),
          ("eog", "eog_p95_abs_corr", "EOG: upper tail of |r|", 1.0),
          ("muscle", "muscle_p95", "Muscle score, upper tail", 1.0),
          ("head", "head_max_displacement", "Head: largest displacement", 1.0))
#: The epoch profiles drawn per family: the recordings with the highest upper tail.
PROFILED = 6


#: What to look at without a value to rank: the calculation measured no channel of the dataset's recordings.
NOTHING_MEASURED = ("Nothing to rank: no channel of this dataset's recordings has a measured value. Each quality "
                    "metric's page says what the calculation noted of them.")


class FindingsPages:
    """What to look at of :class:`meg_qc.report.dataset.Builder`."""

    def page_findings(self, entry) -> Page:
        if not self.data.types:   # no channel measured (none of the types [GENERAL] ch_types names): nothing to rank
            return self.page(entry, [], uses=(), absent=NOTHING_MEASURED)
        return self.page(entry, [
            Section("Ranked", "fd-ranked", [
                self.card("dataset.findings.ranking", "fd-ranking", "The subjects ranked", self.rankings(),
                          views=self.ranking_views(), view_label="Ranked by",
                          sub="Each subject by its recordings' highest value of the chosen quality metric (largest "
                              "first; the GQI lowest first), with their mean and median and the recording it comes "
                              "from.")]),
            Section("Every recording by every quality metric", "fd-map", [
                self.card("dataset.findings.recording_map", "fd-map", "Recordings by quality metric",
                          self.per_type(self.recording_map_key), help="dataset_recording_map",
                          views=(("rec-values", "Recordings: quality metrics"),
                                 ("sub-values", "Subjects: quality metrics"),
                                 ("rec-flags", "Recordings: flags", True), ("sub-flags", "Subjects: flags", True)),
                          view_label="Rows and values")]),
            Section("Epochs and tasks", "fd-epochs", [
                self.card("dataset.findings.epoch_profiles", "fd-epochs", "The epochs of the recordings that stand out",
                          self.per_type(self.epoch_profiles_key), help="dataset_epoch_profiles",
                          views=(("std", "By STD"), ("ptp", "By PtP"))),
                self.card("dataset.findings.across_tasks", "fd-tasks", "Each subject across the tasks",
                          self.per_type(self.across_key), help="dataset_across_tasks",
                          views=(("values", "Quality metrics"), ("flags", "Flags", True)),
                          empty="One task: nothing to compare across tasks.")])], uses=("type", "attempt"))

    def ranking_views(self) -> tuple:
        """The ranking's views: the GQI (with an attempt), each measure, each flag (QC)."""
        views = [("gqi", "GQI", True)] if self.data.attempts else []
        views += [(column, label) for _f, column, label, _s in RANKED]
        views += [(key, FLAG_WORDS[key], True) for key, _f, _w, _u in FLAGS]
        return tuple(views)

    def rankings(self) -> list:
        """The ranking's keys: per channel type, and per GQI attempt when the dataset has one (its GQI view)."""
        if not self.data.attempts:
            return self.per_type(lambda t: self.ranking(t, None))
        out = []
        for a in self.data.attempts:
            for k in self.per_type(lambda t: self.ranking(t, a)):
                k.attempt = a.key
                out.append(k)
        return out

    def ranking(self, t: str, a) -> Key | None:
        """One channel type's ranking tables, a table per view (the GQI of attempt ``a`` first, when given)."""
        recs = self.recs(ALL_TASKS, t)
        if not recs:
            return None
        htmls = {}
        if a is not None:
            htmls["gqi"] = _ranking_table(recs, _gqi_of(a), "GQI", "", low_first=True,
                                          note=f"The GQI of {a.label.lower()}; the top bar's switch shows another "
                                               "attempt.")
        for (_fam, column, label, _scale), (_label, getter, unit) in zip(RANKED, _measure_columns(t, recs)):
            htmls[column] = _ranking_table(recs, getter, label, unit)
        for key, _f, words, unit in FLAGS:
            htmls[key] = _ranking_table(recs, _flag_of(key, t), words, unit)
        htmls = {k: v for k, v in htmls.items() if v}
        return Key(htmls=htmls) if htmls else None

    def recording_map_key(self, t: str) -> Key | None:
        """One channel type's recording-by-measure maps: recordings or subjects, measures or flags."""
        recs = self.recs(ALL_TASKS, t)
        if not recs:
            return None
        views = {}
        for view, columns in (("values", _measure_columns(t, recs)), ("flags", _flag_columns(t))):
            for rows_kind in ("rec", "sub"):
                sid = self.add(_recording_map(recs, columns, rows_kind))
                if sid:
                    views[f"{rows_kind}-{view}"] = [sid]
        return Key(views=views) if views else None

    def epoch_profiles_key(self, t: str) -> Key | None:
        """The epoch profiles of the recordings with the highest upper tail of STD and of PtP."""
        views = {}
        for fam in ("std", "ptp"):
            recs = [r for r in self.recs(ALL_TASKS, t) if np.isfinite(r.value(t, f"{fam}_upper_tail"))]
            recs.sort(key=lambda r: -r.value(t, f"{fam}_upper_tail"))
            sid = self.add(Gr.epoch_profiles(_profiles(recs[:PROFILED], t, fam), unit_of(FAMILIES[fam], t, recs),
                                             FAMILIES[fam].short, help="dataset_epoch_profiles"))
            if sid:
                views[fam] = [sid]
        return Key(views=views) if views else None

    def across_key(self, t: str) -> Key | None:
        """Each subject's value in each task, by measure and (QC) by flag; with two tasks or more."""
        if len(self.tasks) < 2:
            return None
        recs = self.recs(ALL_TASKS, t)
        values = [{"label": label, "unit": unit, "by_subject": _by_subject(recs, getter)}
                  for label, getter, unit in _measure_columns(t, recs, head=False)]
        flags = [{"label": label, "unit": unit, "by_subject": _by_subject(recs, getter)}
                 for label, getter, unit in _flag_columns(t)]
        views = {}
        for view, measures in (("values", values), ("flags", flags)):
            sid = self.add(Gr.across_tasks(measures, self.tasks, help="dataset_across_tasks"))
            if sid:
                views[view] = [sid]
        return Key(views=views) if views else None


def measure_unit(fam: str, scale: float, t: str, recs) -> str:
    """The unit of a ranked measure: mm for head motion, % for a share, the recordings' own for an amplitude."""
    if fam == "head":
        return "mm"
    if scale != 1.0:
        return "%"
    return unit_of(FAMILIES[fam], t, recs) if FAMILIES[fam].amplitude else ""


def _measure_columns(t: str, recs, head: bool = True) -> list:
    """The ranked measures as (label, a recording's value, unit) (head motion left out unless ``head``)."""
    return [(label, _measure_of(fam, column, scale, t), measure_unit(fam, scale, t, recs))
            for fam, column, label, scale in RANKED if head or fam != "head"]


def _flag_columns(t: str) -> list:
    """What the thresholds flag as (words, a recording's value, unit: none for muscle events, whose words say it)."""
    return [(words, _flag_of(key, t), flag_unit(key)) for key, _f, words, _unit in FLAGS]


def _measure_of(fam: str, column: str, scale: float, t: str):
    """A recording's value of a measure (head motion: the recording's own; else its channel type's, scaled)."""
    def value(r: Recording) -> float:
        return r.own(column) if fam == "head" else r.value(t, column) * scale
    return value


def _flag_of(key: str, t: str):
    """A recording's value of what a threshold flags in channel type ``t``."""
    def value(r: Recording) -> float:
        return r.flags[t].get(key, np.nan)
    return value


def _gqi_of(a):
    """A recording's GQI in attempt ``a``."""
    def value(r: Recording) -> float:
        return as_float((a.rows.get(r.key) or {}).get("GQI"))
    return value


def _profiles(recs, t: str, fam: str) -> list:
    """Each recording's epoch profile of a family: its label and the quantiles of its channels in every epoch."""
    panels = []
    for r in recs:
        if r.epochs is None:
            continue
        rows = r.epochs[r.epochs["type"] == t]
        if len(rows):
            panels.append((f"{r.label}<br>upper tail {num(r.value(t, f'{fam}_upper_tail'))}",
                           {q: rows[f"{fam}_{q}"].to_numpy(dtype=float) for q in ("q05", "q25", "q50", "q75", "q95")}))
    return panels


def _ranked(recs, getter, low_first: bool) -> list:
    """Each subject's (pick, subject, recordings, mean, median, the recording picked), the pick its recordings'
    highest value (lowest with ``low_first``), sorted by the pick."""
    by_subject = {}
    for r in recs:
        v = getter(r)
        if np.isfinite(v):
            by_subject.setdefault(r.subject, []).append((v, r))
    rows = []
    for subject, items in by_subject.items():
        vals = np.array([v for v, _r in items])
        pick = items[int(np.argmin(vals) if low_first else np.argmax(vals))]
        rows.append((pick[0], subject, len(items), float(np.mean(vals)), float(np.median(vals)), pick[1]))
    rows.sort(key=lambda x: x[0] if low_first else -x[0])
    return rows


def _ranking_table(recs, getter, label: str, unit: str, low_first: bool = False, note: str = "") -> str:
    """The subjects by their recordings' highest value (the lowest for the GQI), with the mean and median."""
    rows = _ranked(recs, getter, low_first)
    if not rows:
        return ""
    word = "Lowest" if low_first else "Highest"
    u = f" ({unit})" if unit else ""
    body = [[str(i + 1), E(f"sub-{s}"), str(n), num(v), num(m), num(md), E(_task_run(r))]
            for i, (v, s, n, m, md, r) in enumerate(rows)]
    head = f"<p class='note'>{E(note)}</p>" if note else ""
    return head + table(["Rank", "Subject", "Recordings", f"{word}{u}", f"Mean{u}", f"Median{u}", "Its recording"],
                        body, num_cols=(0, 2, 3, 4, 5))


def _task_run(r: Recording) -> str:
    """A recording's task, session and run in words (its key when it has none)."""
    e = r.entities
    return ", ".join(x for x in (f"task {e['task']}" if e.get("task") else "", f"session {e['ses']}" if e.get("ses")
                                 else "", f"run {e['run']}" if e.get("run") else "") if x) or r.key


def _by_subject(recs, getter) -> dict:
    """Each subject's value in each task: the mean over its recordings of the task."""
    out = {}
    for r in recs:
        v = getter(r)
        if np.isfinite(v):
            out.setdefault(r.subject, {}).setdefault(r.task, []).append(v)
    return {s: {t: float(np.mean(v)) for t, v in by.items()} for s, by in out.items()}


def _recording_map(recs, columns, rows_kind: str) -> dict | None:
    """The recording-by-measure map of the recordings (``rows_kind`` "rec") or of the subjects (each the median
    of its recordings: "sub")."""
    values = np.array([[c[1](r) for c in columns] for r in recs], dtype=float)
    keep = np.isfinite(values).any(axis=0)
    if not keep.any():
        return None
    labels = [c[0] for c, k in zip(columns, keep) if k]
    units = [c[2] for c, k in zip(columns, keep) if k]
    rows, values = _subject_rows(recs, values[:, keep]) if rows_kind == "sub" else ([r.label for r in recs],
                                                                                    values[:, keep])
    return Gr.recording_map(rows, labels, values, units, help="dataset_recording_map")


def _subject_rows(recs, values: np.ndarray):
    """Each subject's row: the median of its recordings' rows (a measure a subject has no value of: NaN)."""
    subjects = list(dict.fromkeys(r.subject for r in recs))
    with warnings.catch_warnings():  # a measure a subject has no value of: NaN, said in its hover
        warnings.simplefilter("ignore", RuntimeWarning)
        values = np.array([np.nanmedian(values[[i for i, r in enumerate(recs) if r.subject == s]], axis=0)
                           for s in subjects])
    return [f"sub-{s}" for s in subjects], values


__all__ = ["FindingsPages", "RANKED", "measure_unit"]
