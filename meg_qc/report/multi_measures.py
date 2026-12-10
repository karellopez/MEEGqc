"""The multi-dataset report's Quality metrics and Quality index (M3.3c3, REDESIGN 2.5).

Each family's page in the same order: its values over the datasets (one distribution figure: every recording, and
where stored every channel and epoch, with the datasets as groups, or the datasets and their tasks; the five forms
and the normalized values computed by the page), for the PSD the aperiodic exponent by dataset, then the recordings
(each one's fingerprint colored by dataset, what the thresholds flag by dataset or by dataset and task, where the ECG
and EOG references came from, and the QC results: each dataset's median, spread and furthest recording), then, when
asked, each dataset's own figures (:mod:`meg_qc.report.multi_per_dataset`). The Quality index: every recording's GQI
by dataset (each dataset in the attempt the report shows of it), its penalties and the quality metrics it scored,
and each dataset's GQI in numbers.

Values of an amplitude in another unit than the other datasets' (EEG after a surface Laplacian reference, in µV/m²)
are not pooled with them: such a dataset is left out of that channel type's amplitude figures, said under them.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List

import numpy as np

from meg_qc.report.dataset_measures import (APERIODIC, FAMILIES, Family, Stat, _channel_values, _has_values,
                                            _value, channel_sets, epoch_sets, recording_sets, unit_of)
from meg_qc.report.dataset_reading import FLAG_UNITS, FLAG_WORDS
from meg_qc.report.figures import groups as Gr
from meg_qc.report.figures.common import num, percent
from meg_qc.report.markup import E, as_float, table, wrappable
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.pages_quality import METRIC_WORDS, PENALTY_WORDS
from meg_qc.report.palette import gqi_band

#: The groups a figure offers: (the suffix of its views, the button, the words of its title).
GROUPINGS = (("", "By dataset", "the datasets"), ("tasks", "By dataset and task", "the datasets and their tasks"))
#: A distribution's views: (view, label, its title).
VIEWS = (("recordings", "Recordings"), ("channels", "Channels"), ("epochs", "Epochs"))
#: What the multi-dataset report calls the pooled group.
POOLED = "All datasets"


def flag_axis(key: str) -> str:
    """A flag's axis title: its words with its unit, unless the unit is a count of events or the words already end
    with it ("Muscle events per minute", never "... per minute (per minute)")."""
    words, unit = FLAG_WORDS[key], FLAG_UNITS[key]
    return words if unit == "events" or words.endswith(unit) else f"{words} ({unit})"


class MeasurePages:
    """The Quality metrics and the Quality index of :class:`meg_qc.report.multi.Builder`."""

    # ------------------------------------------------------------------ groups of comparable recordings
    def grouped(self, ch_type: str, family: Family, by: str) -> Dict[str, list]:
        """The recordings of ``ch_type`` by dataset (or by dataset and task), without the datasets whose amplitudes
        are in another unit than most (:meth:`other_units`)."""
        left_out = set(self.other_units(ch_type, family))
        return {label: recs for label, recs in self.groups(ch_type, by).items() if recs[0].dataset not in left_out}

    def other_units(self, ch_type: str, family: Family) -> Dict[str, str]:
        """The datasets whose ``family`` values of ``ch_type`` are in another unit than most datasets' (an EEG
        amplitude after a surface Laplacian), with that unit; {} for values without a unit."""
        if not family.amplitude:
            return {}
        units = {name: unit_of(family, ch_type, recs) for name, recs in self.groups(ch_type).items()}
        common = Counter(units.values()).most_common(1)[0][0] if units else ""
        return {name: u for name, u in units.items() if u != common}

    def unit(self, ch_type: str, family: Family) -> str:
        groups = self.grouped(ch_type, family, "dataset")
        return unit_of(family, ch_type, [r for recs in groups.values() for r in recs])

    def left_out_note(self, ch_type: str, family: Family) -> str:
        """The sentence under a figure naming the datasets left out for their unit ("" for none)."""
        other = self.other_units(ch_type, family)
        if not other:
            return ""
        names = ", ".join(f"{E(n)} ({E(u)})" for n, u in other.items())
        return (f"Not drawn: {names}: values in another unit than the other datasets' (after a surface Laplacian "
                "reference) are not compared with them.")

    def dist(self, sets: list, groups: Dict[str, list], help_: str, **kw) -> str | None:
        """A distribution figure of ``sets`` with ``groups`` as its groups (each in its dataset's color, "All
        datasets" pooled, many groups lying in rows), held in the report; its spec id."""
        return self.add(Gr.distribution(sets, list(groups), title_x="Dataset", pooled_label=POOLED,
                                        colors=self.group_colors(groups), across=True, help=help_, **kw))

    # ------------------------------------------------------------------ a family's page
    def page_family(self, entry, key: str) -> Page:
        family = FAMILIES[key]
        if not any(_has_values(r, family) for r in self.data.recordings):
            return self.page(entry, [], uses=(), absent="" if key == "drift" else _absent(family))
        e = f"multi.{key}"
        values = [self.distribution_card(e, family)]
        if key == "psd":
            values.append(self.aperiodic_card())
        sections = [Section("Over the datasets", f"{key}-values", values), self.recordings_section(e, family)]
        sections += self.per_dataset_sections(key)
        return self.page(entry, sections, uses=self.uses_of(key))

    def recordings_section(self, e: str, family: Family) -> Section:
        key = family.key
        provenance = self.provenance_card(key) if key in ("ecg", "eog") else None
        return Section("Recordings", f"{key}-recordings", [
            self.fingerprint_card(e, family) if key not in ("head", "drift") else None, self.flags_card(e, family),
            provenance, self.numbers_card(e, family)])

    def distribution_card(self, e: str, family: Family):
        def key_of(t):
            views = {}
            for suffix, _button, _words in GROUPINGS:
                groups = self.grouped(t, family, "dataset" if not suffix else "task")
                for view, sets in _distribution_sets(groups, family, t, self.unit(t, family)):
                    sid = self.dist(sets, groups, "multi_distribution", set_title="Statistic") if sets else None
                    if sid:
                        views[view + (f".{suffix}" if suffix else "")] = [sid]
            note = self.left_out_note(t, family)
            return Key(views=views, notes={v: note for v in views} if note else {}) if views else None
        title = f"{family.words}: the recordings by dataset"
        return self.card(f"{e}.distribution", f"{family.key}-dist", title, self.per_type(key_of), views=VIEWS,
                         values=_values(f"{family.words}: the recordings by"), value_label="Groups",
                         help="multi_distribution", view_label="Values of")

    def aperiodic_card(self):
        family = FAMILIES["psd"]

        def key_of(t):
            views = {}
            for suffix, _button, _words in GROUPINGS:
                groups = self.grouped(t, family, "dataset" if not suffix else "task")
                chans = {"label": "Each channel's exponent", "axis": "Each channel's exponent", "groups": {
                    label: np.concatenate([_channel_values(r, t, "aperiodic_exponent") for r in recs] or [np.array([])])
                    for label, recs in groups.items()}}
                sid = self.dist(recording_sets(groups, t, APERIODIC, "") + [chans], groups,
                                "multi_aperiodic_distribution", set_title="Exponent")
                if sid:
                    views["d" + (f".{suffix}" if suffix else "")] = [sid]
            return Key(views=views) if views else None
        return self.card("multi.psd.aperiodic_distribution", "psd-apdist", "Aperiodic exponent: the recordings by "
                         "dataset", self.per_type(key_of), views=(("d", "Exponent"),),
                         values=_values("Aperiodic exponent: the recordings by"),
                         value_label="Groups", help="multi_aperiodic_distribution",
                         sub="The calculation's straight line through log power against log frequency, of each "
                             "recording's average power spectrum (and its channels' median) and of each channel, "
                             "per channel type and never pooled across types.")

    def flags_card(self, e: str, family: Family):
        def key_of(t):
            if not self.has_flags(t, family):
                return None
            views = {}
            for suffix, _button, _words in GROUPINGS:
                groups = self.grouped(t, family, "dataset" if not suffix else "task")
                sid = self.dist(_flag_sets(groups, family, t), groups, "multi_flags", set_title="Flag")
                if sid:
                    views["f" + (f".{suffix}" if suffix else "")] = [sid]
            return Key(views=views) if views else None
        return self.card(f"{e}.flags", f"{family.key}-flags", "What the thresholds flag: the recordings by dataset",
                         self.per_type(key_of), views=(("f", "Flags"),),
                         values=_values("What the thresholds flag: the recordings by"),
                         value_label="Groups", width="half", help="multi_flags")

    def has_flags(self, t: str, family: Family) -> bool:
        """True when a recording of ``t`` holds a value of one of the family's flags."""
        return any(np.isfinite(r.flags[t].get(f, np.nan)) for r in self.recs(t) for f in family.flags)

    def fingerprint_card(self, e: str, family: Family):
        def key_of(t):
            groups = self.grouped(t, family, "dataset")
            unit = self.unit(t, family)
            xs, ys = family.fingerprint
            scale = {s.column: s.scale for s in family.stats}
            label_of = {s.column: s.label for s in family.stats}
            pts = [(_value(r, t, xs) * scale.get(xs, 1.0), _value(r, t, ys) * scale.get(ys, 1.0), r.dataset, r.label)
                   for recs in groups.values() for r in recs]
            sid = self.add(Gr.fingerprint(pts, self.data.names, _with_unit(label_of[xs], unit),
                                          _with_unit(label_of[ys], unit), help="multi_fingerprint",
                                          legend_title="Dataset"))
            return Key(views={"p": [sid]}) if sid else None
        return self.card(f"{e}.fingerprint", f"{family.key}-fp", "Each recording: central value against upper tail, "
                         "by dataset", self.per_type(key_of), width="half", help="multi_fingerprint")

    def numbers_card(self, e: str, family: Family):
        def key_of(t):
            unit = self.unit(t, family)
            st = family.stats[0]
            rows = [row for name, recs in self.grouped(t, family, "dataset").items()
                    for row in [_numbers_row(name, recs, t, st, unit, family)] if row]
            if not rows:
                return None
            heads = ["Dataset", "Recordings", f"{st.label}: median of the recordings",
                     "Middle half of the recordings (25th to 75th percentile)", "Recording furthest from the median",
                     f"{FLAG_WORDS[family.flags[0]]}: median of the recordings"]
            # the middle half wraps (a range is text with two numbers), so the table fits a narrow card
            return Key(html=table(heads, rows, num_cols=(1, 2, 5)))
        return self.card(f"{e}.numbers", f"{family.key}-numbers", f"QC results: {family.stats[0].label.lower()}, "
                         "by dataset", self.per_type(key_of), help="multi_numbers")

    # ------------------------------------------------------------------ the Quality index
    def page_gqi(self, entry) -> Page:
        if not any(m.attempt is not None for m in self.data.members):
            return self.page(entry, [Section("No data", "gqi-none", [])], uses=(),
                             absent="No GQI attempt was found for these datasets' recordings.")
        return self.page(entry, [
            Section("The GQI by dataset", "gqi-values", [
                self.card("multi.gqi.values", "gqi-dist", "The GQI, its penalties and what it scored, one dot per "
                          "recording", [self.gqi_key()], views=(("g", "GQI"),),
                          values=_values("The GQI, its penalties and what it scored: the recordings by"),
                          value_label="Groups", help="multi_gqi_values")]),
            Section("Each dataset", "gqi-table", [
                self.card("multi.gqi.values", "gqi-table", "Each dataset's GQI and the points each part took away",
                          [Key(html=self.gqi_table())], help="multi_gqi_table")])], uses=())

    def gqi_sets(self, groups: Dict[str, list], columns) -> list:
        """The GQI values of ``columns`` ((column, label)) of each group's recordings, each in its dataset's attempt."""
        out = []
        for column, label in columns:
            values_of, dots = {}, {}
            for group, recs in groups.items():
                rows = [self.gqi_row(r) for r in recs]
                kept = [(r, row) for r, row in zip(recs, rows) if row is not None]
                values = np.array([as_float(row.get(column)) for _r, row in kept], dtype=float)
                values_of[group], dots[group] = values, (values, [r.label for r, _row in kept])
            out.append({"label": label, "axis": label, "groups": values_of, "dots": dots})
        return out

    def gqi_row(self, r) -> dict | None:
        """A recording's row of the GQI table of the attempt its dataset is shown in (None without one)."""
        a = self.data.member(r.dataset).attempt
        return None if a is None else a.rows.get(r.key.split("/", 1)[1])

    def gqi_key(self) -> Key:
        present = {c for m in self.data.members if m.attempt is not None for c in m.attempt.table.columns}
        columns = [c for c in GQI_COLUMNS if c[0] in present]
        views = {}
        for suffix, _button, _words in GROUPINGS:
            groups = self.groups(None, "dataset" if not suffix else "task")
            sid = self.dist(self.gqi_sets(groups, columns), groups, "multi_gqi_values", set_title="Value")
            if sid:
                views["g" + (f".{suffix}" if suffix else "")] = [sid]
        return Key(views=views)

    def gqi_table(self) -> str:
        """Each dataset: the attempt shown, its recordings with a GQI, the median GQI and the median points lost."""
        rows = []
        for m in self.data.members:
            if m.attempt is None:
                rows.append([wrappable(m.name), "none", "0", "n/a"] + ["n/a"] * len(PENALTY_WORDS))
                continue
            values = [as_float(row.get("GQI")) for row in m.attempt.rows.values()]
            g = _median(values)
            word, color = gqi_band(g)
            lost = [num(_median([as_float(row.get(f"GQI_penalty_{k}")) for row in m.attempt.rows.values()]), 3)
                    for k in PENALTY_WORDS]
            rows.append([wrappable(m.name), E(m.attempt.label), str(int(np.isfinite(values).sum())),
                         f"<span class='gqi-dot' style='background:{color}'></span>{num(g, 4)} {E(word)}"] + lost)
        # "median" alone in the points columns (the note says of what), so the table fits a narrow card
        return ("<p class='note'>The GQI and the points lost are medians of each dataset's recordings, in the GQI "
                "attempt shown.</p>"
                + table(["Dataset", "Attempt shown", "Recordings", "GQI, median of the recordings"]
                        + [f"Points lost: {w}, median" for w in PENALTY_WORDS.values()], rows,
                        num_cols=(2, 4, 5, 6, 7)))   # the GQI and its band wrap, so the table fits a narrow card


#: The GQI table's columns the Quality index's distribution draws: the GQI, the points each part took away, the
#: quality metrics it scored.
GQI_COLUMNS = ([("GQI", "GQI (of 100)")] + [(f"GQI_penalty_{k}", f"Points lost: {w}") for k, w in PENALTY_WORDS.items()]
               + [(f"GQI_{k}", METRIC_WORDS[k]) for k in METRIC_WORDS])


def _absent(family: Family) -> str:
    """Why a quality metric's page has nothing to draw (the dataset report's words for head motion)."""
    if family.key == "head":
        return "No recording of these datasets has continuous head localization: head motion was not computed."
    return f"No recording of these datasets has {family.short} values."


def _distribution_sets(groups, family: Family, t: str, unit: str) -> list:
    """Each view's value sets of a family's distribution: its recordings, its channels, its epochs (those it has)."""
    return [("recordings", recording_sets(groups, t, family.stats, unit)),
            ("channels", channel_sets(groups, family, t, unit) if family.channel_stats else []),
            ("epochs", epoch_sets(groups, family, t, unit) if family.epoch_prefix else [])]


def _flag_sets(groups, family: Family, t: str) -> list:
    """A family's flags' value sets, each with its axis title."""
    sets = recording_sets(groups, t, [Stat(f, FLAG_WORDS[f]) for f in family.flags], "", flags=True)
    for st, f in zip(sets, family.flags):
        st["axis"] = flag_axis(f)
    return sets


def _values(lead: str):
    """A card's Groups buttons: by dataset, or by dataset and task, each with the card's title for it."""
    return tuple((suffix, button, f"{lead} {'dataset' if not suffix else 'dataset and task'}")
                 for suffix, button, _words in GROUPINGS)


def _median(values) -> float:
    """The median of the finite values (NaN without one, and no warning)."""
    v = np.asarray(values, dtype=float)
    return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else float("nan")


def _with_unit(label: str, unit: str) -> str:
    return f"{label} ({unit})" if unit else label


def _numbers_row(name: str, recs: List, t: str, st: Stat, unit: str, family: Family) -> list | None:
    """One dataset's row of the QC results: its recordings, their median, middle half and furthest recording, and the
    median of their first flag (None without a value)."""
    v = np.array([_value(r, t, st.column) for r in recs]) * st.scale
    if not np.isfinite(v).any():
        return None
    far = recs[int(np.nanargmax(np.abs(v - np.nanmedian(v))))]
    q25, q75 = np.nanpercentile(v, [25, 75])
    flag = np.array([r.flags[t].get(family.flags[0], np.nan) for r in recs])
    flag_unit = FLAG_UNITS[family.flags[0]]
    shown = (percent(float(np.nanmedian(flag))) if flag_unit == "%" else f"{num(float(np.nanmedian(flag)))} "
             f"{E(flag_unit)}") if np.isfinite(flag).any() else "n/a"
    return [wrappable(name), str(int(np.isfinite(v).sum())), f"{num(float(np.nanmedian(v)))} {E(unit)}",
            f"{num(q25)} to {num(q75)} {E(unit)}",
            f"{E(far.own_label)}: {num(_value(far, t, st.column) * st.scale)} {E(unit)}", shown]


__all__ = ["GROUPINGS", "MeasurePages", "POOLED", "flag_axis"]
