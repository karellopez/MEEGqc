"""The subject report's ECG, EOG, Muscle and Head motion pages (M3.3)."""
from __future__ import annotations


import numpy as np

from meg_qc.report.figures import artifacts as X
from meg_qc.report.figures import maps as P
from meg_qc.report.figures.common import num, percent
from meg_qc.report.markup import E, as_float, kv, numbers_in
from meg_qc.report.measures import not_ranked_list, not_ranked_words, problem_lines, unranked
from meg_qc.report.notes import grouped_note_boxes, note_box
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.pages_quality import muscle_rate
from meg_qc.report.reading import TYPE_LABEL, TYPE_WORDS, RecordingData


class ArtifactPages:
    """The ECG, EOG, Muscle and Head motion pages of :class:`meg_qc.report.subject.Builder`."""

    # ------------------------------------------------------------------ ECG and EOG
    def references(self, r: RecordingData, kind: str):
        """The recording's references of ``kind``: the calculation's own, then each plugin's that differs from it."""
        refs = r.references(kind)
        out, seen = [], []
        for ref in refs:
            sig = (ref.channel, ref.info.get("signal_source"), len(ref.signal),
                   float(np.nansum(ref.signal[:5000])) if len(ref.signal) else 0.0)
            if sig in seen:
                continue
            seen.append(sig)
            out.append(ref)
        return out

    def source_views(self, recs, kind: str) -> list[tuple[str, str]]:
        """The view buttons of a card that shows a reference: MEEGqc's, then each plugin's that differs from it, each
        named as its card names it (``MEGnet's reference``, never the plugin's source key)."""
        named = {ref.source: _source_label(ref) for r in recs for ref in self.references(r, kind) if ref.source}
        return [("own", "MEEGqc's reference")] + [(source, named[source]) for source in sorted(named)]

    def page_artifact(self, entry, kind: str) -> Page:
        short, one, many = X.WORDS[kind]
        fam = f"subject.{kind}"
        recs = self.data.recordings
        if not any(r.references(kind) or r.one(f"{kind}_per_channel") for r in recs):
            return self.page(entry, [Section("No data", f"{kind}-none", [])], uses=(), absent=_why_absent(recs, kind))

        def info_key(r):
            rows = [row for ref in self.references(r, kind) for row in _reference_rows(ref, one)]
            out = (kv(rows) if rows else "") + _problems(r, kind) + _noted(list(dict.fromkeys(r.notes(kind.upper()))))
            return Key(html=out or "<p class='note'>No reference.</p>")

        def ref_views(r, fn):
            views = {}
            for ref in self.references(r, kind):
                sid = self.add(fn(ref))
                if sid:
                    views[ref.source or "own"] = [sid]
            return Key(views=views) if views else None

        def trace_key(r):
            return ref_views(r, lambda ref: X.reference_trace(ref, dtype=self.detail.traces,
                                                              envelope=self.detail.envelope,
                                                              help=f"{kind}_reference_trace"))

        def mean_key(r):
            return ref_views(r, lambda ref: X.mean_wave(ref, help=f"{kind}_mean_wave"))

        def correlated_key(r, t):
            views, notes = {}, {}
            for ref in self.references(r, kind):
                c = r.correlated(kind, t, ref.source)
                sid = self.add(X.correlated(c, r.system, help=f"{kind}_affected_channels")) if c else None
                if sid:
                    views[ref.source or "own"] = [sid]
                    notes[ref.source or "own"] = E(not_ranked_words(c.not_ranked, short))
            return Key(views=views, label=TYPE_LABEL[t], notes=notes) if views else _unranked_key(r, kind, [t],
                                                                                                   TYPE_LABEL[t])

        def map_key(r, t):
            types = ["grad", "mag"] if t == "both" else [t]
            layers, flags = [], P.Flags(labels={"high": f"|r| above {num(self.threshold)}"})
            left = {}
            for tt in types:
                c = r.correlated(kind, tt)
                if c is None:
                    return _unranked_key(r, kind, types, "MAG and GRAD" if t == "both" else TYPE_LABEL[t])
                layers.append(P.Layer(tt, c.names, np.abs(c.corr), "|r|", "", TYPE_LABEL[tt]))
                flags.names.setdefault("high", []).extend(n for n, v in zip(c.names, c.corr) if abs(v) > self.threshold)
                left.update(c.not_ranked)
            return self.map_key(r, layers, flags, (f"{kind}_map",) * 3,
                                "MAG and GRAD" if t == "both" else TYPE_LABEL[t], said=not_ranked_words(left, short))

        def components_key(r):
            views = {}
            for source, df in r.components(kind):
                sid = self.add(X.components(df, help="reference_components"))
                if sid:
                    views[source or "own"] = [sid]
            return Key(views=views) if views else None

        def numbers_key(r, t):
            c = r.correlated(kind, t)
            if c is None:
                return _unranked_key(r, kind, [t], "")
            return Key(html=kv(_ranked_rows(c, self.threshold)))

        source_views = self.source_views(recs, kind)
        sections = [
            Section("The reference", f"{kind}-reference", [
                self.card(f"{fam}.reference", f"{kind}-info", f"The {short} reference and its checks",
                          self.keys_for(info_key, types=False), width="half"),
                self.card(f"{fam}.mean_wave", f"{kind}-mean", f"Mean {one} of the reference",
                          self.keys_for(mean_key, types=False), views=source_views, width="half",
                          help=f"{kind}_mean_wave"),
                self.card(f"{fam}.reference", f"{kind}-ref", "The reference over the recording",
                          self.keys_for(trace_key, types=False), views=source_views, help=f"{kind}_reference_trace",
                          sub=f"{self.trace_words()}; a dot on each {one} found.")]),
            Section("The channels", f"{kind}-channels", [
                self.card(f"{fam}.correlated", f"{kind}-aff", f"Each channel's mean {one}, by similarity to the reference",
                          self.keys_for(correlated_key), views=source_views, help=f"{kind}_affected_channels",
                          sub=f"The channels ranked by their similarity score (the correlation with the reference's mean "
                              f"{one} times the amplitude ratio) and cut in three equal groups."),
                self.card(f"{fam}.map", f"{kind}-map", f"Correlation with the {many} on the head",
                          self.keys_for(map_key, both=True), views=P.VIEWS, width="half", help=f"{kind}_map")]),
            Section("MEGnet components", f"{kind}-ica", [
                self.card(f"{fam}.components", f"{kind}-ica", "MEGnet: class probabilities of each ICA component",
                          self.keys_for(components_key, types=False), help="reference_components")]),
            Section("QC results", f"{kind}-numbers", [
                self.card(f"{fam}.numbers", f"{kind}-numbers", "The channels above the correlation threshold",
                          self.keys_for(numbers_key))]),
        ]
        return self.page(entry, sections)

    # ------------------------------------------------------------------ Muscle, Head motion
    def muscle_band(self, r):
        """The band the calculation scored a recording's muscle activity in, and its setting: [Muscle]
        muscle_freqs_eeg on EEG, muscle_freqs otherwise, its high end below the Nyquist frequency of the data as
        computed (the calculation clamps it there)."""
        df = r.muscle
        eeg = df is not None and "ch_type" in df and df["ch_type"].dropna().astype(str).eq("eeg").any()
        setting = "muscle_freqs_eeg" if eeg else "muscle_freqs"
        lo, hi = _band(self.setting("Muscle", setting, ""), (20.0, 100.0) if eeg else (110.0, 140.0))
        nyquist = float(r.info["sfreq"]) / 2 if r.info is not None and not eeg else None
        return (lo, min(hi, nyquist - 1.0) if nyquist and hi >= nyquist else hi), setting

    def page_muscle(self, entry) -> Page:
        fam = "subject.muscle"
        recs = [r for r in self.data.recordings if r.muscle is not None and "scores_muscle" in r.muscle
                and r.muscle["scores_muscle"].notna().any()]
        if not recs:
            return self.page(entry, [Section("No data", "muscle-none", [])], uses=(),
                             absent="Muscle activity was not computed for this subject's recordings."
                                    + _noted_of(self.data.recordings, "MUSCLE"))
        try:
            threshold = float(self.setting("Muscle", "threshold_muscle", None))
        except (TypeError, ValueError):
            threshold = None

        def z_key(r):
            sid = self.add(X.muscle(r.muscle, threshold, band=self.muscle_band(r)[0], dtype=self.detail.traces,
                                    envelope=self.detail.envelope, help="muscle_zscore"))
            return Key(views={"z": [sid]}) if sid else None

        def numbers_key(r):
            mus = r.summary.get("muscle") or {}
            df = r.muscle
            if df is None:
                return None
            n_ev = int(df["high_scores_muscle_times"].notna().sum()) if "high_scores_muscle_times" in df else 0
            ctype = str(df["ch_type"].dropna().iloc[0]) if "ch_type" in df and df["ch_type"].notna().any() else ""
            (lo, hi), setting = self.muscle_band(r)
            rows = [["Computed on", TYPE_WORDS.get(ctype, ctype or "n/a")],
                    ["Band", f"{num(lo)} to {num(hi)} Hz ([Muscle] {setting})"],
                    ["Muscle events (z above the threshold)", muscle_rate(n_ev, mus.get("seconds"))],
                    ["Threshold", f"z {num(threshold)} ([Muscle] threshold_muscle)" if threshold is not None else "n/a"],
                    ["Seconds scored", str(mus.get("seconds", "n/a"))]]
            return Key(html=kv(rows))

        return self.page(entry, [
            Section("Over the recording", "muscle-over", [
                self.note_card(f"{fam}.zscore", "muscle-note", "MUSCLE"),
                self.card(f"{fam}.zscore", "muscle-z", "Muscle z score over time", self.keys_for(z_key, types=False),
                          help="muscle_zscore",
                          sub=f"{self.trace_words()}.")]),
            Section("QC results", "muscle-numbers", [
                self.card(f"{fam}.numbers", "muscle-num", "Muscle events", self.keys_for(numbers_key, types=False))])],
            uses=("rec",))

    def page_head(self, entry) -> Page:
        fam = "subject.head"
        recs = [r for r in self.data.recordings if r.head_motion is not None and not r.head_motion.empty]
        if not recs:
            return self.page(entry, [Section("No data", "head-none", [])], uses=(),
                             absent="No head motion was computed: the recordings hold no continuous head localization "
                                    "(MEGIN cHPI, CTF), or [GENERAL] Head is False.")

        def k(fn, help_):
            def inner(r):
                sid = self.add(fn(r, help_))
                return Key(views={"h": [sid]}) if sid else None
            return inner

        def numbers_key(r):
            rv = r.summary.get("recording_values") or {}
            if rv.get("head_max_displacement") is None:
                return None
            hm = r.head_motion
            src = X.first_value(hm, "source") or "n/a"
            rows = [["Largest displacement from the start", f"{num(rv['head_max_displacement'])} mm"],
                    ["Framewise displacement, mean", f"{num(rv.get('head_fd_mean'))} mm"],
                    ["Seconds above the framewise displacement threshold", _fd_share(rv, hm)],
                    ["Largest rotation", f"{num(rv.get('head_max_rotation'))} degrees"], ["Source", str(src)]]
            return Key(html=kv(rows))

        return self.page(entry, [
            Section("Displacement", "head-disp", [
                self.note_card(f"{fam}.displacement", "head-note", "HEAD"),
                self.card(f"{fam}.displacement", "head-disp", "Displacement and framewise displacement",
                          self.keys_for(k(lambda r, h: X.head_displacement(r.head_motion, help=h), "head_displacement"),
                                        types=False), help="head_displacement")]),
            Section("Position and fit", "head-pos", [
                self.card(f"{fam}.translation_rotation", "head-tr", "Translation and rotation from the start",
                          self.keys_for(k(lambda r, h: X.head_translation_rotation(r.head_motion, help=h),
                                          "head_translation_rotation"), types=False), width="half",
                          help="head_translation_rotation"),
                self.card(f"{fam}.fit_quality", "head-fit", "Localization quality",
                          self.keys_for(k(lambda r, h: X.head_fit_quality(r.head_positions, help=h), "head_fit_quality"),
                                        types=False), width="half", help="head_fit_quality")]),
            Section("QC results", "head-numbers", [
                self.card(f"{fam}.numbers", "head-num", "Head motion: largest values and time above the threshold",
                          self.keys_for(numbers_key, types=False))])],
            uses=("rec",))


def _ranked_rows(c, threshold: float) -> list:
    """The numbers of a type's channels against a reference: how many were ranked (and, apart, those the calculation
    did not rank, with its reason), how many of the ranked are above the correlation threshold, their |r|."""
    hi = [n for n, v in zip(c.names, c.corr) if abs(v) > threshold]
    counted = [["Channels", str(len(c.names))]] if not c.not_ranked else [
        ["Channels ranked", str(len(c.names))],
        ["Not ranked", f"{len(c.not_ranked)}: {not_ranked_list(c.not_ranked)}"]]
    return counted + [
        [f"Channels above |r| {num(threshold)}", f"{len(hi)} ({percent(100 * len(hi) / len(c.names))})" +
                                                 (f": {', '.join(hi)}" if hi else "")],
        ["|r|: median and largest", f"{num(float(np.nanmedian(np.abs(c.corr))), 3)} and "
                                    f"{num(float(np.nanmax(np.abs(c.corr))), 3)}"],
        ["The threshold", f"[GlobalQualityIndex] correlation_threshold = {num(threshold)}"]]


def _unranked_key(r, kind: str, types, label: str):
    """Where a type's ranking against the ``kind`` reference would be, the calculation's sentence when it ranked none
    of its channels (every one flat at the events; :func:`meg_qc.report.measures.unranked`); None otherwise."""
    said = [x for x in (unranked(r.simple, kind, t) for t in types) if x]
    return Key(html=note_box(said, warn=True), label=label) if said else None


def _why_absent(recs, kind: str) -> str:
    """Why a subject's page of ``kind`` (ECG, EOG) has no data: what the calculation noted for each recording (an
    ECG channel without a heartbeat found, a reference that cannot be reconstructed without MEG channels, none
    found), else that no channel or reference was found."""
    short, _one, many = X.WORDS[kind]
    noted = [(r.label, lines) for r in recs
             if (lines := list(dict.fromkeys(problem_lines(r.simple, kind) + r.notes(kind.upper()))))]
    if not noted:
        return f"No {short} channel or reference was found for this subject's recordings, so the {many} were not measured."
    return (f"The {many} were not measured: no recording of this subject has a usable {short} reference. What the "
            f"calculation noted:{grouped_note_boxes(noted, warn=True)}")


#: Said in place of the share of seconds above the framewise displacement threshold when the recording's head motion
#: table holds no threshold (the calculation always writes it; outputs of other versions or layouts may not).
NO_FD_THRESHOLD = ("Not counted: the head motion table holds no framewise displacement threshold (its column "
                   "fd_threshold_mm)")


def _fd_share(rv: dict, table) -> str:
    """The share of seconds above the framewise displacement threshold, or why it was not counted
    (:data:`NO_FD_THRESHOLD`; :func:`meg_qc.summary_values.head_fd_threshold` leaves it out then)."""
    if not np.isfinite(as_float(X.first_value(table, "fd_threshold_mm"))):
        return NO_FD_THRESHOLD
    return percent(rv.get("head_fd_percent"))


def _noted_of(recs, section: str) -> str:
    """What the calculation noted of a measure (``section`` of its notes) for each of ``recs``, one box per distinct
    note after "What the calculation noted:" ("" for none): why a page has no data, where its cards would be."""
    noted = [(r.label, lines) for r in recs if (lines := list(dict.fromkeys(r.notes(section))))]
    return f" What the calculation noted:{grouped_note_boxes(noted, warn=True)}" if noted else ""


def _problems(r, kind: str) -> str:
    """The problems of a recording's ``kind`` reference its record holds, said from the record
    (:data:`meg_qc.report.measures.REFERENCE_PROBLEMS`: no recorded EOG channel carries blinks), "" for none."""
    lines = problem_lines(r.simple, kind)
    return f"<div class='notes' style='margin-top:8px'>{note_box(lines, warn=True)}</div>" if lines else ""


def _band(value, default):
    """A band setting's two frequencies (``default`` when it does not hold two numbers)."""
    found = numbers_in(value)
    return (found[0], found[1]) if len(found) >= 2 else default


def _source_label(ref) -> str:
    """Whose reference it is: MEEGqc's, or the plugin's that gave it."""
    return "MEEGqc's reference" if not ref.source else f"{ref.info.get('signal_source_label') or ref.source}'s reference"


def _reference_rows(ref, one: str):
    """A reference's facts: its channel and what it is, the events found, the ICA components it was made of, how
    the channel was chosen."""
    _f_, _unit, words = X.reference_unit(ref)
    rows = [[_source_label(ref), f"{ref.channel}: {words}"]]
    if ref.info.get("n_events"):
        rows.append([f"{one.capitalize()}s found", f"{num(as_float(ref.info.get('n_events')))} "
                     f"({num(as_float(ref.info.get('events_rate_per_min')))} per minute)"])
    ids, probs = (numbers_in(ref.info.get(k)) for k in ("synthetic_component_ids", "synthetic_component_probs"))
    if ids:
        rows.append(["ICA components used", ", ".join(
            f"{int(i)}" + (f" (probability {num(p, 2)})" if p is not None else "")
            for i, p in zip(ids, probs + [None] * (len(ids) - len(probs))))])
    if ref.info.get("channel_choice"):
        rows.append(["How the channel was chosen", ref.info["channel_choice"]])
    return rows


def _noted(notes) -> str:
    """What the calculation noted of the measure, every line (a long note folds after its first lines:
    :func:`meg_qc.report.notes.note_box`); "" for nothing."""
    if not notes:
        return ""
    return "<div class='notes' style='margin-top:8px'>" + note_box(notes, "What the calculation noted") + "</div>"

__all__ = ["ArtifactPages"]
