"""The dataset report's Measures (M3.3).

Each family's page in the same order: where its references came from (ECG,
EOG; :mod:`meg_qc.report.dataset_quality`), its values on the head (by task),
over time (the PSD profile, the muscle envelope), their distribution (every
recording, and where stored every channel and epoch), the channel x epoch maps
(STD, PtP), the aperiodic slope (PSD), the recordings' fingerprint, then what
the thresholds flag (QC, one dot per recording) and the QC results. The Quality
index: :mod:`meg_qc.report.dataset_quality`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from meg_qc.report.dataset_reading import ALL_TASKS, FLAG_WORDS, Recording, flag_axis
from meg_qc.report.figures import groups as Gr
from meg_qc.report.figures import maps as P
from meg_qc.report.figures.amplitude import _color_range
from meg_qc.report.figures.common import arr, num, spec
from meg_qc.report.markup import E, table
from meg_qc.report.page import Key, Page, Section
from meg_qc.report.reading import TYPE_LABEL
from meg_qc.systems import amplitude_scale_unit


@dataclass(frozen=True)
class Stat:
    """One value of a recording (a DatasetRecordings column) as a figure names it."""

    column: str
    label: str
    scale: float = 1.0


@dataclass(frozen=True)
class Family:
    """What a family's dataset page draws: its recording values (the first the default), the fingerprint's two,
    each channel's values (ChannelSummary columns), the epoch profile's prefix (EpochSummary), its map's value
    (DatasetChannels), the axis words and whether its values are amplitudes (in the type's unit)."""

    key: str
    short: str
    words: str
    stats: Tuple[Stat, ...]
    fingerprint: Tuple[str, str]
    channel_stats: Tuple[Stat, ...] = ()
    epoch_prefix: str = ""
    map_value: str = ""
    map_words: str = ""
    amplitude: bool = False
    unit: str = ""
    flags: Tuple[str, ...] = ()


FAMILIES: Dict[str, Family] = {f.key: f for f in (
    Family("std", "STD", "STD", (Stat("std_median", "Median of the channels"), Stat("std_mean", "Mean of the channels"),
                                 Stat("std_upper_tail", "Upper tail of the channels")),
           ("std_median", "std_upper_tail"),
           (Stat("std_median", "Each channel's median over the epochs"),
            Stat("std_mean", "Each channel's mean over the epochs"),
            Stat("std_q95", "Each channel's 95th percentile over the epochs")),
           "std_", "std_median", "median STD over the epochs", True, "",
           ("std_noisy_ch", "std_flat_ch", "std_noisy_ep", "std_flat_ep")),
    Family("ptp", "PtP", "PtP", (Stat("ptp_upper_tail", "Upper tail of the channels"),
                                 Stat("ptp_mean", "Mean of the channels"), Stat("ptp_median", "Median of the channels")),
           ("ptp_median", "ptp_upper_tail"),
           (Stat("ptp_q95", "Each channel's 95th percentile over the epochs"),
            Stat("ptp_mean", "Each channel's mean over the epochs"),
            Stat("ptp_q99", "Each channel's 99th percentile over the epochs")),
           "ptp_", "ptp_q95", "95th percentile of the PtP over the epochs", True, "",
           ("ptp_noisy_ch", "ptp_flat_ch", "ptp_noisy_ep", "ptp_flat_ep")),
    # drift: what each recording's SimpleMetrics DRIFT block and Drift table hold (the summaries do not gather it)
    Family("drift", "Drift", "Drift", (Stat("drift_median", "Median drift of the channels"),),
           ("drift_median", "drift_median"), (Stat("drift_size", "Each channel's drift size"),), "", "drift_size",
           "drift size", True, "", ("drift_ch",)),
    Family("psd", "PSD", "Mains share of the spectrum", (Stat("mains_ratio", "Mains share, mean of the channels", 100.0),
                                                       Stat("mains_harmonics_ratio", "Harmonics share, mean of the "
                                                            "channels", 100.0)),
           ("mains_ratio", "mains_harmonics_ratio"),
           (Stat("mains_ratio", "Each channel's mains share", 100.0),
            Stat("mains_harmonics_ratio", "Each channel's harmonics share", 100.0)),
           "", "mains_ratio", "mains share of its amplitude spectrum", False, "%", ("psd_noise",)),
    Family("ecg", "ECG", "Correlation with the heartbeats (|r|)",
           (Stat("ecg_mean_abs_corr", "Mean |r| of the channels"), Stat("ecg_p95_abs_corr", "Upper tail (95th "
                                                                       "percentile) of the channels' |r|")),
           ("ecg_mean_abs_corr", "ecg_p95_abs_corr"), (Stat("ecg_abs_r", "Each channel's |r|"),), "",
           "ecg_abs_r", "correlation with the heartbeats (|r|)", False, "", ("ecg_high",)),
    Family("eog", "EOG", "Correlation with the blinks (|r|)",
           (Stat("eog_mean_abs_corr", "Mean |r| of the channels"), Stat("eog_p95_abs_corr", "Upper tail (95th "
                                                                       "percentile) of the channels' |r|")),
           ("eog_mean_abs_corr", "eog_p95_abs_corr"), (Stat("eog_abs_r", "Each channel's |r|"),), "",
           "eog_abs_r", "correlation with the blinks (|r|)", False, "", ("eog_high",)),
    Family("muscle", "Muscle", "Muscle score (z)", (Stat("muscle_median", "Median over the recording"),
                                                    Stat("muscle_mean", "Mean over the recording"),
                                                    Stat("muscle_p95", "Upper tail (95th percentile)")),
           ("muscle_median", "muscle_p95"), (), "", "", "", False, "z", ("muscle_events", "muscle_rate")),
    Family("head", "Head motion", "Head motion", (Stat("head_max_displacement", "Largest displacement (mm)"),
                                                  Stat("head_fd_mean", "Mean framewise displacement (mm)"),
                                                  Stat("head_max_rotation", "Largest rotation (degrees)"),
                                                  Stat("head_from_usual", "Distance from the subject's usual head "
                                                       "position (mm)")),
           ("head_fd_mean", "head_max_displacement"), (), "", "", "", False, "", ("head_fd",)),
)}
#: The families in the reports' order.
ORDER = ("std", "ptp", "drift", "psd", "ecg", "eog", "muscle", "head")
#: The aperiodic values of a recording (the PSD page's third panel and the Overview's strip).
APERIODIC = (Stat("aperiodic_exponent", "Fit of the average power spectrum"),
             Stat("aperiodic_exponent_median", "The channels' median"))


def unit_of(family: Family, ch_type: str, recs: Sequence[Recording]) -> str:
    """The unit of a family's values of ``ch_type`` (an amplitude's: the recordings' own, fT for axial
    gradiometers; µV/m² for EEG after a Laplacian reference, which the summaries' units column does not say)."""
    if not family.amplitude:
        return family.unit
    return eeg_unit_of(ch_type, recs) or _stored_unit(ch_type, recs)


def _channel_means(parts) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """Each channel's mean drift over the recordings' tables ``parts`` (name, drift) and how many it is the mean of;
    None without one."""
    if not parts:
        return None
    g = pd.concat(parts).groupby("name", sort=False)["drift"]
    means, counts = g.mean(), g.count()
    return means.index.astype(str).tolist(), means.to_numpy(dtype=float), counts.to_numpy(dtype=float)


def _stored_unit(ch_type: str, recs: Sequence[Recording]) -> str:
    """The unit the recordings' summaries hold for ``ch_type`` (fT for axial gradiometers), else the reports'."""
    units = [str((r.rows.get(ch_type) or {}).get("units") or "") for r in recs if ch_type in r.rows]
    units = [u for u in units if u and u != "n/a"]
    return units[0] if units else amplitude_scale_unit(ch_type)[1]


def eeg_unit_of(ch_type: str, recs: Sequence[Recording]) -> str:
    """The recordings' EEG display unit when their reference changed it (µV/m² after a Laplacian; "" otherwise, and
    for every other type)."""
    return next((r.eeg_unit for r in recs if r.eeg_unit), "") if ch_type == "eeg" else ""


def _dots(recs: Sequence[Recording], values: np.ndarray):
    """A group's dots: each recording's value and its words."""
    return (values, [r.label for r in recs])


class MeasurePages:
    """The Measures of :class:`meg_qc.report.dataset.Builder`."""

    # ------------------------------------------------------------------ one value of every recording, by task
    def groups_of(self, ch_type: str) -> dict[str, list]:
        """Each task's recordings of ``ch_type``, by task (the groups of a distribution)."""
        return {task: self.recs(task, ch_type) for task in self.tasks}

    def recording_sets(self, ch_type: str, stats: list[Stat] | tuple, unit: str, flags: bool = False) -> list[dict]:
        """The distribution sets of recording values (DatasetRecordings columns, or the flags with ``flags``)."""
        return recording_sets(self.groups_of(ch_type), ch_type, stats, unit, flags)

    def channel_sets(self, family: Family, ch_type: str, unit: str) -> list[dict]:
        """The distribution sets of every channel of every recording (ChannelSummary columns), by task."""
        return channel_sets(self.groups_of(ch_type), family, ch_type, unit)

    def epoch_sets(self, family: Family, ch_type: str, unit: str) -> list[dict]:
        """The distribution sets of every epoch of every recording (EpochSummary), by task."""
        return epoch_sets(self.groups_of(ch_type), family, ch_type, unit)

    def distribution_views(self, family: Family, ch_type: str, help_: str) -> dict[str, list[str]]:
        """A family's distribution card's views: its recordings, its channels and its epochs (those stored)."""
        recs = self.recs(ALL_TASKS, ch_type)
        unit = unit_of(family, ch_type, recs)
        views = {}
        for view, sets, title in (("recordings", self.recording_sets(ch_type, family.stats, unit), "Recording value"),
                                  ("channels", self.channel_sets(family, ch_type, unit) if family.channel_stats else [],
                                   "Channel value"),
                                  ("epochs", self.epoch_sets(family, ch_type, unit) if family.epoch_prefix else [],
                                   "Epoch value")):
            spec_ = Gr.distribution(sets, self.tasks, set_title=title, help=help_) if sets else None
            sid = self.add(spec_) if spec_ else None
            if sid:
                views[view] = [sid]
        return views

    # ------------------------------------------------------------------ a family's page
    def page_family(self, entry, key: str) -> Page:
        family = FAMILIES[key]
        if not any(_has_values(r, family) for r in self.data.recordings):
            # outputs without drift (older ones, or Drift off) have no drift page: About this report says why
            return self.page(entry, [], uses=(), absent="" if key == "drift" else self.absent_words(family.key))
        e = f"dataset.{key}"
        sections = [Section("Over the recordings", f"{key}-values", self.values_cards(e, family))]
        if key in ("std", "ptp"):
            sections.append(Section("In each epoch", f"{key}-epochs", [self.cem_card(e, family)]))
        if key == "psd":
            sections.append(self.aperiodic_section())
        sections.append(self.recordings_section(e, family))
        return self.page(entry, sections)

    def values_cards(self, e: str, family: Family) -> list:
        """The map and the distribution side by side, then what runs over time, full width."""
        return [self.map_card(f"{e}.map", family) if family.map_value else None,
                self.distribution_card(e, family), self.unmeasured_card(e, family),
                self.muscle_envelope_card() if family.key == "muscle" else None,
                self.psd_profile_card() if family.key == "psd" else None]

    def recordings_section(self, e: str, family: Family) -> Section:
        """Each recording: its fingerprint, what the thresholds flag, where its references came from and the QC
        results."""
        key = family.key
        provenance = self.provenance_card(key) if key in ("ecg", "eog") else None
        return Section("Recordings", f"{key}-recordings", [
            self.fingerprint_card(e, family) if key not in ("head", "drift") else None, self.flags_card(e, family),
            provenance, self.numbers_card(e, family, "half" if provenance is not None else "full")])

    def distribution_card(self, e: str, family: Family):
        keys = self.per_type(lambda t: _views_key(self.distribution_views(family, t, f"dataset_{family.key}_"
                                                                                       "distribution")))
        return self.card(f"{e}.distribution", f"{family.key}-dist", f"{family.words}: the recordings by task", keys,
                         views=(("recordings", "Recordings"), ("channels", "Channels"), ("epochs", "Epochs")),
                         width="half", help=f"dataset_{family.key}_distribution", view_label="Values of")

    def flags_card(self, e: str, family: Family):
        def key_of(t):
            recs = self.recs(ALL_TASKS, t)
            if not any(np.isfinite(r.flags[t].get(f, np.nan)) for r in recs for f in family.flags):
                return None
            sets = self.recording_sets(t, [Stat(f, FLAG_WORDS[f]) for f in family.flags], "", flags=True)
            for st, f in zip(sets, family.flags):
                st["axis"] = flag_axis(f)
            sid = self.add(Gr.distribution(sets, self.tasks, set_title="Flag", help="dataset_flags"))
            return Key(views={"f": [sid]}) if sid else None
        return self.card(f"{e}.flags", f"{family.key}-flags", "What the thresholds flag, one dot per recording",
                         self.per_type(key_of), width="half", help="dataset_flags")

    def fingerprint_card(self, e: str, family: Family):
        def key_of(t):
            recs = self.recs(ALL_TASKS, t)
            unit = unit_of(family, t, recs)
            xs, ys = family.fingerprint
            scale = {s.column: s.scale for s in family.stats}
            pts = [(_value(r, t, xs) * scale.get(xs, 1.0), _value(r, t, ys) * scale.get(ys, 1.0), r.task, r.label)
                   for r in recs]
            label_of = {s.column: s.label for s in family.stats}
            sid = self.add(Gr.fingerprint(pts, self.tasks, _with_unit(label_of[xs], unit),
                                          _with_unit(label_of[ys], unit), help="dataset_fingerprint"))
            return Key(views={"p": [sid]}) if sid else None
        return self.card(f"{e}.fingerprint", f"{family.key}-fp", "Each recording: central value against upper tail",
                         self.per_type(key_of), width="half", help="dataset_fingerprint")

    def numbers_card(self, e: str, family: Family, width: str = "full"):
        def key_of(t):
            recs = self.recs(ALL_TASKS, t)
            unit = unit_of(family, t, recs)
            st = family.stats[0]
            rows = []
            for task in self.task_keys:
                mine = [r for r in self.recs(task, t)]
                v = np.array([_value(r, t, st.column) for r in mine]) * st.scale
                if not np.isfinite(v).any():
                    continue
                far = mine[int(np.nanargmax(np.abs(v - np.nanmedian(v))))]
                q25, q75 = np.nanpercentile(v, [25, 75])
                rows.append([E(task if task != ALL_TASKS else "All tasks"), str(int(np.isfinite(v).sum())),
                             f"{num(float(np.nanmedian(v)))} {E(unit)}", f"{num(q25)} to {num(q75)} {E(unit)}",
                             f"{E(far.label)}: {num(_value(far, t, st.column) * st.scale)} {E(unit)}"])
            if not rows:
                return None
            return Key(html=table(["Task", "Recordings", f"{st.label}: median", "Middle half of the recordings",
                                   "Furthest from the median"], rows, num_cols=(1, 2, 3)))
        return self.card(f"{e}.numbers", f"{family.key}-numbers", f"QC results: {family.stats[0].label.lower()}",
                         self.per_type(key_of), width=width)

    # ------------------------------------------------------------------ maps, channel x epoch maps, profiles
    def map_card(self, pid: str, family: Family, value: str | None = None, cid: str | None = None,
                 title: str | None = None, help_: str | None = None):
        value = value or family.map_value

        def key_of(task, t):
            got = self.map_layers(task, ["grad", "mag"] if t == "both" else [t], family, value)
            place = self.data.place_of(task)
            if got is None or place is None:
                return None
            layers, partial = got
            helps = (help_ or f"dataset_{family.key}_map",) * 3
            return _with_coverage(self.map_key(place, layers, P.Flags(), helps,
                                               "MAG and GRAD" if t == "both" else TYPE_LABEL[t]), partial)
        keys = self.per_task_type(key_of, both=True)
        return self.card(pid, cid or f"{family.key}-map", title or f"{family.words} of each channel on the head", keys,
                         views=P.VIEWS, width="half", help=help_ or f"dataset_{family.key}_map",
                         sub=f"The mean over the task's recordings of each channel's {family.map_words if value == family.map_value else 'aperiodic exponent'}; the sensors at their places in one recording of the task.",
                         empty="No channel of this type has a position: nothing to draw on a head.")

    def map_layers(self, task: str, types, family: Family, value: str):
        """The map's layers of ``types`` (each channel's mean over the task's recordings, in its unit) and the
        channels missing from some recordings (name, recordings it is in, the most any is in); None when a type
        has no value."""
        what = {"aperiodic_exponent": "exponent", "mains_ratio": "mains share", "ecg_abs_r": "|r|",
                "eog_abs_r": "|r|"}.get(value, family.short)
        scale = 100.0 if value == "mains_ratio" else 1.0
        layers, partial = [], []
        for tt in types:
            got = self.channel_means(task, tt, value)
            if got is None:
                return None
            unit = "%" if scale != 1.0 else ("" if value in ("ecg_abs_r", "eog_abs_r", "aperiodic_exponent")
                                             else unit_of(family, tt, self.recs(task, tt)))
            layers.append(P.Layer(tt, got[0], got[1] * scale, what, unit, TYPE_LABEL[tt]))
            partial += [(name, int(n), int(got[2].max())) for name, n in zip(got[0], got[2]) if n < got[2].max()]
        return layers, partial

    def channel_means(self, task: str, ch_type: str, value: str
                      ) -> tuple[list[str], np.ndarray, np.ndarray] | None:
        """Each channel's mean over a task's recordings of a DatasetChannels value (over every task, each task's
        mean weighted by its recordings, for "All tasks") and the number of recordings it is the mean of; None
        without one."""
        if value == "drift_size":
            return self.drift_means(task, ch_type)
        dc = self.data.view.channels
        if dc is None or f"{value}_mean" not in dc.columns:
            return None
        part = dc[(dc["type"] == ch_type) & dc[f"{value}_recordings"].notna()]
        if task != ALL_TASKS:
            part = part[part["task"].fillna("").astype(str).replace("", "all recordings").isin([task])]
        if part.empty:
            return None
        n = part[f"{value}_recordings"].to_numpy(dtype=float)
        if task != ALL_TASKS:
            return part["name"].astype(str).tolist(), part[f"{value}_mean"].to_numpy(dtype=float), n
        weighted = part.assign(_w=part[f"{value}_mean"].to_numpy(dtype=float) * n, _n=n)
        g = weighted.groupby("name", sort=False)[["_w", "_n"]].sum()
        return g.index.astype(str).tolist(), (g["_w"] / g["_n"]).to_numpy(dtype=float), g["_n"].to_numpy()

    def drift_means(self, task: str, ch_type: str) -> tuple[list[str], np.ndarray, np.ndarray] | None:
        """Each channel's mean drift size over the task's recordings (over every recording for "All tasks") and the
        number of recordings it is the mean of, from each recording's Drift table; None without one."""
        parts = [r.drift_sizes[r.drift_sizes["type"] == ch_type] for r in self.recs(task, ch_type)
                 if r.drift_sizes is not None]
        return _channel_means([x for x in parts if len(x)])

    def cem_card(self, e: str, family: Family):
        matrix = "STDs" if family.key == "std" else "PtPsManual"

        def key_of(task, t):
            table_ = self.data.view.matrices.get((task, matrix)) if task != ALL_TASKS else None
            if table_ is None:
                return None
            sid = self.add(_cem_spec(table_, t, family, unit_of(family, t, self.recs(task, t)), self.detail.heatmaps))
            return Key(views={"m": [sid]}) if sid else None
        return self.card(f"{e}.channel_epoch_map", f"{family.key}-cem", f"{family.short} of each channel in each epoch",
                         self.per_task_type(key_of), help="dataset_channel_epoch_map",
                         empty="The channel x epoch map is made per task: choose a task in the top bar.")

    def psd_profile_card(self):
        def key_of(task, t):
            bands = {tk: p for tk in ([task] if task != ALL_TASKS else self.tasks)
                     for p in [self.psd_profile(tk, t)] if p is not None}
            unit = self.display_unit(t)[1]
            sid = self.add(Gr.band_profile(bands, list(bands), "Frequency (Hz)", f"Amplitude spectral density "
                                           f"({unit}/√Hz)", f"{unit}/√Hz", help="dataset_psd_profile",
                                           kind="Line / spectrum")) if bands else None
            return Key(views={"p": [sid]}) if sid else None
        return self.card("dataset.psd.profile", "psd-profile", "Spectrum profile over the recordings",
                         self.per_task_type(key_of), help="dataset_psd_profile")

    def display_unit(self, ch_type: str) -> tuple[float, str]:
        """A channel type's display unit and its factor from SI (fT, fT/cm, µV; µV/m² for EEG after a Laplacian
        reference: :func:`unit_of`)."""
        factor, unit = amplitude_scale_unit(ch_type, self._system(ch_type))
        return factor, eeg_unit_of(ch_type, self.recs(ALL_TASKS, ch_type)) or unit

    def _system(self, ch_type: str) -> str:
        recs = self.recs(ALL_TASKS, ch_type)
        return recs[0].text("system") if recs else ""

    def psd_profile(self, task: str, ch_type: str) -> dict[str, np.ndarray] | None:
        """The median over a task's recordings of their PSD profiles' quantiles (the reports' rule), in the
        display unit."""
        profiles = []
        for r in self.recs(task, ch_type):
            if r.psd is None:
                continue
            rows = r.psd[r.psd["type"] == ch_type]
            if len(rows):
                profiles.append(rows)
        if not profiles:
            return None
        factor = amplitude_scale_unit(ch_type, self._system(ch_type))[0]
        ref = max(profiles, key=len)["frequency"].to_numpy(dtype=float)
        out = {"x": ref}
        for q in ("q05", "q25", "q50", "q75", "q95"):
            stack = np.vstack([np.interp(ref, p["frequency"].to_numpy(dtype=float), p[q].to_numpy(dtype=float),
                                         left=np.nan, right=np.nan) for p in profiles])
            out[q] = np.nanmedian(stack, axis=0) * factor
        return out

    def aperiodic_section(self) -> Section:
        family = FAMILIES["psd"]

        def loglog(task, t):
            prof = self.psd_profile(task, t) if task != ALL_TASKS else None
            if prof is None:
                return None
            recs = self.recs(task, t)
            exp = np.array([r.value(t, "aperiodic_exponent") for r in recs])
            off = np.array([r.value(t, "aperiodic_offset") for r in recs])
            lo, hi = recs[0].value(t, "aperiodic_fit_low_hz"), recs[0].value(t, "aperiodic_fit_high_hz")
            fit = ((float(np.nanmedian(exp)), float(np.nanmedian(off)), lo, hi, int(np.isfinite(exp).sum()))
                   if np.isfinite(exp).any() else None)
            factor, unit = self.display_unit(t)
            sid = self.add(Gr.power_loglog(prof, fit, unit, 2 * np.log10(factor), help="dataset_aperiodic_fit"))
            return Key(views={"l": [sid]}) if sid else None

        def dist(t):
            sets = self.recording_sets(t, APERIODIC, "")
            chans = {"label": "Each channel's exponent", "axis": "Each channel's exponent", "groups": {
                task: np.concatenate([_channel_values(r, t, "aperiodic_exponent") for r in self.recs(task, t)] or
                                     [np.array([])]) for task in self.tasks}}
            sid = self.add(Gr.distribution(sets + [chans], self.tasks, set_title="Exponent",
                                           help="dataset_aperiodic_distribution"))
            return Key(views={"d": [sid]}) if sid else None
        return Section("Aperiodic slope", "psd-aperiodic", [
            self.card("dataset.psd.aperiodic_fit", "psd-loglog", "Power spectrum in log-log axes and the median fit",
                      self.per_task_type(loglog), help="dataset_aperiodic_fit",
                      empty="The spectrum profile is made per task: choose a task in the top bar."),
            self.map_card("dataset.psd.aperiodic_map", family, "aperiodic_exponent", "psd-apmap",
                          "Aperiodic exponent of each channel on the head", "dataset_aperiodic_map"),
            self.card("dataset.psd.aperiodic_distribution", "psd-apdist", "Aperiodic exponent of the recordings",
                      self.per_type(dist), width="half", help="dataset_aperiodic_distribution")],
            text="The calculation's straight line through log power against log frequency, of each recording's "
                 "average power spectrum and of each channel, per channel type and never pooled across types.")

    def muscle_envelope_card(self):
        def key_of(task, t):
            prof = self.data.view.muscle
            if prof is None:
                return None
            bands = {}
            for tk in ([task] if task != ALL_TASKS else self.tasks):
                rows = prof[(prof["type"] == t) & (prof["scope"] == "task")
                            & (prof["task"].fillna("").astype(str).replace("", "all recordings") == tk)]
                if len(rows):
                    bands[tk] = {"x": rows["second"].to_numpy(dtype=float),
                                 **{q: rows[q].to_numpy(dtype=float) for q in ("q05", "q25", "q50", "q75", "q95")}}
            sid = self.add(Gr.band_profile(bands, list(bands), "Seconds from the start of the analyzed signal",
                                           "Each second's highest muscle z score", "z", help="dataset_muscle_envelope",
                                           kind="Line / profile")) if bands else None
            return Key(views={"e": [sid]}) if sid else None
        return self.card("dataset.muscle.envelope", "muscle-env", "Muscle score over the recordings, second by second",
                         self.per_task_type(key_of), help="dataset_muscle_envelope")



def recording_sets(groups: Dict[str, Sequence[Recording]], ch_type: str, stats: Sequence[Stat], unit: str,
                   flags: bool = False) -> list[dict]:
    """The distribution sets of one value of each recording (DatasetRecordings columns, or the flags with ``flags``),
    each group's recordings (``groups``: by task, or by dataset in the multi-dataset report) its values and dots."""
    out = []
    for st in stats:
        values_of, dots = {}, {}
        for label, recs in groups.items():
            values = (np.array([r.flags[ch_type].get(st.column, np.nan) for r in recs], dtype=float) if flags
                      else np.array([_value(r, ch_type, st.column) for r in recs], dtype=float) * st.scale)
            values_of[label], dots[label] = values, _dots(recs, values)
        out.append({"label": st.label, "axis": f"{st.label}" + (f" ({unit})" if unit else ""), "groups": values_of,
                    "dots": dots})
    return out


def channel_sets(groups: Dict[str, Sequence[Recording]], family: Family, ch_type: str, unit: str) -> list[dict]:
    """The distribution sets of every channel of every recording (ChannelSummary columns), by group; each recording's
    dot at its own value of the family's first statistic."""
    out = []
    first = family.stats[0]
    for st in family.channel_stats:
        values_of, dots = {}, {}
        for label, recs in groups.items():
            vals = [_channel_values(r, ch_type, st.column) * st.scale for r in recs]
            values_of[label] = np.concatenate(vals) if vals else np.array([])
            dots[label] = _dots(recs, np.array([r.value(ch_type, first.column) for r in recs]) * first.scale)
        out.append({"label": st.label, "axis": f"{st.label}" + (f" ({unit})" if unit else ""), "groups": values_of,
                    "dots": dots})
    return out


def epoch_sets(groups: Dict[str, Sequence[Recording]], family: Family, ch_type: str, unit: str) -> list[dict]:
    """The distribution sets of every epoch of every recording (EpochSummary: the channels' median, mean and 95th
    percentile in each epoch), by group."""
    out = []
    for field, label in (("q50", "Median of the channels in each epoch"),
                         ("mean", "Mean of the channels in each epoch"),
                         ("q95", "95th percentile of the channels in each epoch")):
        values_of = {}
        for group, recs in groups.items():
            vals = [_epoch_values(r, ch_type, f"{family.epoch_prefix}{field}") for r in recs]
            values_of[group] = np.concatenate(vals) if vals else np.array([])
        out.append({"label": label, "axis": f"{label} ({unit})", "groups": values_of})
    return out


def coverage_sentence(partial: Sequence[Tuple[str, int, int]], shown: int = 5) -> str:
    """What a map of means says of the channels missing from some recordings (name, recordings it is in, the
    most any channel is in): each is the mean of the recordings it is in."""
    n = len(partial)
    names = ", ".join(f"{E(name)} ({k} of {of})" for name, k, of in partial[:shown])
    more = f" and {n - shown} more" if n > shown else ""
    return (f"{n} channel{'s are' if n != 1 else ' is'} missing from some recordings: each is the mean of the "
            f"recordings it is in: {names}{more}.")


def _with_coverage(key: Key | None, partial) -> Key | None:
    """A map's key with the coverage sentence under its 2-D and boxes views (the 3-D view has its own note) when
    some channels are missing from some recordings."""
    if key is None or not partial:
        return key
    said = coverage_sentence(partial)
    for view in key.views:
        if view != "3d":
            key.notes[view] = f"{key.notes[view]} {said}" if key.notes.get(view) else said
    return key


def _value(r: Recording, ch_type: str, column: str) -> float:
    """A recording's value of a column: its channel type's, or (head motion) its own."""
    return r.own(column) if column.startswith("head_") else r.value(ch_type, column)


def _with_unit(label: str, unit: str) -> str:
    return f"{label} ({unit})" if unit else label


def _views_key(views: Dict[str, List[str]]) -> Optional[Key]:
    return Key(views=views) if views else None


def _channel_values(r: Recording, ch_type: str, column: str) -> np.ndarray:
    if column == "drift_size":
        part = r.drift_sizes[r.drift_sizes["type"] == ch_type] if r.drift_sizes is not None else None
        return part["drift"].to_numpy(dtype=float) if part is not None else np.array([])
    if r.channels is None or column not in r.channels.columns:
        return np.array([])
    part = r.channels[r.channels["type"] == ch_type]
    return pd.to_numeric(part[column], errors="coerce").to_numpy(dtype=float)


def _epoch_values(r: Recording, ch_type: str, column: str) -> np.ndarray:
    if r.epochs is None or column not in r.epochs.columns:
        return np.array([])
    part = r.epochs[r.epochs["type"] == ch_type]
    return pd.to_numeric(part[column], errors="coerce").to_numpy(dtype=float)


def _has_values(r: Recording, family: Family) -> bool:
    return any(np.isfinite(_value(r, t, family.stats[0].column)) for t in r.types)


def absent_words(key: str, short: str) -> str:
    """Why a family's page of a dataset has no data (the family's key and short name)."""
    if key == "head":
        return "No recording of this dataset has continuous head localization: head motion was not computed."
    return f"No recording of this dataset has {short} values."


def _cem_variants(rows: pd.DataFrame, names, cols, title: str, dtype: str) -> list:
    """The median, mean and upper tail of the map, each in the channels' natural order; a variant equal to an
    earlier one (one or two recordings: the mean and the median, and the upper tail of one, are the same numbers)
    held once, by that one's index (``z_of``)."""
    variants, held = [], []
    for statistic, label in (("median", "Median"), ("mean", "Mean"), ("q95", "Upper tail")):
        part = rows[rows["statistic"] == statistic].set_index("name").reindex(names)
        if part.empty:
            continue
        m = part[cols].to_numpy(dtype=float)
        zmin, zmax = _color_range(m)
        variant = {"label": label, "zmin": zmin, "zmax": zmax, "title": title}
        same = next((j for j, other in enumerate(held) if np.array_equal(other, m, equal_nan=True)), None)
        if same is None:
            variant["z"] = arr(m.ravel(), dtype)
        else:
            variant["z_of"] = same
        held.append(m)
        variants.append(variant)
    return variants


def _cem_spec(table_: pd.DataFrame, ch_type: str, family: Family, unit: str, dtype: str) -> Optional[dict]:
    """A task's channel x epoch map of one channel type as data the page draws (``t`` "cem"): the median, mean
    and upper tail over the task's recordings (DatasetSTDs or DatasetPtPsManual), each stored once in the
    channels' natural order; Viridis, as the dataset reports draw it."""
    rows = table_[table_["type"] == ch_type]
    if rows.empty:
        return None
    cols = [c for c in rows.columns if str(c).startswith("epoch_")]
    median = rows[rows["statistic"] == "median"]
    if median.empty or not cols:
        return None
    # the epochs some recording of the task has (the table's columns go as far as the longest type's)
    keep = np.isfinite(median[cols].to_numpy(dtype=float)).any(axis=0)
    cols = [c for c, k in zip(cols, keep) if k] or cols
    names = median["name"].astype(str).tolist()
    variants = _cem_variants(rows, names, cols, f"{family.short}<br>({unit})", dtype)
    n_epochs = len(cols)
    layout = {
        "xaxis": {"domain": [0.0, 0.84], "anchor": "y", "showticklabels": False, "automargin": True},
        "yaxis": {"domain": [0.78, 1.0], "anchor": "x", "title": {"text": f"{family.short} ({unit})"},
                  "automargin": True, "exponentformat": "none", "separatethousands": True},
        "xaxis3": {"domain": [0.0, 0.84], "anchor": "y3", "title": {"text": "Epoch"}, "matches": "x", "automargin": True},
        "yaxis3": {"domain": [0.0, 0.72], "anchor": "x3", "automargin": True},
        "xaxis4": {"domain": [0.865, 1.0], "anchor": "y4", "showticklabels": True, "nticks": 3, "automargin": True,
                   "title": {"text": f"{family.short} ({unit})"}},
        "yaxis4": {"domain": [0.0, 0.72], "anchor": "x4", "matches": "y3", "showticklabels": False},
        "margin": {"l": 10, "r": 86, "t": 10, "b": 10},
        "legend": {"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "bgcolor": "rgba(0,0,0,0)"},
        "hovermode": "closest"}
    s = spec([], layout, kind="Heatmap", size=((560, 520), (1100, 660)), help="dataset_channel_epoch_map")
    s.update({"t": "cem", "names": names, "epochs": arr(np.arange(n_epochs), "i4"), "unit": unit,
              "measure": family.short, "variants": variants, "colorscale": "Viridis", "normalize": True,
              "heat_name": f"{family.short} of each channel in each epoch, over the task's recordings"})
    return s


__all__ = ["APERIODIC", "FAMILIES", "Family", "MeasurePages", "ORDER", "Stat", "channel_sets", "epoch_sets",
           "recording_sets", "unit_of"]
