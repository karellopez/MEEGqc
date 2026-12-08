"""The subject report's STD, PtP and PSD pages (M3.3)."""
from __future__ import annotations

from typing import Optional

import numpy as np

from meg_qc.report.figures import amplitude as A
from meg_qc.report.figures import maps as P
from meg_qc.report.figures import aperiodic as AP
from meg_qc.report.figures import spectra as S
from meg_qc.report.figures.common import num, percent
from meg_qc.report.markup import E, kv, table
from meg_qc.report.notes import note_box
from meg_qc.report.page import Card, Key, Page, Section
from meg_qc.report.reading import TYPE_LABEL


class MeasurePages:
    """The STD, PtP and PSD pages of :class:`meg_qc.report.subject.Builder`."""

    # ------------------------------------------------------------------ STD and PtP
    def page_amplitude(self, entry, measure: str) -> Page:
        short, long = A.WORDS[measure]
        fam = f"subject.{measure}"
        noisy_label, flat_label = f"noisy by {short}", f"flat by {short}"

        def map_key(r, t):
            types = ["grad", "mag"] if t == "both" else [t]
            layers, flags = [], P.Flags(labels={"noisy": noisy_label, "flat": flat_label})
            for tt in types:
                a = self.amp(r, measure, tt)
                if a is None:
                    return None
                layers.append(P.Layer(tt, a.names, a.values, short, a.unit, TYPE_LABEL[tt]))
                flags.names.setdefault("noisy", []).extend(a.noisy)
                flags.names.setdefault("flat", []).extend(a.flat)
            return self.map_key(r, layers, flags, (f"{measure}_map",) * 3,
                                "MAG and GRAD" if t == "both" else TYPE_LABEL[t])

        def dist_key(r, t):
            a = self.amp(r, measure, t)
            sid = self.add(A.distribution(a, r.area_of(), r.system, help=f"{measure}_distribution")) if a else None
            return Key(views={"d": [sid]}, label=TYPE_LABEL[t]) if sid else None

        def cem_key(r, t):
            a = self.amp(r, measure, t)
            sid = self.add(A.channel_epoch_map(a, r.area_of(), dtype=self.detail.heatmaps,
                                               help=f"{measure}_channel_epoch_map")) if a else None
            return Key(views={"m": [sid]}, label=TYPE_LABEL[t]) if sid else None

        def numbers_key(r, t):
            a = self.amp(r, measure, t)
            return Key(html=kv(A.numbers_rows(a))) if a else None

        section = "STD" if measure == "std" else "PTP_MANUAL"
        note = self.note_card(f"{fam}.map", f"{measure}-note", section)
        sections = [
            Section("Over the recording", f"{measure}-over", [
                note,
                self.card(f"{fam}.map", f"{measure}-map", f"{short} of each channel on the head",
                          self.keys_for(map_key, both=True), views=P.VIEWS, width="half", help=f"{measure}_map",
                          empty="No channel of this type has a position: nothing to draw on a head."),
                self.card(f"{fam}.distribution", f"{measure}-dist", f"{short} of each channel over the recording",
                          self.keys_for(dist_key), width="half", help=f"{measure}_distribution")]),
            Section("In each epoch", f"{measure}-epochs", [
                self.card(f"{fam}.channel_epoch_map", f"{measure}-cem", f"{short} of each channel in each epoch",
                          self.keys_for(cem_key), help=f"{measure}_channel_epoch_map",
                          empty="The recording was not cut into epochs.")]),
            Section("The numbers", f"{measure}-numbers", [
                self.card(f"{fam}.numbers", f"{measure}-numbers", f"The {short} numbers and what the thresholds flag",
                          self.keys_for(numbers_key))]),
        ]
        return self.page(entry, sections)

    def note_card(self, pid: str, cid: str, section: str, title: str = "What the calculation noted") -> Optional[Card]:
        """The calculation's note of a measure: one note, its lines together."""
        keys = []
        for r in self.data.recordings:
            lines = [ln for ln in dict.fromkeys(r.notes(section)) if ln]
            if lines:
                keys.append(Key(rec=r.key, html="<div class='notes'>" + note_box(lines[:12]) + "</div>"))
        return self.card(pid, cid, title, keys) if keys else None

    # ------------------------------------------------------------------ PSD
    def page_psd(self, entry) -> Page:
        fam = "subject.psd"
        poor = float(self.setting("PSD", "slope_poor_r_squared", 0.5) or 0.5)

        def spectra_key(r, t):
            sp = r.spectra(t)
            sid = self.add(S.spectra(sp, r.area_of(), r.system, help="psd_spectra")) if sp else None
            return Key(views={"s": [sid]}, label=TYPE_LABEL[t]) if sid else None

        def shares_key(r, t):
            sp = r.spectra(t)
            if sp is None:
                return None
            views = {}
            for which, help_ in (("noise", "psd_shares"), ("bands", "psd_shares")):
                got = S.shares(sp, which, help=help_)
                if got:
                    views[f"{which}-pie"] = [self.add(got[0])]
                    views[f"{which}-bar"] = [self.add(got[1])]
            return Key(views=views, label=TYPE_LABEL[t]) if views else None

        def mains_key(r, t):
            types = ["grad", "mag"] if t == "both" else [t]
            layers = []
            for tt in types:
                got = r.mains_ratio(tt)
                if got is None:
                    return None
                layers.append(P.Layer(tt, got[0], got[1], "mains ratio", "", TYPE_LABEL[tt]))
            return self.map_key(r, layers, P.Flags(), ("psd_mains_map",) * 3,
                                "MAG and GRAD" if t == "both" else TYPE_LABEL[t])

        def fit_key(r, t):
            ap = r.aperiodic(t)
            fig = AP.aperiodic_fit(ap, r.spectra(t), r.area_of(), r.system, help="aperiodic_fit") if ap else None
            sid = self.add(fig) if fig else None
            note = {"f": E(fig["note"])} if fig and fig.get("note") else {}
            return Key(views={"f": [sid]}, label=TYPE_LABEL[t], notes=note) if sid else None

        def global_key(r, t):
            ap = r.aperiodic(t)
            return Key(html=kv(AP.global_rows(ap))) if ap else None

        def apmap_key(r, t):
            types = ["grad", "mag"] if t == "both" else [t]
            layers, flags = [], P.Flags(labels={"poor": f"poor fit (R² below {num(poor)})"})
            for tt in types:
                ap = r.aperiodic(tt)
                if ap is None:
                    return None
                layers.append(P.Layer(tt, ap.names, ap.exponent, "exponent", "", TYPE_LABEL[tt]))
                flags.names.setdefault("poor", []).extend(
                    n for n, q in zip(ap.names, ap.r_squared) if np.isfinite(q) and q < poor)
            return self.map_key(r, layers, flags, ("aperiodic_map",) * 3,
                                "MAG and GRAD" if t == "both" else TYPE_LABEL[t])

        def apdist_key(r, t):
            ap = r.aperiodic(t)
            sid = self.add(AP.aperiodic_distribution(ap, r.area_of(), r.system, poor, help="aperiodic_distribution")) \
                if ap else None
            return Key(views={"d": [sid]}, label=TYPE_LABEL[t]) if sid else None

        def numbers_key(r, t):
            sp = r.spectra(t)
            rows = []
            if sp is not None and sp.noise is not None and len(sp.noise):
                for _i, row in sp.noise.iterrows():
                    rows.append([f"{float(row['frequency']):g} Hz", f"{num(float(row['amplitude']))} {sp.unit}·√Hz",
                                 percent(100 * float(row["share"]))])
            body = (table(["Noise frequency", "Its area under the average spectrum", "Share of the spectrum"], rows,
                          num_cols=(1, 2)) if rows else "<p class='note'>The calculation found no noise peak.</p>")
            return Key(html=body)

        shares_views = (("noise-pie", "Noise peaks: pie"), ("noise-bar", "Noise peaks: bars"),
                        ("bands-pie", "Frequency bands: pie"), ("bands-bar", "Frequency bands: bars"))
        sections = [
            Section("Spectra", "psd-spectra", [
                self.note_card(f"{fam}.spectra", "psd-note", "PSD"),
                self.card(f"{fam}.spectra", "psd-spectra", "Amplitude spectrum of each channel",
                          self.keys_for(spectra_key), help="psd_spectra")]),
            Section("Where the amplitude is", "psd-where", [
                self.card(f"{fam}.shares", "psd-shares", "Noise peaks and frequency bands of the average spectrum",
                          self.keys_for(shares_key), views=shares_views, width="half", help="psd_shares"),
                self.card(f"{fam}.mains_map", "psd-mains", "Mains ratio of each channel on the head",
                          self.keys_for(mains_key, both=True), views=P.VIEWS, width="half", help="psd_mains_map",
                          sub="A ratio, not a share: each channel's amplitude at the mains frequency over its own "
                              "median amplitude from 1 to 40 Hz (1: no more than the low frequencies).")]),
            Section("Aperiodic slope", "psd-aperiodic", [
                self.card(f"{fam}.aperiodic_fit", "psd-apglobal", "The aperiodic exponent of each channel type",
                          self.keys_for(global_key)),
                self.card(f"{fam}.aperiodic_fit", "psd-apfit", "Power spectrum in log-log axes and its fit",
                          self.keys_for(fit_key), help="aperiodic_fit"),
                self.card(f"{fam}.aperiodic_map", "psd-apmap", "Aperiodic exponent on the head",
                          self.keys_for(apmap_key, both=True), views=P.VIEWS, width="half", help="aperiodic_map"),
                self.card(f"{fam}.aperiodic_distribution", "psd-apdist", "Aperiodic exponent of each channel",
                          self.keys_for(apdist_key), width="half", help="aperiodic_distribution")],
                text="Computed by the calculation for each channel and for each type's average power spectrum: a "
                     "straight line through log power against log frequency, never pooled across types."),
            Section("The numbers", "psd-numbers", [
                self.card(f"{fam}.numbers", "psd-numbers", "The noise frequencies the calculation found",
                          self.keys_for(numbers_key))]),
        ]
        return self.page(entry, sections)


__all__ = ["MeasurePages"]
