"""The subject report's About this report (M3.3): the recording and its facts, its digitization, the settings, the
sources and how the report was built."""
from __future__ import annotations

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import info as INFO
from meg_qc.report.figures import digitization as D
from meg_qc.report.figures.common import num
from meg_qc.report.markup import E, table
from meg_qc.report.page import Card, Key, Page, Section
from meg_qc.report.parts import BY_ID
from meg_qc.report.reading import TYPE_WORDS, RecordingData


class AboutPages:
    """The About page of :class:`meg_qc.report.subject.Builder`."""

    # ------------------------------------------------------------------ About this report
    def page_about(self, entry) -> Page:
        recs = self.data.recordings
        sections = []
        facts = self.card("subject.about.recording", "about-facts", "The recording",
                          self.keys_for(lambda r: Key(html=self.recording_facts(r)), types=False))
        sections.append(Section("Recording", "about-recording", [facts]))
        sections.append(Section("Digitization", "about-digitization", [self.card(
            "subject.about.digitization", "about-digit", "Digitization in 3-D", [self.digitization(r) for r in recs],
            help="digitization_3d",
            sub="The helmet, every sensor at its position lying flat in its own plane, the head-shape points, the "
                "landmarks and the head coils, from the calculation's Digitization table; no head surface is drawn.")]))
        if self.has("subject.about.settings"):
            sections.append(self.settings_section())
        sources = self.card("subject.about.sources", "about-sources", "The files this report read",
                            self.keys_for(lambda r: Key(html=self.sources(r)), types=False))
        sections.append(Section("Sources", "about-sources", [sources]))
        sections.append(Section("Report information", "about-information", [
            Card("about-info", "Report information", "subject.about.information", [Key(html=self.information())]),
            Card("about-options", "Report options", "subject.about.information", [Key(html=self.options_html())])]))
        return self.page(entry, sections, uses=("rec",))

    def digitization(self, r: RecordingData) -> Key:
        """A recording's digitization in 3-D, its facts beside it (the facts alone when nothing can be drawn)."""
        spec = D.figure(r.digitization, dict(zip(r.channels["name"], r.channels["type"])), r.area_of(), r.system,
                        self.place(r).helmet_ref, help="digitization_3d")
        facts_html = "<dl class='facts'>" + "".join(f"<dt>{E(k)}</dt><dd>{E(v)}</dd>" for k, v in D.facts(r.digitization)) + "</dl>"
        sid = self.add(spec)
        if not sid:
            return Key(rec=r.key, views={}, html=facts_html, notes={})
        return Key(rec=r.key, views={"3d": [sid]}, html="", notes={"3d": facts_html})

    def settings_section(self) -> Section:
        """The settings the calculation used, and each GQI attempt's (its raw text kept for Copy and Download)."""
        used = self.data.used_settings
        text = used and open(used.path, encoding="utf-8", errors="replace").read()
        attempts = [(a, found.path.name, open(found.path, encoding="utf-8", errors="replace").read())
                    for a, found in sorted(self.data.gqi_settings.items())]
        body, raw = INFO.settings_viewer(text, used.path.name if used else "settings.ini", "settings-ini", attempts)
        if raw:
            self.r.tail.append(raw)
        return Section("Settings", "about-settings", [Card("about-settings", "The settings the calculation used",
                                                           "subject.about.settings", [Key(html=body)])])

    def recording_facts(self, r: RecordingData) -> str:
        rows = [("Recording", r.key), ("Task and run", r.label), ("System", r.system or "n/a")]
        rows.append(("Channels", _channel_words(r.summary.get("channel_types") or {})))
        if r.duration is not None:
            rows.append(("Duration", f"{r.duration:.1f} s ({r.duration / 60:.1f} minutes)"))
        if r.info is not None:
            rows += _header_rows(r.info, r.digitization)
        filtering = _filtering(self.settings.get("Filtering") or {})
        if filtering:
            rows.append(("Filtering for the measures", filtering))
        out = "<dl class='facts'>" + "".join(f"<dt>{E(k)}</dt><dd>{E(str(v))}</dd>" for k, v in rows) + "</dl>"
        return out + _noted(r.notes("INITIAL_INFO"))

    def sources(self, r: RecordingData) -> str:
        """The recording's files this report read: those of the kinds its parts read (the parts declare them,
        :mod:`meg_qc.report.parts`), never the others a file layout holds."""
        read = {kind for pid in self.selected for kind in BY_ID[pid].reads}
        rows = []
        for kind, founds in sorted(r.files.items()):
            for f in founds if kind in read else ():
                try:
                    size = f.path.stat().st_size / 1e6
                except OSError:
                    size = float("nan")
                rows.append([f"<code>{E(f.relpath)}</code>", E(kind), f"{size:.2f} MB"])
        for a, f in r.gqi if "gqi_recording" in read else ():
            rows.append([f"<code>{E(f.relpath)}</code>", f"GQI attempt {a}", ""])
        return table(["File (relative to the analysis folder)", "Kind", "Size"], rows, num_cols=(2,))

    def information(self) -> str:
        # The calculation's run log (its kind of run, as meg_qc.calculation.meg_qc_pipeline names it), the latest.
        calc_logs = [f for f in self.data.inventory.found if f.kind == "run_log" and f.param("run") == "calculation"]
        calc = INFO.log_header(max(calc_logs, key=lambda f: (f.param("started") or "", f.param("n") or "")).path) \
            if calc_logs else {}
        attempts = [{"attempt": a, "text": f"settings in {f.path.name}"} for a, f in sorted(self.data.gqi_settings.items())]
        return INFO.report_information(built=INFO.now(), calc=calc, summaries=[r.summary for r in self.data.recordings],
                                       attempts=attempts, report_command=self.command, options=self.options,
                                       parts_note=self.parts_note)

    def options_html(self) -> str:
        detail = ("full: every stored sample of the long traces and every heatmap value in 64-bit floats"
                  if self.detail == type(self.detail)() else
                  "compact: " + ", ".join(w for w, on in (("long traces in 32-bit floats", self.detail.traces == "f4"),
                                                         ("long traces as their envelope", self.detail.envelope),
                                                         ("heatmaps in 32-bit floats", self.detail.heatmaps == "f4")) if on))
        return ("<p>Which parts a report holds, one file or a folder of pages, and full or compact detail are chosen "
                "when it is built: on the command line (<code>--parts</code>, <code>--skip-parts</code>, "
                "<code>--add-parts</code>, <code>--list-parts</code>, <code>--split-output</code>, "
                "<code>--float32-traces</code>, <code>--trace-envelope</code>, <code>--float32-heatmaps</code>, "
                "<code>--compact</code>), in the Python API and in the app.</p>"
                f"<dl class='facts'><dt>Detail</dt><dd>{E(detail)}</dd>"
                f"<dt>Parts</dt><dd>{E(self.parts_note or 'every part')}</dd></dl>")


def _channel_words(cts) -> str:
    """The recording's channels by type, with their units ("n/a" for none)."""
    return ", ".join(f"{v.get('n_channels')} {TYPE_WORDS[t]} ({v.get('units')})"
                     for t, v in cts.items() if t in TYPE_WORDS) or "n/a"


def _header_rows(info, digitization):
    """The recording's facts from its header: sampling rate, band, line frequency, date, device, head pose."""
    rows = [("Sampling rate", f"{num(info['sfreq'])} Hz, as computed"),
            ("Recorded band", f"{num(info['highpass'])} to {num(info['lowpass'])} Hz")]
    lf = info.get("line_freq")
    rows.append(("Line frequency", f"{num(lf)} Hz" if lf else "not stated in the recording"))
    if info.get("meas_date") is not None:
        rows.append(("Recorded", str(info["meas_date"])[:19]))
    dev = info.get("device_info") or {}
    if dev.get("model"):
        rows.append(("Device", str(dev.get("model"))))
    pose = head_pose(G.device_to_head(digitization))
    if pose:
        rows.append(("Head in the helmet", pose))
    return rows


def _filtering(f) -> str:
    """The [Filtering] settings in words ("" without the section)."""
    if not f:
        return ""
    on = str(f.get("apply_filtering", "")).strip().lower() in ("true", "1", "yes")
    band = (f"filtered from {f.get('l_freq') or 0} Hz" + (f" to {f['h_freq']} Hz" if f.get("h_freq") else
                                                          " (no low-pass)")
            + (f" ({f['method']})" if f.get("method") else "")) if on else "not filtered"
    down = str(f.get("downsample_to_hz", "")).strip()
    resampled = ("not resampled" if down.lower() in ("", "false", "0", "none")
                 else f"resampled to {down} Hz at most")
    return f"{band}; {resampled} ([Filtering] in the settings)"


def _noted(notes) -> str:
    """What the calculation noted when it read the recording ("" for nothing)."""
    if not notes:
        return ""
    return "<h4>What the calculation noted when it read the recording</h4><div class='notes'>" + "".join(
        f"<div class='notebox'>{E(n)}</div>" for n in notes) + "</div>"


def head_pose(dev_head) -> str:
    """The head's turn, nod and tilt in the helmet, in words, when worth saying (BIDS Manager's ``pose_words``)."""
    if dev_head is None:
        return ""
    r = np.asarray(dev_head)[:3, :3]
    turn = float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))
    nod = float(np.degrees(np.arctan2(r[2, 1], r[2, 2])))
    tilt = float(np.degrees(np.arcsin(np.clip(r[2, 0], -1.0, 1.0))))
    parts = []
    if abs(turn) >= 3:
        parts.append(f"turned {abs(turn):.0f} degrees to the {'right' if turn > 0 else 'left'}")
    if abs(nod) >= 3:
        parts.append(f"{'bent forward' if nod > 0 else 'tilted back'} {abs(nod):.0f} degrees")
    if abs(tilt) >= 3:
        parts.append(f"leaning {abs(tilt):.0f} degrees to the {'right' if tilt > 0 else 'left'}")
    if not parts:
        return "straight (turned, bent and leaning less than 3 degrees)"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


__all__ = ["AboutPages", "head_pose"]
