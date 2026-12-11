"""The subject report's About this report (M3.3): the recording and its facts (its filters by kind of measure, the
drift's cutoff or why there is no drift, and for EEG the recorded and the applied reference with its details: since
3.3c2o; how the calculation prepared it, the channel types it gave, the projectors, the head localization's signal
and each type's typical amplitude: since 3.3c4), its digitization, the settings, the sources and how the report was
built."""
from __future__ import annotations

import numpy as np

from meg_qc.report import geometry as G
from meg_qc.report import info as INFO
from meg_qc.report import preparation as PREP
from meg_qc.report.figures import digitization as D
from meg_qc.report.figures.common import num
from meg_qc.report.markup import E, table
from meg_qc.report.page import Card, Key, Page, Section
from meg_qc.report.parts import BY_ID
from meg_qc.report.reading import TYPE_WORDS, RecordingData


#: What the Digitization card shows, by modality: a MEG recording's helmet, sensors and head coils; an EEG recording's
#: electrodes (no helmet, no head coils).
DIGITIZATION_SUB = {
    "meg": "The helmet, every sensor at its position lying flat in its own plane, the head-shape points, the landmarks "
           "and the head coils, from the calculation's Digitization table; no head surface is drawn.",
    "eeg": "Every electrode at its digitized position as a small sphere, the head-shape points and the landmarks, "
           "from the calculation's Digitization table; no head surface is drawn.",
}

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
            help="digitization_3d", sub=DIGITIZATION_SUB[self.data.modality])]))
        if self.has("subject.about.settings"):
            sections.append(self.settings_section())
        sources = self.card("subject.about.sources", "about-sources", "The files this report read",
                            self.keys_for(lambda r: Key(html=self.sources(r)), types=False))
        sections.append(Section("Sources", "about-sources", [sources]))
        sections.append(Section("Report information", "about-information", [
            Card("about-info", "Report information", "subject.about.information", [Key(html=self.information())]),
            Card("about-options", "Report options", "subject.about.information", [Key(html=self.options_html())])]))
        return self.page(entry, sections, uses=("rec",))

    def alerts(self, name: str) -> list:
        """A page's alerts (:class:`meg_qc.report.page.Page`): on a page of amplitudes, each recording's channel type
        whose typical amplitude is outside what its sensors can record (shown with that recording and type)."""
        if name not in PREP.AMPLITUDE_PAGES:
            return []
        return [Key(rec=r.key, type=t, html=PREP.alert_html(f"The {PREP.WORDS[t]}' amplitudes are implausible",
                                                             PREP.warning_words(check, t, r.system)))
                for r in self.data.recordings for t, check in PREP.implausible(r.simple).items() if t in r.types]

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
        text, problem = INFO.read_text(used.path) if used else (None, "")
        attempts, problems = [], [problem]
        for a, found in sorted(self.data.gqi_settings.items()):
            gtext, gproblem = INFO.read_text(found.path)
            attempts.append((a, found.path.name, gtext))
            problems.append(gproblem)
        body, raw = INFO.settings_viewer(text, used.path.name if used else "settings.ini", "settings-ini", attempts,
                                         problems)
        if raw:
            self.r.tail.append(raw)
        return Section("Settings", "about-settings", [Card("about-settings", "The settings the calculation used",
                                                           "subject.about.settings", [Key(html=body)])])

    def recording_facts(self, r: RecordingData) -> str:
        rows = [("Recording", r.key), ("Task and run", r.label), ("System", r.system or "n/a")]
        rows.append(("Channels", _channel_words(r.summary.get("channel_types") or {}, r)))
        rows += prepared_rows(r)
        if r.duration is not None:
            rows.append(("Duration", f"{r.duration:.1f} s ({r.duration / 60:.1f} minutes)"))
        if r.info is not None:
            rows += _header_rows(r.info, r.digitization)
        rows += filter_rows(self.settings, "DRIFT" in r.simple, r.info["sfreq"] if r.info is not None else None)
        rows.append(("Drift", drift_words(self.settings, r)))
        rows += reference_rows(r.eeg_reference, r.simple)
        out = "<dl class='facts'>" + "".join(f"<dt>{E(k)}</dt><dd>{E(str(v))}</dd>" for k, v in rows) + "</dl>"
        return out + _implausible(r) + _noted(_not_said(r))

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
        calc = INFO.calculation_header(self.data.inventory)
        attempts = [{"attempt": a, "text": f"settings in {f.path.name}"} for a, f in sorted(self.data.gqi_settings.items())]
        return INFO.report_information(built=INFO.now(), calc=calc, summaries=[r.summary for r in self.data.recordings],
                                       attempts=attempts, report_command=self.command, options=self.options,
                                       parts_note=self.parts_note, datasets=[self.data.dataset_name])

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


def prepared_rows(r: RecordingData) -> list:
    """How the calculation prepared the recording before its quality metrics read it, as facts: the channel types it
    gave (from channels.tsv, or by the channels' names), the projectors (SSP) in the file and whether they were
    applied, the head localization's signal (MEG: removed, or why not) and each type's typical amplitude against what
    its sensors can record. Outputs written before these were stored have none of them."""
    rows = [("Channel types", "; ".join(PREP.type_notes(r.notes("INITIAL_INFO")))),
            ("Projectors (SSP)", PREP.projector_words(r.simple)),
            ("Head localization (cHPI)", PREP.chpi_words(r.simple))] + PREP.amplitude_rows(r.simple)
    return [(k, v) for k, v in rows if v]


def _not_said(r: RecordingData) -> list:
    """The calculation's notes of the recording but those its facts already say (the channels it typed, the EEG
    reference applied, where the electrodes' positions came from)."""
    positions = (r.simple.get("EEG") or {}).get("positions") or {}
    said = set(PREP.type_notes(r.notes("INITIAL_INFO"))) | {str(r.eeg_reference.get("description") or ""),
                                                             str(positions.get("description") or "")}
    return [x for x in r.notes("INITIAL_INFO") if x not in said]


def _implausible(r: RecordingData) -> str:
    """The warning of each channel type whose typical amplitude is outside what its sensors can record ("" for
    none)."""
    from meg_qc.report.notes import note_box

    boxes = [note_box([PREP.warning_words(check, t, r.system)], f"{PREP.LABEL[t]} amplitudes", warn=True)
             for t, check in PREP.implausible(r.simple).items()]
    return f"<div class='notes'>{''.join(boxes)}</div>" if boxes else ""


def _channel_words(cts, r=None) -> str:
    """The recording's channels by type, with their units ("n/a" for none; the recording's own display unit when its
    reference changed it: µV/m² after a Laplacian)."""
    def unit(t, v):
        return r.unit(t)[1] if r is not None and t == "eeg" and r.eeg_reference.get("unit", "V") != "V" else v.get("units")
    return ", ".join(f"{v.get('n_channels')} {TYPE_WORDS[t]} ({unit(t, v)})" for t, v in cts.items()
                     if t in TYPE_WORDS) or "n/a"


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


def _float_of(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _resampled(f) -> str:
    down = str(f.get("downsample_to_hz", "")).strip()
    return "not resampled" if down.lower() in ("", "false", "0", "none") else f"resampled to {down} Hz at most"


def filter_rows(settings, split: bool, sfreq=None) -> list:
    """The filters by kind of measure, as facts ([] without a [Filtering] section). Outputs since the filters were
    split (``split``, 3.3c2n: a recording's simple metrics hold a DRIFT block) read the high-pass in every measure but
    ECG, EOG and head motion, the low-pass and the resampling in the amplitude measures only; older outputs read one
    band in every measure but those three. With the recording's sampling rate ``sfreq`` the low-pass is the edge it
    was filtered at (one above its Nyquist frequency less 1 Hz is lowered to that, as the calculation does)."""
    f = settings.get("Filtering") or {}
    if not f:
        return []
    if str(f.get("apply_filtering", "")).strip().lower() not in ("true", "1", "yes"):
        return [("Filters", "none ([Filtering] apply_filtering is False): every quality metric reads the recording "
                            "as recorded")]
    high, low = _float_of(f.get("l_freq")), _low_pass(f.get("h_freq"), sfreq)
    how = f" ({f['method']})" if f.get("method") else ""
    if not split:
        return [("Filtering for the quality metrics", f"{_one_band(high, low)}{how}, {_resampled(f)}, for every "
                                                      "metric but ECG, EOG and head motion ([Filtering] in the "
                                                      "settings)")]
    hp = f"high-passed at {num(high)} Hz" if high > 0 else "no high-pass (the drift kept)"
    return [("Amplitude band (STD, PtP and their epochs)", f"{hp}, " + (f"low-passed at {low}" if low else
                                                                         "no low-pass") + f"{how}, {_resampled(f)}"),
            ("Spectral high-pass (PSD, aperiodic slope, muscle)", f"{hp}, no low-pass (their own frequency settings "
                                                                  "decide their range)"),
            ("ECG, EOG and head motion", "read as recorded, unfiltered")]


def _low_pass(h_freq, sfreq) -> str:
    """The low-pass edge in words ("" for none): the setting's, or the recording's own when the setting lies above
    its Nyquist frequency less 1 Hz (``sfreq`` given)."""
    asked = _float_of(h_freq)
    if not asked:
        return ""
    edge = float(sfreq) / 2 - 1 if sfreq else None
    if edge is not None and asked > edge:
        return f"{num(edge)} Hz ([Filtering] h_freq {num(asked)} Hz is above this recording's Nyquist frequency)"
    return f"{num(asked)} Hz"


def _one_band(high: float, low: str) -> str:
    """The one band older outputs filtered every measure with."""
    if low:
        return f"{num(high)} to {low}" if high > 0 else f"up to {low} (no high-pass)"
    return f"from {num(high)} Hz (no low-pass)" if high > 0 else "no filter"


def drift_words(settings, r) -> str:
    """The drift's cutoff and threshold as the calculation measured it, else why the recording has no drift."""
    why = r.drift_absent()
    if why:
        return why
    d = (r.simple.get("DRIFT") or {}).get("settings") or settings.get("Drift") or {}
    return (f"the slow part below {d.get('freq_max', 'n/a')} Hz ([Drift] freq_max), a channel drifting above its "
            f"type's mean plus {d.get('drift_lvl', 'n/a')} standard deviations ([Drift] drift_lvl)")


#: How the reference's own details are said (its ``details`` keys), the others by their key.
_DETAIL_WORDS = {"iterations": "Robust average: stable after {} iterations", "pairs_from": "Pairs: {} ([EEG] "
                 "bipolar_pairs)"}


def reference_rows(ref: dict, simple: dict) -> list:
    """An EEG recording's reference as facts: the one recorded (eeg.json), the one applied and its details (the
    channels left out of a robust average and why, the bipolar pairs, the electrodes left out or without a position,
    the head model, the unit of the values); [] for MEG or outputs without it."""
    if not ref:
        return []
    rows = [("Recorded reference", recorded_words(ref)),
            ("Reference applied", str(ref.get("description") or ref.get("applied") or "n/a"))]
    rows += _channel_rows(ref) + _detail_rows(ref.get("details") or {})
    if str(ref.get("unit") or "V") != "V":
        rows.append(("Unit of the EEG values", f"µ{ref['unit']} (the reference's {ref['unit']}, scaled as volts are)"))
    return rows + _positions_row(simple)


def _positions_row(simple: dict) -> list:
    """Where the recording's electrode positions came from (the calculation's sentence; [] without it)."""
    block = simple.get("EEG") if isinstance(simple.get("EEG"), dict) else {}
    pos = block.get("positions") or {}
    return [("Electrode positions", str(pos["description"]))] if pos.get("description") else []


def recorded_words(ref: dict) -> str:
    """The reference the dataset states the recording was made against (eeg.json's EEGReference), in words."""
    recorded = str(ref.get("recorded") or "n/a")
    src = ref.get("recorded_from") or "eeg.json"
    return f"{recorded} ({src}, EEGReference)" if recorded != "n/a" else \
        f"not stated by the dataset ({src} has no EEGReference)"


def _channel_rows(ref: dict) -> list:
    """The reference's channels: those left out of a robust average and why, the bipolar pairs, the electrodes left
    out of every quality metric and those without a position (none of them: no row)."""
    rows = []
    if ref.get("excluded"):
        rows.append(("Left out of the reference", "; ".join(f"{n} ({', '.join(why)})" for n, why in
                                                            ref["excluded"].items())))
    if ref.get("pairs"):
        rows.append((f"Bipolar pairs ({len(ref['pairs'])})", ", ".join(ref["pairs"])))
    for key, word in (("left_out", "Electrodes left out of every quality metric"),
                      ("unplaced", "Electrodes without a position")):
        if ref.get(key):
            rows.append((word, ", ".join(map(str, ref[key]))))
    return rows


def _detail_rows(details: dict) -> list:
    """The reference's details in words: the head model's sphere (radius and center in mm), the robust average's
    iterations, where the pairs came from and those lacking; any other by its key."""
    rows = []
    sphere = details.get("sphere_radius_m")
    if sphere is not None:
        center = ", ".join(num(1000 * float(c)) for c in details.get("sphere_center_m") or [])
        how = f"{details.get('sphere', 'fitted to the electrodes')}, radius {num(1000 * float(sphere))} mm" + (
            f", center ({center}) mm" if center else "")
        rows.append(("Head model", f"a sphere {how}"))
    for key, value in details.items():
        if key.startswith("sphere") or value in (None, [], ""):
            continue
        text = ", ".join(map(str, value)) if isinstance(value, list) else str(value)
        rows.append(tuple(_DETAIL_WORDS[key].format(text).split(": ", 1)) if key in _DETAIL_WORDS else
                    (key.replace("_", " ").capitalize(), text))
    return rows


def _noted(notes) -> str:
    """What the calculation noted when it read the recording ("" for nothing)."""
    if not notes:
        return ""
    from meg_qc.report.notes import note_box

    return ("<h4>What the calculation noted when it read the recording</h4><div class='notes'>"
            + note_box(list(dict.fromkeys(notes))) + "</div>")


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


__all__ = ["AboutPages", "drift_words", "filter_rows", "head_pose", "prepared_rows", "reference_rows"]
