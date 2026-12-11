"""GQI 2's family measures of one recording, computed at calculation after
its metrics, from what they computed and from the copies of the recording
initial processing made (before they are removed), and stored beside its
results (``desc-FamilyMeasures``, JSON) with the MEEGqc version and the
settings that computed them, so that GQI 2, of any version or settings, is
scored again in seconds without the metrics (:mod:`meg_qc.calculation.gqi2.scoring`).

Every family of the recording's modality is in the record (head motion is a
MEG family: on EEG it is not applicable): measured, or missing with the
reason (its metric off or failed, no reference, no head localization), never
as if it were perfect. Each channel type the recording has gets its own
values; a family's value pools every channel of the types the recording has
(a type it lacks adds nothing: the plan's answer 14), its time-based families
the time lost on any of them.
"""
from __future__ import annotations

import traceback
from typing import Dict, List, Optional

import numpy as np

from meg_qc.calculation.gqi2 import amplitude, line_noise, physiology, timeline
from meg_qc.calculation.gqi2.definitions import (
    CHANNEL_TYPES, DEFINITION, FAMILIES, MEASURED, MEASURES_VERSION, MISSING, NOT_APPLICABLE, SCORED, UNITS,
)
from meg_qc.calculation.loading import crop_of_file, load_data
from meg_qc.calculation.objects import NONE_OF_THE_TYPES, QC_derivative

#: The record's description, for a reader of the file.
DESCRIPTION = (
    "The family measures GQI 2 is scored from (MEEGqc plan section 9): each family's value in its own unit "
    "(value; the measures its score reads in measures), each channel type's own values (types), or why it is "
    "missing (why). Channels: percent of channels flat (their robust amplitude as recorded, before reference and "
    "filters, the median over the segments of their interquartile range scaled to a standard deviation, below the "
    "floor of what they measure; or their samples repeating the previous one more than half of the time) or "
    "unusually variable (their robust amplitude as analyzed a robust outlier of their type's channels not flat). "
    "Segments: percent of the recording's segments lost to "
    "jumps, stuck or saturated stretches, or many channels unusually variable or flat at once. Line noise: the line "
    "frequency, its harmonics and the environmental frequencies in dB of power above each channel's own "
    "background, per channel and piece of the recording; its typical level (median) and extent (percent of "
    "channel-pieces above the threshold). Cardiac and Ocular: percent of each channel's variance (in the band MNE "
    "finds the events in) its average artifact repeated at every event explains, less the same at random times; "
    "the median channel. Muscle: percent of time in muscle events. Head motion: percent of time the head was "
    "farther than the threshold from where it started. usable: the percent of time and of channels free of every "
    "problem found that costs data (segments lost, muscle events, blinks, head motion beyond the threshold; "
    "channels flat or unusually variable). Values of a family pool every channel of the types the recording "
    "has. Stored so that GQI 2 is scored again without the metrics.")


def _types_of(ini) -> Dict[str, List[str]]:
    """The channel types analyzed that the recording has, with their channels."""
    return {kind: list(ini.channels.get(kind) or []) for kind in CHANNEL_TYPES
            if kind in ini.m_or_g_chosen and ini.channels.get(kind)}


def _missing(why: str) -> dict:
    return {"status": MISSING, "value": None, "why": why}


def _measured(value, **more) -> dict:
    return {"status": MEASURED if value is not None else MISSING, "value": value, **more}


def _original(run):
    """The recording as recorded (no reference, no filter), cropped as analyzed."""
    raw = load_data(run.data_file)[0]
    default = run.all_qc_params["default"]
    tmin = default.get("crop_tmin") or 0
    tmax = default.get("crop_tmax")
    end = raw.times[-1]
    if tmin > 0 or (tmax is not None and tmax < end):
        # An EDF of mixed rates is read now, from whole records (loading.crop_of_file, C3.8).
        raw = crop_of_file(raw, tmin, end if tmax is None or tmax > end else tmax)
    return raw


class _Recording:
    """What the families of one recording are computed from."""

    def __init__(self, run, qc_derivs: dict, qc_simple: dict):
        self.run = run
        self.ini = run.initial
        self.derivs = qc_derivs
        self.simple = qc_simple
        self.settings = run.all_qc_params["GQI2"]["measures"]
        self.types = _types_of(self.ini)
        self.modality = "eeg" if self.ini.meg_system == "EEG" else "meg"
        self.duration_s = 0.0
        self.windows: Dict[str, amplitude.Windows] = {}
        self.lines: Dict[str, dict] = {}

    def runs(self, switch: str) -> bool:
        return self.run.all_qc_params["default"].get(switch) is True

    def working(self, kind: str) -> List[str]:
        """The channels of ``kind`` the Channels family found working (all of
        them before it ran): a broken channel's share of an artifact says
        nothing of the body, and it is counted once, as broken."""
        win = self.windows.get(kind)
        if win is None or win.good is None:
            return self.types[kind]
        return [name for name, good in zip(win.names, win.good) if good]


def _windows(rec: _Recording) -> None:
    """Every type's segments, read from the amplitude copy, with their stuck
    stretches from the recording as recorded."""
    raw = load_data(rec.ini.raw_cropped_filtered_resampled)[0]
    rec.duration_s = raw.n_times / raw.info["sfreq"]
    seconds = rec.settings["segment_length"]
    rec.windows = {kind: amplitude.amplitude_windows(raw, names, seconds) for kind, names in rec.types.items()}
    original = _original(rec.run)
    for kind, win in rec.windows.items():
        win.stuck, win.recorded, win.repeats = amplitude.recorded_windows(original, win.names, seconds,
                                                                          win.n_windows)
        if kind == "grad" and rec.ini.meg_system == "CTF":
            # CTF's axial gradiometers (typed grad by MEEGqc, its header then
            # says T/m) measure a field in tesla.
            win.units = [amplitude.FIELD_UNIT] * len(win.units)


def _channels(rec: _Recording) -> dict:
    """The Channels family's record: every channel of the types pooled."""
    types = {kind: amplitude.channel_family_of_type(win, rec.settings) for kind, win in rec.windows.items()}
    total = sum(t["n_channels"] for t in types.values())
    bad = sum(len(t["flat"]) + len(t["unusually_variable"]) for t in types.values())
    return _measured(round(100.0 * bad / total, 4) if total else None, types=types)


def _segments(rec: _Recording) -> dict:
    """The Segments family's record: the segments lost on any type."""
    why = {kind: amplitude.lost_segments(win, rec.settings) for kind, win in rec.windows.items()}
    n_windows = max((w.n_windows for w in rec.windows.values()), default=0)
    lost = [w["lost"] for w in why.values() if w is not None]
    types = {kind: amplitude.segment_record_of_type(w, n_windows) for kind, w in why.items()}
    seconds = rec.settings["segment_length"]
    union = np.logical_or.reduce(lost) if lost else np.zeros(0, dtype=bool)
    if not union.size:
        return {**_missing("no whole segment, or no working channel"), "types": types, "segment_length_s": seconds}
    return _measured(round(100.0 * float(union.mean()), 4), types=types, segment_length_s=seconds,
                     lost=[int(k) for k in np.flatnonzero(union)])


def _line_targets(rec: _Recording, raw) -> dict:
    """What the Line noise family measures in ``raw`` (the spectral copy):
    the frequencies, the line frequency and where it came from, the cHPI
    frequencies, the highest frequency and the pieces' length."""
    highest = min(float(rec.run.all_qc_params["PSD"]["freq_max"]), raw.info["sfreq"] / 2.0)
    seconds = rec.settings["line_noise_segment_length"]
    chpi = [f for f in (rec.simple.get("CHPI") or {}).get("frequencies", []) if f <= highest - 5.0]
    aperiodic = (rec.simple.get("PSD") or {}).get("PSD_aperiodic") or {}
    first = {kind: next(line_noise.piece_spectra(raw, names, seconds, highest), None)
             for kind, names in rec.types.items()}
    line, source = line_noise.line_frequency(aperiodic.get("line_frequency"), raw.info.get("line_freq"),
                                             {k: v for k, v in first.items() if v is not None})
    return {"line_frequency": line, "line_frequency_from": source, "chpi_frequencies": chpi,
            "frequencies": line_noise.targets(line, rec.settings["environmental_frequencies"], highest, chpi),
            "highest": highest, "piece_length_s": seconds}


def _line_noise(rec: _Recording) -> dict:
    """The Line noise family's record (the spectral copy, piece by piece)."""
    raw = load_data(rec.ini.raw_cropped_filtered)[0]
    found = _line_targets(rec, raw)
    measured, chpi = found["frequencies"], found["chpi_frequencies"]
    if not measured:
        return _missing("no line frequency is known and none stands out of the spectrum")
    threshold, highest = rec.settings["line_noise_threshold_db"], found.pop("highest")
    pooled = []
    for kind, names in rec.types.items():
        lines = line_noise.TypeLines(names)
        for freqs, power in line_noise.piece_spectra(raw, names, found["piece_length_s"], highest):
            lines.add(freqs, power, measured, chpi)
        rec.lines[kind] = lines.record(measured, chpi, threshold, rec.settings["segment_channel_share"])
        pooled.append(lines.values().ravel())
    level, extent = line_noise.level_and_extent(np.concatenate(pooled), threshold)
    return _measured(level, measures={"line_noise": level, "line_noise_extent": extent}, types=rec.lines,
                     other_peaks=line_noise.other_peaks(rec.simple.get("PSD"), measured), **found)


def _artifact_reasons(rec: _Recording, kind: str, reference: Optional[dict]) -> str:
    """Why the ``kind`` (``ECG`` / ``EOG``) family cannot be measured: '' when it can."""
    if not rec.runs(f"run_{kind}"):
        return f"the {kind} measure is off ([GENERAL] {kind} = False)"
    if reference is None or len(reference["events"]) == 0:
        return f"the {kind} measure found no reference events"
    if reference.get("no_blinks"):
        # One rule with the BIDS layout's events file (meg_qc.reference_tables): peaks shown for inspection.
        return "no EOG channel carries blinks: the peaks found on the EOG are not blinks"
    if not physiology.enough(reference["events"]):
        return f"fewer than {physiology.MIN_EVENTS} {kind} reference events"
    return ""


def _physiology(rec: _Recording) -> Dict[str, dict]:
    """The Cardiac and Ocular families' records (the unfiltered copy)."""
    found = {family: (kind, physiology.reference_of(rec.derivs.get(kind), kind))
             for family, kind in (("cardiac", "ECG"), ("ocular", "EOG"))}
    why = {family: _artifact_reasons(rec, kind, ref) for family, (kind, ref) in found.items()}
    out = {family: _missing(why[family]) for family in found if why[family]}
    if len(out) == len(found):
        return out
    raw = _unfiltered(rec)
    for family, (_kind, ref) in found.items():
        if family not in out:
            out[family] = _artifact_family(rec, raw, family, ref)
    return out


def _unfiltered(rec: _Recording):
    """The unfiltered copy (ECG's and EOG's), its analyzed channels read."""
    raw = load_data(rec.ini.raw_cropped)[0]
    have = set(raw.ch_names)
    return raw.pick([n for names in rec.types.values() for n in names if n in have]).load_data()


def _artifact_family(rec: _Recording, raw, family: str, ref: dict) -> dict:
    """One physiological family's record from its reference's events."""
    events = physiology.usable_events(ref, raw.info["sfreq"], raw.n_times, family)
    if not physiology.enough(events):
        return _missing(f"fewer than {physiology.MIN_EVENTS} reference events with a whole window in the data")
    shares = {kind: physiology.type_shares(raw, rec.working(kind), events, family) for kind in rec.types}
    value, types = physiology.family_of_types(shares)
    record = _measured(value, types=types, reference_source=ref["source"],
                       synthetic=physiology.is_synthetic(ref["source"]), n_events=int(len(events)),
                       band_hz=list(physiology.ARTIFACT_BANDS[family]),
                       window_s=list(physiology.ARTIFACT_WINDOWS[family]))
    if family == "ocular":
        record["blink_time_percent"] = physiology.blink_time_percent(ref, len(events), rec.duration_s)
        width = physiology.half_height_width(ref["mean_wave"], ref["mean_wave_times"]) or 0.0
        sfreq = raw.info["sfreq"]
        record["intervals_s"] = [[round(e / sfreq - width / 2, 3), round(e / sfreq + width / 2, 3)] for e in events]
    return record


def _muscle(rec: _Recording) -> dict:
    if not rec.runs("run_Muscle"):
        return _missing("the muscle measure is off ([GENERAL] Muscle = False)")
    record = timeline.muscle_family(rec.derivs.get("High frequency (Muscle) artifacts"),
                                    rec.run.all_qc_params["Muscle"])
    return _measured(record.pop("value"), **record) if record["value"] is not None else _missing(
        "the muscle measure has no z-score trace (it failed or found no channel)")


def _head(rec: _Recording) -> dict:
    if rec.modality == "eeg":
        return {"status": NOT_APPLICABLE, "value": None, "why": "head motion is a MEG family (head localization)"}
    if not rec.runs("run_Head"):
        return _missing("the head motion measure is off ([GENERAL] Head = False)")
    record = timeline.head_family(rec.simple.get("HEAD"), rec.derivs.get("Head movement artifacts"))
    value = record.pop("value")
    if value is None:
        return _missing(record.get("why") or "no head positions")
    return _measured(value, **record)


def _usable(rec: _Recording, families: dict) -> dict:
    """The headline: percent of time and of channels free of every problem
    found that costs data: segments lost, muscle events, blinks, the head
    farther than the threshold; channels flat or unusually variable. Line
    noise is not among them: a notch filter removes it without losing time or
    channels (its family scores it). Without a channel analyzed (C5.1) no
    problem could be found: neither share is known (None), never 100 %."""
    seg = families["segments"]
    intervals = [[[k * seg.get("segment_length_s", 0), (k + 1) * seg.get("segment_length_s", 0)]
                  for k in seg.get("lost", [])]]
    for family in ("muscle", "ocular", "head_motion"):
        intervals.append(families.get(family, {}).get("intervals_s", []))
    bad = [n for t in families["channels"].get("types", {}).values() for n in t["flat"] + t["unusually_variable"]]
    total = sum(len(names) for names in rec.types.values())
    return {"percent_time": timeline.usable_time(rec.duration_s, intervals) if total else None,
            "percent_channels": timeline.usable_channels(total, bad), "n_channels": total,
            "duration_s": round(rec.duration_s, 3)}


def _with_measures(families: dict) -> dict:
    """Each family with the measures its score reads (``measures``) and its unit."""
    for family, record in families.items():
        record.setdefault("measures", {m: record.get("value") for m in SCORED[family]})
        record["unit"] = UNITS[SCORED[family][0]]
    return families


def _families(rec: _Recording) -> dict:
    """Every family's record. When no channel type is analyzed (the recording
    has none of the types ``[GENERAL] ch_types`` names, C5.1), every family of
    channels is missing and says so (Line noise found no array to pool and
    failed the whole record; the Channels family was missing without a
    reason); Head motion reads no channel of them."""
    if not rec.types:
        why = f"the recording has {NONE_OF_THE_TYPES}"
        return {**{family: _missing(why) for family in FAMILIES}, "head_motion": _head(rec)}
    return {"channels": _channels(rec), "segments": _segments(rec), "line_noise": _line_noise(rec),
            **_physiology(rec), "muscle": _muscle(rec), "head_motion": _head(rec)}


def family_measures(run, qc_derivs: dict, qc_simple: dict) -> dict:
    """The record of one recording's family measures (see the module)."""
    import meg_qc
    rec = _Recording(run, qc_derivs, qc_simple)
    _windows(rec)
    families = _families(rec)
    families = _with_measures({f: families[f] for f in FAMILIES})
    return {"description": DESCRIPTION, "meegqc_version": meg_qc.__version__,
            "measures_version": MEASURES_VERSION, "modality": rec.modality, "channel_types": list(rec.types),
            "definition": list(DEFINITION[rec.modality]), "duration_s": round(rec.duration_s, 3),
            "settings": _settings_record(rec), "families": families, "usable": _usable(rec, families)}


def _settings_record(rec: _Recording) -> dict:
    out = {k: (list(v) if isinstance(v, tuple) else v) for k, v in rec.settings.items()}
    out["threshold_muscle"] = rec.run.all_qc_params["Muscle"]["threshold_muscle"][0]
    out["displacement_threshold_mm"] = (rec.run.all_qc_params.get("Head") or {}).get("displacement_threshold_mm")
    return out


def failed_record(run, error: BaseException) -> dict:
    """The record of a recording whose family measures could not be
    computed: every family missing, with the error said."""
    import meg_qc
    meg = getattr(run.initial, "meg_system", "") != "EEG"
    why = f"the family measures could not be computed ({type(error).__name__}: {error})"
    families = {f: (_missing(why) if f in DEFINITION["meg" if meg else "eeg"] else
                    {"status": NOT_APPLICABLE, "value": None, "why": "head motion is a MEG family"})
                for f in FAMILIES}
    return {"description": DESCRIPTION, "meegqc_version": meg_qc.__version__,
            "measures_version": MEASURES_VERSION, "modality": "meg" if meg else "eeg",
            "families": _with_measures(families), "usable": {}, "error": "".join(
                traceback.format_exception_only(type(error), error)).strip()}


def family_measures_derivs(run, qc_derivs: dict, qc_simple: dict) -> list:
    """GQI 2's family measures of the recording ``run`` computes, timed as
    the stage ``family_measures``, as the derivative written beside its
    results (``FamilyMeasures``). A failure never fails the recording: its
    record says every family is missing and why, and the log says it."""
    with run.timer.stage("family_measures"):
        try:
            record = family_measures(run, qc_derivs, qc_simple)
        except Exception as exc:       # one recording's measures never stop its results
            print(f"___MEGqc___: GQI 2's family measures could not be computed: {type(exc).__name__}: {exc}")
            print(traceback.format_exc())
            record = failed_record(run, exc)
    return [QC_derivative(record, "FamilyMeasures", "json")]
