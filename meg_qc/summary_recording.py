"""A recording's summaries (roadmap 2.3, MEEGQC_NEXT_ROUND_PLAN section 13):
what each of its summary files holds.

* ``desc-ChannelSummary`` (:func:`channel_summary`): one row per channel,
  what the reports draw per channel;
* ``desc-EpochSummary`` (:func:`epoch_summary`): one row per channel type
  and epoch, the quantiles over channels and how many channels each epoch
  flagged;
* ``desc-MuscleProfile`` (:func:`muscle_profile`): one row per second;
* ``desc-PSDProfile`` (:func:`psd_profile`): one row per channel type and
  frequency;
* ``desc-Summary`` (JSON, :data:`SUMMARY_KEYS`): the recording's scalars
  (:func:`summary_content`; :func:`meg_qc.summaries.recording_summary` adds
  the measures GQI 1 scores and GQI 2's family measures).

Part of the summaries (:mod:`meg_qc.summaries`, which writes them).
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import meg_qc
from meg_qc.outputs import Found, read
from meg_qc.outputs.columns import names as column_names
from meg_qc.plotting.reference_sources import first_row
from meg_qc.summary_records import MuscleSeconds, RecordingTables, RunRecord, condition_of, read_table
from meg_qc.summary_tables import PROFILE_FIELDS, na, safe_dict, table
from meg_qc.summary_values import RECORDING_SCALARS, TYPE_SCALARS, TypeValues, mains_peak_ratio
from meg_qc.systems import display_unit

#: The keys of a recording's Summary (JSON).
SUMMARY_KEYS: Dict[str, str] = {
    "recording": "The recording's name: its entities, as its outputs are named.",
    "modality": "meg or eeg.",
    "system": "The system the recording was made with, as the recording states it (Vectorview, TRIUX, CTF 275, "
              "EEG, ...; meg_qc.systems), as its tables name it; null when they name none (outputs of an earlier "
              "MEEGqc hold its names: TRIUX, CTF, EEG, OTHER). It decides the units of axial gradiometers (fT).",
    "entities": "The recording's BIDS entities, labels as in the raw name.",
    "condition_label": "What the dataset report groups it by: its task, or \"all recordings\".",
    "meegqc_version": "MEEGqc version that computed the metrics (for outputs of earlier versions: "
                      "the version their profile manifest names; null when not recorded).",
    "settings_sha256": "SHA-256 of the settings snapshot (config/desc-UsedSettings...) the metrics "
                       "were computed with (null when not known).",
    "summarized_by": "MEEGqc version that wrote this summary.",
    "summary_format": "The form of the summaries (SUMMARY_FORMAT): summaries of another form are made again.",
    "simple_metrics_sha256": "SHA-256 of the SimpleMetrics file the summary was made with: a "
                             "recording computed again gets a new one, so its summaries are made again.",
    "duration_s": "Seconds of signal the muscle z-scores cover (null: no muscle metric).",
    "channel_types": "Per channel type: units, channels, epochs, the metrics with values of it, and "
                     "the values the dataset reports derive (the DatasetRecordings columns of that type).",
    "recording_values": "The recording's own values (ECG/EOG reference sources, plugins, head motion).",
    "ecg": "The ECG reference: channel, source, events found and their rate per minute.",
    "eog": "The EOG reference: channel, source, events found and their rate per minute.",
    "muscle": "The channel type the muscle z-scores were computed on, seconds scored, events found.",
    "digitization": "What the Digitization table holds, counted: per kind (landmarks, head_coils, head_shape, "
                    "electrodes, sensors) the rows and how many came from each source (recording, dataset, "
                    "template), the frames and whether the device-to-head transform is there; null when the "
                    "recording has no table (computed by an earlier MEEGqc).",
    "gqi_measures": "What the Global Quality Index scores, before its grading (GQI_metrics), with the "
                    "correlation_threshold its ECG and EOG percents count channels above.",
    "gqi2_measures": "GQI 2's family measures (the recording's desc-FamilyMeasures record without its lists: each "
                     "family's status, value, why, unit, scored measures and per-type values, the usable time and "
                     "channels, the versions and settings that computed them) and the record's SHA-256 "
                     "(family_measures_sha256); null when the recording has none (computed before GQI 2). GQI 2's "
                     "scores are not here: they belong to a GQI attempt (meg_qc.summary_gqi2).",
}


#: The form of the summaries this version writes (``summary_format`` of
#: every Summary and dataset index): summaries of another form are made
#: again (:func:`dataset_stale`). 2: each channel type's metrics and the PSD
#: profile; summaries without the key (MEEGqc's first) are of form 1. 3: the
#: system, axial gradiometers in fT, the correlation threshold, the aperiodic
#: fit and the digitization. 4: GQI 2's family measures (``gqi2_measures``,
#: and the ``gqi2_*`` columns of DatasetRecordings).
SUMMARY_FORMAT = 4


#: The metrics a channel type can have values of, as a Summary names them,
#: in this order (the dataset reports' modules STD, PTP, PSD, ECG, EOG, Muscle).
METRICS = ("std", "ptp", "psd", "ecg", "eog", "muscle")


def sha256_of(found: Optional[Found]) -> Optional[str]:
    """The SHA-256 of a file's bytes (hex); None for no file."""
    if found is None:
        return None
    digest = hashlib.sha256()
    try:
        with open(found.path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# The tables
# --------------------------------------------------------------------------- #
#: The rows the STD and PtP metrics add under the channels of a flag table
#: (``number noisy channels``, ``% noisy channels``, ``noisy < 70.0 perc``).
_FLAG_SUMMARY_ROWS = ("number ", "% ", "noisy < ", "flat < ")


def flag_tables(record: RunRecord, ch_type: str) -> Dict[str, Tuple[Dict[str, float], List[float]]]:
    """For each flag (``std_noisy``, ``std_flat``, ``ptp_noisy``,
    ``ptp_flat``) of a channel type: each channel's percent of flagged
    epochs, and each epoch's percent of flagged channels as the metric
    computed it (the table's ``% ... channels`` row)."""
    out = {}
    label = ch_type.capitalize()
    for prefix, metric in (("std", "STD"), ("ptp", "PtP")):
        for flag, kind in (("noisy", "Noisy"), ("flat", "Flat")):
            percents = _flag_percents(record.found.get(f"{kind}EpochsOn{metric}Base{label}"), flag)
            if percents is not None:
                out[f"{prefix}_{flag}"] = percents
    return out


def _flag_percents(found: Optional[Found], flag: str) -> Optional[Tuple[Dict[str, float], List[float]]]:
    """One flag table's percents (:func:`flag_tables`); None without the
    table, when it cannot be read, or without epochs."""
    if found is None:
        return None
    try:
        df = read(found, verbatim=True)
    except Exception:
        return None
    epochs = sorted((c for c in df.columns[1:] if str(c).isdigit()), key=int)
    if not epochs:
        return None
    names = df.iloc[:, 0].astype(str).to_numpy()
    cells = np.char.strip(df[epochs].to_numpy(dtype=str))
    percent = names == f"% {flag} channels"
    per_epoch = ([float(v) if v else float("nan") for v in cells[percent][0]]
                 if percent.any() else [])
    # The channels' rows: not the metric's rows under them, and only
    # True or False in every epoch.
    channel = np.array([not n.startswith(_FLAG_SUMMARY_ROWS) for n in names], dtype=bool)
    channel &= np.isin(cells, ("True", "False")).all(axis=1)
    flagged = (cells[channel] == "True").sum(axis=1)
    per_channel = dict(zip(names[channel].tolist(), (100.0 * flagged / len(epochs)).tolist()))
    return per_channel, per_epoch


def _onsets(record: RunRecord) -> List[float]:
    found = record.files.get("EventSummary")
    if found is None:
        return []
    try:
        content = read(found)
    except Exception:
        return []
    onsets = content.get("epoch_onset_times_s") if isinstance(content, dict) else None
    return [float(t) for t in onsets] if isinstance(onsets, list) else []


def _layouts_by_name(tables: RecordingTables, ch_type: str) -> Dict[str, Tuple[float, float, float, str]]:
    """Each channel's position and lobe, from the first table that places it."""
    out: Dict[str, Tuple[float, float, float, str]] = {}
    for desc in ("STDs", "PtPsManual", "PSDs", "ECGs", "EOGs"):
        layout = tables.layout_cache.get(desc, {}).get(ch_type)
        if layout is None:
            continue
        for i, name in enumerate(layout.names):
            if name in out:
                continue
            z = float(layout.z[i]) if layout.z is not None else float("nan")
            lobe = layout.lobes[i] if layout.lobes is not None else ""
            out[name] = (float(layout.x[i]), float(layout.y[i]), z, lobe)
    return out


def channel_summary(record: RunRecord, tables: RecordingTables, values: Dict[str, TypeValues],
                    flags: Dict[str, dict]) -> Optional[pd.DataFrame]:
    """The ChannelSummary table: one row per channel, in the order the
    recording's tables list them (STD first), for each channel type
    (``flags``: :func:`flag_tables` of each type)."""
    rows: List[Dict[str, object]] = []
    simple = simple_metrics(record)
    for ch_type, v in values.items():
        units = display_unit(ch_type, tables.system, simple)
        rows += _channel_rows(tables, ch_type, v, flags[ch_type], units)
    if not rows:
        return None
    return table(rows, column_names("channel_summary"))


def _channel_rows(tables: RecordingTables, ch_type: str, v: TypeValues, flags: dict,
                  units: str) -> List[Dict[str, object]]:
    """The ChannelSummary rows of one channel type (``flags``: its
    :func:`flag_tables`), with each channel's place and lobe."""
    order, cells = _channel_cells(tables, ch_type, v)
    if not order:
        return []
    for flag, (per_channel, _per_epoch) in flags.items():
        for name in order:
            if name in per_channel:
                cells[name][f"{flag}_epochs_percent"] = per_channel[name]
    where = _layouts_by_name(tables, ch_type)
    rows = []
    for name in order:
        x, y, z, lobe = where.get(name, (None, None, None, None))
        rows.append({"name": name, "type": ch_type, "lobe": lobe or None, "x": x, "y": y, "z": z,
                     "units": units, **cells[name]})
    return rows


def _channel_cells(tables: RecordingTables, ch_type: str,
                   v: TypeValues) -> Tuple[List[str], Dict[str, Dict[str, object]]]:
    """Each channel's values of one channel type, by its name, and the
    channels in the order the recording's tables list them (STD first)."""
    order: List[str] = []
    cells: Dict[str, Dict[str, object]] = defaultdict(dict)

    def put(names, **columns):
        for i, name in enumerate(names):
            if name not in cells:
                order.append(name)
            for column, array in columns.items():
                if array is not None and i < len(array):
                    cells[name][column] = array[i]

    if v.std is not None:
        put(v.std.names, std_median=v.std.per_channel, std_mean=v.std.mean, std_q95=v.std.upper)
    if v.ptp is not None:
        put(v.ptp.names, ptp_q95=v.ptp.per_channel, ptp_mean=v.ptp.mean, ptp_q99=v.ptp.upper)
    if v.psd is not None:
        put(v.psd.names, mains_ratio=v.psd.mains, mains_harmonics_ratio=v.psd.harmonics,
            mains_peak_ratio=mains_peak_ratio(v.psd.matrix, v.psd.freqs))
    if v.ecg is not None:
        put(tables.ecg_names.get(ch_type, []), ecg_abs_r=v.ecg)
    if v.eog is not None:
        put(tables.eog_names.get(ch_type, []), eog_abs_r=v.eog)
    names, exponents, r2 = tables.aperiodic.get(ch_type, ([], None, None))
    put(names, aperiodic_exponent=exponents, aperiodic_r_squared=r2)
    return order, cells


def epoch_summary(record: RunRecord, values: Dict[str, TypeValues],
                  flags: Dict[str, dict], system: Optional[str] = None) -> Optional[pd.DataFrame]:
    """The EpochSummary table: one row per channel type and epoch (amplitudes
    in the display units of the recording's ``system``)."""
    onsets = _onsets(record)
    rows: List[Dict[str, object]] = []
    simple = simple_metrics(record)
    for ch_type, v in values.items():
        if v.std is None and v.ptp is None:
            continue
        units = display_unit(ch_type, system, simple)
        n_epochs = max((a.matrix.shape[1] for a in (v.std, v.ptp) if a is not None), default=0)
        whole = _not_epoched(record, v)
        rows += [_epoch_row(v, flags[ch_type], e, whole, onsets, units) for e in range(n_epochs)]
    if not rows:
        return None
    return table(rows, column_names("epoch_summary"))


def _epoch_row(v: TypeValues, flags: dict, e: int, whole: bool, onsets: List[float],
               units: str) -> Dict[str, object]:
    """The EpochSummary row of epoch ``e`` of one channel type (``whole``: the
    recording was not epoched, its one row is the whole recording)."""
    row: Dict[str, object] = {"epoch": None if whole else e, "type": v.ch_type, "units": units,
                              "onset": onsets[e] if (not whole and e < len(onsets)) else None}
    for prefix, a in (("std", v.std), ("ptp", v.ptp)):
        if a is None or e >= a.matrix.shape[1]:
            continue
        for name in PROFILE_FIELDS:
            row[f"{prefix}_{name}"] = a.profile[name][e]
    for flag, (_per_channel, per_epoch) in flags.items():
        if e < len(per_epoch):
            row[f"{flag}_channels_percent"] = per_epoch[e]
    return row


def _not_epoched(record: RunRecord, v: TypeValues) -> bool:
    """True when the STD/PtP matrix is the tables' whole-recording column
    (the recording was not epoched)."""
    for desc, prefix, a in (("STDs", "STD epoch_", v.std), ("PtPsManual", "PtP epoch_", v.ptp)):
        if a is None or desc not in record.found:
            continue
        try:
            header = read(record.found[desc], rows=0)
        except Exception:
            continue
        return not any(str(c).startswith(prefix) for c in header.columns)
    return False


def muscle_profile(tables: RecordingTables) -> Optional[pd.DataFrame]:
    """The MuscleProfile table: one row per second."""
    seconds = tables.muscle_seconds
    if seconds is None or seconds.maxima.size == 0:
        return None
    rows = [{"second": seconds.first + i, "type": seconds.ch_type, "zscore_max": value}
            for i, value in enumerate(seconds.maxima)]
    return table(rows, column_names("muscle_profile"))


def psd_profile(values: Dict[str, TypeValues]) -> Optional[pd.DataFrame]:
    """The PSDProfile table: per channel type and frequency, the quantiles
    over channels the dataset reports' PSD profiles draw
    (:func:`profile_quantiles` of the PSDs table)."""
    rows = []
    for ch_type, v in values.items():
        if v.psd is None:
            continue
        for i, frequency in enumerate(v.psd.freqs):
            rows.append({"type": ch_type, "frequency": frequency,
                         **{name: v.psd.profile[name][i] for name in PROFILE_FIELDS}})
    if not rows:
        return None
    return table(rows, column_names("psd_profile"))


# --------------------------------------------------------------------------- #
# The Summary (JSON)
# --------------------------------------------------------------------------- #
def metrics_of(v: TypeValues) -> List[str]:
    """The metrics (:data:`METRICS`) with values of one channel type of a
    recording: what the dataset reports count as present for it."""
    parts = (v.std, v.ptp, v.psd, v.ecg, v.eog, v.muscle)
    return [name for name, part in zip(METRICS, parts) if part is not None]


def simple_metrics(record: RunRecord) -> dict:
    found = record.files.get("SimpleMetrics")
    if found is None:
        return {}
    try:
        content = read(found)
    except Exception:
        return {}
    return content if isinstance(content, dict) else {}


def _reference_block(found: Optional[Found]) -> Dict[str, object]:
    """The recording's own ECG or EOG reference: its channel, source and events."""
    if found is None:
        return {}
    row = first_row(found)

    def number(column):
        try:
            value = float(row.get(column, ""))
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    return {
        "channel": row.get("channel_label", "") or None,
        "signal_source": row.get("signal_source", "") or row.get("recorded_or_reconstructed", "") or None,
        "signal_source_label": row.get("signal_source_label", "") or None,
        "n_events": number("n_events"),
        "events_rate_per_min": number("events_rate_per_min"),
    }


#: The values of a channel type's aperiodic fit a Summary keeps (from the
#: SimpleMetrics block ``PSD.PSD_aperiodic``), with the Summary's names.
APERIODIC_VALUES = (("exponent", "aperiodic_exponent"), ("offset", "aperiodic_offset"),
                    ("r_squared", "aperiodic_r_squared"), ("exponent_median", "aperiodic_exponent_median"),
                    ("exponent_q25", "aperiodic_exponent_q25"), ("exponent_q75", "aperiodic_exponent_q75"),
                    ("poor_fits", "aperiodic_poor_fits"), ("channels_fitted", "aperiodic_channels_fitted"))


def aperiodic_values(simple: dict, ch_type: str) -> Dict[str, object]:
    """A channel type's aperiodic fit as a Summary keeps it (``aperiodic_*``),
    from a recording's SimpleMetrics content; empty when the PSD fitted none
    for the type (outputs of an earlier MEEGqc: absent)."""
    block = safe_dict(safe_dict(simple.get("PSD")).get("PSD_aperiodic"))
    values = safe_dict(block.get(ch_type))
    if not values:
        return {}
    out: Dict[str, object] = {name: na(values.get(key)) for key, name in APERIODIC_VALUES}
    out["aperiodic_method"] = block.get("method")
    out["aperiodic_fit_low_hz"] = na(block.get("fit_low_hz"))
    out["aperiodic_fit_high_hz"] = na(block.get("fit_high_hz"))
    return out


#: The kinds of row of a Digitization table a Summary counts, by their names there.
_DIGITIZATION_PARTS = (("landmark", "landmarks"), ("head_coil", "head_coils"), ("head_shape", "head_shape"),
                       ("electrode", "electrodes"), ("sensor", "sensors"))


def digitization_counts(found: Optional[Found]) -> Optional[Dict[str, object]]:
    """What a recording's Digitization table holds, counted: per kind of row
    its count and how many came from each source (recording, dataset,
    template), the frames, and whether it has the device-to-head transform;
    None without the table (outputs of an earlier MEEGqc)."""
    if found is None:
        return None
    df = read_table(found)
    if df is None or "kind" not in df.columns:
        return None
    out: Dict[str, object] = {"frames": sorted(set(df["frame"].dropna().astype(str))) if "frame" in df else []}
    for kind, name in _DIGITIZATION_PARTS:
        part = df[df["kind"].astype(str) == kind]
        sources = part["source"].astype(str).value_counts() if "source" in part else pd.Series(dtype=int)
        out[name] = {"count": int(len(part)), **{str(k): int(v) for k, v in sorted(sources.items())}}
    out["device_to_head"] = bool((df["kind"].astype(str) == "device").any())
    return out


def summary_content(record: RunRecord, tables: RecordingTables, values: Dict[str, TypeValues],
                    shared: Dict[str, object], provenance, simple: dict) -> dict:
    """A recording's Summary (JSON) but the measures the GQI scores, which
    :func:`meg_qc.summaries.recording_summary` adds last: its scalars
    (:data:`SUMMARY_KEYS`). ``shared``: :func:`meg_qc.summary_values.shared_values`
    of it; ``provenance``: what computed it (:class:`meg_qc.summaries.Provenance`);
    ``simple``: its SimpleMetrics content (:func:`simple_metrics`)."""
    recording = record.recording
    seconds = tables.muscle_seconds
    return {
        "recording": recording.stem,
        "modality": recording.modality,
        "system": tables.system,
        "entities": dict(recording.entities),
        "condition_label": condition_of(record.meta),
        "meegqc_version": provenance.meegqc_version,
        "settings_sha256": provenance.settings_sha256,
        "summarized_by": meg_qc.__version__,
        "summary_format": SUMMARY_FORMAT,
        "simple_metrics_sha256": sha256_of(record.files.get("SimpleMetrics")),
        "duration_s": na(seconds.duration) if seconds is not None else None,
        "channel_types": {ch_type: _type_block(ch_type, v, tables, simple) for ch_type, v in values.items()},
        "recording_values": {name: na(shared.get(name)) for name in RECORDING_SCALARS},
        "ecg": _reference_block(record.found.get("ECGchannel")),
        "eog": _reference_block(record.found.get("EOGchannel")),
        "muscle": _muscle_block(seconds, simple),
        "digitization": digitization_counts(record.found.get("Digitization")),
    }


def _type_block(ch_type: str, v: TypeValues, tables: RecordingTables, simple: dict) -> Dict[str, object]:
    """A channel type's block of a Summary: its units, channels, epochs, the
    metrics with values of it and the values the dataset reports derive."""
    units = display_unit(ch_type, tables.system, simple)
    n_channels = max((len(names) for names in (
        v.std.names if v.std is not None else [], v.ptp.names if v.ptp is not None else [],
        v.psd.names if v.psd is not None else [], tables.ecg_names.get(ch_type, []),
        tables.eog_names.get(ch_type, []))), default=0)
    return {
        "units": units,
        "n_channels": n_channels,
        "std_n_epochs": int(v.std.matrix.shape[1]) if v.std is not None else None,
        "ptp_n_epochs": int(v.ptp.matrix.shape[1]) if v.ptp is not None else None,
        "metrics": metrics_of(v),
        **{name: na(getattr(v.row, name)) for name in TYPE_SCALARS},
        **aperiodic_values(simple, ch_type),
    }


def _muscle_block(seconds: Optional[MuscleSeconds], simple: dict) -> Dict[str, object]:
    """A Summary's muscle block: the channel type scored, the seconds and the
    events found."""
    muscle = safe_dict(simple.get("MUSCLE"))
    return {
        "channel_type": seconds.ch_type if seconds is not None else None,
        "seconds": int(seconds.maxima.size) if seconds is not None else None,
        "n_events": na(safe_dict(muscle.get("zscore_thresholds")).get("number_muscle_events")),
    }
