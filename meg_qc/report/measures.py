"""What the calculation measured, in the forms the subject report's figures take (M3.3): the amplitudes (STD and
PtP) with their flags, the drift (its slow part, since 3.3c2n), the spectra, the aperiodic fits, the ECG and EOG
references and the channels' correlation with them; and :class:`MeasureReading`, the part of :class:`meg_qc.report.reading.RecordingData` that reads them
from a recording's files, each table once, in the display units every report uses
(:func:`meg_qc.summaries.amplitude_scale_unit`: fT, fT/cm, µV)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Found, read

#: The kinds of the per-type epoch flag tables, by measure.
EPOCH_FLAGS = {"std": ("std_noisy_epochs", "std_flat_epochs"), "ptp": ("ptp_noisy_epochs", "ptp_flat_epochs")}
#: The SimpleMetrics blocks and sections of the amplitude measures.
AMPLITUDE_BLOCKS = {"std": ("STD", "STD_all_time_series", "STD_epoch", "STD"),
                    "ptp": ("PTP_MANUAL", "ptp_manual_all", "ptp_manual_epoch", "PtP")}
#: The table kind and value columns of the amplitude measures.
AMPLITUDE_TABLES = {"std": ("std_per_channel", "STD all", "STD epoch_"),
                    "ptp": ("ptp_per_channel", "PtP all", "PtP epoch_")}


def _num(value) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out


def _text(value) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return ""
    return str(value).strip()


@dataclass
class Amplitude:
    """One amplitude measure (STD or PtP) of one channel type of a recording."""

    measure: str                     # "std" or "ptp"
    ch_type: str
    unit: str
    names: List[str]
    values: np.ndarray               # over the recording, display unit
    matrix: Optional[np.ndarray]     # channels x epochs, display unit; None when not epoched
    epochs: List[int]
    noisy: List[str]
    flat: List[str]
    std_lvl: float
    epoch_params: Dict[str, float]
    noisy_cells: Optional[np.ndarray]  # channels x epochs bool, the names' order
    flat_cells: Optional[np.ndarray]
    flagged_epochs: List[int]
    noisy_epochs: List[int]
    flat_epochs: List[int]


@dataclass
class Drift:
    """The drift of one channel type of a recording (``meg_qc.calculation.metrics.drift_meg_qc``): each channel's drift
    size (the standard deviation of its slow part), range and trend (per minute) and the slow part over time, in the
    display unit, the drifting channels and the threshold (the type's mean plus ``drift_lvl`` standard deviations;
    NaN when not stored), the median drift and the settings it was measured with."""

    ch_type: str
    unit: str
    names: List[str]
    size: np.ndarray
    range: np.ndarray
    trend: np.ndarray
    times: np.ndarray                # s from the start of the analyzed recording
    traces: np.ndarray               # channels x times
    drifting: List[str]
    threshold: float
    drift_lvl: float
    median: float
    settings: Dict[str, object]


@dataclass
class Spectra:
    """The amplitude spectra of one channel type."""

    ch_type: str
    unit: str                        # the amplitude's unit; the spectrum's is unit/√Hz
    names: List[str]
    freqs: np.ndarray
    asd: np.ndarray                  # channels x frequencies, unit/√Hz
    noise: Optional[pd.DataFrame]    # frequency, amplitude, share of the total, total
    waves: Optional[dict]            # bands, absolute (unit/√Hz x Hz), relative (shares), total


@dataclass
class Aperiodic:
    """The aperiodic slope of one channel type."""

    ch_type: str
    names: List[str]
    exponent: np.ndarray
    offset: np.ndarray
    r_squared: np.ndarray
    method: str
    fit_low: float
    fit_high: float
    summary: Dict[str, object]       # SimpleMetrics' PSD_aperiodic block for the type
    block: Dict[str, object]         # the whole block (settings, method, line frequency ...)


@dataclass
class Reference:
    """An ECG or EOG reference: the calculation's own (``source`` "") or a plugin's."""

    kind: str                        # "ecg" or "eog"
    source: str
    channel: str
    fs: float
    signal: np.ndarray
    events: np.ndarray               # sample indexes
    wave_time: np.ndarray
    wave: np.ndarray
    wave_shifted: Optional[np.ndarray]
    info: Dict[str, str]             # the first row's other columns


@dataclass
class Correlated:
    """The channels' mean heartbeat or blink and their scores, one channel type."""

    kind: str
    ch_type: str
    unit: str
    names: List[str]
    areas: List[str]
    corr: np.ndarray
    pval: np.ndarray
    amp_ratio: np.ndarray
    similarity: np.ndarray
    time: np.ndarray
    waves: np.ndarray                # channels x time, smoothed, display unit


class MeasureReading:
    """The measures of a recording (a part of :class:`meg_qc.report.reading.RecordingData`, which gives it
    ``one``, ``all``, ``table``, ``unit``, ``simple``, ``notes`` and ``__dict__`` for its caches)."""

    # -- amplitude --------------------------------------------------------------------------------------------
    def amplitude(self, measure: str, ch_type: str) -> Optional[Amplitude]:
        cache = self.__dict__.setdefault("cache_amplitude", {})
        if (measure, ch_type) not in cache:
            cache[(measure, ch_type)] = self._amplitude(measure, ch_type)
        return cache[(measure, ch_type)]

    def _amp_table(self, measure: str) -> Optional[pd.DataFrame]:
        cache = self.__dict__.setdefault("cache_amp_tables", {})
        if measure not in cache:
            cache[measure] = self.table(AMPLITUDE_TABLES[measure][0])
        return cache[measure]

    def _amplitude(self, measure: str, ch_type: str) -> Optional[Amplitude]:
        _kind, col_all, col_ep = AMPLITUDE_TABLES[measure]
        rows = _rows_of(self._amp_table(measure), "Type", ch_type)
        if rows is None or col_all not in rows:
            return None
        factor, unit = self.unit(ch_type)
        names = rows["Name"].astype(str).tolist()
        values = pd.to_numeric(rows[col_all], errors="coerce").to_numpy(float) * factor
        ep_cols, epochs = _epoch_columns(rows, col_ep)
        matrix = rows[ep_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float) * factor if ep_cols else None
        block, sec_all, sec_ep, _short = AMPLITUDE_BLOCKS[measure]
        sm = self._simple_of(block, sec_all, ch_type)
        ep = self._simple_of(block, sec_ep, ch_type)
        noisy_cells, flat_cells = self._flag_cells(measure, ch_type, names, epochs)
        noisy_epochs, flat_epochs = _flagged(ep, "epoch_too_noisy"), _flagged(ep, "epoch_too_flat")
        params = {k: _num(ep.get(k)) for k in ("allow_percent_noisy_flat_epochs", "noisy_channel_multiplier",
                                               "flat_multiplier")}
        return Amplitude(measure, ch_type, unit, names, values, matrix, epochs, *_flagged_channels(sm),
                         _num(sm.get("std_lvl", sm.get("ptp_lvl"))) if sm else float("nan"), params,
                         noisy_cells, flat_cells, sorted(set(noisy_epochs) | set(flat_epochs)), noisy_epochs,
                         flat_epochs)

    def _simple_of(self, block: str, section: str, ch_type: str) -> Dict:
        """A channel type's entry of a section of the recording's simple metrics ({} when it has none)."""
        return ((self.simple.get(block) or {}).get(section) or {}).get(ch_type) or {}

    def _flag_cells(self, measure: str, ch_type: str, names: Sequence[str], epochs: Sequence[int]):
        """The noisy and the flat channel-by-epoch flags of a measure (None, None without epochs)."""
        if not epochs:
            return None, None
        return (self._epoch_cells(EPOCH_FLAGS[measure][0], ch_type, names, epochs),
                self._epoch_cells(EPOCH_FLAGS[measure][1], ch_type, names, epochs))

    def _epoch_cells(self, kind: str, ch_type: str, names: Sequence[str], epochs: Sequence[int]):
        found = self.one(kind, ch={"mag": "Mag", "grad": "Grad", "eeg": "Eeg"}[ch_type])
        if found is None:
            return None
        try:
            df = read(found, verbatim=True)
        except Exception:
            return None
        # The channels' rows (the metric's summary rows under them are not channels), by name.
        first = df.iloc[:, 0].astype(str)
        df = df[~first.str.startswith(("number ", "% ", "noisy < ", "flat < "))]
        df = df.drop_duplicates(subset=df.columns[0], keep="first").set_index(df.columns[0])
        wanted = set(epochs)
        cols = sorted((c for c in df.columns if str(c).isdigit() and int(c) in wanted), key=int)
        sub = df.reindex(list(names))[cols]
        return (sub.fillna("").astype(str).apply(lambda s: s.str.strip()) == "True").to_numpy(bool)

    # -- drift ------------------------------------------------------------------------------------------------
    @cached_property
    def _drift_table(self) -> Optional[pd.DataFrame]:
        return self.table("drift_per_channel")

    def drift(self, ch_type: str):
        """The :class:`Drift` of ``ch_type`` (:func:`drift_of`; None when the recording's outputs hold none of it:
        1.2.0's, Drift off, a recording too short for it)."""
        rows = _rows_of(self._drift_table, "Type", ch_type)
        if rows is None or "Drift" not in rows:
            return None
        return drift_of(rows, self.simple, ch_type, *self.unit(ch_type))

    def drift_absent(self) -> str:
        """Why the recording has no drift, in a sentence ("" when it has: :func:`drift_reason`)."""
        if self._drift_table is not None:
            return ""
        return drift_reason(self.simple, " ".join(self.notes("DRIFT")))

    # -- spectra -----------------------------------------------------------------------------------------------
    @cached_property
    def _psd_table(self) -> Optional[pd.DataFrame]:
        return self.table("psd_per_channel")

    def spectra(self, ch_type: str) -> Optional[Spectra]:
        df = self._psd_table
        if df is None or "Type" not in df:
            return None
        rows = df[df["Type"].astype(str) == ch_type]
        cols = [c for c in rows.columns if str(c).startswith("PSD_Hz_")]
        if rows.empty or not cols:
            return None
        factor, unit = self.unit(ch_type)
        freqs = np.array([float(str(c)[7:]) for c in cols])
        asd = rows[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float) * factor
        ch = {"mag": "Mag", "grad": "Grad", "eeg": "Eeg"}[ch_type]
        noise = _noise_table(self.table("psd_noise", ch=ch), factor)
        waves = _band_amplitudes(_read_or_none(self.one("psd_waves", ch=ch)), ch_type, factor)
        return Spectra(ch_type, unit, rows["Name"].astype(str).tolist(), freqs, asd, noise, waves)

    def mains_ratio(self, ch_type: str) -> Optional[Tuple[List[str], np.ndarray]]:
        """Each channel's mains ratio of ``ch_type`` (:func:`mains_ratio`)."""
        return mains_ratio(self._psd_table, ch_type)

    def aperiodic(self, ch_type: str) -> Optional[Aperiodic]:
        df = self.__dict__.get("cache_aperiodic_table")
        if df is None:
            df = self.table("psd_aperiodic")
            self.__dict__["cache_aperiodic_table"] = df if df is not None else pd.DataFrame()
        if df is None or df.empty or "type" not in df:
            return None
        rows = df[df["type"].astype(str) == ch_type]
        if rows.empty:
            return None
        block = ((self.simple.get("PSD") or {}).get("PSD_aperiodic")) or {}
        return Aperiodic(ch_type, rows["name"].astype(str).tolist(),
                         pd.to_numeric(rows["exponent"], errors="coerce").to_numpy(float),
                         pd.to_numeric(rows["offset"], errors="coerce").to_numpy(float),
                         pd.to_numeric(rows["r_squared"], errors="coerce").to_numpy(float),
                         _text(rows["method"].iloc[0]), _num(rows["fit_low_hz"].iloc[0]),
                         _num(rows["fit_high_hz"].iloc[0]), block.get(ch_type) or {}, block)

    # -- ECG and EOG -------------------------------------------------------------------------------------------
    def references(self, kind: str) -> List[Reference]:
        """The recording's ECG or EOG references: the calculation's own first, then each plugin's."""
        cache = self.__dict__.setdefault("cache_references", {})
        if kind not in cache:
            out = []
            for found in sorted(self.all(f"{kind}_reference"), key=lambda f: (f.param("source") or "") != ""):
                ref = _reference(kind, found)
                if ref is not None:
                    out.append(ref)
            cache[kind] = out
        return cache[kind]

    def correlated(self, kind: str, ch_type: str, source: str = "") -> Optional[Correlated]:
        found = self.one(f"{kind}_per_channel", source=source)
        if found is None:
            return None
        try:
            df = read(found)
        except Exception:
            return None
        df = df[df["Type"].astype(str) == ch_type]
        prefix = f"smoothed_mean_{kind}_sec_"
        cols = [c for c in df.columns if str(c).startswith(prefix)]
        score = f"{kind}_similarity_score"
        if df.empty or not cols or score not in df:
            return None
        factor, unit = self.unit(ch_type)
        return Correlated(kind, ch_type, unit, df["Name"].astype(str).tolist(), df["Lobe"].fillna("").astype(str).tolist(),
                          pd.to_numeric(df[f"{kind}_corr_coeff"], errors="coerce").to_numpy(float),
                          pd.to_numeric(df[f"{kind}_pval"], errors="coerce").to_numpy(float),
                          pd.to_numeric(df[f"{kind}_amplitude_ratio"], errors="coerce").to_numpy(float),
                          pd.to_numeric(df[score], errors="coerce").to_numpy(float),
                          np.array([float(str(c)[len(prefix):]) for c in cols]),
                          df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float) * factor)

    def components(self, kind: str) -> List[Tuple[str, pd.DataFrame]]:
        out = []
        for found in self.all("reference_components"):
            if (found.param("metric") or "").upper() != kind.upper():
                continue
            try:
                out.append((found.param("source") or "", read(found)))
            except Exception:
                continue
        return out


def drift_of(rows: pd.DataFrame, simple: dict, ch_type: str, factor: float, unit: str) -> Drift:
    """``ch_type``'s drift from its rows of the Drift table and the simple metrics' DRIFT block, in the display unit
    (``factor`` times the stored SI values)."""
    times, cols = _drift_times(rows)
    block = simple.get("DRIFT") or {}
    part = (block.get("DRIFT_all_time_series") or {}).get(ch_type) or {}
    return Drift(ch_type, unit, rows["Name"].astype(str).tolist(), _scaled(rows["Drift"], factor),
                 _scaled(rows["Drift range"], factor), _scaled(rows["Drift trend"], factor), times,
                 _scaled(rows[cols], factor) if cols else np.zeros((len(rows), 0)),
                 list(((part.get("details") or {}).get("drifting_ch") or {}).keys()),
                 _num(part.get("threshold")) * factor, _num(part.get("drift_lvl")),
                 _num(part.get("median_drift")) * factor, dict(block.get("settings") or {}))


def drift_reason(simple: dict, note: str = "") -> str:
    """Why a recording without a Drift table has no drift, in a sentence: outputs older than drift (no DRIFT block:
    MEEGqc 1.2.0's), the calculation's own note (a recording too short for it: the block's description; a failure:
    ``note``, its ReportStrings line), or the settings (``[GENERAL] Drift`` False: an empty block and no note)."""
    block = simple.get("DRIFT") if isinstance(simple, dict) else None
    if block is None:
        return ("Drift not measured: these outputs come from a MEEGqc version that did not measure drift; computed "
                "again with this version, the recording has it.")
    if isinstance(block, dict) and block.get("description"):
        return str(block["description"])
    return note or "Drift not measured: [GENERAL] Drift is False in the settings the calculation used."


def mains_ratio(table: Optional[pd.DataFrame], ch_type: str) -> Optional[Tuple[List[str], np.ndarray]]:
    """The channels of ``ch_type`` in a per-channel spectra table as the calculation stored it, and each one's
    mains ratio (:func:`meg_qc.summaries.mains_peak_ratio`) computed from the stored values, unscaled: the value
    the recording's channel summary holds, bit for bit. None when the table holds no spectrum of the type."""
    from meg_qc.summaries import mains_peak_ratio

    if table is None or "Type" not in table:
        return None
    rows = table[table["Type"].astype(str) == ch_type]
    cols = [c for c in rows.columns if str(c).startswith("PSD_Hz_")]
    if rows.empty or not cols:
        return None
    freqs = np.array([float(str(c).replace("PSD_Hz_", "")) for c in cols], dtype=float)
    ratio = mains_peak_ratio(rows[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float), freqs)
    return None if ratio is None else (rows["Name"].astype(str).tolist(), np.asarray(ratio, float))


def _reference(kind: str, found: Found) -> Optional[Reference]:
    df = _read_or_none(found)
    if df is None or df.empty:
        return None
    df = df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed:")], errors="ignore")
    channel = str(df.columns[0])
    signal = pd.to_numeric(df[channel], errors="coerce").to_numpy(float)
    fs = _num(df["fs"].dropna().iloc[0]) if "fs" in df and df["fs"].notna().any() else float("nan")
    events = pd.to_numeric(df.get("event_indexes", pd.Series(dtype=float)), errors="coerce").dropna()
    events = events.to_numpy(float).astype(int)
    wave_time, wave, shifted = _mean_wave(df)
    return Reference(kind, found.param("source") or "", channel, fs, signal, events, wave_time, wave, shifted,
                     _first_values(df, channel))


#: The columns of a reference's table that are not its channel's other facts.
_REFERENCE_COLUMNS = {"event_indexes", "fs", "mean_rwave", "mean_rwave_time", "mean_rwave_shifted"}


def _mean_wave(df: pd.DataFrame):
    """A reference's mean wave: its times, its values and (when stored) the values shifted (None otherwise)."""
    held = df["mean_rwave_time"].notna() if "mean_rwave_time" in df else pd.Series(False, index=df.index)
    wave_time = pd.to_numeric(df.loc[held, "mean_rwave_time"], errors="coerce").to_numpy(float)
    wave = pd.to_numeric(df.loc[held, "mean_rwave"], errors="coerce").to_numpy(float) if "mean_rwave" in df \
        else np.zeros(0)
    shifted = None
    if "mean_rwave_shifted" in df and df["mean_rwave_shifted"].notna().any():
        shifted = pd.to_numeric(df.loc[held, "mean_rwave_shifted"], errors="coerce").to_numpy(float)
    return wave_time, wave, shifted


def _first_values(df: pd.DataFrame, channel: str) -> Dict[str, str]:
    """The first value of each of a reference table's other columns, as text ("" for an empty column)."""
    first = {}
    for col in df.columns:
        if col in _REFERENCE_COLUMNS or col == channel:
            continue
        values = df[col].dropna()
        first[str(col)] = _text(values.iloc[0]) if len(values) else ""
    return first


def _read_or_none(found: Optional[Found]) -> Optional[pd.DataFrame]:
    """A found table read, or None when there is none or it cannot be read."""
    if found is None:
        return None
    try:
        return read(found)
    except Exception:
        return None


def _rows_of(df: Optional[pd.DataFrame], column: str, value: str) -> Optional[pd.DataFrame]:
    """The rows of a table whose ``column`` is ``value`` (None when it has no such column or no such row)."""
    if df is None or column not in df:
        return None
    rows = df[df[column].astype(str) == value]
    return None if rows.empty else rows


def _scaled(values, factor: float) -> np.ndarray:
    """A column (or columns) of a table as numbers in the display unit (NaN where not a number)."""
    if isinstance(values, pd.DataFrame):
        return values.apply(pd.to_numeric, errors="coerce").to_numpy(float) * factor
    return pd.to_numeric(values, errors="coerce").to_numpy(float) * factor


def _drift_times(rows: pd.DataFrame) -> Tuple[np.ndarray, List]:
    """The Drift table's slow-part columns (``Drift_sec_<t>``) in time order, and their times (s)."""
    cols = [c for c in rows.columns if str(c).startswith("Drift_sec_")]
    times = np.array([float(str(c)[len("Drift_sec_"):]) for c in cols])
    order = np.argsort(times, kind="stable")
    return times[order], [cols[i] for i in order]


def _epoch_columns(rows: pd.DataFrame, prefix: str) -> Tuple[List, List[int]]:
    """A table's per-epoch columns (``prefix`` and a number), in epoch order, and their epochs."""
    cols = sorted([c for c in rows.columns if str(c).startswith(prefix) and str(c)[len(prefix):].isdigit()],
                  key=lambda c: int(str(c)[len(prefix):]))
    return cols, [int(str(c)[len(prefix):]) for c in cols]


def _flagged(section: Dict, key: str) -> List[int]:
    """The epochs a section's details flag with ``key``."""
    return [int(d.get("epoch")) for d in section.get("details") or [] if isinstance(d, dict) and d.get(key)]


def _flagged_channels(section: Dict) -> Tuple[List[str], List[str]]:
    """The noisy and the flat channels a section's details name."""
    details = section.get("details") or {}
    return list((details.get("noisy_ch") or {}).keys()), list((details.get("flat_ch") or {}).keys())


def _noise_table(noise: Optional[pd.DataFrame], factor: float) -> Optional[pd.DataFrame]:
    """The mains noise peaks of a channel type in display units (as stored when empty or missing)."""
    if noise is None or noise.empty:
        return noise
    return pd.DataFrame({"frequency": pd.to_numeric(noise.iloc[:, 0], errors="coerce"),
                         "amplitude": pd.to_numeric(noise.iloc[:, 1], errors="coerce") * factor,
                         "share": pd.to_numeric(noise.iloc[:, 2], errors="coerce"),
                         "total": pd.to_numeric(noise.iloc[:, 3], errors="coerce") * factor})


def _band_amplitudes(waves_df: Optional[pd.DataFrame], ch_type: str, factor: float) -> Optional[Dict]:
    """The bands' absolute (display units) and relative amplitudes of a channel type, and the total."""
    if waves_df is None or waves_df.empty:
        return None
    waves_df = waves_df.set_index(waves_df.columns[0])
    waves_df.index = waves_df.index.astype(str)
    if f"absolute_{ch_type}" not in waves_df.index:
        return None
    bands = [c for c in waves_df.columns if c != "total_amplitude"]
    absolute = waves_df.loc[f"absolute_{ch_type}"]
    rel = f"relative_{ch_type}"
    return {"bands": [str(b) for b in bands],
            "absolute": [_num(absolute[b]) * factor for b in bands],
            "relative": [_num(waves_df.loc[rel][b]) for b in bands] if rel in waves_df.index else None,
            "total": _num(absolute.get("total_amplitude")) * factor}


# ------------------------------------------------------------------------------------------- the subject


__all__ = ["AMPLITUDE_BLOCKS", "AMPLITUDE_TABLES", "Amplitude", "Aperiodic", "Correlated", "Drift", "EPOCH_FLAGS",
           "MeasureReading", "Reference", "Spectra", "drift_of", "drift_reason", "mains_ratio"]
