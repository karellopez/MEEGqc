"""The ECG and EOG measures by their reference (:func:`ECG_meg_qc`,
:func:`EOG_meg_qc`): the recording's own ECG or EOG channel, a plugin's
reference (MEGnet) standing in for it or analyzed beside it, or MNE's ECG
reconstructed from the magnetometers; each reference checked, and every
channel ranked against it (the analysis itself:
:mod:`meg_qc.calculation.metrics.ECG_EOG_meg_qc`)."""
import copy
from dataclasses import dataclass, field
from typing import List, Sequence, Union

import mne
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from meg_qc.calculation.loading import load_data
from meg_qc.calculation.metrics import blinks
from meg_qc.calculation.metrics.ECG_EOG_meg_qc import (
    EOG_WITHOUT_BLINKS, NO_EOG_CHANNEL, PLUGIN_FAILED, REFERENCE_PROBLEMS,
    _reconstructed_ecg, align_mean_rwave, alignment_score, calculate_artifacts_on_channels,
    check_mean_wave, find_affected_by_amplitude_ratio, find_affected_by_correlation,
    find_affected_by_similarity_score, get_ECG_data_choose_method,
    find_heartbeats, flat_channels_note, get_EOG_data, make_simple_metric_ECG_EOG, mean_wave_problems, shown_name,
    unranked_type_note, with_type_notes,
)
from meg_qc.calculation.objects import NONE_OF_THE_TYPES, QC_derivative, chs_dict_to_csv


def _build_reference_df(
    channel_name: str,
    signal: np.ndarray,
    event_indexes: np.ndarray,
    sfreq: float,
    mean_wave: np.ndarray,
    mean_wave_time: np.ndarray,
    source_label: str,
    mean_wave_shifted: Union[np.ndarray, None] = None,
    component_ids: Union[List[int], None] = None,
    component_probs: Union[List[float], None] = None,
    source_name: str = '',
    extra: Union[dict, None] = None,
) -> pd.DataFrame:
    """Build a channel-level ECG/EOG dataframe with provenance columns.

    ``source_label`` is the reference's source ("recorded", "mne_reconstructed"
    or a plugin's name such as "megnet"); ``source_name`` is how a plugin calls
    itself ("MEGnet"), so a report can name it without the plugin installed.
    ``extra`` adds one-value columns (how far a plugin's events agree with a
    recorded channel's).
    """
    sig = np.asarray(signal).reshape(-1)
    idx_arr = np.asarray(event_indexes).reshape(-1)
    mean_wave = np.asarray(mean_wave).reshape(-1) if mean_wave is not None else np.array([])
    mean_wave_time = np.asarray(mean_wave_time).reshape(-1) if mean_wave_time is not None else np.array([])

    n_events = int(len(idx_arr))
    minutes = (len(sig) / sfreq / 60.0) if len(sig) > 0 else 0.001
    events_rate = round(n_events / minutes, 1)

    df = pd.DataFrame({
        channel_name: sig,
        'event_indexes': idx_arr.tolist() + [None] * max(0, len(sig) - len(idx_arr)),
        'fs': [sfreq] + [None] * max(0, len(sig) - 1),
        'mean_rwave': mean_wave.tolist() + [None] * max(0, len(sig) - len(mean_wave)),
        'mean_rwave_time': mean_wave_time.tolist() + [None] * max(0, len(sig) - len(mean_wave_time)),
        'recorded_or_reconstructed': [source_label] + [None] * max(0, len(sig) - 1),
        'signal_source': [source_label] + [None] * max(0, len(sig) - 1),
        'signal_source_label': [source_name] + [None] * max(0, len(sig) - 1),
        'synthetic_component_ids': [','.join(map(str, component_ids or []))] + [None] * max(0, len(sig) - 1),
        'synthetic_component_probs': [','.join([f'{float(p):.6f}' for p in (component_probs or [])])] + [None] * max(0, len(sig) - 1),
        'n_events': [n_events] + [None] * max(0, len(sig) - 1),
        'events_rate_per_min': [events_rate] + [None] * max(0, len(sig) - 1),
    })

    for key, value in (extra or {}).items():
        # One value for the whole reference, in the first row like the others.
        df[key] = [value] + [None] * max(0, len(sig) - 1)

    if mean_wave_shifted is None:
        df['mean_rwave_shifted'] = [None] * len(sig)
    else:
        shifted = np.asarray(mean_wave_shifted).reshape(-1)
        df['mean_rwave_shifted'] = shifted.tolist() + [None] * max(0, len(sig) - len(shifted))

    return df


def _source_from_method(use_method: str) -> str:
    """The reference's source for a method name: correlation_recorded ->
    "recorded", correlation_reconstructed (and reconstructed-bad) ->
    "mne_reconstructed", correlation_<plugin> -> the plugin's name."""
    val = str(use_method).lower()
    if val.startswith('correlation_'):
        src = val[len('correlation_'):]
        return {'recorded': 'recorded', 'reconstructed': 'mne_reconstructed'}.get(src, src)
    if 'reconstructed' in val:
        return 'mne_reconstructed'
    return 'recorded'


def _lowpass_reference(signal: np.ndarray, sfreq: float, h_freq: float) -> np.ndarray:
    """Low-pass a plugin's reference signal (``h_freq`` <= 0: unchanged)."""
    sig = np.asarray(signal, dtype=float).reshape(-1)
    nyquist = float(sfreq) / 2.0
    if sig.size == 0 or h_freq <= 0 or nyquist <= 0:
        return sig
    if h_freq >= nyquist:
        h_freq = max(nyquist - 0.5, nyquist * 0.95)
    if h_freq <= 0:
        return sig
    filtered = mne.filter.filter_data(
        sig[np.newaxis, :],
        sfreq=float(sfreq),
        l_freq=None,
        h_freq=float(h_freq),
        verbose=False,
    )
    return np.asarray(filtered[0], dtype=float)


def _reference_events(signal: np.ndarray, ref_kind: str, sfreq: float) -> tuple:
    """Heartbeats or blinks in a plugin's reference, and the sign that makes
    them upward.

    An ICA component has no meaningful sign, and it can carry jumps that a
    recorded ECG/EOG channel would not (a CTF recording's zero-padded end
    becomes one huge step in every component). So the events are not found
    with the recorded channels' ``mean + k * std`` peaks:

    * heartbeats with MNE's QRS detector (``mne.preprocessing.find_ecg_events``:
      a 5-35 Hz band, absolute value, a threshold set from one-second maxima);
    * blinks in the 1-10 Hz band, turned so that the deflections found in
      many one-second windows point up, above a threshold set from the
      windows' maxima: the value that best splits them into quiet windows
      and blink windows (Otsu's method, the top 1 % clipped so that a jump
      cannot stretch the scale), and never below twice the maximum of a
      quiet window (their 30th percentile), at least 0.3 s apart. The share
      of windows with a blink does not move it: a subject blinking 19 times
      a minute has blinks in most windows.

    Checked against recorded channels (2026-11): MOUS sub-A2004 rest, CTF, the
    MEGnet cardiac component with a zero-padded end: 384 heartbeats, 99 % of
    them within 80 ms of the recorded ECG's and 99 % of those found (the
    ``mean + k * std`` peaks found 2). Blink components against MNE's blink
    detection on the recorded EOG: CamCAN sub-CC321025 (8 per minute) 72 of
    72 (310 before, 23 % right); ds_meg_example_1 sub-009 (19 per minute)
    precision and recall 0.89.
    """
    sig = np.asarray(signal, dtype=float).reshape(-1)
    if sig.size < int(2 * sfreq) or not np.any(np.isfinite(sig)) or np.ptp(sig) == 0:
        return np.array([], dtype=int), 1.0
    if ref_kind.upper() == 'ECG':
        info = mne.create_info(['ECG'], float(sfreq), ['ecg'])
        ref_raw = mne.io.RawArray(sig[np.newaxis, :], info, verbose=False)
        try:
            events, _, _ = find_heartbeats(ref_raw, ch_name='ECG', verbose=False)
        except Exception as exc:
            print(f'___MEGqc___: heartbeat detection on the reference failed: {exc}')
            return np.array([], dtype=int), 1.0
        peaks = np.asarray(events[:, 0], dtype=int) - ref_raw.first_samp
        filt = mne.filter.filter_data(sig, float(sfreq), 5.0, 35.0, verbose=False)
        median = np.median(filt)
        sign = 1.0 if peaks.size == 0 or np.median(filt[peaks]) >= median else -1.0
        return peaks, sign

    filt = mne.filter.filter_data(sig, float(sfreq), 1.0, 10.0, verbose=False)
    filt = filt - np.median(filt)
    width = max(1, int(round(sfreq)))
    n_win = filt.size // width
    windows = filt[:n_win * width].reshape(n_win, width)
    # Blinks are the deflections found in many one-second windows; a jump
    # fills only a few. So the sign follows the 95th percentile of the
    # windows' maxima against that of their minima, not the extreme samples.
    upward = np.percentile(windows.max(axis=1), 95)
    downward = np.percentile(-windows.min(axis=1), 95)
    sign = 1.0 if upward >= downward else -1.0
    filt = sign * filt
    maxima = (sign * windows).max(axis=1)
    threshold = max(_two_groups_threshold(np.minimum(maxima, np.percentile(maxima, 99))),
                    2.0 * np.percentile(maxima, 30))
    peaks, _ = find_peaks(filt, height=threshold, distance=max(1, int(round(0.3 * sfreq))))
    return np.asarray(peaks, dtype=int), sign


def _two_groups_threshold(values: np.ndarray, bins: int = 128) -> float:
    """The value that best splits ``values`` into two groups (Otsu's method:
    the largest variance between the groups)."""
    counts, edges = np.histogram(values, bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    best, threshold = -1.0, float(np.median(values))
    for i in range(1, bins):
        low, high = counts[:i].sum(), counts[i:].sum()
        if low == 0 or high == 0:
            continue
        mean_low = (counts[:i] * centers[:i]).sum() / low
        mean_high = (counts[i:] * centers[i:]).sum() / high
        between = low * high * (mean_low - mean_high) ** 2
        if between > best:
            best, threshold = between, float(edges[i])
    return threshold


def _preprocess_synthetic_reference(signal: np.ndarray, ref_kind: str, sfreq: float,
                                    ref_params: dict, h_freq: float) -> tuple:
    """A plugin's reference ready for the metrics: turned so its heartbeats or
    blinks point up, low-passed (``h_freq``, the plugin's
    ``<kind>_lowpass_h_freq``; it shapes the mean waveform and the plotted
    trace, not the detection), and its events (see :func:`_reference_events`).
    Returns ``(signal, events, {})``."""
    sig = np.asarray(signal, dtype=float).reshape(-1)
    if sig.size == 0:
        return sig, np.array([], dtype=int), {}
    events, sign = _reference_events(sig, ref_kind, sfreq)
    sig = _lowpass_reference(sign * sig, sfreq, h_freq)
    return sig, events, {}


#%%
def _epochs_at(raw, events, picks, tmin: float, tmax: float):
    """MEG epochs around a reference's events (sample numbers from the start
    of the data; MNE counts from ``raw.first_samp``), the data as they are:
    a projector the file holds unapplied is not applied (``[GENERAL]
    apply_projectors`` applies them to the data before every measure; MNE's
    ECG epochs never apply them either)."""
    events = np.asarray(events, dtype=int).reshape(-1)
    ev = np.column_stack([events + raw.first_samp, np.zeros(events.size, dtype=int),
                          np.ones(events.size, dtype=int)])
    return mne.Epochs(raw, ev, event_id=1, tmin=tmin, tmax=tmax, picks=picks, preload=True,
                      baseline=None, reject_by_annotation=False, proj=False, verbose=False)


def _with_notes(text: str, notes: dict, m_or_g_chosen, kind: str) -> str:
    """The text of the ``kind`` metric with the sentence of each channel type
    not ranked (:func:`with_type_notes`); when no type is analyzed (the
    recording has none of the types ``[GENERAL] ch_types`` names, C5.1), that
    no channel is ranked."""
    if m_or_g_chosen:
        return with_type_notes(text, notes)
    return text + f'<br><br>No channel is ranked against the {kind}: the recording has {NONE_OF_THE_TYPES}.'


def _rank_against(raw, kind: str, events, mean_wave, *, channels, chs_by_lobe, m_or_g_chosen,
                  tmin, tmax, params_internal, thresh_lvl_peakfinder, gaussian_sigma):
    """Every channel's average artifact at the reference's events, ranked by
    its likeness to the reference's mean waveform (correlation, amplitude
    ratio, similarity). For ECG the mean waveform is also shifted to the
    alignment that correlates best, as for a recorded channel.

    A type whose every channel is flat at the events is not ranked: its
    sentence (:func:`unranked_type_note`) is in the notes returned.

    Returns ``({m_or_g: ranked channels}, mean waveform as aligned, {m_or_g:
    the sentence of a type not ranked, else ''})``."""
    ranked, shifted_best, notes = {}, np.asarray(mean_wave), {}
    for m_or_g in m_or_g_chosen:
        epochs = _epochs_at(raw, events, channels[m_or_g], tmin, tmax)
        if len(epochs) == 0:
            ranked[m_or_g] = []
            continue
        artif = calculate_artifacts_on_channels(
            epochs, channels[m_or_g], chs_by_lobe=chs_by_lobe[m_or_g],
            thresh_lvl_peakfinder=thresh_lvl_peakfinder, tmin=tmin, tmax=tmax,
            params_internal=params_internal, gaussian_sigma=gaussian_sigma)
        notes[m_or_g] = unranked_type_note(m_or_g, kind, artif)
        if notes[m_or_g]:
            ranked[m_or_g] = []
            continue
        notes[m_or_g] = flat_channels_note(kind, artif)
        ranked[m_or_g], shifted = _ranked_type(kind, artif, mean_wave, tmin, tmax)
        shifted_best = shifted_best if shifted is None else shifted
    return ranked, shifted_best, notes


def _ranked_type(kind: str, artif: list, mean_wave, tmin: float, tmax: float) -> tuple:
    """One type's channels (``artif``, one of them at least not flat) ranked
    against a reference's mean wave; for ECG the wave shifted to the
    alignment the type's channels correlate most with (:func:`alignment_score`;
    a channel that varies has a correlation, so one alignment always wins).
    ``(the channels ranked, the mean wave as aligned; None for EOG)``."""
    if kind != 'ECG':
        best, shifted_best = find_affected_by_correlation(np.asarray(mean_wave), artif), None
    else:
        best_corr = -1.0
        for shifted in align_mean_rwave(np.asarray(mean_wave), artif, tmin, tmax):
            corr = find_affected_by_correlation(shifted, copy.deepcopy(artif))
            score = alignment_score(corr)
            if score > best_corr:
                best_corr, best, shifted_best = score, corr, shifted
    return find_affected_by_similarity_score(find_affected_by_amplitude_ratio(best)), shifted_best


def _event_agreement(events, other_events, sfreq: float, tolerance_s: float) -> dict:
    """How well two sets of events agree: the share of ``events`` with one of
    ``other_events`` within ``tolerance_s`` (precision, taking the other as
    truth) and the share of ``other_events`` found that way (recall)."""
    a = np.sort(np.asarray(events, dtype=float).reshape(-1))
    b = np.sort(np.asarray(other_events, dtype=float).reshape(-1))
    if a.size == 0 or b.size == 0:
        return {}
    tol = tolerance_s * float(sfreq)

    def share(x, y):
        pos = np.clip(np.searchsorted(y, x), 1, y.size - 1) if y.size > 1 else np.zeros(x.size, int)
        near = np.minimum(np.abs(x - y[pos]), np.abs(x - y[np.maximum(pos - 1, 0)]))
        return float(np.mean(near <= tol))

    return {'agreement_precision': round(share(a, b), 3),
            'agreement_recall': round(share(b, a), 3),
            'agreement_tolerance_ms': round(1000 * tolerance_s)}


def _rate(n_events: int, n_samples: int, sfreq: float) -> float:
    minutes = n_samples / float(sfreq) / 60.0 if n_samples else 0.0
    return round(n_events / minutes, 1) if minutes > 0 else 0.0


def _closest_agreement(events, compare_with, kind: str, sfreq: float) -> dict:
    """How a plugin's events agree with a recorded or reconstructed
    reference's (``compare_with``: one ``(events, label)``, or several, each
    recorded EOG channel's): the closest match, with its label; ``{}``
    without one."""
    agreement = {}
    # ``compare_with``: one (events, label) or several (each recorded EOG
    # channel): the closest match is reported, with the channel's name.
    candidates = [compare_with] if isinstance(compare_with, tuple) else list(compare_with or [])
    best_score = -1.0
    for other_events, other_label in candidates:
        if len(other_events) == 0:
            continue
        found = _event_agreement(events, other_events, sfreq, 0.08 if kind == 'ECG' else 0.25)
        if found:
            score = found['agreement_precision'] + found['agreement_recall']
            if score > best_score:
                best_score, agreement = score, dict(found, agreement_reference=other_label)
    return agreement


def _plugin_reference_text(ref, kind: str, n_events: int, rate: float, agreement: dict) -> str:
    """What the report says of a plugin's reference: its source, its events
    and their rate, and how far they agree with the recording's own."""
    what = 'heartbeats' if kind == 'ECG' else ('blinks' if 'saccade' not in str(ref.signal(kind).description) else 'eye movements')
    source = ref.signal(kind).description or ref.label
    text = (f'{ref.label} {kind} reference: {source}. {n_events} {what} detected '
            f'({rate} per minute).')
    if agreement:
        text += (f' Against the {agreement["agreement_reference"]}: '
                 f'{round(100 * agreement["agreement_precision"])} % of its {what} match one there '
                 f'within {agreement["agreement_tolerance_ms"]} ms, and '
                 f'{round(100 * agreement["agreement_recall"])} % of those are found.')
    return text


def _plugin_table(ref, kind: str, signal, events, sfreq: float, mean_wave, mean_time, agreement: dict,
                  suffix: str, shifted=None) -> QC_derivative:
    """A plugin reference's table (``ECGchannel`` / ``EOGchannel``, with the
    plugin's name as ``suffix`` when it is not the main reference)."""
    df = _build_reference_df(channel_name=ref.channel_name(kind), signal=signal, event_indexes=events,
                             sfreq=sfreq, mean_wave=mean_wave, mean_wave_time=mean_time,
                             source_label=ref.source, source_name=ref.label,
                             **({} if shifted is None else {'mean_wave_shifted': shifted}),
                             component_ids=ref.signal(kind).component_ids,
                             component_probs=ref.signal(kind).component_probs, extra=agreement)
    return QC_derivative(content=df, name=f'{kind}channel{suffix}', content_type='df')


def _analyze_plugin_reference(raw, kind: str, ref, *, params, params_internal, channels,
                              chs_by_lobe, m_or_g_chosen, as_main: bool,
                              compare_with=None) -> tuple:
    """A plugin's reference analyzed like a recorded ECG/EOG channel: its
    events, its mean waveform and the shape check, then every channel ranked
    against it at its events.

    ``as_main``: it stands in for the recorded or reconstructed reference, so
    its files carry the main names (``desc-ECGchannel``, ``desc-ECGs``) and its
    simple metric is the metric's. Otherwise they are named after the plugin
    (``desc-ECGchannelmegnet``, ``desc-ECGsmegnet``). ``compare_with`` is
    ``(events, label)`` of a recorded or reconstructed reference of the same
    recording, to say how far the two agree.

    Returns ``(derivatives, simple_metric, text, ok)``."""
    sfreq = raw.info['sfreq']
    tmin = params_internal[f'{kind.lower()}_epoch_tmin']
    tmax = params_internal[f'{kind.lower()}_epoch_tmax']
    thresh = params['thresh_lvl_peakfinder']
    signal, events, _ = _preprocess_synthetic_reference(
        np.asarray(ref.signal(kind).signal), kind, sfreq, params, ref.lowpass_h_freq[kind])
    n_events = int(len(events))
    rate = _rate(n_events, len(signal), sfreq)
    agreement = _closest_agreement(events, compare_with, kind, sfreq)
    text = _plugin_reference_text(ref, kind, n_events, rate, agreement)

    mean_good, checked, mean_wave, mean_time = check_mean_wave(
        signal, kind, events, tmin, tmax, sfreq, params_internal, thresh)
    text += ' ' + checked
    suffix = '' if as_main else ref.source
    problems = mean_wave_problems(mean_good, n_events)
    simple = {'description': text, 'n_events': n_events, 'events_rate_per_min': rate,
              'mean_waveform_ok': bool(mean_good), REFERENCE_PROBLEMS: problems}
    if not mean_good or n_events == 0:
        return [_plugin_table(ref, kind, signal, events, sfreq, mean_wave, mean_time, agreement, suffix)], \
            simple, text, False

    lobes = copy.deepcopy(chs_by_lobe)
    ranked, shifted, notes = _rank_against(
        raw, kind, events, mean_wave, channels=channels, chs_by_lobe=lobes,
        m_or_g_chosen=m_or_g_chosen, tmin=tmin, tmax=tmax, params_internal=params_internal,
        thresh_lvl_peakfinder=thresh, gaussian_sigma=params['gaussian_sigma'])
    text = _with_notes(text, notes, m_or_g_chosen, kind)
    _add_ranked(lobes, ranked, kind, m_or_g_chosen, np.round(np.arange(tmin, tmax + 1 / sfreq, 1 / sfreq), 3))
    derivs = [_plugin_table(ref, kind, signal, events, sfreq, mean_wave, mean_time, agreement, suffix,
                            shifted=shifted if kind == 'ECG' else None)]
    derivs += chs_dict_to_csv(lobes, file_name_prefix=f'{kind}s{suffix}')
    if as_main:
        simple = make_simple_metric_ECG_EOG(ranked, m_or_g_chosen, kind,
                                            {m: notes.get(m, '') for m in ('mag', 'grad', 'eeg')}, ref.method)
        simple['n_events'], simple['events_rate_per_min'] = n_events, rate
    simple['description'] = text
    simple[REFERENCE_PROBLEMS] = problems
    return derivs, simple, text, True


def _add_ranked(lobes: dict, ranked: dict, kind: str, m_or_g_chosen, time_vector) -> None:
    """Each channel's average artifact and ranking against a reference added
    to its object."""
    for m_or_g in m_or_g_chosen:
        for lobe_channels in lobes[m_or_g].values():
            for lobe_ch in lobe_channels:
                (lobe_ch.add_ecg_info if kind == 'ECG' else lobe_ch.add_eog_info)(ranked[m_or_g], time_vector)


def stand_in_reference(references, kind: str):
    """The first plugin reference that may stand in for the recording's own
    (``fallback`` or ``always``) and found one, computed now if it was not:
    with ``fallback`` this is the only moment a plugin runs."""
    for ref in references:
        if ref.stands_in(kind) and ref.ensure().signal(kind) is not None:
            return ref
    return None


def main_reference_source(derivs, kind: str) -> str:
    """Where the main ``kind`` reference came from, as its table records it:
    ``recorded``, ``mne_reconstructed`` or a plugin's name (``megnet``);
    ``none`` when there was no reference."""
    for deriv in derivs:
        if getattr(deriv, 'name', '') == f'{kind}channel' and isinstance(getattr(deriv, 'content', None), pd.DataFrame):
            column = deriv.content.get('signal_source')
            if column is not None and len(column) and pd.notna(column.iloc[0]):
                return str(column.iloc[0])
    return 'none'


def _plugin_notes(kind: str, references) -> List[str]:
    """What became of each requested plugin: not needed, or why it gave no
    reference of this kind."""
    notes = []
    for ref in references:
        if not ref.requested(kind):
            continue
        if not ref.computed:
            notes.append(f'{ref.label} did not run: the recording\'s own {kind} passed its checks '
                         f'({kind.lower()} = {ref.use[kind]}).')
        elif ref.signal(kind) is None:
            reason = ref.reason or ('it returned no signal' if ref.status == 'ok' else ref.status)
            notes.append(f'{ref.label} gave no {kind} reference: {reason}.')
    return notes


def _beside_analyses(raw, kind: str, references, primary_ref, compare_with, **kwargs) -> tuple:
    """Every plugin reference asked for as ``always``, analyzed on its own
    whatever the main reference did, plus the one that stood in for it (its
    files under the plugin's name too)."""
    derivs, texts, summary = [], [], {}
    for ref in references:
        if ref.signal(kind) is None or not (ref.beside(kind) or ref is primary_ref):
            continue
        d, simple, text, _ok = _analyze_plugin_reference(
            raw, kind, ref, as_main=False,
            compare_with=None if ref is primary_ref else compare_with, **kwargs)
        derivs += d
        texts.append(text)
        summary[ref.source] = {k: simple[k] for k in ('n_events', 'events_rate_per_min', 'mean_waveform_ok')}
    return derivs, texts, summary


@dataclass
class _Context:
    """What an ECG or EOG analysis of one recording works with."""

    raw: object
    kind: str
    params: dict
    params_internal: dict
    channels: dict
    chs_by_lobe: dict
    m_or_g_chosen: list
    references: list

    @property
    def sfreq(self) -> float:
        return self.raw.info['sfreq']

    @property
    def tmin(self) -> float:
        return self.params_internal[f'{self.kind.lower()}_epoch_tmin']

    @property
    def tmax(self) -> float:
        return self.params_internal[f'{self.kind.lower()}_epoch_tmax']

    @property
    def thresh(self) -> float:
        return self.params['thresh_lvl_peakfinder']

    def stood_in(self, ref, lead: str, own, problems: list) -> tuple:
        """The analysis of a plugin's reference standing in for the
        recording's own (:func:`_analyze_plugin_reference`), its text and
        description led by ``lead``, its problems by ``problems`` (those met
        before it, which ``lead`` says): ``(the main analysis' result,
        whether the plugin's reference passed its checks)``."""
        derivs, simple, text, ok = _analyze_plugin_reference(
            self.raw, self.kind, ref, params=self.params, params_internal=self.params_internal,
            channels=self.channels, chs_by_lobe=self.chs_by_lobe, m_or_g_chosen=self.m_or_g_chosen, as_main=True)
        simple = dict(simple)
        simple['description'] = lead + simple['description']
        simple[REFERENCE_PROBLEMS] = problems + simple[REFERENCE_PROBLEMS] + ([] if ok else [PLUGIN_FAILED])
        return (derivs, simple, lead + text, [], ref, own), ok

    def time_vector(self) -> np.ndarray:
        """The times of an average artifact's samples."""
        return np.round(np.arange(self.tmin, self.tmax + 1 / self.sfreq, 1 / self.sfreq), 3)

    def add_to_channels(self, ranked: dict) -> list:
        """Each channel's average artifact and ranking added to its object,
        and the channel table (``ECGs``/``EOGs``) made of them."""
        kind = self.kind
        _add_ranked(self.chs_by_lobe, ranked, kind, self.m_or_g_chosen, self.time_vector())
        return chs_dict_to_csv(self.chs_by_lobe, file_name_prefix=f'{kind}s')

    def artifacts_at(self, epochs, m_or_g: str) -> list:
        """The average artifact of every channel of type ``m_or_g`` in ``epochs``."""
        return calculate_artifacts_on_channels(
            epochs, self.channels[m_or_g], chs_by_lobe=self.chs_by_lobe[m_or_g],
            thresh_lvl_peakfinder=self.thresh, tmin=self.tmin, tmax=self.tmax,
            params_internal=self.params_internal, gaussian_sigma=self.params['gaussian_sigma'])


def _compared_with(kind: str, primary_ref, main_events):
    """The recording's own reference's events a plugin's are compared with
    (an ECG's only when it found heartbeats); None when a plugin stood in."""
    return main_events if primary_ref is None and (kind == 'EOG' or len(main_events[0]) > 0) else None


def _with_plugin_texts(text: str, texts: list, notes: list) -> str:
    """The metric's text with what each plugin reference found and what
    became of each plugin asked for, each said."""
    for line in texts + notes:
        print(f'___MEGqc___: {line}')
    if texts or notes:
        text += '<br><br>' + '<br><br>'.join(texts + notes)
    return text


def _measured_with_references(main, raw, kind: str, params: dict, params_internal: dict, channels: dict,
                              chs_by_lobe_orig: dict, m_or_g_chosen: List, references: Sequence) -> tuple:
    """The main analysis of ``kind`` (``main``: :func:`_ecg_main` or
    :func:`_eog_main`), then every plugin reference asked for beside it, and
    what became of each plugin, said: ``(derivatives, simple metric, text,
    average artifacts)``."""
    chs_by_lobe = copy.deepcopy(chs_by_lobe_orig)
    references = [r for r in references if r.requested(kind)]
    for ref in references:
        if ref.beside(kind):
            ref.ensure()          # "always": every recording
    main_derivs, simple, text, avg_objects, primary_ref, main_events = main(
        raw, params, params_internal, channels, chs_by_lobe, m_or_g_chosen, references)
    extra, texts, summary = _beside_analyses(
        raw, kind, references, primary_ref, _compared_with(kind, primary_ref, main_events), params=params,
        params_internal=params_internal, channels=channels, chs_by_lobe=chs_by_lobe_orig,
        m_or_g_chosen=m_or_g_chosen)
    text = _with_plugin_texts(text, texts, _plugin_notes(kind, references))
    simple = dict(simple)
    if summary:
        simple['plugin_references'] = summary
    # The GQI says where each recording's reference came from.
    simple['reference_source'] = main_reference_source(main_derivs, kind)
    return main_derivs + extra, simple, text, avg_objects


def ECG_meg_qc(
    ecg_params: dict,
    ecg_params_internal: dict,
    data_path: str,
    channels: List,
    chs_by_lobe_orig: dict,
    m_or_g_chosen: List,
    references: Sequence = (),
):
    """
    Main ECG function. Calculates average ECG artifact and finds affected channels.

    The reference is the recorded ECG channel. When it is missing or fails
    its checks, a plugin's reference (MEGnet) stands in if its settings say
    ``fallback`` or ``always``, and MNE's reconstruction from the
    magnetometers comes after it. With ``always`` the plugin's reference is
    also analyzed beside the recording's own for every recording.

    Parameters
    ----------
    ecg_params : dict
        Dictionary with ECG parameters originating from config file.
    ecg_params_internal : dict
        Dictionary with ECG parameters originating from config file preset, not to be changed by user.
    data_path : str
        Path to the data file.
    channels : dict
        Dictionary with listds of channels for each channel type (mag and grad).
    chs_by_lobe : dict
        Dictionary with lists of channels by lobe.
    m_or_g_chosen : List
        List of channel types chosen for the analysis.
    references : sequence of SyntheticReference
        Reference signals from plugins (meg_qc.calculation.references).

    Returns
    -------
    ecg_derivs : List
        List of all derivatives (plotly figures) as QC_derivative instances
    simple_metric_ECG : dict
        Dictionary with simple metrics for ECG artifacts to be exported into json file.
    ecg_str : str
        String with information about ECG channel used in the final report.
    avg_objects_ecg : List
        List of Avg_artif objects, each of which contains the ECG artifact from one MEG channel.
    """
    raw, shielding_str, meg_system, _modality = load_data(data_path)
    return _measured_with_references(_ecg_main, raw, 'ECG', ecg_params, ecg_params_internal, channels,
                                     chs_by_lobe_orig, m_or_g_chosen, references)


@dataclass
class _EcgReference:
    """The ECG reference a recording's analysis uses: how it was found
    (``use_method``), the text so far, its channel, its signal and its
    heartbeats; whether a plugin was tried in its place already."""

    method: str
    text: str
    name: str
    data: object
    events: object
    plugins_tried: bool = False
    #: What went wrong in finding it (:data:`REFERENCE_PROBLEMS`), as its text says.
    problems: list = field(default_factory=list)


def _ecg_lead(ecg_str: str, reason: str, ref) -> str:
    """The text that leads a plugin's ECG standing in for the recording's."""
    return ecg_str + f'<br><br>{reason} {ref.label} stands in for it ({ref.use["ECG"]}).<br>'


def _no_heartbeats():
    """The recorded ECG's events when a plugin's reference stood in."""
    return (np.array([], dtype=int), 'recorded ECG')


def _ecg_reference(ctx: _Context):
    """Priority: the recording's own ECG; when it is missing or too noisy, a
    plugin's reference (MEGnet, computed only now); then MNE's
    reconstruction from the magnetometers. ``(a plugin's analysis that
    stood in, or None; the reference otherwise)``."""
    use_method, ecg_str, ecg_ch_name, ecg_data, event_indexes, problems = get_ECG_data_choose_method(
        ctx.raw, ctx.params, reconstruct=False)
    if use_method != 'needs_reconstruction':
        return None, _EcgReference(use_method, ecg_str, ecg_ch_name, ecg_data, event_indexes, problems=problems)
    ref = stand_in_reference(ctx.references, 'ECG')
    if ref is not None:
        result, ok = ctx.stood_in(ref, _ecg_lead(ecg_str, 'No usable recorded ECG.', ref), _no_heartbeats(),
                                  problems)
        if ok:
            return result, None
        ecg_str += f'<br>{ref.label}\'s heartbeats failed their checks too.<br>'
        problems = problems + [PLUGIN_FAILED]
    use_method, text, ecg_ch_name, ecg_data, event_indexes, more = _reconstructed_ecg(ctx.raw, ctx.params)
    return None, _EcgReference(use_method, ecg_str + text, ecg_ch_name, ecg_data, event_indexes, True,
                               problems + more)


def _own_ecg_events(found: _EcgReference) -> tuple:
    """The heartbeats of the recorded or reconstructed ECG, which a plugin's
    are compared with."""
    return (np.asarray(found.events, dtype=int) if found.method != 'no_ecg' else np.array([], dtype=int),
            'recorded ECG' if found.method == 'correlation_recorded' else 'ECG reconstructed by MNE')


def _ecg_table(ctx: _Context, found: _EcgReference, mean_wave, mean_wave_time, **shifted) -> list:
    """The ECG reference's table (``ECGchannel``): its signal, heartbeats and
    mean wave."""
    ecg_ch_df = _build_reference_df(
        channel_name=found.name, signal=np.asarray(found.data),
        event_indexes=np.asarray(found.events), sfreq=ctx.sfreq, mean_wave=mean_wave,
        mean_wave_time=mean_wave_time, source_label=_source_from_method(found.method),
        **shifted, extra={'channel_label': shown_name(ctx.raw, found.name, 'ECG')})
    return [QC_derivative(content=ecg_ch_df, name='ECGchannel', content_type='df')]


def _ecg_skipped(ctx: _Context, found: _EcgReference, own_events) -> tuple:
    """No recorded or reconstructed ECG: a plugin's standing in when one may
    and was not tried yet, else the metric skipped, said."""
    ref = None if found.plugins_tried else stand_in_reference(ctx.references, 'ECG')
    if ref is not None:
        return ctx.stood_in(ref, _ecg_lead(found.text, 'No recorded or reconstructed ECG.', ref),
                            _no_heartbeats(), found.problems)[0]
    print('___MEGqc___: ECG metric skipped - no ECG channel available.')
    return [], {'description': found.text, REFERENCE_PROBLEMS: found.problems}, found.text, [], None, own_events


def _heartbeat_rate(ctx: _Context, found: _EcgReference) -> tuple:
    """The heartbeats found and their rate per minute, said: ``(count,
    rate, the report's words)``."""
    n_events = len(found.events)
    events_rate_per_min = _rate(n_events, len(found.data), ctx.sfreq)
    print('___MEGqc___: ', 'ECG events detected: ', n_events)
    print('___MEGqc___: ', 'Heart beats per minute: ', events_rate_per_min)
    n_events_str = ('<br><br>ECG events detected: ' + str(n_events)
                    + '<br>Heart beats per minute: ' + str(events_rate_per_min))
    return n_events, events_rate_per_min, n_events_str


def _failed_mean_heartbeat(ctx: _Context, found: _EcgReference, ecg_str: str, n_events: int, rate: float,
                           mean_rwave, mean_rwave_time, own_events, problems: list) -> tuple:
    """The mean heartbeat failed its shape check: the reference shown for
    inspection, no channel ranked, said (``problems``: its record's)."""
    if n_events > 0:
        ecg_str += (
            '<br><br><b>Note:</b> ' + str(n_events) + ' ECG events were detected, but the averaged '
            'R-wave did not pass the expected shape check. This may indicate '
            'noisy ECG data, atypical heartbeat morphology, or an incorrect '
            'ECG channel. The raw ECG signal and detected peak locations are '
            'displayed for inspection.'
        )
    else:
        ecg_str += (
            '<br><br><b>Note:</b> No heartbeat events were detected on the ECG channel. '
            'This may indicate that the signal does not contain clear R-wave peaks, '
            'the detection threshold is too strict, or the ECG channel is unreliable. '
            'The raw ECG signal is displayed for inspection.'
        )
    simple_metric_ECG = {
        'description': ecg_str,
        'n_events': n_events,
        'events_rate_per_min': rate,
        'mean_waveform_ok': False,
        REFERENCE_PROBLEMS: problems,
    }
    derivs = _ecg_table(ctx, found, np.asarray(mean_rwave), np.asarray(mean_rwave_time))
    return derivs, simple_metric_ECG, ecg_str, [], None, own_events


def heartbeat_epochs(raw, ch_name, picks, tmin: float, tmax: float):
    """``mne.preprocessing.create_ecg_epochs(raw, ch_name=ch_name, picks=picks,
    tmin=tmin, tmax=tmax)``, its heartbeats found with the filter fitted to
    the data (:func:`find_heartbeats`): create_ecg_epochs takes no filter
    length, and MNE's was longer than a 10 s recording (C3.5). Its events in
    MNE's 8-16 Hz band, the epochs as it makes them."""
    events = find_heartbeats(raw, ch_name=ch_name, event_id=999, l_freq=8, h_freq=16)[0]
    if not len(events):
        raise ValueError('No ECG events could be found.')
    return mne.Epochs(raw, events=events, event_id=999, tmin=tmin, tmax=tmax, proj=False, picks=picks,
                      baseline=None, reject_by_annotation=True, preload=True)


def _best_alignment(ctx: _Context, mean_rwave, artif_per_ch: list, m_or_g: str, shifted_best):
    """The mean ECG wave aligned with the artifacts on the channels: of all
    the shifts tried, the one the type's channels correlate most with
    (:func:`alignment_score`). ``(those channels ranked, or None when no
    shift could be correlated; the mean wave as shifted)``."""
    best, best_score = None, 0
    for mean_shifted in align_mean_rwave(mean_rwave, artif_per_ch, ctx.tmin, ctx.tmax):
        affected = find_affected_by_correlation(mean_shifted, artif_per_ch)
        score = alignment_score(affected)
        if score > best_score:
            best_score = score
            shifted_best = mean_shifted
            best = copy.deepcopy(affected)
    return best, shifted_best


def _ecg_ranked(ctx: _Context, found: _EcgReference, mean_rwave) -> tuple:
    """Every channel's average artifact at the heartbeats, ranked by its
    likeness to the mean heartbeat (correlation, amplitude ratio,
    similarity): ``(ranked channels by type, the mean wave as aligned,
    average artifact objects, {type: the sentence of a type not ranked, its
    every channel flat at the heartbeats, else ''})``."""
    best_affected_channels, notes = {}, {}
    avg_objects_ecg = []
    best_mean_rwave_shifted = np.asarray(mean_rwave)
    # MEG epochs at the heartbeats of the channel that was checked: MNE
    # would otherwise take an ECG-typed channel or reconstruct one, whatever
    # channel was chosen (a lead typed EEG, fixed_channel_names).
    recorded_channel = found.name if found.method == 'correlation_recorded' else None
    for m_or_g in ctx.m_or_g_chosen:
        ecg_epochs = heartbeat_epochs(ctx.raw, recorded_channel, ctx.channels[m_or_g], ctx.tmin, ctx.tmax)
        artif_per_ch = ctx.artifacts_at(ecg_epochs, m_or_g)
        avg_objects_ecg.append(None)
        notes[m_or_g] = unranked_type_note(m_or_g, 'ECG', artif_per_ch)
        if notes[m_or_g]:
            best_affected_channels[m_or_g] = []
            continue
        notes[m_or_g] = flat_channels_note('ECG', artif_per_ch)
        best, best_mean_rwave_shifted = _best_alignment(ctx, mean_rwave, artif_per_ch, m_or_g,
                                                        best_mean_rwave_shifted)
        if best is not None:
            best = find_affected_by_amplitude_ratio(best)
            best_affected_channels[m_or_g] = find_affected_by_similarity_score(best)
        else:
            print(f'___MEGqc___: ECG correlation analysis produced no results for {m_or_g} - using raw artifact data.')
            best_affected_channels[m_or_g] = artif_per_ch
    return best_affected_channels, best_mean_rwave_shifted, avg_objects_ecg, notes


def _ecg_main(raw, ecg_params, ecg_params_internal, channels, chs_by_lobe, m_or_g_chosen, references):
    """The main ECG analysis. Returns ``(derivatives, simple metric, text,
    average artifacts, plugin reference used in its place or None, events of
    the recorded/reconstructed reference)``."""
    ctx = _Context(raw, 'ECG', ecg_params, ecg_params_internal, channels, chs_by_lobe, m_or_g_chosen,
                   references)
    result, found = _ecg_reference(ctx)
    if result is not None:
        return result
    own_events = _own_ecg_events(found)
    if found.method == 'no_ecg':
        return _ecg_skipped(ctx, found, own_events)

    n_events, events_rate_per_min, n_events_str = _heartbeat_rate(ctx, found)
    if found.method == 'reconstructed-bad':
        # A plugin, if any, was tried before the reconstruction.
        return (_ecg_table(ctx, found, np.array([]), np.array([])),
                {'description': found.text, REFERENCE_PROBLEMS: found.problems},
                found.text + n_events_str, [], None, own_events)

    mean_good, ecg_str_checked, mean_rwave, mean_rwave_time = check_mean_wave(
        found.data, 'ECG', found.events, ctx.tmin, ctx.tmax, ctx.sfreq, ecg_params_internal, ctx.thresh)
    ecg_str = found.text + ecg_str_checked + n_events_str
    problems = found.problems + mean_wave_problems(mean_good, n_events)
    ref = stand_in_reference(references, 'ECG') if mean_good is False and not found.plugins_tried else None
    if ref is not None:
        return ctx.stood_in(ref, _ecg_lead(ecg_str, 'The recorded ECG failed its checks.', ref), _no_heartbeats(),
                            problems)[0]
    if mean_good is False:
        return _failed_mean_heartbeat(ctx, found, ecg_str, n_events, events_rate_per_min, mean_rwave,
                                      mean_rwave_time, own_events, problems)

    best_affected_channels, best_mean_rwave_shifted, avg_objects_ecg, notes = _ecg_ranked(ctx, found, mean_rwave)
    ecg_derivs = _ecg_table(ctx, found, np.asarray(mean_rwave), np.asarray(mean_rwave_time),
                            mean_wave_shifted=np.asarray(best_mean_rwave_shifted))
    # A type not ranked holds its sentence in place of its channels.
    simple_metric_ECG = make_simple_metric_ECG_EOG(best_affected_channels, m_or_g_chosen, 'ECG', notes, found.method)
    simple_metric_ECG[REFERENCE_PROBLEMS] = found.problems
    ecg_derivs += ctx.add_to_channels(best_affected_channels)
    return (ecg_derivs, simple_metric_ECG, _with_notes(ecg_str, notes, m_or_g_chosen, 'ECG'), avg_objects_ecg, None,
            own_events)





#%%
def EOG_meg_qc(
    eog_params: dict,
    eog_params_internal: dict,
    data_path: str,
    channels: dict,
    chs_by_lobe_orig: dict,
    m_or_g_chosen: List,
    references: Sequence = (),
):
    """
    Main EOG function. Calculates average EOG artifact and finds affected channels.

    The reference is the EOG channel carrying the blinks. When there is none,
    or its mean blink fails the shape check, a plugin's reference (MEGnet's
    blink component) stands in if its settings say ``fallback`` or
    ``always``; with ``always`` it is also analyzed beside the recording's
    own for every recording.

    Parameters
    ----------
    eog_params : dict
        Dictionary with EOG parameters originating from the config file.
    eog_params_internal : dict
        Dictionary with EOG parameters originating from the config file - preset for internal use, not to be changed by the user.
    data_path : str
        Path to the data file.
    channels : dict
        Dictionary with listds of channels for each channel type (mag and grad).
    chs_by_lobe : dict
        Dictionary with lists of channels separated by lobe.
    m_or_g_chosen : List
        List of channel types chosen for the analysis.
    references : sequence of SyntheticReference
        Reference signals from plugins (meg_qc.calculation.references).

    Returns
    -------
    eog_derivs : List
        List of all derivatives (plotly figures) as QC_derivative instances
    simple_metric_EOG : dict
        Dictionary with simple metrics for ECG artifacts to be exported into json file.
    eog_str : str
        String with information about EOG channel used in the final report.
    avg_objects_eog : List
        List of Avg_artif objects, each of which contains the EOG artifact from one MEG channel.
    """
    raw, shielding_str, meg_system, _modality = load_data(data_path)
    return _measured_with_references(_eog_main, raw, 'EOG', eog_params, eog_params_internal, channels,
                                     chs_by_lobe_orig, m_or_g_chosen, references)


def _eog_lead(eog_str: str, reason: str, ref) -> str:
    """The text that leads a plugin's EOG standing in for the recording's."""
    return eog_str + f'<br>{reason} {ref.label} stands in for it ({ref.use["EOG"]}).<br>'


def _mean_blink(ctx: _Context, ch) -> tuple:
    """The mean blink of the EOG channel ``ch`` at its blinks, checked:
    ``(ch, its signal, the check's verdict, its words, the mean blink, its
    times)``."""
    data = ctx.raw.get_data(picks=[ch.name])[0]
    return (ch, data) + tuple(check_mean_wave(
        data, 'EOG', ch.events, ctx.tmin, ctx.tmax, ctx.sfreq, ctx.params_internal, ctx.thresh))


def _blink_channel(ctx: _Context, ranked: list) -> tuple:
    """The mean blink of the channels carrying blinks, best first, until one
    has the shape of a blink: ``(the channel chosen or None, the mean blink
    shown)``; when none passes, the best channel's is shown for inspection."""
    chosen, checked = None, None
    for ch in [c for c in ranked if c.usable]:
        attempt = _mean_blink(ctx, ch)
        checked = checked or attempt
        if attempt[2]:
            chosen, checked = ch, attempt
            break
        print(f'___MEGqc___: The mean blink on {ch.name} does not have the shape of a blink.')
    return chosen, checked or _mean_blink(ctx, ranked[0])


def _eog_table(ctx: _Context, ch, eog_data, mean_blink, mean_rwave_time, ranked: list) -> list:
    """The EOG reference's table (``EOGchannel``): its signal, blinks and mean
    blink, and how the channel was chosen."""
    eog_ch_df = _build_reference_df(
        channel_name=ch.name, signal=np.asarray(eog_data),
        event_indexes=np.asarray(ch.events), sfreq=ctx.sfreq, mean_wave=np.asarray(mean_blink),
        mean_wave_time=np.asarray(mean_rwave_time), source_label=_source_from_method('correlation_recorded'),
        extra={'blink_polarity': 'up' if ch.polarity > 0 else 'down',
               'blink_amplitude_uV': round(ch.amplitude * 1e6, 1),
               'blink_times_noise': round(ch.times_noise, 1),
               'carries_blinks': bool(ch.usable),
               'channel_label': ch.shown,
               'channel_choice': ' '.join(blinks.summary_lines(ranked))})
    return [QC_derivative(content=eog_ch_df, name='EOGchannel', content_type='df')]


def _blink_problems(ch, mean_good, n_events: int) -> List[str]:
    """The problems of the EOG reference's record (C4.4): no EOG channel
    carrying blinks (``ch``, the channel shown, does not: the channels
    carrying blinks come first, :data:`EOG_WITHOUT_BLINKS`, C5.2), then the
    shape of the mean blink shown (``mean_good``, at ``n_events`` blinks)."""
    return ([] if ch.usable else [EOG_WITHOUT_BLINKS]) + mean_wave_problems(mean_good, n_events)


def _failed_mean_blink(ch, eog_str: str, n_events: int, problems: list, mean_good) -> tuple:
    """The words and the simple metric when the mean blink failed its shape
    check (or no channel carries blinks): ``(text, simple metric)``
    (``problems``: its record's; ``mean_good``: the shape check's verdict,
    True where no channel carries blinks but the mean of the best one's peaks
    has the shape)."""
    if not ch.usable:
        eog_str += ('<br><br><b>Note:</b> no EOG channel carries blinks (' + ch.problem + ' on '
                    + ch.name + '). The raw EOG signal and the peaks found on it are displayed '
                    'for inspection.')
    else:
        eog_str += (
            '<br><br><b>Note:</b> ' + str(n_events) + ' blinks were found on ' + ch.name + ', '
            'but the averaged blink did not pass the expected shape check. This may indicate '
            'noisy EOG data or atypical blink morphology. The raw EOG signal and detected peak '
            'locations are displayed for inspection.')
    return eog_str, {
        'description': eog_str,
        'n_events': n_events,
        'events_rate_per_min': ch.rate_per_min,
        'mean_waveform_ok': bool(mean_good),
        REFERENCE_PROBLEMS: problems,
    }


def _eog_ranked(ctx: _Context, chosen, mean_blink) -> tuple:
    """Every channel's average artifact at the chosen channel's blinks,
    ranked by its likeness to the mean blink (correlation, amplitude ratio,
    similarity): ``(ranked channels by type, {type: the sentence of a type
    not ranked, its every channel flat at the blinks, else ''})``."""
    best_affected_channels, notes = {}, {}
    for m_or_g in ctx.m_or_g_chosen:
        eog_epochs = _epochs_at(ctx.raw, chosen.events, ctx.channels[m_or_g], ctx.tmin, ctx.tmax)
        artif_per_ch = ctx.artifacts_at(eog_epochs, m_or_g)
        notes[m_or_g] = unranked_type_note(m_or_g, 'EOG', artif_per_ch)
        if notes[m_or_g]:
            best_affected_channels[m_or_g] = []
            continue
        notes[m_or_g] = flat_channels_note('EOG', artif_per_ch)
        affected = find_affected_by_correlation(mean_blink, artif_per_ch)
        best = find_affected_by_amplitude_ratio(copy.deepcopy(affected))
        best_affected_channels[m_or_g] = find_affected_by_similarity_score(best)
    return best_affected_channels, notes


def _eog_main(raw, eog_params, eog_params_internal, channels, chs_by_lobe, m_or_g_chosen, references):
    """The main EOG analysis; returns as :func:`_ecg_main`.

    One channel and one set of blinks serve everything: the mean blink, the
    blink rate and the MEG epochs. The channel is the one carrying the most
    blinks (:mod:`meg_qc.calculation.metrics.blinks`); when its mean blink
    fails the shape check the next channel carrying blinks is tried."""
    ctx = _Context(raw, 'EOG', eog_params, eog_params_internal, channels, chs_by_lobe, m_or_g_chosen,
                   references)
    eog_str, ranked = get_EOG_data(raw, eog_params)
    # The blinks of every channel carrying them, which a plugin's blinks are
    # compared with.
    own_events = [(ch.events, f'recorded EOG ({ch.name})') for ch in ranked if ch.usable]

    if not ranked:
        ref = stand_in_reference(references, 'EOG')
        if ref is not None:
            return ctx.stood_in(ref, _eog_lead(eog_str, 'No recorded EOG.', ref), [], [NO_EOG_CHANNEL])[0]
        return [], {'description': eog_str, REFERENCE_PROBLEMS: [NO_EOG_CHANNEL]}, eog_str, [], None, []

    chosen, (ch, eog_data, mean_good, eog_str_checked, mean_blink, mean_rwave_time) = _blink_channel(ctx, ranked)

    n_events = len(ch.events)
    print(f'___MEGqc___: Blinks: {n_events} on {ch.shown}, {ch.rate_per_min} per minute.')
    eog_str += (eog_str_checked + '<br><br>EOG events detected: ' + str(n_events)
                + '<br>Blink rate per minute: ' + str(ch.rate_per_min))

    problems = _blink_problems(ch, mean_good, n_events)
    # A reference only where a channel carrying blinks has a mean blink of
    # their shape (_blink_channel chose it): the mean of peaks that are not
    # blinks (too small, too few ...) can have that shape too (C5.2: the
    # channels were then ranked at the blinks of no channel and it failed).
    good = chosen is not None
    ref = None if good else stand_in_reference(references, 'EOG')
    if ref is not None:
        reason = ('The recorded EOG failed its checks.' if ch.usable
                  else 'No recorded EOG channel carries blinks.')
        return ctx.stood_in(ref, _eog_lead(eog_str, reason, ref), own_events, problems)[0]

    eog_derivs = _eog_table(ctx, ch, eog_data, mean_blink, mean_rwave_time, ranked)
    if not good:
        eog_str, simple_metric_EOG = _failed_mean_blink(ch, eog_str, n_events, problems, mean_good)
        return eog_derivs, simple_metric_EOG, eog_str, [], None, own_events

    best_affected_channels, notes = _eog_ranked(ctx, chosen, mean_blink)
    # A type not ranked holds its sentence in place of its channels.
    simple_metric_EOG = make_simple_metric_ECG_EOG(best_affected_channels, m_or_g_chosen, 'EOG', notes,
                                                   'correlation_recorded')
    simple_metric_EOG[REFERENCE_PROBLEMS] = problems
    eog_derivs += ctx.add_to_channels(best_affected_channels)
    return (eog_derivs, simple_metric_EOG, _with_notes(eog_str, notes, m_or_g_chosen, 'EOG'),
            [None] * len(m_or_g_chosen), None, own_events)



