"""What is done to a recording's data before its measures, beside the EEG
reference and the filters (:mod:`meg_qc.calculation.initial_meg_qc`), and what
is checked of them. Each step returns the record the recording's simple
metrics keep under its key:

* ``PROJECTORS``: the projectors (SSP) a recording's file holds without having
  applied them (MEGIN recordings carry the empty room's, 3 to 15 of them). By
  default none is applied, the data as recorded; ``[GENERAL]
  apply_projectors = True`` applies them to the data before every measure
  (the whole-recording and per-epoch values, the spectra, ECG, EOG, muscle,
  head motion and a plugin's input alike). Up to 1.2.0 the per-epoch values
  and the EOG epochs applied them and nothing else did.
* ``CHPI``: the continuous head localization coils' sines (MEGIN: 150 to 330
  Hz, nanotesla on the gradiometers), which MNE finds in the recording's
  information (:func:`mne.chpi.get_chpi_info`), removed with MNE's
  :func:`mne.chpi.filter_chpi` from the copies the measures read, before they
  are filtered ([Filtering] remove_chpi; only when the data are filtered, and
  not after Maxwell filtering: MaxFilter removes or reshapes the sines, and
  MNE fits them on the original data only; ds_meg_example_1's coil bins hold
  no more power than their neighbors).
  Head motion reads the recording with them, ECG and EOG too. A low-pass filter
  passes the corner where a large sine is cut at the end of a recording into
  its last milliseconds (ds_camcan CC320904, two minutes: MEG0922's
  whole-recording STD 7.5 % above that without its outer second, 13 channels
  more than 1 %); with the sines removed, within 0.3 %, none.
* ``AMPLITUDE_CHECK``: each channel type's typical amplitude (the median of
  its channels' standard deviation over the analyzed recording, as the STD
  measure computes it) against what that kind of sensor can record
  (:data:`AMPLITUDE_LIMITS`): outside it, a warning, in the record and the
  log. Never rescaled: an amplitude outside it is the file's (ds_007262 holds
  microvolts as volts).
"""
from __future__ import annotations

from typing import Dict

import mne
import numpy as np

PROJECTORS_DESCRIPTION = (
    "The projectors (SSP) the recording's file holds without having applied them (in_file, by their names): "
    "applied to the data before every measure when [GENERAL] apply_projectors is True (applied), none applied "
    "otherwise: the data as recorded. setting: apply_projectors as the calculation read it.")

#: The time step of :func:`mne.chpi.filter_chpi` (s): the coils' amplitudes
#: are fitted every 50 ms (MNE's default, 10 ms, removes the same corner of
#: the low-pass to four digits and the lines to below their neighbors' power
#: as well, in twice the time: 8.9 against 4.5 s for two minutes of a
#: 306-channel MEGIN recording; 100 ms left lines up to a third of their
#: neighbors' power). The window is MNE's own ('auto': the shortest that
#: tells the coils' and the line's frequencies apart).
CHPI_T_STEP = 0.05

CHPI_DESCRIPTION = (
    "The continuous head localization (cHPI) coils' sines, at the frequencies the recording's information gives "
    "(frequencies, Hz): removed from the copies every measure but head motion, ECG and EOG reads, before they are "
    "filtered (removed; why_not says why not: no coils, a setting, or Maxwell filtering), with MNE's filter_chpi (its own window, a time step of t_step_s; the line frequency and "
    "its harmonics fitted beside the coils, not removed: the PSD measures them), when [Filtering] remove_chpi and "
    "apply_filtering are True (setting: remove_chpi as read). Head motion reads the recording with them.")

#: What the typical amplitude of each channel type can be, ``(low, high,
#: unit, why)``: outside it no sensor of that kind records.
AMPLITUDE_LIMITS = {
    'eeg': (1e-8, 1.0, 'V',
            "scalp EEG is 10 to 100 microvolts (Teplan 2002, Measurement Science Review 2(2)); no EEG amplifier "
            "records more than about half a volt (input ranges: BioSemi ActiveTwo 262 mV, Brain Products "
            "actiCHamp 400 mV) nor less than its own noise, 0.2 to 1 microvolt rms"),
    'mag': (1e-15, 1e-6, 'T',
            "the brain's fields are 10 femtotesla to a few picotesla, a SQUID's own noise 2 to 5 fT per root hertz "
            "(tens of fT rms over the band), the urban noise outside a shielded room 0.1 to 1 microtesla "
            "(Hamalainen et al. 1993, Reviews of Modern Physics 65, Fig. 1)"),
    'grad': (1e-14, 1e-4, 'T/m',
             "planar gradiometers' own noise is 2 to 4 fT/cm per root hertz (picotesla per meter rms over the "
             "band); a microtesla across their 17 mm baseline is 6e-5 T/m (Hamalainen et al. 1993). CTF and KIT "
             "axial gradiometers, in tesla, fall in the same range"),
}

AMPLITUDE_DESCRIPTION = (
    "Each channel type's typical amplitude (typical: the median of its channels' standard deviation over the "
    "analyzed recording, the copy the STD measure reads, in unit) against what that kind of sensor can record "
    "(low to high, with why): plausible False and a warning when it is outside. Never rescaled. A Laplacian "
    "reference's channels (V/m2) are not checked.")

#: Rows of channels whose standard deviation is computed at once (a
#: recording's data are not copied whole for it).
_ROWS = 16


def projectors(raw, apply: bool) -> dict:
    """The record of the projectors ``raw``'s file holds unapplied (a raw
    read lazily or loaded, changed in place), applied to it when ``apply``
    ([GENERAL] apply_projectors); said in the log."""
    held = [p['desc'] for p in raw.info['projs'] if not p['active']]
    if apply and held:
        raw.apply_proj(verbose=False)
    applied = held if apply else []
    if held:
        print(f'___MEGqc___: The file holds {len(held)} projector(s) not applied ({", ".join(held)}): '
              + ('applied to the data before every measure ([GENERAL] apply_projectors).' if apply
                 else 'not applied, the data analyzed as recorded ([GENERAL] apply_projectors is False).'))
    return {'description': PROJECTORS_DESCRIPTION, 'setting': bool(apply), 'in_file': held, 'applied': applied}


def _maxwell_filtered(info) -> bool:
    """True when the recording's history records Maxwell filtering (MaxFilter,
    MNE's maxwell_filter): MNE's own test before it fits the coils' sines,
    which it then warns may not work (``mne.chpi._setup_hpi_amplitude_fitting``)."""
    return any(len((entry.get('max_info') or {}).get('sss_info') or {}) for entry in info.get('proc_history') or [])


def _chpi_kept(raw, filtering_settings: dict) -> str:
    """Why the coils' sines are kept ("": they are removed)."""
    if not filtering_settings.get('remove_chpi', True):
        return 'kept: [Filtering] remove_chpi is False'
    if filtering_settings.get('apply_filtering') is not True:
        return 'kept: the data are not filtered ([Filtering] apply_filtering is False)'
    if _maxwell_filtered(raw.info):
        return ('none removed: the recording was Maxwell filtered (MaxFilter), which removes or reshapes the '
                'coils\' sines, and MNE fits them on the original data only')
    return ''


def remove_chpi(raw, filtering_settings: dict) -> Dict[str, dict]:
    """The coils' sines removed from the loaded ``raw`` (in place) as
    ``[Filtering]`` asks, at the original rate, before any filter; its record
    under ``CHPI`` (nothing for a recording without MEG channels)."""
    if not len(mne.pick_types(raw.info, meg=True, ref_meg=False, exclude=[])):
        return {}
    freqs = [float(f) for f in mne.chpi.get_chpi_info(raw.info, on_missing='ignore')[0]]
    kept = _chpi_kept(raw, filtering_settings) if freqs else 'none: the recording holds no cHPI coils'
    if not kept:
        mne.chpi.filter_chpi(raw, include_line=False, t_step=CHPI_T_STEP, verbose='ERROR')
        print(f'___MEGqc___: The cHPI coils\' sines ({", ".join(f"{f:g}" for f in freqs)} Hz) removed from the '
              'copies the measures read, before the filters (MNE filter_chpi; [Filtering] remove_chpi).')
    return {'CHPI': {'description': CHPI_DESCRIPTION, 'setting': bool(filtering_settings.get('remove_chpi', True)),
                     'frequencies': freqs, 'removed': not kept, 'why_not': kept, 't_step_s': CHPI_T_STEP}}


def _typical(raw, picks) -> float:
    """The median over the channels ``picks`` of each one's standard
    deviation over ``raw`` (its data, :data:`_ROWS` rows at a time)."""
    stds = [np.std(raw.get_data(picks=picks[first:first + _ROWS]), axis=1) for first in range(0, len(picks), _ROWS)]
    return float(np.median(np.concatenate(stds)))


def _checked(kind: str, typical: float) -> dict:
    low, high, unit, why = AMPLITUDE_LIMITS[kind]
    plausible = bool(low <= typical <= high)
    warning = '' if plausible else (
        f"The {kind} channels' typical amplitude, {typical:.3g} {unit} (median STD), is outside what such a "
        f"sensor can record ({low:g} to {high:g} {unit}): the file's values are very likely in another unit than "
        "it says. Nothing was rescaled.")
    if warning:
        print(f'___MEGqc___: WARNING: {warning}')
    return {'typical': typical, 'unit': unit, 'low': low, 'high': high, 'plausible': plausible, 'warning': warning,
            'why': why}


def amplitude_check(raw, channels: dict) -> dict:
    """The record of each channel type's typical amplitude in ``raw`` (the
    loaded amplitude copy: filtered and resampled as the STD measure reads
    it) against :data:`AMPLITUDE_LIMITS`; ``channels``: the channels of each
    type MEEGqc analyzes (``choose_channels``)."""
    record = {'description': AMPLITUDE_DESCRIPTION}
    for kind in AMPLITUDE_LIMITS:
        names = [n for n in channels.get(kind, []) if n in raw.ch_names]
        if not names or 'csd' in raw.get_channel_types(picks=names):
            record[kind] = None
            continue
        record[kind] = _checked(kind, _typical(raw, names))
    return record
