"""The type of each channel of a recording, from its dataset's ``channels.tsv``.

A type ``channels.tsv`` gives replaces the one MNE read from the file (an EEG
format types every channel EEG: its EOG, ECG and EMG leads too). A channel
``channels.tsv`` types ``n/a`` keeps the type the file gives it, unless that is
EEG, the type every EEG reader gives a channel it knows nothing about: such a
channel is typed by its name (:func:`type_by_name`), and stays EEG when its
name says nothing. ds007347 types every channel ``n/a``, and its
polysomnography leads (eyes, chin, heart, legs, breathing) entered the EEG
average reference.

The names, matched ignoring case, each a rule MNE or the recording systems use:

* MNE's own: a name that starts with a type word of MNE's EDF reader (it reads
  ``ECG ECG1`` as an ECG channel: ``mne.io.edf.edf.CH_TYPE_MAPPING``), here
  followed by at most one letter, then anything but a letter (``ECG``,
  ``ECG2``, ``ECGL``, ``ECG-V1``, ``EOGH``, ``EMG_chin``, ``RESP``, ``SaO2``);
  EEG and the intracranial words are left out, which would type nothing new.
* The channel names of polysomnography (the AASM scoring manual and the
  systems that record it), each with or without a number, a side or a
  midline letter (L, R, Z), ``DR`` and a pole (``+``, ``-``) after it:
  ``EKG`` the heart; ``HEOG``, ``VEOG`` (and ``LEOG``, ``REOG``, ``HEO``,
  ``VEO``) the eyes, and ``E1``, ``E2`` when the recording has no other
  ``E<number>`` channel (an EGI cap names its EEG electrodes ``E1`` to
  ``E256``); ``Chin``, ``LAT``, ``RAT``, ``Leg``, ``RLeg``, ``LLeg`` muscles
  (the chin and the anterior tibialis); ``Chest``, the abdomen (its short
  forms too), ``Thor``, ``Flow``, ``Airflow``, ``XFlow``, ``Nasal``,
  ``Therm``, ``Pressure`` (nasal), ``XSum``, ``XVolume`` and ``RR`` (the
  inductance belts' sum, volume and rate) breathing; ``SpO2``, ``OSat``,
  ``Pleth``, ``Pulse``, ``PR``, ``HR``, ``PPG`` and ``PTT`` the blood's oxygen
  and the pulse; ``Trig`` a trigger; ``Snore``, ``Pos`` (body position),
  ``Elevation``, ``Activity`` and the systems' auxiliary inputs ``DC<n>`` and
  ``DIF<n>``, none of them an EEG electrode, other channels. A name none of
  these says (``X28``, ``Phase``) stays EEG.
"""
from __future__ import annotations

import re
from typing import Dict, Optional, Sequence, Tuple

import mne

#: channels.tsv's type (upper case) as MNE's channel type.
BIDS_TO_MNE = {
    'EEG': 'eeg',
    'EOG': 'eog',
    'VEOG': 'eog',
    'HEOG': 'eog',
    'EMG': 'emg',
    'ECG': 'ecg',
    'MISC': 'misc',
    'STIM': 'stim',
    'REF': 'eeg',      # Reference EEG channels stay as EEG
    'TRIG': 'stim',
    'BIO': 'bio',
    'RESP': 'resp',
}

#: A channels.tsv type that gives none: ``n/a`` (pandas reads it as NaN), or empty.
UNTYPED = frozenset({'N/A', 'NAN', 'NA', ''})

#: The type words of MNE's EDF reader (``mne.io.edf.edf.CH_TYPE_MAPPING``),
#: as MNE's channel types, but EEG and the intracranial ones.
MNE_TYPE_WORDS = {'ECG': 'ecg', 'EOG': 'eog', 'EMG': 'emg', 'RESP': 'resp', 'BIO': 'bio', 'SAO2': 'bio',
                  'TEMP': 'temperature', 'MISC': 'misc', 'STIM': 'stim'}

#: The polysomnography names (module docstring), each a whole name but for
#: what may follow it.
PSG_NAMES = (
    ('ecg', r'EKG'),
    ('eog', r'(?:H|V|L|R)EOG|HEO|VEO'),
    ('emg', r'CHIN|LAT|RAT|[RL]?LEG'),
    ('resp', r'CHEST|ABDO?(?:MEN)?|THOR(?:AX)?|(?:AIR|X)?FLOW|NASAL|THERM|PRESSURE|XSUM|XVOLUME|RR'),
    ('bio', r'SPO2|OSAT|PLETH|PULSE|PR|HR|PPG|PTT'),
    ('stim', r'TRIG'),
    ('misc', r'SNORE|POS(?:ITION)?|ELEVATION|ACTIVITY|DC\d+|DIF\d+'),
)
_WORDS = re.compile(r'(%s)[A-Z]?(?![A-Z])' % '|'.join(MNE_TYPE_WORDS))
_PSG = [(kind, re.compile(r'(?:%s)(?:[-_ ]?(?:\d+|[LRZ]|DR))?[+-]?' % pattern)) for kind, pattern in PSG_NAMES]
_EYE = re.compile(r'E[12]')
_NUMBERED = re.compile(r'E\d+')


def type_by_name(name: str, names: Sequence[str]) -> Optional[str]:
    """The MNE type the channel ``name`` of a recording holding the channels
    ``names`` has by its name (module docstring), None when its name says
    none."""
    upper = name.strip().upper()
    word = _WORDS.match(upper)
    if word:
        return MNE_TYPE_WORDS[word.group(1)]
    for kind, pattern in _PSG:
        if pattern.fullmatch(upper):
            return kind
    numbered = {n.strip().upper() for n in names if _NUMBERED.fullmatch(n.strip().upper())}
    return 'eog' if _EYE.fullmatch(upper) and numbered <= {'E1', 'E2'} else None


def _typed(raw, name: str, bids_type: str) -> Tuple[Optional[str], bool]:
    """``(the type channels.tsv gives the channel name, typed by its name)``:
    None when it keeps the type the file gives it."""
    if bids_type in UNTYPED:
        if mne.channel_type(raw.info, raw.ch_names.index(name)) != 'eeg':
            return None, False
        return type_by_name(name, raw.ch_names), True
    return BIDS_TO_MNE.get(bids_type), False


def corrections(raw, channels_df) -> Tuple[Dict[str, str], Dict[str, str]]:
    """The channels of ``raw`` whose type ``channels_df`` (a channels.tsv
    with columns name and type) changes: ``(from their channels.tsv type, by
    their name)``, each channel name with its new MNE type."""
    from_tsv, by_name = {}, {}
    present = set(raw.ch_names)
    for name, value in zip(channels_df['name'], channels_df['type']):
        name = str(name).strip()
        if name not in present:
            continue
        target, named = _typed(raw, name, str(value).strip().upper())
        if target is not None and target != mne.channel_type(raw.info, raw.ch_names.index(name)):
            (by_name if named else from_tsv)[name] = target
    return from_tsv, by_name


def _listed(changed: Dict[str, str]) -> str:
    items = list(changed.items())
    return ", ".join(f"{k}→{v}" for k, v in items[:10]) + ("..." if len(items) > 10 else "")


def said(from_tsv: Dict[str, str], by_name: Dict[str, str], after: str = '') -> str:
    """What was changed, in the sentence the report shows (``after``: how,
    when the conflicting projectors had to go first)."""
    parts = [f'Corrected channel types from BIDS channels.tsv for {len(from_tsv)} channel(s){after}: '
             f'{_listed(from_tsv)}'] if from_tsv else []
    if by_name:
        parts.append(f'Typed by their names, channels.tsv giving no type (n/a), {len(by_name)} channel(s){after}: '
                     f'{_listed(by_name)}')
    return '. '.join(parts)


def _without_projectors_of(raw, names) -> None:
    """Remove the projectors not applied yet that hold any of the channels
    ``names`` (MNE refuses to retype a channel a projector holds), each said.
    An applied one cannot be removed: the retyping then fails, said. (Up to
    1.2.0 they were assigned away, which MNE refuses: the recording failed.)"""
    for index in reversed(range(len(raw.info['projs']))):
        proj = raw.info['projs'][index]
        if set(proj['data'].get('col_names', [])) & set(names) and not proj['active']:
            print(f'___MEGqc___: Removing projector "{proj["desc"]}" '
                  f'that conflicts with channel type correction.')
            raw.del_proj(index)


def apply_channel_types(raw, channels_df) -> str:
    """Retype the channels of ``raw`` (in place) as ``channels_df`` says
    (:func:`corrections`); returns the sentence that says so ("" when
    nothing changed). A projector holding a channel retyped is removed and
    the retyping tried again; a failure is said, the types left as they were."""
    from_tsv, by_name = corrections(raw, channels_df)
    changed = {**from_tsv, **by_name}
    if not changed:
        print('___MEGqc___: BIDS channels.tsv found: all channel types already match MNE detection.')
        return ''
    try:
        try:
            raw.set_channel_types(changed)
            text = said(from_tsv, by_name)
        except RuntimeError:
            _without_projectors_of(raw, changed)
            raw.set_channel_types(changed)
            text = said(from_tsv, by_name, ' (after removing conflicting projectors)')
    except Exception as exc:
        text = f'Failed to apply BIDS channel type corrections: {exc}'
        print(f'___MEGqc___: WARNING: {text}')
        return text
    print(f'___MEGqc___: {text}')
    return text
