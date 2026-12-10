"""The EEG reference MEEGqc applies to a recording's data before any measure
reads it (``[EEG] reference_method``).

The reference is applied ONCE, to the data, after the recording is cropped
and before any temporary copy is made, so every measure (the whole-recording
and per-epoch STD and PtP, the PSD, the aperiodic slope, muscle, drift, ECG
and EOG) reads the same referenced signal. Earlier versions added the
average reference as an MNE projector, which only the epochs applied: the
whole-recording measures and the spectra read the recorded reference.

The options (the setting's value, its words read ignoring case):

- ``average`` (default): the mean of the EEG channels, those marked bad in
  the dataset's ``channels.tsv`` left out of it (MNE's
  ``set_eeg_reference(ref_channels=...)``);
- ``robust_average``: PREP's robust average (:mod:`meg_qc.calculation.robust_reference`):
  broken channels found and left out, again until the set is stable;
- ``median``: each sample's median over the good channels;
- ``REST``: the Reference Electrode Standardization Technique, MNE's, with a
  sphere head model fitted to the electrodes (it needs every electrode's
  position);
- ``laplacian``: the surface Laplacian (current source density), MNE's; the
  channels become ``csd`` channels in V/m²; electrodes without a position or
  marked bad have no value and are left out of every measure;
- ``bipolar``: each pair of ``[EEG] bipolar_pairs`` (MNE's
  ``set_bipolar_reference``), a channel named ``A-B`` at the midpoint of its
  electrodes; electrodes in no pair are left out of every measure;
- ``none``: the recording as recorded;
- channel names (``Cz``; ``M1, M2``, matched ignoring case): their mean.

A choice that is not possible for a recording (REST without positions, named
channels it does not have, no bipolar pair) keeps the recorded reference and
says why. Bad channels are never written into ``raw.info['bads']``: MNE's
functions leave such channels out silently.

What was done is an :class:`AppliedReference`: its sentence goes into the
report, its fields into the recording's simple metrics (``EEG``/``reference``).
Qt-free; NumPy and MNE.
"""
from __future__ import annotations

import csv
import json
import re
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from meg_qc.calculation.positions import beside, has_position, sphere_center

#: The words ``[EEG] reference_method`` takes (read ignoring case); any other
#: value names the reference channels.
METHODS = ("average", "robust_average", "median", "REST", "laplacian", "bipolar", "none")
DEFAULT_METHOD = "average"
#: What a value naming channels is called in the outputs.
CHANNELS = "channels"
#: The words ``[EEG] bipolar_pairs`` takes; any other value lists pairs.
PAIR_SETS = ("longitudinal", "transverse", "nearest")
DEFAULT_PAIRS = "longitudinal"

#: The longitudinal bipolar montage, the "double banana" (ACNS Guideline 3,
#: Acharya et al. 2016, LB-18.1): left temporal, left parasagittal, midline,
#: right parasagittal, right temporal chains, front to back.
LONGITUDINAL = (("Fp1", "F7"), ("F7", "T7"), ("T7", "P7"), ("P7", "O1"),
                ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
                ("Fz", "Cz"), ("Cz", "Pz"),
                ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
                ("Fp2", "F8"), ("F8", "T8"), ("T8", "P8"), ("P8", "O2"))
#: The transverse bipolar montage (ACNS Guideline 3, TB): rows left to right,
#: front to back.
TRANSVERSE = (("F7", "Fp1"), ("Fp1", "Fp2"), ("Fp2", "F8"),
              ("F7", "F3"), ("F3", "Fz"), ("Fz", "F4"), ("F4", "F8"),
              ("A1", "T7"), ("T7", "C3"), ("C3", "Cz"), ("Cz", "C4"), ("C4", "T8"), ("T8", "A2"),
              ("P7", "P3"), ("P3", "Pz"), ("Pz", "P4"), ("P4", "P8"),
              ("P7", "O1"), ("O1", "O2"), ("O2", "P8"))
#: The older 10-20 names of the same places (and the mastoids for the ears),
#: tried when a recording lacks a name of the montages above.
SAME_PLACE = {"T7": ("T3",), "T8": ("T4",), "P7": ("T5",), "P8": ("T6",), "A1": ("M1",), "A2": ("M2",)}
#: A Laplacian needs this many electrodes at least.
MIN_LAPLACIAN = 4
#: The unit of the EEG channels after each reference.
UNIT = "V"
CSD_UNIT = "V/m²"


class ReferenceNotPossible(ValueError):
    """The chosen reference cannot be applied to this recording; the
    message says why."""


def parse_method(text) -> Tuple[str, List[str]]:
    """``[EEG] reference_method``: ``(method, channels)``, the method one of
    :data:`METHODS` (blank: the default) with no channels, or
    :data:`CHANNELS` with the names the value lists (comma separated)."""
    value = str(text or "").strip()
    if not value:
        return DEFAULT_METHOD, []
    for method in METHODS:
        if value.lower() == method.lower():
            return method, []
    return CHANNELS, [name.strip() for name in value.split(",") if name.strip()]


def parse_pairs(text) -> Tuple[str, List[str]]:
    """``[EEG] bipolar_pairs``: ``(set, items)``, the set one of
    :data:`PAIR_SETS` (blank: the default) with no items, or ``"typed"``
    with the pairs as written (``Fp1-F7``), comma separated. A value that is
    neither is a ValueError."""
    value = str(text or "").strip()
    if not value:
        return DEFAULT_PAIRS, []
    for name in PAIR_SETS:
        if value.lower() == name:
            return name, []
    items = [item.strip() for item in value.split(",") if item.strip()]
    if not items or any("-" not in item.strip("-") for item in items):
        raise ValueError("it must be longitudinal, transverse, nearest, or pairs of channels such as Fp1-F7, F7-T7")
    return "typed", items


@dataclass
class AppliedReference:
    """What the EEG reference step did to a recording."""

    #: ``[EEG] reference_method`` as written.
    setting: str = DEFAULT_METHOD
    #: The method asked for: one of :data:`METHODS`, or :data:`CHANNELS`.
    method: str = DEFAULT_METHOD
    #: What the data carry now: the method, or ``none`` (nothing applied).
    applied: str = "none"
    #: Why the method asked for was not applied ("" when it was).
    not_possible: str = ""
    #: The recording's own reference as its eeg.json states it
    #: (``EEGReference``, as written; "" when not stated), the file, and its
    #: ``Manufacturer``.
    recorded: str = ""
    recorded_from: str = ""
    manufacturer: str = ""
    #: The channels the reference is computed from (averaged, named, the
    #: median's or REST's), in the recording's order.
    channels: List[str] = field(default_factory=list)
    #: Channels left out of computing it, each with why (``marked bad`` in
    #: channels.tsv or the recording, or the robust average's kinds).
    excluded: Dict[str, List[str]] = field(default_factory=dict)
    #: Bipolar: the pairs, as their channels are named (``Fp1-F7``).
    pairs: List[str] = field(default_factory=list)
    #: EEG channels left out of every measure (bipolar: in no pair;
    #: laplacian: no position or marked bad).
    left_out: List[str] = field(default_factory=list)
    #: EEG channels without a position.
    unplaced: List[str] = field(default_factory=list)
    #: The unit of the EEG channels' values now.
    unit: str = UNIT
    #: Facts of the method (the robust average's iterations, the sphere of
    #: REST and the Laplacian).
    details: Dict[str, object] = field(default_factory=dict)
    #: The sentence the report says it with.
    sentence: str = ""

    def as_json(self) -> dict:
        """The fields, for the recording's simple metrics."""
        return {"setting": self.setting, "method": self.method, "applied": self.applied,
                "not_possible": self.not_possible, "recorded": self.recorded,
                "recorded_from": self.recorded_from, "manufacturer": self.manufacturer,
                "channels": list(self.channels), "excluded": {k: list(v) for k, v in self.excluded.items()},
                "pairs": list(self.pairs), "left_out": list(self.left_out), "unplaced": list(self.unplaced),
                "unit": self.unit, "details": dict(self.details), "description": self.sentence}


# --------------------------------------------------------------------------- #
# What the dataset says
# --------------------------------------------------------------------------- #
def _sidecar(recording: Path) -> Tuple[dict, str]:
    """The recording's eeg.json, BIDS inheritance applied (the file beside
    it, then the same name in the folders above, up to the dataset), and
    the nearest file's name."""
    recording = Path(recording)
    merged: dict = {}
    nearest = ""
    folder = recording.parent
    for _level in range(4):
        for path in reversed(beside(folder / recording.name, "eeg", (".json",))):
            try:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                merged = {**data, **merged} if merged else data
                nearest = nearest or path.name
        if (folder / "dataset_description.json").is_file():
            break
        folder = folder.parent
    return merged, nearest


def recorded_reference(file_path) -> Tuple[str, str, str]:
    """``(EEGReference, file, Manufacturer)`` as the recording's eeg.json
    writes them ("" for what it does not state)."""
    try:
        meta, name = _sidecar(Path(file_path))
    except OSError:
        return "", "", ""
    def text(key):
        value = meta.get(key, "")
        return "" if value is None else str(value)
    return text("EEGReference"), name if meta.get("EEGReference") is not None else "", text("Manufacturer")


def marked_bad(file_path) -> List[str]:
    """The channels the recording's channels.tsv marks bad (``status``)."""
    found = beside(Path(file_path), "channels", (".tsv",))
    if not found:
        return []
    try:
        with open(found[0], encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
    except (OSError, csv.Error):
        return []
    return [row["name"] for row in rows if row.get("name") and str(row.get("status", "")).strip().lower() == "bad"]


def no_true_reference(recorded: str, manufacturer: str) -> bool:
    """A system that records against no true reference: BioSemi's CMS."""
    return bool(re.search(r"\bcms\b", recorded, re.IGNORECASE)) or "biosemi" in manufacturer.lower()


# --------------------------------------------------------------------------- #
# Applying it
# --------------------------------------------------------------------------- #
def _eeg_names(raw) -> List[str]:
    import mne

    return [raw.ch_names[i] for i in range(len(raw.ch_names)) if mne.channel_type(raw.info, i) == "eeg"]


@contextmanager
def _bads_as(raw, bads: Sequence[str]) -> Iterator[None]:
    """``raw.info['bads']`` set to ``bads`` for one MNE call, restored
    after: MNE leaves its bads out of the channels a reference is applied
    to."""
    kept = list(raw.info["bads"])
    raw.info["bads"] = list(bads)
    try:
        yield
    finally:
        raw.info["bads"] = kept


def _by_name(names: Sequence[str], wanted: Sequence[str]) -> Tuple[List[str], List[str]]:
    """``wanted`` matched to ``names`` ignoring case: ``(found, missing)``."""
    lower = {n.lower(): n for n in names}
    found = [lower[w.lower()] for w in wanted if w.lower() in lower]
    missing = [w for w in wanted if w.lower() not in lower]
    return found, missing


def _listed(names: Sequence[str], limit: int = 12) -> str:
    names = list(names)
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" and {len(names) - limit} more"


@contextmanager
def _by_mne(what: str) -> Iterator[None]:
    """One step of MNE's, made before anything of the data has changed (MNE
    checks what it needs before it changes them): its failure is a
    reference not possible, in MNE's words, and the recorded reference is
    kept. Running out of memory is no question of the reference and is
    raised as it is."""
    try:
        yield
    except (ReferenceNotPossible, MemoryError):
        raise
    except Exception as why:  # any failure of MNE's: the recording keeps its recorded reference
        raise ReferenceNotPossible(f"MNE could not compute {what} ({type(why).__name__}: {why})") from None


def _set_reference(raw, ref_channels: Sequence[str]) -> None:
    """MNE's reference to the mean of ``ref_channels``, applied to the data
    of every EEG channel."""
    with _by_mne("the reference"), _bads_as(raw, []), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_eeg_reference(ref_channels=list(ref_channels), projection=False, ch_type="eeg", verbose=False)


@dataclass
class _Case:
    """What every reference handler is given: the recording's EEG channels,
    those marked bad, the settings, the channels a value names, the same
    recording's reference worked out before, and the record it fills in."""

    eeg: List[str]
    bads: List[str]
    settings: dict
    named: List[str]
    known: Optional[AppliedReference]
    out: AppliedReference

    @property
    def good(self) -> List[str]:
        return [ch for ch in self.eeg if ch not in self.bads]


def _none(raw, case: _Case):
    return raw


def _average(raw, case: _Case):
    good = [ch for ch in case.eeg if ch not in case.bads]
    if not good:
        raise ReferenceNotPossible("every EEG channel is marked bad")
    _set_reference(raw, good)
    case.out.channels = good
    return raw


def _robust_found(raw, case: _Case) -> Tuple[List[str], Dict[str, List[str]], dict]:
    """The robust average's channels, those it left out with why, and its
    facts: from ``case.known`` when the recording was referenced before."""
    from meg_qc.calculation.robust_reference import DEFAULTS, WORDS, robust_channels

    if case.known is not None and case.known.applied == "robust_average":
        return list(case.known.channels), {k: list(v) for k, v in case.known.excluded.items()}, dict(case.known.details)
    try:
        found = robust_channels(raw.get_data(picks=case.eeg), case.eeg, raw.info["sfreq"], manual=case.bads,
                                settings={k: case.settings[k] for k in DEFAULTS if k in case.settings}, copy=False)
    except ValueError as why:
        raise ReferenceNotPossible(str(why)) from None
    excluded = {ch: [WORDS.get(kind, kind) for kind in kinds] for ch, kinds in found.excluded.items()}
    return found.good, excluded, {"iterations": found.iterations}


def _robust(raw, case: _Case):
    good, excluded, details = _robust_found(raw, case)
    if len(good) < 2:
        raise ReferenceNotPossible("fewer than two EEG channels are good enough for the robust average")
    _set_reference(raw, good)
    case.out.channels, case.out.excluded, case.out.details = good, excluded, details
    return raw


def _median(raw, case: _Case):
    import mne

    if not case.good:
        raise ReferenceNotPossible("every EEG channel is marked bad")
    rows = np.array([raw.ch_names.index(ch) for ch in case.eeg])
    take = np.isin(case.eeg, case.good)
    data = raw._data
    step = 1 << 15
    for start in range(0, data.shape[1], step):
        block = data[rows, start:start + step]
        block -= np.median(block[take], axis=0)
        data[rows, start:start + step] = block
    with raw.info._unlock():
        raw.info["custom_ref_applied"] = mne.io.constants.FIFF.FIFFV_MNE_CUSTOM_REF_ON
    case.out.channels = case.good
    return raw


def _electrode_sphere(raw, names: Sequence[str]) -> Tuple[np.ndarray, float]:
    """A sphere through the electrodes ``names`` (head frame, m): its center
    and radius."""
    points = np.array([raw.info["chs"][raw.ch_names.index(ch)]["loc"][:3] for ch in names], dtype=float)
    center = sphere_center(points)
    return center, float(np.median(np.linalg.norm(points - center, axis=1)))


#: REST's forward model per electrode layout, made once in a process.
_FORWARDS: Dict[tuple, object] = {}


def _layout_key(raw, names: Sequence[str]) -> tuple:
    return tuple((ch, tuple(np.round(raw.info["chs"][raw.ch_names.index(ch)]["loc"][:3] * 1e5).astype(int)))
                 for ch in names)


def _rest_forward(raw, names: Sequence[str]):
    """MNE's forward model for REST (its example: a sphere head model, a
    volume source space of 15 mm, sources 30 mm in from the scalp), for the
    electrodes ``names``; made once per layout and kept."""
    import mne

    key = _layout_key(raw, names)
    if key not in _FORWARDS:
        if len(_FORWARDS) >= 8:
            _FORWARDS.clear()
        center, radius = _electrode_sphere(raw, names)
        info = mne.pick_info(raw.info, [raw.ch_names.index(ch) for ch in names])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sphere = mne.make_sphere_model(r0=center, head_radius=radius, verbose=False)
            src = mne.setup_volume_source_space(sphere=sphere, exclude=30.0, pos=15.0, verbose=False)
            _FORWARDS[key] = mne.make_forward_solution(info, trans=None, src=src, bem=sphere, meg=False,
                                                       eeg=True, verbose=False)
    return _FORWARDS[key]


def _sphere_facts(center: np.ndarray, radius: float) -> dict:
    return {"sphere_center_m": [round(float(v), 5) for v in center], "sphere_radius_m": round(radius, 5)}


def _rest_ready(forward, names: Sequence[str]) -> None:
    """What MNE's REST computes only AFTER it has average-referenced the
    data in place (the forward model's electrodes ``names`` picked, the
    pseudo-inverse of their average-referenced gain), computed first, as
    MNE computes it: a failure there would leave the data half-referenced."""
    import mne
    from mne.utils import pinv

    gain = mne.pick_channels_forward(forward, list(names), ordered=True, verbose=False)["sol"]["data"]
    if gain.shape[0] != len(names):
        raise ReferenceNotPossible("REST's forward model lacks some of the electrodes")
    pinv(gain - np.mean(gain, axis=0, keepdims=True), rtol=1e-6)


def _rest(raw, case: _Case):
    good = case.good
    unplaced = [ch for ch in good if ch in case.out.unplaced]
    if unplaced:
        raise ReferenceNotPossible(f"REST needs the position of every electrode it uses, and {len(unplaced)} have "
                                   f"none ({_listed(unplaced)})")
    if len(good) < MIN_LAPLACIAN:
        raise ReferenceNotPossible("REST needs at least four placed electrodes")
    with _by_mne("REST's forward model"):
        forward = _rest_forward(raw, good)
        _rest_ready(forward, good)
    first = raw.ch_names.index(good[0])
    before = raw._data[first].copy()
    others = [ch for ch in case.eeg if ch not in good]
    with _by_mne("REST"), _bads_as(raw, others), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_eeg_reference("REST", forward=forward, ch_type="eeg", verbose=False)
    # REST's signal, taken from a channel it referenced, is subtracted from
    # the channels left out of computing it too.
    signal = before - raw._data[first]
    for ch in others:
        raw._data[raw.ch_names.index(ch)] -= signal
    case.out.channels, case.out.details = good, _sphere_facts(*_electrode_sphere(raw, good))
    return raw


def _csd(raw, use: Sequence[str]) -> dict:
    """MNE's current source density of ``raw``'s EEG channels, in place,
    with MNE's sphere fitted to the head's digitized points, else (none) a
    sphere fitted to the electrodes ``use``; what sphere, as facts."""
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            mne.preprocessing.compute_current_source_density(raw, sphere="auto", copy=False, verbose=False)
            return {"sphere": "fitted by MNE to the head's digitized points"}
        except (RuntimeError, ValueError):
            center, radius = _electrode_sphere(raw, use)
            mne.preprocessing.compute_current_source_density(raw, sphere=(*center, radius), copy=False,
                                                             verbose=False)
            return {"sphere": "fitted to the electrodes", **_sphere_facts(center, radius)}


@contextmanager
def _as_misc(raw, names: Sequence[str]) -> Iterator[None]:
    """The channels ``names`` of kind misc for one MNE call, their kind
    restored after (their data are not touched): MNE's current source
    density then leaves them out, and nothing is dropped before it has
    worked."""
    from mne.io.constants import FIFF

    rows = [raw.ch_names.index(ch) for ch in names]
    kinds = [raw.info["chs"][row]["kind"] for row in rows]
    for row in rows:
        raw.info["chs"][row]["kind"] = FIFF.FIFFV_MISC_CH
    try:
        yield
    finally:
        for row, kind in zip(rows, kinds):
            raw.info["chs"][row]["kind"] = kind


def _laplacian(raw, case: _Case):
    use = [ch for ch in case.eeg if ch not in case.bads and ch not in case.out.unplaced]
    if len(use) < MIN_LAPLACIAN:
        raise ReferenceNotPossible(f"a Laplacian needs at least {MIN_LAPLACIAN} placed electrodes that are not "
                                   f"marked bad; this recording has {len(use)}")
    left_out = [ch for ch in case.eeg if ch not in use]
    with _by_mne("the surface Laplacian"), _as_misc(raw, left_out):
        details = _csd(raw, use)
    if left_out:
        raw.drop_channels(left_out)
    case.out.details = details
    case.out.channels, case.out.left_out, case.out.unit = use, left_out, CSD_UNIT
    return raw


def _resolve_pair(item: str, names: Sequence[str]) -> Optional[Tuple[str, str]]:
    """A typed pair ``A-B`` as two of ``names`` (ignoring case); a name
    holding a hyphen is found by trying every hyphen."""
    lower = {n.lower(): n for n in names}
    parts = item.split("-")
    for cut in range(1, len(parts)):
        a, b = "-".join(parts[:cut]).strip(), "-".join(parts[cut:]).strip()
        if a.lower() in lower and b.lower() in lower:
            return lower[a.lower()], lower[b.lower()]
    return None


def _standard_name(name: str, lower: Dict[str, str]) -> Optional[str]:
    for candidate in (name, *SAME_PLACE.get(name, ())):
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def _nearest_pairs(raw, names: Sequence[str]) -> List[Tuple[str, str]]:
    """Each electrode with its nearest placed neighbor, the pair once."""
    if len(names) < 2:
        return []
    pos = np.array([raw.info["chs"][raw.ch_names.index(ch)]["loc"][:3] for ch in names], dtype=float)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=2)
    np.fill_diagonal(dist, np.inf)
    pairs, seen = [], set()
    for i, j in enumerate(np.argmin(dist, axis=1)):
        if frozenset((i, j)) not in seen:
            seen.add(frozenset((i, j)))
            pairs.append((names[i], names[j]))
    return pairs


def _montage_pairs(eeg: Sequence[str], montage) -> Tuple[List[Tuple[str, str]], List[str]]:
    """The pairs of a 10-20 montage the recording has (its names, or the
    older names of the same places), and those it lacks."""
    lower = {n.lower(): n for n in eeg}
    pairs, lacking = [], []
    for a, b in montage:
        name_a, name_b = _standard_name(a, lower), _standard_name(b, lower)
        if name_a and name_b:
            pairs.append((name_a, name_b))
        else:
            lacking.append(f"{a}-{b}")
    return pairs, lacking


def _typed_pairs(items: Sequence[str], eeg: Sequence[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """The pairs written out in ``[EEG] bipolar_pairs`` the recording has,
    and those it lacks (as written)."""
    found = [(item, _resolve_pair(item, eeg)) for item in items]
    return [p for _i, p in found if p], [i for i, p in found if not p]


def bipolar_pairs(raw, eeg: Sequence[str], spec: str, items: Sequence[str],
                  unplaced: Sequence[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """The pairs of ``[EEG] bipolar_pairs`` this recording has: ``(pairs,
    pairs it lacks)``, both by the recording's names."""
    if spec == "nearest":
        return _nearest_pairs(raw, [ch for ch in eeg if ch not in unplaced]), []
    if spec == "typed":
        return _typed_pairs(items, eeg)
    return _montage_pairs(eeg, LONGITUDINAL if spec == "longitudinal" else TRANSVERSE)


def _place_pairs(raw, pairs, names, positions: Dict[str, np.ndarray], unplaced: Sequence[str]) -> None:
    """Each pair's channel placed between its two electrodes (MNE gives it
    the anode's position; it stands for the signal between the two), its
    reference electrode the cathode; unplaced when either electrode is."""
    for (a, b), name in zip(pairs, names):
        loc = raw.info["chs"][raw.ch_names.index(name)]["loc"]
        if a not in unplaced and b not in unplaced:
            loc[:3] = (positions[a] + positions[b]) / 2
            loc[3:6] = positions[b]
        else:
            loc[:6] = 0.0


def _pairs_of(raw, case: _Case) -> Tuple[str, List[Tuple[str, str]], List[str]]:
    """``[EEG] bipolar_pairs`` for this recording: ``(set, pairs, pairs it
    lacks)``; none at all is not possible."""
    setting = case.settings.get("bipolar_pairs", DEFAULT_PAIRS)
    spec, items = parse_pairs(setting)
    pairs, lacking = bipolar_pairs(raw, case.eeg, spec, items, case.out.unplaced)
    if not pairs:
        why = ("the electrodes have no positions to find neighbors by" if spec == "nearest" else
               f"the recording has none of the pairs of bipolar_pairs = {setting}")
        raise ReferenceNotPossible(f"no bipolar pair: {why}")
    return spec, pairs, lacking


def _set_pairs(raw, pairs: Sequence[Tuple[str, str]], names: Sequence[str]):
    """MNE's bipolar reference: each pair a channel ``names[k]``, its two
    electrodes dropped."""
    import mne

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mne.set_bipolar_reference(raw, [a for a, _b in pairs], [b for _a, b in pairs], ch_name=list(names),
                                         drop_refs=True, copy=False, on_bad="ignore", verbose=False)


def _bipolar(raw, case: _Case):
    spec, pairs, lacking = _pairs_of(raw, case)
    positions = {ch: np.array(raw.info["chs"][raw.ch_names.index(ch)]["loc"][:3], dtype=float) for ch in case.eeg}
    names = [f"{a}-{b}" for a, b in pairs]
    used = {ch for pair in pairs for ch in pair}
    with _by_mne("the bipolar reference"):
        raw = _set_pairs(raw, pairs, names)
    left_out = [ch for ch in case.eeg if ch not in used]
    if left_out:
        raw.drop_channels(left_out)
    _place_pairs(raw, pairs, names, positions, case.out.unplaced)
    case.out.pairs, case.out.left_out, case.out.channels = names, left_out, sorted(used, key=list(case.eeg).index)
    case.out.details = {"pairs_from": spec, "pairs_lacking": lacking}
    case.out.excluded = {}
    return raw


def _named(raw, case: _Case):
    found, missing = _by_name(case.eeg, case.named)
    if missing:
        raise ReferenceNotPossible(f"the recording has no EEG channel named {_listed(missing)}")
    _set_reference(raw, found)
    case.out.channels = found
    case.out.excluded = {ch: v for ch, v in case.out.excluded.items() if ch not in found}
    return raw


#: What applies each option (:data:`METHODS`, and :data:`CHANNELS`).
_HANDLERS = {"none": _none, "average": _average, "robust_average": _robust, "median": _median, "REST": _rest,
             "laplacian": _laplacian, "bipolar": _bipolar, CHANNELS: _named}


def _stated(recorded: str) -> bool:
    return bool(recorded) and recorded.lower() != "n/a"


def _kept_sentence(out: AppliedReference) -> str:
    """The sentence when the data keep the recorded reference."""
    if out.not_possible:
        kept = out.recorded if _stated(out.recorded) else "not stated by the dataset"
        return (f"EEG reference: {out.setting} was not possible: {out.not_possible}. The recorded reference was "
                f"kept ({kept}).")
    recorded = f" (recorded against {out.recorded})" if _stated(out.recorded) else " (not stated by the dataset)"
    text = f"EEG reference: none applied, the recorded one kept{recorded}."
    if no_true_reference(out.recorded, out.manufacturer):
        text += (" BioSemi systems record against CMS, which is not a reference: the signals still carry the "
                 "noise common to all electrodes until a reference is chosen ([EEG] reference_method).")
    return text


def _what(out: AppliedReference, n_eeg: int) -> str:
    """What the data are referenced to, in words."""
    if out.applied == CHANNELS:
        return f"{out.channels[0]} (now zero)" if len(out.channels) == 1 else f"the mean of {', '.join(out.channels)}"
    return {
        "average": f"the average of {len(out.channels)} of the {n_eeg} EEG channels",
        "robust_average": f"the robust average (PREP) of {len(out.channels)} of the {n_eeg} EEG channels",
        "median": f"each sample's median over {len(out.channels)} of the {n_eeg} EEG channels",
        "REST": f"REST over {len(out.channels)} electrodes (a sphere head model)",
        "laplacian": f"the surface Laplacian of {len(out.channels)} electrodes (values in {CSD_UNIT})",
        "bipolar": f"{len(out.pairs)} bipolar pairs ({out.details.get('pairs_from')})",
    }[out.applied]


def _sentence(out: AppliedReference, n_eeg: int) -> str:
    if out.applied == "none":
        return _kept_sentence(out)
    recorded = f" (recorded against {out.recorded})" if _stated(out.recorded) else ""
    excluded = (f"; left out of it: {_listed(out.excluded)}" if out.excluded else "")
    left = (f" Left out of every measure: {_listed(out.left_out)}." if out.left_out else "")
    return (f"EEG reference: {_what(out, n_eeg)}{recorded}{excluded}. Applied to the EEG channels' data before any "
            f"measure reads them: drift, ECG and EOG read them unfiltered; STD, PtP, PSD, the aperiodic slope and "
            f"muscle filtered.{left}")


def _case(raw, settings: dict, file_path, known: Optional[AppliedReference]) -> _Case:
    """The recording's EEG channels, those marked bad (in its channels.tsv
    or its file), what its dataset says of its reference, and the record
    the handler fills in."""
    setting = str(settings.get("reference_method", DEFAULT_METHOD) or DEFAULT_METHOD).strip()
    method, named = parse_method(setting)
    recorded, recorded_from, manufacturer = recorded_reference(file_path)
    out = AppliedReference(setting=setting, method=method, recorded=recorded, recorded_from=recorded_from,
                           manufacturer=manufacturer)
    eeg = _eeg_names(raw)
    out.unplaced = [ch for ch in eeg if not has_position(raw.info["chs"][raw.ch_names.index(ch)]["loc"])]
    marked = set(marked_bad(file_path)) | set(raw.info["bads"])
    bads = [ch for ch in eeg if ch in marked]
    out.excluded = {ch: ["marked bad"] for ch in bads}
    return _Case(eeg, bads, settings, named, known, out)


def apply_reference(raw, eeg_settings: Optional[dict], file_path, known: Optional[AppliedReference] = None):
    """Apply ``[EEG] reference_method`` to the loaded ``raw`` (an EEG
    recording; changed in place) and say what was done: ``(raw,
    AppliedReference)``. ``known``: the same recording's reference worked
    out before (the robust average's channels are taken from it, not found
    again)."""
    case = _case(raw, eeg_settings or {}, file_path, known)
    out = case.out
    try:
        if not case.eeg:
            raise ReferenceNotPossible("the recording has no EEG channels")
        if known is not None and known.not_possible:
            raise ReferenceNotPossible(known.not_possible)
        raw = _HANDLERS[out.method](raw, case)
        out.applied = out.method
    except ReferenceNotPossible as why:
        out.applied, out.not_possible = "none", str(why)
        out.channels, out.pairs, out.left_out, out.unit = [], [], [], UNIT
    if out.applied == "none":
        out.excluded = {}
    out.sentence = _sentence(out, len(case.eeg))
    print(f"___MEGqc___: {out.sentence}")
    return raw, out


def add_eeg_record(simple: dict, record: Optional[dict]) -> None:
    """An EEG recording's electrodes and reference (``record``: initial
    processing's; None for a MEG recording) into its simple metrics, under
    the key ``EEG``; after a Laplacian reference its channels are in V/m²,
    and every block's EEG unit says so (``measurement_unit_eeg``: Volts/m²,
    per hertz for the spectra). ``simple`` is changed in place."""
    if record is None:
        return
    simple["EEG"] = record
    if record.get("reference", {}).get("unit") != CSD_UNIT:
        return
    for block in simple.values():
        if isinstance(block, dict) and isinstance(block.get("measurement_unit_eeg"), str):
            block["measurement_unit_eeg"] = block["measurement_unit_eeg"].replace("Volts", "Volts/m²", 1)
