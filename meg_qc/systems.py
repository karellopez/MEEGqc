"""The acquisition system a recording was made with, named as the recording
states it, and what the name decides (planar or axial gradiometers).

A MEG system is recognized from the coils its channels are wound as (the
coil type of each MEG channel in the recording's information: what MNE
reads, and what MNE picks a helmet by), and named as the recording states
it: a MEGIN 306-channel system is a Vectorview or a TRIUX, which the coils
alone do not tell apart (both have planar gradiometers of type 3012), so the
name comes from the recording's own header (its device information or its
description) when it says which, from the first magnetometer type (3022)
that only the Vectorview had otherwise, else "MEGIN 306". An EEG recording's
system is "EEG".

The name is stored with every channel (the ``System`` column of a
recording's channel tables) and in the recording's summary; reading it back,
:func:`is_axial` says whether the system's gradiometers are axial (CTF, 4D,
KIT and the other systems whose gradiometers measure T) or planar (MEGIN,
T/m). Names an earlier MEEGqc stored (``TRIUX`` for any MEGIN 306-channel
system, ``CTF``, ``EEG``, ``OTHER``) read the same way.

Qt-free, and without MNE: the coil types are MNE's FIFF constants as
numbers (a test keeps them equal to :mod:`mne.io.constants`).
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

#: MNE's FIFF channel kind of a MEG channel (FIFFV_MEG_CH).
MEG_CHANNEL = 1

#: Coil types (FIFFV_COIL_*), by the system family they belong to.
NEUROMAG_122 = 2
VV_MAG_T1 = 3022
MAGNES_MAG = 4001
MAGNES_GRAD = 4002
CTF_GRAD = 5001
KIT_GRAD = 6001
BABY_GRAD = 7001
ARTEMIS123_GRAD = 7501
QUSPIN_OPM = (8001, 8002)
FIELDLINE_OPM = 8101
KERNEL_OPM = 8201
KRISS_GRAD = 9001
COMPUMEDICS_GRAD = (9101, 9102)

#: The names an EEG recording and a MEG system MEEGqc does not recognize get.
EEG = "EEG"
UNKNOWN_MEG = "MEG"

#: Words in a system's name that make its gradiometers axial (they measure a
#: field difference along the coil's axis, in T; planar ones measure a
#: gradient across the coil, in T/m). Earlier MEEGqc versions stored
#: ``CTF`` for a CTF system; the others are the names :func:`system_name`
#: gives and those a user may meet in older outputs.
_AXIAL_WORDS = ("CTF", "4D", "BTI", "MAGNES", "KIT", "YOKOGAWA", "RICOH", "BABYSQUID", "ARTEMIS",
                "KRISS", "COMPUMEDICS")


def is_axial(system: Optional[str]) -> bool:
    """True when the gradiometers of ``system`` (a name :func:`system_name`
    gives, or one an earlier MEEGqc stored) are axial."""
    name = str(system or "").upper()
    return any(word in name for word in _AXIAL_WORDS)


def _megin_model(texts: Iterable[str], coils: Sequence[int]) -> str:
    """Vectorview or TRIUX, as the header says; Vectorview by its first
    magnetometer type; else the family."""
    said = " ".join(str(t) for t in texts if t).lower()
    if "triux" in said:
        return "TRIUX"
    if "vectorview" in said or "vector view" in said:
        return "Vectorview"
    if VV_MAG_T1 in coils:
        return "Vectorview"
    return "MEGIN 306"


def _ctf_model(n_gradiometers: int) -> str:
    """CTF systems by their number of axial gradiometers (64, 151 or 275;
    a recording may have a few less, left out as bad)."""
    if n_gradiometers > 151:
        return "CTF 275"
    if n_gradiometers > 64:
        return "CTF 151"
    return "CTF 64"


#: Systems named by their first MEG channel's coil type alone.
_BY_COIL = {NEUROMAG_122: "Neuromag 122", KIT_GRAD: "KIT", BABY_GRAD: "BabySQUID",
            ARTEMIS123_GRAD: "ARTEMIS123", FIELDLINE_OPM: "FieldLine OPM", KERNEL_OPM: "Kernel Flux",
            KRISS_GRAD: "KRISS", **dict.fromkeys(QUSPIN_OPM, "QuSpin OPM"),
            **dict.fromkeys(COMPUMEDICS_GRAD, "Compumedics")}


def _named_by_coils(coils: Sequence[int], texts: Sequence[str]) -> str:
    """A MEG system by its channels' coil types (the first one's family) and
    its header's ``texts`` (a MEGIN model)."""
    first = coils[0]
    if first // 1000 == 3:
        return _megin_model(texts, coils)
    if first in (MAGNES_MAG, MAGNES_GRAD):
        return "4D Magnes 3600" if len(coils) > 150 else "4D Magnes 2500"
    if first == CTF_GRAD:
        return _ctf_model(list(coils).count(CTF_GRAD))
    return _BY_COIL.get(first, UNKNOWN_MEG)


def system_name(channels: Sequence[Mapping], *, modality: str = "meg",
                device_info: Optional[Mapping] = None, description: Optional[str] = None) -> str:
    """The system a recording was made with, named as the recording states
    it, from its channels (``info['chs']``: each a mapping with ``kind`` and
    ``coil_type``), its ``device_info`` and its ``description`` (the header's
    texts). ``modality`` "eeg": :data:`EEG`."""
    if modality == "eeg":
        return EEG
    coils = [int(ch.get("coil_type", 0)) & 0xFFFF for ch in channels if int(ch.get("kind", 0)) == MEG_CHANNEL]
    if not coils:
        return UNKNOWN_MEG
    return _named_by_coils(coils, [description or ""] + [str(v) for v in (device_info or {}).values()])


def recording_system(info, modality: str) -> str:
    """:func:`system_name` of an MNE ``info`` (the recording as read from its
    own file, before any copy)."""
    return system_name(info["chs"], modality=modality, device_info=info.get("device_info"),
                       description=info.get("description"))


FAMILIES = {**dict.fromkeys(("Vectorview", "TRIUX", "MEGIN 306", "Neuromag 122"), "Triux"), EEG: "EEG"}


def family(system: Optional[str]) -> str:
    """How the calculation types and groups the channels of ``system`` (a
    name :func:`system_name` gives from the coils, never the file's format)."""
    return "CTF" if str(system).startswith("CTF") else FAMILIES.get(system, "OTHER")


# --------------------------------------------------------------------------- #
# Display units
# --------------------------------------------------------------------------- #
def amplitude_scale_unit(ch_type, system=None):
    """Return ``(scale, unit_label)`` to convert SI amplitudes to display units.

    Used to keep units identical across every figure / report:

    - Magnetometers: Tesla -> femtotesla (fT), x1e15.
    - Gradiometers: planar (Neuromag / Elekta / MEGIN, stored in T/m) -> fT/cm,
      x1e13; axial (CTF / 4D-BTi / KIT, stored in T) -> fT, x1e15.
    - EEG / ECG / EOG: Volts -> microvolts (uV), x1e6.

    ``system`` is the acquisition system's name (the ``System`` column of a
    recording's tables, :mod:`meg_qc.systems`), used only to pick planar vs
    axial gradiometer convention (:func:`is_axial`); None
    reads as planar.
    """
    t = str(ch_type or '').lower()
    if t == 'mag':
        return 1e15, 'fT'
    if t == 'grad':
        if is_axial(system):
            return 1e15, 'fT'
        return 1e13, 'fT/cm'
    if t in ('eeg', 'ecg', 'eog'):
        return 1e6, 'µV'
    return 1.0, 'a.u.'


def eeg_unit(simple) -> str:
    """The display unit of a recording's EEG values when its reference changed their unit ("" otherwise): a surface
    Laplacian's V/m² (its SimpleMetrics' EEG reference block) is shown as µV/m², the values scaled as volts are."""
    block = simple.get("EEG") if isinstance(simple, dict) else None
    ref = block.get("reference") if isinstance(block, dict) else None
    unit = str(ref.get("unit") or "") if isinstance(ref, dict) else ""
    return "µ" + unit if unit.startswith("V/") else ""


def display_unit(ch_type, system=None, simple=None) -> str:
    """The unit a channel type's amplitudes are stored and shown in: :func:`amplitude_scale_unit`'s, and µV/m² for
    EEG after a surface Laplacian reference (:func:`eeg_unit` of the recording's SimpleMetrics ``simple``)."""
    unit = amplitude_scale_unit(ch_type, system)[1]
    return (eeg_unit(simple) or unit) if str(ch_type or "").lower() == "eeg" else unit


__all__ = ["EEG", "FAMILIES", "UNKNOWN_MEG", "amplitude_scale_unit", "display_unit", "eeg_unit", "family", "is_axial",
           "recording_system", "system_name"]
