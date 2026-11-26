"""The BIDS layout, as far as it is decided: a skeleton.

The same two functions and three names as :mod:`meg_qc.outputs.layout_meegqc`. What is
decided (MEEGQC_NEXT_ROUND_PLAN, sections 13, 14, 14b, 14c): a recording's
results and their summaries in ``calculation/sub-X/[ses-Y/]<mod>/`` under
today's names and content; the dataset's summaries at the top of
``calculation/``, as in the MEEGqc layout; the analysis's description, README
and ``.bidsignore`` in ``calculation/``,
MEEGqc's own description in the MEEGqc folder above a profile; the GQI,
the settings snapshots and the temporary files where the MEEGqc layout puts
them. Every other kind raises :class:`NotDecided`, so this layout cannot hold
a whole run and is not offered to users until roadmap 2.4 has decided them
and the forms (channels, events, physio, motion) the plan lists.
"""
from __future__ import annotations

from typing import Mapping, Optional

from . import kinds as K
from . import layout_meegqc
from .kinds import NotInLayout, fill, kind_for_desc
from .names import Matched, Recording, UnknownEntity, ordered, parse_name

LAYOUT = "bids"
#: Its only form: not released.
VARIANT = "unreleased"
#: The folder every recording's results are in (the profile's derivative
#: dataset, section 14).
RESULTS_FOLDER = K.CALCULATION


class NotDecided(NotInLayout):
    """The BIDS layout does not define this kind yet (roadmap 2.4)."""


#: Per-recording kinds whose BIDS form is still open (inventory, M2.1).
UNDECIDED_RECORDING_KINDS = frozenset({"stimulus", "head_positions", "head_motion"})

#: Kinds placed exactly where the MEEGqc layout places them; the dataset's
#: summaries are at the top of ``calculation/`` in both (section 13).
SAME_AS_MEEGQC = frozenset({
    "gqi_recording", "gqi_table", "gqi_settings", "used_settings", "used_settings_recordings",
    "holder_description", "temp_recording", "temp_plugin_recording", "temp_plugin_cache",
}) | frozenset(K.DATASET_SUMMARIES)

#: Kinds in ``calculation/``.
IN_CALCULATION = {
    "description": K.DESCRIPTION_FILE,
    "readme": K.README_FILE,
    "bidsignore": K.BIDSIGNORE_FILE,
}


def refusal(kind_name: str) -> str:
    """Why the BIDS layout writes no ``kind_name`` yet."""
    return f"the BIDS layout does not define {kind_name} yet (MEEGQC_NEXT_ROUND_PLAN 2.4)"


def relpath(kind, recording: Optional[Recording] = None, params: Optional[Mapping] = None) -> str:
    """Where ``kind`` goes, POSIX, relative to the folder it lives in;
    :class:`NotDecided` for a kind the layout does not define yet."""
    k = K.kind(kind)
    values = {key: value for key, value in dict(params or {}).items() if value is not None}
    if k.until is not None:
        raise NotInLayout(f"{k.name} is not written since MEEGqc {k.until}")
    if k.name in K.IN_RECORDING_FOLDER and k.name not in UNDECIDED_RECORDING_KINDS:
        if recording is None:
            raise ValueError(f"{k.name} is named after a recording: give recording=")
        folder = [K.CALCULATION, f"sub-{recording.subject}"]
        if recording.session:
            folder.append(f"ses-{recording.session}")
        folder.append(recording.modality)
        name = f"{recording.stem}_desc-{fill(k.desc, values)}_{recording.modality}{k.extension}"
        return "/".join(folder + [name])
    if k.name in IN_CALCULATION:
        return f"{K.CALCULATION}/{IN_CALCULATION[k.name]}"
    if k.name in SAME_AS_MEEGQC:
        return layout_meegqc.relpath(k, recording, values)
    raise NotDecided(refusal(k.name))


def match(relpath: str) -> Optional[Matched]:
    """Which kind ``relpath`` is in the BIDS layout's decided part (the parts
    it shares with the MEEGqc layout are that layout's to read)."""
    parts = relpath.split("/")
    if parts[0] != K.CALCULATION:
        return None
    if len(parts) == 2:
        for name, file_name in IN_CALCULATION.items():
            if parts[1] == file_name:
                return Matched(name, None, (), LAYOUT, VARIANT)
        return None
    found = parse_name(parts[-1])
    if found is None or found.desc is None or found.suffix not in K.MODALITIES:
        return None
    current = kind_for_desc(found.desc)
    if current is None:
        return None
    k, values = current
    if k.name in UNDECIDED_RECORDING_KINDS or found.extension != k.extension:
        return None
    try:
        rec = ordered(found.entities, found.suffix)
    except UnknownEntity:
        return None
    expected = [f"sub-{rec.subject}"] + ([f"ses-{rec.session}"] if rec.session else []) + [rec.modality]
    if list(rec.entities) != list(found.entities) or parts[1:-1] != expected:
        return None
    return Matched(k.name, rec, tuple((p, values.get(p, "")) for p in k.params), LAYOUT, VARIANT)
