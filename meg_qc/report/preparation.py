"""How the calculation prepared a recording before its quality metrics read it, in words (3.3c4).

The calculation stores, in each recording's SimpleMetrics (:mod:`meg_qc.calculation.preparation`):

* ``PROJECTORS``: the projectors (SSP) the file holds without having applied them (``in_file``), those applied
  (``applied``) and ``[GENERAL] apply_projectors`` as read (``setting``): applied before every quality metric when it
  is True, the data as recorded otherwise;
* ``CHPI`` (MEG): the head-localization coils' frequencies, whether their sines were removed before the quality
  metrics (``removed``) or why not (``why_not``), MNE's time step and ``[Filtering] remove_chpi``;
* ``AMPLITUDE_CHECK``: each channel type's typical amplitude (the median of its channels' STD, in SI units) against
  what that kind of sensor can record (``low`` to ``high``, ``why``): ``plausible`` False when it is outside. The
  values are never rescaled: a recording outside says so wherever its values are shown.

And among its notes the channels typed by their names or from channels.tsv. This module says each in words for the
subject report's About page, the warnings at the top of the pages that show amplitudes, and the dataset and
multi-dataset reports' tables. Outputs written before these blocks existed have none: each function then says
nothing ("" or None).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence

from meg_qc.report.figures.common import num
from meg_qc.report.markup import E
from meg_qc.systems import amplitude_scale_unit

#: The pages whose values are amplitudes (or read from them), at every level: a recording whose typical amplitude is
#: implausible says so at their top.
AMPLITUDE_PAGES = frozenset({"overview", "findings", "std", "ptp", "drift", "psd", "ecg", "eog"})
#: The channel types the amplitude check judges, in the reports' order, and what each is called.
CHECKED = ("mag", "grad", "eeg")
WORDS = {"mag": "magnetometers", "grad": "gradiometers", "eeg": "EEG channels"}
LABEL = {"mag": "MAG", "grad": "GRAD", "eeg": "EEG"}
#: The SI prefixes a value is said with (a power of ten, its prefix).
PREFIXES = ((-15, "f"), (-12, "p"), (-9, "n"), (-6, "µ"), (-3, "m"), (0, ""), (3, "k"))


def block(simple: dict, name: str) -> Optional[dict]:
    """A SimpleMetrics block (None when the outputs hold none, or not as a dictionary)."""
    value = simple.get(name) if isinstance(simple, dict) else None
    return value if isinstance(value, dict) else None


def si(value, unit: str) -> str:
    """A value in SI units with the prefix that reads best (4.56 pT, 61.9 V, 10 nV)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v) or v == 0:
        return f"{num(v)} {unit}"
    power = math.floor(math.log10(abs(v)) / 3) * 3
    power = max(PREFIXES[0][0], min(PREFIXES[-1][0], power))
    prefix = dict(PREFIXES)[power]
    return f"{num(v / 10 ** power)} {prefix}{unit}"


# ------------------------------------------------------------------ projectors (SSP)
def projector_words(simple: dict) -> str:
    """The projectors in words: those the file holds and whether they were applied, and the setting that decides it
    ("" without the block)."""
    p = block(simple, "PROJECTORS")
    if p is None:
        return ""
    held, applied = list(p.get("in_file") or []), list(p.get("applied") or [])
    setting = f"[GENERAL] apply_projectors = {_setting(p.get('setting'))}"
    if applied:
        return (f"{_count(len(applied), 'projector')} applied to the data before every quality metric ({setting}): "
                f"{', '.join(map(str, applied))}")
    if held:
        return (f"{_count(len(held), 'projector')} in the file, not applied ({setting}): every quality metric read the "
                f"data as recorded. In the file: {', '.join(map(str, held))}")
    return f"none in the file ({setting})"


def projector_counts(simple: dict) -> Optional[tuple]:
    """(projectors in the file, projectors applied) of a recording, None without the block."""
    p = block(simple, "PROJECTORS")
    if p is None:
        return None
    return len(p.get("in_file") or []), len(p.get("applied") or [])


# ------------------------------------------------------------------ head localization (cHPI)
def chpi_words(simple: dict) -> str:
    """Whether the head-localization coils' signal was removed before the quality metrics, at which frequencies, or
    why not ("" without the block: EEG, or outputs written before it)."""
    c = block(simple, "CHPI")
    if c is None:
        return ""
    freqs = ", ".join(f"{num(f)}" for f in c.get("frequencies") or [])
    setting = f"[Filtering] remove_chpi = {_setting(c.get('setting'))}"
    if c.get("removed"):
        return (f"removed before the quality metrics: the coils' sines at {freqs} Hz (MNE's filter_chpi, a time step of "
                f"{num(c.get('t_step_s'))} s; {setting}). Head motion, ECG and EOG read the recording with them")
    # the calculation's reason says it whole ("kept: ...", "none removed: ...", "none: ... no cHPI coils")
    why = str(c.get("why_not") or "").strip() or f"kept ({setting})"
    return why + (f" (the coils at {freqs} Hz)" if freqs else "")


# ------------------------------------------------------------------ the typical amplitude
def amplitude(simple: dict, ch_type: str) -> Optional[dict]:
    """A channel type's amplitude check (None when not checked: the type absent, a Laplacian's channels, or outputs
    written before the check)."""
    a = block(simple, "AMPLITUDE_CHECK")
    value = a.get(ch_type) if a is not None else None
    return value if isinstance(value, dict) and value.get("typical") is not None else None


def implausible(simple: dict) -> Dict[str, dict]:
    """The channel types whose typical amplitude is outside what their sensors can record, with their checks."""
    out = {}
    for t in CHECKED:
        check = amplitude(simple, t)
        if check is not None and check.get("plausible") is False:
            out[t] = check
    return out


def amplitude_words(check: dict) -> str:
    """One type's check in words: its typical amplitude, and within or outside what its sensors can record."""
    unit = str(check.get("unit") or "")
    span = f"{si(check.get('low'), unit)} to {si(check.get('high'), unit)}"
    where = "within" if check.get("plausible") is not False else "outside"
    return (f"typical {si(check.get('typical'), unit)} (the median of the channels' STD), {where} what such sensors "
            f"can record ({span})")


def amplitude_rows(simple: dict) -> List[tuple]:
    """Each checked type's typical amplitude as a fact (label, words), in the reports' order."""
    return [(f"Typical amplitude, {WORDS[t]}", amplitude_words(c)) for t in CHECKED
            if (c := amplitude(simple, t)) is not None]


def warning_words(check: dict, ch_type: str, system: str = "") -> str:
    """The plain warning of a type whose typical amplitude is implausible: the value as checked and as the report shows
    it, the range its sensors can record, what it very likely means, and that nothing was rescaled."""
    unit = str(check.get("unit") or "")
    factor, shown = amplitude_scale_unit(ch_type, system)
    try:
        as_shown = f" ({num(float(check['typical']) * factor)} {shown} as this report shows its values)"
    except (TypeError, ValueError):
        as_shown = ""
    return (f"The {WORDS[ch_type]}' typical amplitude, {si(check.get('typical'), unit)}{as_shown}, is outside what such "
            f"a sensor can record ({si(check.get('low'), unit)} to {si(check.get('high'), unit)}): the file's values "
            "are very likely in another unit than it says. Nothing was rescaled: every amplitude of this recording is "
            "shown as read.")


def alert_html(title: str, body: str) -> str:
    """An alert's HTML (a page's, :class:`meg_qc.report.page.Page`): its title and its sentence."""
    return f"<b>{E(title)}</b><p>{E(body)}</p>"


#: The recordings an alert names (the others counted: About this report lists every one).
NAMED = 20


def recordings_alert(bad: Sequence[tuple], total: int, ch_type: str) -> str:
    """The alert of the recordings (``bad``: (its words, its check)) of ``total`` whose ``ch_type`` amplitudes are
    implausible: each one's typical amplitude, the range its sensors can record, what it very likely means."""
    unit = str(bad[0][1].get("unit") or "")
    named = "; ".join(f"{label}, {si(check.get('typical'), unit)}" for label, check in bad[:NAMED])
    more = f"; and {len(bad) - NAMED} more (About this report lists every one)" if len(bad) > NAMED else ""
    beside = ", beside the other recordings'" if len(bad) < total else ""
    return alert_html(
        f"Implausible {LABEL[ch_type]} amplitudes in {len(bad)} of {total} recording{'s' if total != 1 else ''}",
        f"The typical amplitude of their {WORDS[ch_type]} (the median of the channels' STD) is outside what such "
        f"sensors can record ({si(bad[0][1].get('low'), unit)} to {si(bad[0][1].get('high'), unit)}): {named}{more}. "
        "Their files' values are very likely in another unit than they say. Nothing was rescaled: their values are "
        f"shown as read{beside}.")


def datasets_alert(bad: Sequence[tuple], total: int, ch_type: str) -> str:
    """The alert of the datasets (``bad``: (its name, its recordings' checks, its recordings)) of ``total`` holding
    recordings whose ``ch_type`` amplitudes are implausible."""
    unit = str(bad[0][1][0].get("unit") or "")

    def span(checks) -> str:
        low, high = (si(f(float(c.get("typical")) for c in checks), unit) for f in (min, max))
        return low if low == high else f"{low} to {high}"
    named = "; ".join(f"{name}: {len(checks)} of {n} recordings ({span(checks)})" for name, checks, n in bad)
    first = bad[0][1][0]
    return alert_html(
        f"Implausible {LABEL[ch_type]} amplitudes in {len(bad)} of {total} dataset{'s' if total != 1 else ''}",
        f"Recordings whose {WORDS[ch_type]}' typical amplitude (the median of the channels' STD) is outside what such "
        f"sensors can record ({si(first.get('low'), unit)} to {si(first.get('high'), unit)}): {named}. Their files' "
        "values are very likely in another unit than they say. Nothing was rescaled: their values are shown as read"
        + (", beside the other datasets'." if len(bad) < total else "."))


# ------------------------------------------------------------------ a recording in a row of a table, and counted
def projector_cell(simple: dict) -> str:
    """The projectors in a table's cell: "8 in the file, none applied", "3 applied", "none" ("" without the block)."""
    counts = projector_counts(simple)
    if counts is None:
        return ""
    held, applied = counts
    if applied:
        return f"{applied} applied"
    return f"{held} in the file, none applied" if held else "none"


def chpi_cell(simple: dict) -> str:
    """The head localization in a table's cell: removed at its frequencies, not removed and why, or no coils."""
    c = block(simple, "CHPI")
    if c is None:
        return ""
    freqs = ", ".join(num(f) for f in c.get("frequencies") or [])
    if c.get("removed"):
        return f"removed ({freqs} Hz)"
    return (str(c.get("why_not") or "").strip() or "kept") + (f" (the coils at {freqs} Hz)" if freqs else "")


def amplitude_cell(simple: dict) -> str:
    """Each checked type's typical amplitude in a table's cell, the implausible ones said so."""
    out = []
    for t in CHECKED:
        check = amplitude(simple, t)
        if check is None:
            continue
        unit = str(check.get("unit") or "")
        text = f"{LABEL[t]} {si(check.get('typical'), unit)}"
        if check.get("plausible") is False:
            text += f": outside what such sensors can record ({si(check.get('low'), unit)} to {si(check.get('high'), unit)})"
        out.append(text)
    return "; ".join(out)


def _blocks(simples: Sequence[dict], name: str) -> List[dict]:
    """The recordings' SimpleMetrics blocks ``name``, those that hold one."""
    return [b for b in (block(s, name) for s in simples) if b is not None]


def _holding(blocks: Sequence[dict], key: str) -> int:
    """How many of ``blocks`` hold a value at ``key`` (a non-empty list, True)."""
    return sum(1 for b in blocks if b.get(key))


def projector_summary(simples: Sequence[dict]) -> str:
    """The recordings' projectors counted: in how many files, applied in how many, and the setting ("" without)."""
    blocks = _blocks(simples, "PROJECTORS")
    if not blocks:
        return ""
    held, applied = _holding(blocks, "in_file"), _holding(blocks, "applied")
    setting = f"[GENERAL] apply_projectors = {', '.join(sorted({_setting(b.get('setting')) for b in blocks}))}"
    if held + applied == 0:
        return f"none in the file of any of the {len(blocks)} recordings ({setting})"
    return f"in the file of {held} of {len(blocks)} recordings, applied in {applied} ({setting})"


def chpi_summary(simples: Sequence[dict]) -> str:
    """The recordings' head localization counted: removed in how many, and how many kept it and why (the
    calculation's reasons: a setting, Maxwell filtering, no coils); "" for none with the block."""
    blocks = _blocks(simples, "CHPI")
    if not blocks:
        return ""
    n, removed = len(blocks), _holding(blocks, "removed")
    why = Counter(str(c.get("why_not") or "kept") for c in blocks if not c.get("removed"))
    said = [f"removed before the quality metrics in {removed} of {n} recordings"] if removed else []
    return "; ".join(said + [f"{reason} ({k} of {n} recordings)" for reason, k in why.items()])


def amplitude_summary(simples: Sequence[dict]) -> str:
    """The recordings' typical amplitudes counted: within what their sensors can record in every one, or outside in
    how many and of which types ("" when none was checked)."""
    checked = [s for s in simples if _checked(s)]
    if not checked:
        return ""
    bad = [b for b in (implausible(s) for s in checked) if b]
    if not bad:
        return f"within what the sensors can record ({len(checked)} of {len(checked)} recordings)"
    return (f"outside what the sensors can record in {len(bad)} of {len(checked)} recordings ({_types_in(bad)}): "
            "their values are shown as read, never rescaled (How each recording was read names them)")


def _types_in(found: Sequence[dict]) -> str:
    """The channel types any of ``found`` (each a recording's implausible types) holds, in words: "EEG", "MAG, GRAD"."""
    return ", ".join(LABEL[t] for t in CHECKED if any(t in b for b in found))


def _checked(simple: dict) -> bool:
    """True when the calculation checked a channel type's typical amplitude of the recording."""
    return any(amplitude(simple, t) is not None for t in CHECKED)


# ------------------------------------------------------------------ the channel types
def type_notes(lines: Sequence[str]) -> List[str]:
    """The calculation's notes on the channels it typed: from channels.tsv, or by their names when channels.tsv gives
    no type (n/a)."""
    return [x for x in lines if "channels.tsv" in x and ("channel types" in x or "Typed by their names" in x)]


def _setting(value) -> str:
    return "n/a" if value is None else str(value)


def _count(n: int, word: str) -> str:
    return f"{n} {word}{'s' if n != 1 else ''}"


__all__ = ["AMPLITUDE_PAGES", "CHECKED", "LABEL", "NAMED", "WORDS", "alert_html", "amplitude", "amplitude_rows", "amplitude_words", "block",
           "amplitude_cell", "amplitude_summary", "chpi_cell", "chpi_summary", "chpi_words",
           "datasets_alert", "implausible", "projector_cell", "projector_counts", "projector_summary",
           "projector_words", "recordings_alert", "si", "type_notes", "warning_words"]
