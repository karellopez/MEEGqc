"""The file layout a calculation writes (the ``output_format`` setting), and
how a folder's files say which layout they are in.

Two layouts write MEEGqc's outputs (:data:`meg_qc.outputs.files.LAYOUTS`):
the MEEGqc layout, the default, which every released version writes and
CBRAIN reads, and the BIDS layout. ``output_format`` in ``[GENERAL]`` of
settings.ini chooses one for a calculation; ``run-meegqc --output_format``
and the GUI's "File layout" choose over it. The setting is in settings.ini
because it changes what a run writes: the run's settings snapshot records
it with the rest. Every other step (the Global Quality Index, the reports,
the summaries, the QC Viewer) adds to an analysis in the layout its outputs
are in. Not ``output_layout``, which says where the MEEGqc folder sits.

Both layouts put most files at the same place (a recording's results, the
reports, the logs), so a folder is judged by the files only one layout
writes there: the BIDS layout's README and ``.bidsignore``, the derivative
dataset's description in ``calculation/``, the files a BIDS rule defines and
the motion folder; the MEEGqc layout's description at the top of a profile,
its EEG metric logs named ``_meg``, and every form a released version wrote.
A folder of shared files only is the MEEGqc layout's. MEEGqc never writes two
layouts into one folder: :func:`refuse` says so, and what to do instead.

Decisions only, on what the caller hands in: no file is read and nothing of
``meg_qc`` is imported here (:mod:`meg_qc.outputs.files` walks a folder and
asks :func:`claims` and :func:`judge`; :mod:`meg_qc.outputs.location` asks
:func:`layout_read` and :func:`refuse` for an analysis).
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

#: The setting's key, in ``[GENERAL]`` of settings.ini.
OUTPUT_FORMAT = "output_format"
#: Its section (settings files that have no ``[GENERAL]`` keep their
#: settings in ``[DEFAULT]``, as get_all_config_params reads them).
SECTION = "GENERAL"
#: Its default: the MEEGqc layout (plan 14c: until CBRAIN has adapted).
DEFAULT_OUTPUT_FORMAT = "meegqc"
#: Each layout as a sentence names it.
LAYOUT_NAMES = {"meegqc": "the MEEGqc layout", "bids": "the BIDS layout"}
#: The command that converts a folder from one layout to the other
#: (meg_qc.outputs.convert).
CONVERT_COMMAND = "meegqc-convert-layout"


def layout_name(layout: str) -> str:
    """``layout`` as a sentence names it (``the BIDS layout``)."""
    return LAYOUT_NAMES.get(layout, f"the {layout} layout")


def _listed(words: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def named(value, accepted: Sequence[str], where: str = "") -> str:
    """The layout ``value`` names (case and spaces ignored); the default when
    it is None or blank. A value naming none of ``accepted`` is refused with
    a ValueError that names the accepted ones; ``where`` says where the value
    came from (``output_format in /path/settings.ini``)."""
    text = "" if value is None else str(value).strip().lower()
    if not text:
        return DEFAULT_OUTPUT_FORMAT
    if text in accepted:
        return text
    choices = [f"{name} ({layout_name(name)}{', the default' if name == DEFAULT_OUTPUT_FORMAT else ''})"
               for name in accepted]
    raise ValueError(f"'{value}' ({where or OUTPUT_FORMAT}) is not a file layout: the accepted ones are "
                     f"{_listed(choices)}.")


# --------------------------------------------------------------------------- #
# Which layouts a folder's files are written in
# --------------------------------------------------------------------------- #
#: A split report's first page (the report option ``split_output``,
#: :mod:`meg_qc.outputs.split_reports`): a folder named like the report's
#: file holds it, and it is read as the report.
SPLIT_INDEX = "index.html"


def single_form(rel: str) -> str:
    """``rel`` (POSIX) of a split report's ``index.html`` as the place of the
    report's single file (``reports/X/index.html`` gives ``reports/X.html``),
    where a layout places the report; any other path as it is."""
    folder, sep, name = rel.rpartition("/")
    return folder + ".html" if sep and name == SPLIT_INDEX else rel


#: The kinds a report can be written as a folder (the report option
#: ``split_output``, :mod:`meg_qc.outputs.split_reports`): the folder's
#: ``index.html`` is the report.
SPLIT_KINDS = frozenset({"subject_report", "dataset_qa_report", "dataset_qc_report", "multi_qa_report",
                         "multi_qc_report"})


def split_match(matched, variant: str):
    """A layout's reading (``matched``) of the single file's place of a split
    report's ``index.html``, when it is a report of today's form ``variant``
    (only today's version splits a report); None otherwise."""
    if matched is None or matched.kind not in SPLIT_KINDS or matched.variant != variant:
        return None
    return matched


def placed_at(layout, matched, rel: str) -> bool:
    """True when ``layout`` puts ``matched``'s kind, recording and values at
    ``rel`` (a layout refuses a kind it has no place for with a LookupError,
    a missing value with a KeyError, a recording it cannot name with a
    ValueError)."""
    try:
        return layout.relpath(matched.kind, matched.recording, dict(matched.params)) == single_form(rel)
    except (LookupError, ValueError):
        return False


def claims(rel: str, layouts: Mapping[str, object], folder_files: FrozenSet[str], meegqc_folder: bool) -> List:
    """What every layout of ``layouts`` that writes a file at ``rel`` (POSIX,
    relative to an analysis folder) reads it as, in their order: a layout's
    own ``match``; or, for a file another layout reads and this one places at
    that very path (the kinds the BIDS layout leaves to the MEEGqc layout's
    ``match``: the logs, the GQI, the dataset's summaries), that reading
    under this layout's name and form. The MEEGqc folder's own files
    (``folder_files``: its description, README and ``.bidsignore``) count
    only at the top of a MEEGqc folder (``meegqc_folder``), never in a
    profile's folder."""
    own = {}
    for name, layout in layouts.items():
        found = layout.match(rel)
        if found is not None and (meegqc_folder or found.kind not in folder_files):
            own[name] = found
    if not own:
        return []
    first = next(iter(own.values()))
    return [own[name] if name in own else dataclasses.replace(first, layout=name, variant=layout.VARIANT)
            for name, layout in layouts.items() if name in own or placed_at(layout, first, rel)]


@dataclass(frozen=True)
class Held:
    """The layouts one analysis folder's own outputs are written in (:func:`judge`)."""

    #: The layouts some file there is written in and no other layout writes
    #: at that place.
    deciding: FrozenSet[str]
    #: The (layout, variant) pairs of its files: a file is the deciding
    #: layouts' when they write it, else the first layout's that does.
    pairs: FrozenSet[Tuple[str, str]]

    @property
    def layouts(self) -> FrozenSet[str]:
        """None for a folder with no output, two for one that mixes them."""
        return frozenset(layout for layout, _variant in self.pairs)


def judge(listed: Iterable[Sequence], folder_kinds: FrozenSet[str],
          variant: Callable[[str], str] = str) -> Held:
    """The layouts of a folder whose files' claims (:func:`claims`, one list
    per file) are ``listed``: a file claimed by one layout decides for it;
    the shared files are the deciding layouts', or the first layout's (the
    MEEGqc layout's) when nothing decides. The MEEGqc folder's own files
    alone (``folder_kinds``: a folder above profiles holding only its
    description) make no layout's analysis. ``variant`` maps each file's form
    (an old folder's are capped at the form it could hold)."""
    listed = [found for found in listed if found]
    deciding = _deciding(listed)
    fallback = bool(deciding) or _has_outputs(listed, folder_kinds)
    pairs = {(m.layout, variant(m.variant)) for found in listed for m in _chosen(found, deciding, fallback)}
    return Held(deciding, frozenset(pairs))


def _deciding(listed: Sequence[Sequence]) -> FrozenSet[str]:
    """The layouts of the files only one layout claims."""
    return frozenset(found[0].layout for found in listed if len(found) == 1)


def _has_outputs(listed: Sequence[Sequence], folder_kinds: FrozenSet[str]) -> bool:
    """Whether a file is more than the MEEGqc folder's own."""
    return any(m.kind not in folder_kinds for found in listed for m in found)


def _chosen(found: Sequence, deciding: FrozenSet[str], fallback: bool) -> List:
    """The readings of one file that count: the deciding layouts'; else the
    first layout's when ``fallback`` (something decides, or the folder holds
    outputs of its own)."""
    return [m for m in found if m.layout in deciding] or (list(found[:1]) if fallback else [])


def holder_files(layout, folder_files: Iterable[str]) -> FrozenSet[str]:
    """The MEEGqc folder's own files (of ``folder_files``) ``layout`` writes:
    its description in every layout, the BIDS layout's README and
    ``.bidsignore`` too."""
    out = set()
    for name in folder_files:
        try:
            layout.relpath(name)
        except LookupError:
            continue
        out.add(name)
    return frozenset(out)


# --------------------------------------------------------------------------- #
# The layout a step writes, and the refusal to mix two
# --------------------------------------------------------------------------- #
class Judged:
    """The layouts each folder holds, judged once per folder: ``held`` gives
    a folder's :class:`Held` (:func:`meg_qc.outputs.files.held`)."""

    def __init__(self, held: Callable[[object], Held]) -> None:
        self._held = held
        self._layouts: Dict[object, FrozenSet[str]] = {}

    def __call__(self, folder) -> FrozenSet[str]:
        if folder not in self._layouts:
            self._layouts[folder] = self._held(folder).layouts
        return self._layouts[folder]


def layout_for(output_format: Optional[str], folders: Sequence, judged: Judged, accepted: Sequence[str]) -> str:
    """The layout an analysis writes: ``output_format`` when given (a
    calculation's choice, :func:`named`), else :func:`layout_read`."""
    if output_format is not None:
        return named(output_format, accepted)
    return layout_read(folders, judged, accepted)


def layout_read(folders: Sequence, judged: Judged, order: Sequence[str]) -> str:
    """The layout a step that adds to an analysis writes: the one the first of
    ``folders`` that holds outputs is in (its calculation's folder, then its
    own), the first of ``order`` when it mixes them (writing there is
    refused); the default when none holds any."""
    for folder in dict.fromkeys(folders):
        layouts = judged(folder)
        if layouts:
            return next(name for name in order if name in layouts)
    return DEFAULT_OUTPUT_FORMAT


class MixedLayouts(ValueError):
    """A run would write one layout into a folder that holds another (or
    both): MEEGqc never mixes them in one folder. The text says what to do."""


def _mixed(folder, holds: FrozenSet[str], analysis, chosen: bool) -> str:
    """Why writing ``analysis.layout`` into ``folder`` is refused, and what to
    do instead."""
    writes = layout_name(analysis.layout)
    if len(holds) > 1:
        return (f"{folder} holds MEEGqc outputs in {_listed([layout_name(n) for n in sorted(holds)])} at once, so "
                "MEEGqc cannot tell which to add to: it never mixes two layouts in one folder. Convert the folder "
                f"to one layout with `{CONVERT_COMMAND}`, or move one layout's files elsewhere.")
    (other,) = holds
    if chosen:
        why = f"this calculation would write {writes} there ({OUTPUT_FORMAT} = {analysis.layout})"
        advice = (f"Choose {OUTPUT_FORMAT} = {other} to add to it, write into another folder (a new profile or "
                  f"another output folder), or convert the folder to {writes} first with `{CONVERT_COMMAND}`.")
    else:
        why = f"this run would write {writes} there, the layout of the outputs in {analysis.source}"
        advice = ("Write into another output folder, or convert one of the two folders with "
                  f"`{CONVERT_COMMAND}` so that both are in one layout.")
    return (f"{folder} holds MEEGqc outputs in {layout_name(other)}, and {why}: MEEGqc never mixes the two "
            f"layouts in one folder. {advice}")


def _beside(layouts: Mapping[str, object], layout: str, other: str, folder_files: Iterable[str]) -> List[str]:
    """The MEEGqc folder's files ``layout`` writes and ``other`` does not (the
    BIDS layout's README and ``.bidsignore``), by name."""
    extra = holder_files(layouts[layout], folder_files) - holder_files(layouts[other], folder_files)
    return [layouts[layout].relpath(kind) for kind in folder_files if kind in extra]


def refuse(analysis, judged: Judged, layouts: Mapping[str, object], folder_files: Iterable[str],
           chosen: bool = False) -> None:
    """Raise :class:`MixedLayouts` when writing ``analysis`` (an
    :class:`meg_qc.outputs.Analysis`) in its layout of ``layouts`` would mix
    two layouts in one folder: its own folder or its calculation's holds
    another layout (or both); or, for a profile, the MEEGqc folder above it
    holds an analysis of another layout beside which the profile would write
    MEEGqc-folder files (of ``folder_files``) that layout has not (the BIDS
    layout's README and ``.bidsignore`` beside the MEEGqc layout's).
    ``chosen``: the layout is the run's choice (``output_format``), so the
    sentence offers the other."""
    for folder in dict.fromkeys((analysis.root, analysis.source)):
        holds = judged(folder)
        if holds - {analysis.layout}:
            raise MixedLayouts(_mixed(folder, holds, analysis, chosen))
    if analysis.holder is None:
        return
    for other in sorted(judged(analysis.holder) - {analysis.layout}):
        names = _beside(layouts, analysis.layout, other, folder_files)
        if names:
            raise MixedLayouts(
                f"{analysis.holder} holds an analysis in {layout_name(other)}, and the profile {analysis.profile} "
                f"in {layout_name(analysis.layout)} would write {_listed(names)} beside it: MEEGqc never mixes the "
                f"two layouts in one folder. Choose {OUTPUT_FORMAT} = {other} for this profile, use another output "
                f"folder, or convert {analysis.holder} first with `{CONVERT_COMMAND}`.")


# --------------------------------------------------------------------------- #
# The setting in a run's settings snapshot
# --------------------------------------------------------------------------- #
_HEADER = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_KEY = re.compile(rf"^(\s*{OUTPUT_FORMAT}\s*[=:]\s*)(.*?)(\s*)$", re.IGNORECASE)


def _section(lines: List[str]) -> Optional[Tuple[int, int]]:
    """Where the setting's section is in ``lines`` (from its header to the next
    one): ``[GENERAL]``, else ``[DEFAULT]``; None when the text has neither."""
    headers = [(i, m.group(1).strip()) for i, line in enumerate(lines) for m in [_HEADER.match(line)] if m]
    for name in (SECTION, "DEFAULT"):
        for n, (start, header) in enumerate(headers):
            if header == name:
                end = headers[n + 1][0] if n + 1 < len(headers) else len(lines)
                return start, end
    return None


def _last_setting(lines: List[str], start: int, end: int) -> int:
    """The line after the last line of the section that is neither blank nor a
    comment (a setting or its continuation), the header's when there is none."""
    last = start
    for i in range(start + 1, end):
        if lines[i].strip() and not lines[i].lstrip().startswith(("#", ";")):
            last = i
    return last + 1


def recorded(text: str, value: str) -> str:
    """``text`` (a settings file) saying ``output_format = value``: its value
    replaced where the key is in ``[GENERAL]`` (an older file's
    ``[DEFAULT]``), else the key added after the section's last setting, in
    the file's own line ending. Unchanged when it names that layout already
    (case and spaces as written), or when it has neither section."""
    lines = text.splitlines(keepends=True)
    where = _section(lines)
    if where is None:
        return text
    start, end = where
    for i in range(start + 1, end):
        m = _KEY.match(lines[i].rstrip("\r\n"))
        if m:
            if m.group(2).strip().lower() == value:
                return text
            lines[i] = m.group(1) + value + lines[i][len(lines[i].rstrip("\r\n")):]
            return "".join(lines)
    at = _last_setting(lines, start, end)
    newline = "\r\n" if lines[start].endswith("\r\n") else "\n"
    if at > 0 and not lines[at - 1].endswith(("\n", "\r")):
        lines[at - 1] += newline
    lines.insert(at, f"{OUTPUT_FORMAT} = {value}{newline}")
    return "".join(lines)
