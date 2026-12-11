"""Converting MEEGqc's outputs from one file layout to the other: the engine
of ``meegqc-convert-layout`` (roadmap 2.6a, MEEGQC_NEXT_ROUND_PLAN 14c).

:func:`convert` converts a MEEGqc folder as a whole (its own analysis and
every profile, the profile hierarchy kept) or one profile's folder, into a
copy beside it (``<name>-<layout>``), a copy ``<output>/MEEGqc``, or in
place; with ``dry_run`` it only says what it would do. Three modules do the
work: :mod:`.convert_plan` says what becomes of each file and where the
converted folder goes; :mod:`.convert_changes` what a file holds in the
other layout (most are copied byte for byte; the settings snapshots, the
profile manifest, the summaries that record a hash and the reports that show
the settings change with the layout) and whether two files hold the same
values; this module writes, checks and puts in place.

Each analysis folder is written into a hidden temporary folder (:func:`write_files`),
then made complete as a calculation in the target layout leaves it
(:func:`complete`: the summaries a recording lacks, the column descriptions
when there are none, the files the BIDS layout defines, made from the
tables, and the descriptions, each with the conversion's GeneratedBy entry
after the ones it had, the README and ``.bidsignore`` where the layout has
them), then checked: every file of the source read in its layout and
compared with its converted file read in the target's. Any difference stops
the conversion, and nothing is put in place. Then the converted folder is
put in place: renamed to the copy, or swapped with the original (the
original renamed aside, the converted folder renamed in, the original
removed; a failure in between puts the original back), each rename waiting
for a program that holds a file open (Windows, CROSS_PLATFORM_RULES 2.1). A
failure before that leaves the original exactly as it was and removes the
temporary folder. Last, each converted analysis gets its run log
(``logs/<started>_convert-layout.log``, with its timings), and each profile
folder keeps its times, so the latest profile is the same one.

Qt-free; the paths said and logged are where the files are once in place.
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from . import convert_changes as C
from . import formats
from . import kinds as K
from . import released
from .convert_plan import (DESCRIPTIONS, LAYOUT_TEXTS, Part, Plan, Refused, apart, final_root, how_to_use, key,
                           plan, plan_lines, staging_of, unit_of)
from .files import LAYOUTS, Found, _replace, detect, found_for, held, os_path, read, scan, write
from .folders import Analysis
from .report_row import converted_blocks

__all__ = ["Completed", "Converted", "Refused", "SwapFailed", "check", "complete", "convert", "write_files"]

#: The name of a conversion's run log (``<started>_convert-layout.log``).
RUN = "convert-layout"
#: How long a folder rename waits for a program that holds a file in it
#: open (Windows refuses the rename meanwhile): 50 tries, 0.2 s apart.
_RENAME_TRIES, _RENAME_WAIT = 50, 0.2


@dataclass
class Converted:
    """What :func:`convert` did: ``status`` 0 (converted, or nothing to do)
    or 1 (a difference stopped it, or the folder holds no output);
    ``problems``: the differences."""

    status: int
    plan: Optional[Plan] = None
    problems: List[str] = field(default_factory=list)


class SwapFailed(OSError):
    """The original could not be put back after a failed swap: the text says
    where it is."""


@dataclass
class Completed:
    """What completing a converted analysis folder wrote (:func:`complete`)."""

    #: Written by the summaries (:func:`meg_qc.summaries.summarize`), and said so.
    summarized: Tuple[Path, ...] = ()
    summary_note: str = ""
    #: The column descriptions, written when the source had none.
    columns: Tuple[Path, ...] = ()
    #: The files a BIDS rule defines.
    made: Tuple[Path, ...] = ()
    #: The descriptions, READMEs and .bidsignore files, by kind; and the
    #: descriptions' content before the conversion's entry.
    described: Dict[str, Path] = field(default_factory=dict)
    contents: Dict[str, Optional[dict]] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #
def _copy(source: Path, target: Path) -> None:
    os.makedirs(os_path(os.fspath(target.parent)), exist_ok=True)
    shutil.copy2(os_path(os.fspath(source)), os_path(os.fspath(target)))


def _converted(part: Part, move, hashes: Dict[str, str]) -> Optional[Path]:
    """Write the converted file of ``move`` (a report a block at a time, in
    its form: a split report's ``index.html``, :mod:`meg_qc.outputs.split_reports`;
    any other changed file in its kind's style) and return its path; None
    when its content does not change in the target layout (it is copied)."""
    if not part.converts:
        return None
    if C.CHANGES.get(move.source.kind) == "report":
        return _write_converted_report(Path(move.source.path), Path(move.target.path), part.target.layout)
    content = C.changed(move.source, part.target.layout, hashes)
    if content is None:
        return None
    return write(part.target, move.source.kind, content, recording=move.target.recording,
                 **dict(move.source.params))


def _write_converted_report(source: Path, target: Path, layout: str) -> Path:
    """Write the converted report: at ``target``, the report ``source`` with
    its settings row saying ``layout``. It is read and written a block at a
    time (:func:`meg_qc.outputs.report_row.converted_blocks`, the bytes
    ``bytes.replace`` gives on the whole page), never held whole: a subject
    report can be hundreds of megabytes, and a conversion that read it whole
    and copied it rose by more than a gigabyte for one report. The file is
    written beside its place under a temporary name and put in place when
    complete, as every output is. Returns ``target``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with open(os_path(os.fspath(tmp)), "wb") as fh:
            for data in converted_blocks(source, layout):
                fh.write(data)
        _replace(tmp, target)
    except BaseException:
        if tmp.exists():
            os.remove(os_path(os.fspath(tmp)))
        raise
    return target


def write_files(part: Part) -> None:
    """Write a part's files into its temporary folder: each move (a changed
    file through :func:`meg_qc.outputs.write`, in its kind's style; the
    snapshots first, so that each hash is known before a file that records
    it), each file kept unchanged."""
    hashes: Dict[str, str] = {}
    os.makedirs(os_path(os.fspath(part.target.root)), exist_ok=True)
    for move in sorted(part.moves, key=lambda m: C.WRITE_ORDER.get(m.source.kind, 1)):
        path = _converted(part, move, hashes)
        if path is None:
            _copy(Path(move.source.path), Path(move.target.path))
            continue
        before, after = C.file_sha256(move.source.path), C.file_sha256(path)
        if before != after:
            hashes[before] = after
    for _rel, source, target, _why in part.kept:
        _copy(source, target)


def _description_contents(part: Part) -> Dict[str, Optional[dict]]:
    """Each description of the converted analysis as it was before the
    conversion: the analysis's own from the source's own (else the MEEGqc
    folder's), the MEEGqc folder's from the source's MEEGqc folder's (else
    the analysis's); in a layout that keeps one description in a MEEGqc
    folder without profiles, that is the MEEGqc folder's. Without either, as
    any step describes the analysis. A description MEEGqc did not write
    itself (the copy of the raw dataset's description ancpbids wrote up to
    1.2.0, a 0.7.x profile's stub) is replaced by MEEGqc's own description
    of the source's folder, as the next step of today's version would write
    it (the versions its profile manifests name, the raw dataset's DOI)."""
    own, folder = part.descriptions.get("description"), part.descriptions.get("holder_description")
    analysis_file = own or folder
    if part.target.profile is None and not apart(part.target.layout):
        analysis_file = folder or own
    raw = released.raw_copy_of(part.source)
    out = {}
    for kind, found in (("description", analysis_file), ("holder_description", folder or own)):
        try:
            out[kind] = released.description_of(found, part.source, part.target, kind, raw)
        except ValueError:
            continue  # a kind the analysis has no file of (a profile's MEEGqc folder in the MEEGqc layout)
    return out


def _summarize(part: Part, note: Callable[[str], None]) -> Tuple[Tuple[Path, ...], str]:
    from meg_qc import summaries
    from meg_qc.summary_freshness import absent_said

    if not part.recordings:
        return (), ""
    done = summaries.summarize(part.target, log=note)
    said = [f"the summaries of {len(done.recordings)} recording(s) that lacked them"] if done.recordings else []
    said += [f"the {modality.upper()} dataset summaries ({why})" for modality, why in done.datasets]
    said += absent_said(done.absent)
    return tuple(Path(p) for p in done.files), "; ".join(said)


def _described(part: Part) -> Dict[str, Path]:
    """The descriptions, READMEs and .bidsignore files a part's analysis has
    in its layout, by kind."""
    out = {}
    for kind in DESCRIPTIONS + LAYOUT_TEXTS:
        try:
            path = found_for(part.target, kind).path
        except (K.NotInLayout, ValueError):
            continue
        if path.is_file():
            out[kind] = path
    return out


def complete(part: Part, entry: dict, note: Callable[[str], None] = print) -> Completed:
    """Make a converted part what a calculation in its layout leaves (see
    the module docstring); nothing for a part copied as it is."""
    from meg_qc.derivative_description import write_column_descriptions, write_description

    if not part.converts:
        return Completed()
    done = Completed()
    done.summarized, done.summary_note = _summarize(part, note)
    if part.recordings and not any(m.source.kind == "column_descriptions" for m in part.moves):
        done.columns = tuple(write_column_descriptions(part.target))
    if LAYOUTS[part.target.layout].BIDS_DEFINED and part.recordings:
        done.made = tuple(C.bids_defined(part.target, scan(part.target), note))
    done.contents = _description_contents(part)
    write_description(part.target)
    done.described = _described(part)
    for kind in DESCRIPTIONS:
        if kind in done.described and kind in done.contents:
            write(part.target, kind, C.with_conversion(done.contents[kind], entry))
    return done


# --------------------------------------------------------------------------- #
# The check, before anything is put in place
# --------------------------------------------------------------------------- #
def _hashes(part: Part) -> Dict[str, str]:
    """Each changed file's SHA-256 and its converted file's, from the disk."""
    out = {}
    for move in part.moves:
        if move.source.kind in C.CHANGES and Path(move.target.path).is_file():
            before, after = C.file_sha256(move.source.path), C.file_sha256(move.target.path)
            if before != after:
                out[before] = after
    return out


def _move_problems(part: Part, by_key: Dict[tuple, Found], done: Completed) -> List[str]:
    hashes, layout = _hashes(part), part.target.layout
    rebuilt = set(done.summarized)
    problems = []
    for move in part.moves:
        if Path(move.target.path) in rebuilt:
            continue  # written again by the summaries, and said with them
        found = by_key.get(key(move.target))
        if found is None or Path(found.path) != Path(move.target.path):
            problems.append(f"{move.target.relpath}: not read as {move.source.kind} in {formats.layout_name(layout)}")
            continue
        problems += [f"{move.source.relpath}: {p}" for p in C.differences(move.source, found, layout, hashes)]
    return problems


def _remade(part: Part, note: Callable[[str], None]) -> Tuple[Dict[tuple, Found], Optional[Path]]:
    """The files a BIDS rule defines as the source's layout makes them again
    from the converted tables: those of the converted folder in a layout that
    writes them, else made in a scratch folder (returned, to remove)."""
    if not part.derived:
        return {}, None
    if LAYOUTS[part.target.layout].BIDS_DEFINED:
        return {key(f): f for f in scan(part.target).found if f.kind in K.BIDS_FILES}, None
    scratch = Path(tempfile.mkdtemp(prefix="meegqc-convert-check-"))
    analysis = Analysis(root=scratch, source=scratch, dataset=part.target.dataset, layout=part.derived[0].layout,
                        profile=part.target.profile)
    C.bids_defined(analysis, scan(part.target), note)
    return {key(f): f for f in scan(analysis).found if f.kind in K.BIDS_FILES}, scratch


def _derived_problems(part: Part, note: Callable[[str], None]) -> List[str]:
    remade, scratch = _remade(part, note)
    try:
        problems = []
        for found in part.derived:
            again = remade.get(key(found))
            if again is None:
                problems.append(f"{found.relpath}: not made again from the converted tables")
                continue
            problems += [f"{found.relpath}: {p} from the one made again from the converted tables"
                         for p in C.differences(found, again, found.layout, {})]
        return problems
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)


def _description_problems(part: Part, done: Completed, entry: dict) -> List[str]:
    problems = []
    for kind in DESCRIPTIONS:
        given = done.contents.get(kind)
        if kind in done.described and given is not None:
            if not C.equal(read(found_for(part.target, kind)), C.with_conversion(given, entry)):
                problems.append(f"{done.described[kind].name}: not the source's description with the "
                                "conversion's entry")
    return problems


def _folder_problems(part: Part, duplicates) -> List[str]:
    others = held(part.target.root).layouts - {part.target.layout}
    problems = []
    if others:
        kept = ", ".join(rel for rel, *_ in part.kept[:5])
        problems.append(f"the converted folder holds files of {formats.layout_name(sorted(others)[0])}"
                        + (f" (among the files copied unchanged: {kept})" if kept else ""))
    return problems + [f"{f.relpath}: two files of one kind in the converted folder" for f in duplicates]


def check(part: Part, done: Completed, entry: dict, note: Callable[[str], None] = print) -> List[str]:
    """What differs between a part's source and its converted folder, before
    anything is put in place; ``[]`` when nothing does. Every file of the
    source, read in its layout, against its converted file, found by kind,
    recording and values in a scan of the converted folder and read in the
    target layout (:func:`meg_qc.outputs.convert_changes.differences`; the
    hashes mapped by the files on disk; a file the summaries wrote again is
    said with them); every file copied unchanged, byte for byte; every file
    of the source a BIDS rule defines against the one the BIDS layout makes
    again from the converted tables (in the converted folder, or in a scratch
    folder for a layout that defines none: the MEEGqc layout loses nothing a
    BIDS layout needs to make them); each description against the source's
    with the conversion's entry; and the converted folder in one layout,
    with one file of each kind."""
    inventory = scan(part.target)
    problems = _move_problems(part, {key(f): f for f in inventory.found}, done)
    for rel, source, target, _why in part.kept:
        problems += [f"{rel}: {p}" for p in C.bytes_differ(source, target)]
    problems += _derived_problems(part, note)
    problems += _description_problems(part, done, entry)
    return problems + _folder_problems(part, inventory.duplicates)


# --------------------------------------------------------------------------- #
# Putting the converted folder in place
# --------------------------------------------------------------------------- #
def _rename(source: Path, target: Path) -> None:
    """Rename a folder, never over an existing one (POSIX would replace an
    empty one), waiting up to 10 s while a program holds a file in it open."""
    if target.exists():
        raise FileExistsError(f"{target} exists already")
    for attempt in range(_RENAME_TRIES):
        try:
            os.rename(os_path(os.fspath(source)), os_path(os.fspath(target)))
            return
        except PermissionError:
            if attempt == _RENAME_TRIES - 1:
                raise
            time.sleep(_RENAME_WAIT)


def _swap(the_plan: Plan) -> Optional[Path]:
    """The converted folder in the original's place; returns where the
    original's files are when they could not be removed after."""
    aside = staging_of(the_plan.destination, "original")
    _rename(the_plan.unit.folder, aside)
    try:
        _rename(the_plan.staging, the_plan.destination)
    except BaseException as exc:
        try:
            _rename(aside, the_plan.unit.folder)
        except BaseException:
            raise SwapFailed(f"the converted folder could not be put in place ({exc}), nor the original back: "
                             f"the original is {aside}; rename it {the_plan.unit.folder}.") from exc
        raise
    try:
        shutil.rmtree(os_path(os.fspath(aside)))
    except OSError:
        return aside
    return None


def _publish(the_plan: Plan) -> Optional[Path]:
    if the_plan.mode == "in-place":
        return _swap(the_plan)
    _rename(the_plan.staging, the_plan.destination)
    return None


def _restore_times(the_plan: Plan) -> None:
    """Each profile folder's times as the source's: the latest profile
    (``latest-profile``) is the same one after a copy."""
    for part in the_plan.parts:
        if part.times is not None:
            try:
                os.utime(os_path(os.fspath(final_root(the_plan, part))), ns=part.times)
            except OSError:
                pass


# --------------------------------------------------------------------------- #
# The conversion
# --------------------------------------------------------------------------- #
@dataclass
class _Outcome:
    part: Part
    problems: List[str]
    clock: object


def _convert_part(part: Part, entry: dict, say: Callable[[str], None]) -> _Outcome:
    """One part written, completed and checked, timed."""
    from meg_qc.timing import Laps

    def note(line: str) -> None:
        say(line)
        part.notes.append(line)

    clock = Laps()
    write_files(part)
    clock.lap("conversion_files")
    done = complete(part, entry, note)
    clock.lap("conversion_completed")
    problems = check(part, done, entry, note)
    clock.lap("conversion_check")
    if part.converts:
        made = len(done.made) + len(done.described) + len(done.columns)
        note(f"___MEGqc___:   {len(part.moves)} file(s) written, {made} made"
             + (f", and {done.summary_note}" if done.summary_note else "") + ".")
    checked = len(part.moves) + len(part.kept) + len(part.derived)
    note(f"___MEGqc___:   checked: {checked} file(s) read in both layouts, "
         + (f"{len(problems)} difference(s)." if problems else "every value equal."))
    return _Outcome(part, problems, clock)


def _logs(the_plan: Plan, outcomes: List[_Outcome]) -> None:
    """Each converted analysis's run log in its logs folder once in place,
    with what was said about it and its timings."""
    from meg_qc import logs
    from meg_qc.timing import end_log_with_timings

    details = {"Converted": the_plan.unit.folder, "To": formats.layout_name(the_plan.layout),
               "Into": the_plan.destination}
    for outcome in outcomes:
        part = outcome.part
        if not part.converts or not (part.moves or part.derived):
            continue  # copied as it is, or the MEEGqc folder's own descriptions alone
        root = final_root(the_plan, part)
        analysis = replace(part.target, root=root, source=root)
        with logs.run_log(analysis, RUN, details) as log_file:
            for line in part.notes:
                log_file.write_line(line)
            end_log_with_timings(analysis, log_file, [], span=outcome.clock.span(), name=root.name,
                                 phases=outcome.clock.phases, made=f"{len(part.moves)} files converted")


def _built(the_plan: Plan, entry: dict, say: Callable[[str], None]) -> Tuple[List[_Outcome], List[str]]:
    """Every part written, completed and checked into the temporary folder,
    with the loose files; the differences found."""
    outcomes = [_convert_part(part, entry, say) for part in the_plan.parts]
    for _rel, source, target in the_plan.loose:
        _copy(source, target)
    return outcomes, [f"{o.part.source.root}: {p}" for o in outcomes for p in o.problems]


def _cleaned(the_plan: Plan, made_parent: bool) -> None:
    shutil.rmtree(os_path(os.fspath(the_plan.staging)), ignore_errors=True)
    parent = the_plan.staging.parent
    if made_parent and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()


def _run(the_plan: Plan, say: Callable[[str], None]) -> Converted:
    from meg_qc.timing import format_duration

    started = time.time()
    sources = sorted({layout for part in the_plan.parts for layout, _variant in part.pairs})
    entry = C.conversion_entry(sources, the_plan.layout, dt.date.today().isoformat())
    made_parent = not the_plan.staging.parent.exists()
    try:
        outcomes, problems = _built(the_plan, entry, say)
        if problems:
            say(f"___MEGqc___: Nothing was converted: the converted files differ from the source in "
                f"{len(problems)} place(s):")
            for line in problems:
                say(f"___MEGqc___:   {line}")
            return Converted(1, the_plan, problems)
        left_behind = _publish(the_plan)
    finally:
        _cleaned(the_plan, made_parent)
    _logs(the_plan, outcomes)
    _restore_times(the_plan)
    if left_behind is not None:
        say(f"___MEGqc___: The original's files could not all be removed: they are in {left_behind}.")
    say(f"___MEGqc___: Converted {the_plan.unit.folder} to {formats.layout_name(the_plan.layout)} in "
        f"{format_duration(time.time() - started)}.")
    kept = released.kept_line([(final_root(the_plan, p), p.kept, p.target.root) for p in the_plan.parts])
    if kept:
        say(kept)
    say(how_to_use(the_plan))
    return Converted(0, the_plan)


def convert(folder, layout: str, *, output=None, in_place: bool = False, dry_run: bool = False,
            say: Callable[[str], None] = print) -> Converted:
    """Convert the MEEGqc folder or profile ``folder`` to ``layout`` (a
    layout's name): a copy beside it by default, ``<output>/MEEGqc``, or
    ``in_place``; ``dry_run`` says what it would do and writes nothing.
    :class:`Refused` (nothing written) when it cannot start; a folder in
    ``layout`` already is said so, and left alone."""
    layout = formats.named(layout, tuple(LAYOUTS), "the layout to convert to")
    unit = unit_of(folder)
    pairs = detect(unit.folder)
    if not pairs:
        say(f"___MEGqc___: {unit.folder} holds no MEEGqc outputs: nothing to convert.")
        return Converted(1)
    if pairs <= {(layout, LAYOUTS[layout].VARIANT)}:
        say(f"___MEGqc___: {unit.folder} is in {formats.layout_name(layout)} already: nothing to convert.")
        return Converted(0)
    the_plan = plan(unit.folder, layout, output=output, in_place=in_place)
    for line in plan_lines(the_plan):
        say(line)
    if dry_run:
        say("___MEGqc___: Dry run: nothing was written.")
        return Converted(0, the_plan)
    return _run(the_plan, say)
