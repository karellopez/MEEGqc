"""One interface to MEEGqc's outputs (roadmap M2.2): the registry of kinds,
the layouts that place them, one scan, one reader and one writer.

Qt-free; pandas and MNE are imported only by the functions that read or
write a table or a recording's Info. See the modules for the details:
:mod:`.kinds` (the registry and the folder names), :mod:`.names`
(recordings and file names), :mod:`.folders` (the folders' names and
:class:`Analysis`), :mod:`.location` (where an analysis folder is),
:mod:`.layout_meegqc` and :mod:`.layout_bids` (where each kind goes),
:mod:`.files` (finding, reading, writing), :mod:`.formats` (the
``output_format`` setting, and which layout a folder's files are in),
:mod:`.columns` (what every
column of every table holds), :mod:`.dataset_files` (the names a derivative
dataset's README and ``.bidsignore`` are made of), :mod:`.foreign` (the
``.bidsignore`` lines of the files MEEGqc did not write), :mod:`.convert` with
:mod:`.convert_plan` and :mod:`.convert_changes` (converting an analysis
folder from one layout to the other, ``meegqc-convert-layout``; imported by
its command only).
"""
from .files import (
    LAYOUTS,
    Found,
    Inventory,
    beside,
    detect,
    find,
    find_one,
    found_for,
    gqi_of,
    header,
    held,
    listed_as,
    listed_name,
    names_a_file,
    newest_first,
    next_attempt,
    path_for,
    read,
    read_pieces,
    report_path,
    scan,
    select,
    write,
    write_beside,
)
from .kinds import KINDS, Kind, NotInLayout, kind, kind_for_desc, kind_for_old_desc
from .layout_bids import NotDecided
from .folders import Analysis
from .location import MixedLayouts, analyses_in, analyses_near, analysis_for
from .names import ENTITY_ORDER, NameParts, Recording, UnknownEntity, parse_name, recording_from_raw

__all__ = [
    "Analysis", "ENTITY_ORDER", "Found", "Inventory", "KINDS", "Kind", "LAYOUTS", "MixedLayouts", "NameParts",
    "NotDecided", "NotInLayout", "Recording", "UnknownEntity", "analyses_in", "analyses_near", "analysis_for", "beside", "detect", "find",
    "find_one", "found_for", "gqi_of", "header", "held", "kind", "listed_as", "listed_name", "kind_for_desc", "kind_for_old_desc", "names_a_file", "newest_first", "next_attempt", "parse_name",
    "path_for", "read", "read_pieces", "recording_from_raw", "report_path", "scan", "select", "write", "write_beside",
]
