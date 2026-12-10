"""Where an analysis folder is: the MEEGqc folder, profiles, the external and
literal output folders, how each path is written into an output, and which
file layout an analysis is in.

An analysis writes into ONE folder (``<M>``): ``<dataset>/derivatives/MEEGqc``
(in the dataset), ``<out>/<dataset>/derivatives/MEEGqc`` (an external
BIDS-style folder) or ``<out>/MEEGqc`` (literal), and in profile mode
``.../MEEGqc/profiles/<id>`` below that. :func:`analysis_for` gives it as one
:class:`Analysis`; :func:`resolve_analysis_root` is the rule it follows.

The file layout an analysis writes (:attr:`Analysis.layout`) is the
``output_format`` setting for a calculation, and the layout its outputs are
in for every other step (:mod:`meg_qc.outputs.formats`, whose names this
module gives the package: ``OUTPUT_FORMAT``, ``DEFAULT_OUTPUT_FORMAT``,
``MixedLayouts``, ...).
"""
from __future__ import annotations

import datetime as dt
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from . import formats
from .formats import CONVERT_COMMAND, DEFAULT_OUTPUT_FORMAT, OUTPUT_FORMAT, MixedLayouts, layout_name  # noqa: F401 - re-exported: callers import them from here
from .kinds import DESCRIPTION_FILE

OUTPUT_LAYOUTS = ("bids", "literal")

#: The folder of MEEGqc's output, in the derivatives folder (or, in the
#: literal layout, in the output folder). It is the BIDS derivative dataset.
MEEGQC_FOLDER = "MEEGqc"
#: The same folder as versions up to 1.0.7 named it.
OLD_MEEGQC_FOLDER = "Meg_QC"
#: The folder in it that holds one folder per profile id.
PROFILES_FOLDER = "profiles"
#: The derivatives folder of a BIDS dataset.
DERIVATIVES_FOLDER = "derivatives"

#: The analysis mode without profiles: write straight to derivatives/MEEGqc,
#: no versioning. The default of every function that takes a mode.
NON_PROFILE = "non-profile"
#: Analysis-mode names. The top-level choice is non-profile vs a "profile" run
#: (versioned under derivatives/MEEGqc/profiles/<id>) with one of three
#: profile actions.
ANALYSIS_MODES = {NON_PROFILE, "new-profile", "reuse-profile", "latest-profile"}


def profiles_folder(meegqc_folder: str) -> str:
    """``<MEEGqc folder>/profiles``, where the profiles' folders are."""
    return os.path.join(meegqc_folder, PROFILES_FOLDER)


def holding_meegqc_folder(megqc_root) -> str | None:
    """The MEEGqc folder (the BIDS derivative dataset) that holds the
    profile folder ``megqc_root``: ``.../MEEGqc`` for
    ``.../MEEGqc/profiles/<id>``. None when ``megqc_root`` is not a
    profile's folder (in non-profile mode it is the MEEGqc folder itself)."""
    parent = os.path.dirname(os.path.normpath(os.fspath(megqc_root)))
    holder = os.path.dirname(parent)
    if (os.path.basename(parent) == PROFILES_FOLDER
            and os.path.basename(holder) == MEEGQC_FOLDER):
        return holder
    return None


def stored_path(path, root) -> str:
    """``path`` as MEEGqc writes it into an output: relative to ``root`` and
    spelled POSIX ("/") when it lies inside ``root``, else only its base name.

    A native absolute path means nothing once the folder moves or is read on
    another machine, and on Windows it carries backslashes, so none is ever
    written (CROSS_PLATFORM_RULES 1.1 and 1.6). ``root`` is the raw dataset
    for a file in it (a recording's events table), the folder holding the
    output for a file in the output (the settings snapshot); ``None`` when it
    is not known gives the base name. The root and the file's folder are
    resolved here, at the boundary, so a root given through a symbolic link
    (macOS's ``/tmp``) still contains its files; the file itself is NOT
    resolved, because in a DataLad or git-annex dataset every file is a link
    into ``.git/annex/objects``.

    Outputs written by 1.2.0 and earlier hold the absolute path in the same
    fields; a reader that needs the file joins a relative value to ``root``
    and takes an absolute one as it is.
    """
    name = Path(path)
    if root is None:
        return name.name
    try:
        where = name.parent.resolve() / name.name
        return where.relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return name.name


def output_format_named(value, where: str = "") -> str:
    """The layout ``value`` (an ``output_format``) names, of the layouts'
    names (:data:`meg_qc.outputs.files.LAYOUTS`); the default when it is
    None or blank; a ValueError naming the accepted ones for any other value
    (``where``: where it came from)."""
    from .files import LAYOUTS  # files imports this module

    return formats.named(value, tuple(LAYOUTS), where)


def normalize_output_layout(output_layout: str) -> str:
    """Return a validated output layout name."""
    layout = str(output_layout or "bids").strip().lower()
    if layout not in OUTPUT_LAYOUTS:
        supported = ", ".join(OUTPUT_LAYOUTS)
        raise ValueError(
            f"Invalid output_layout '{output_layout}'. Supported values: {supported}."
        )
    return layout


def validate_literal_dataset_names(dataset_paths: Sequence[str], output_layout: str) -> None:
    """Reject ambiguous literal destinations before a batch starts writing.

    Multi-dataset literal output uses the input directory names. Require these
    names to be unique ignoring case, so outputs also stay separate on
    case-insensitive filesystems. The existing BIDS layout is unchanged.
    """
    if normalize_output_layout(output_layout) != "literal":
        return
    names = [
        os.path.basename(os.path.normpath(path)).casefold() for path in dataset_paths
    ]
    if len(names) != len(set(names)):
        raise ValueError(
            "Literal output requires unique dataset directory names (ignoring case). "
            "Rename the input directories or run each dataset with a separate output."
        )


def dataset_derivatives_output(
    derivatives_output: str | None,
    dataset_path: str,
    output_layout: str,
    *,
    multiple_datasets: bool,
) -> str | None:
    """Return the external output argument to use for one dataset.

    Literal output for a multi-dataset run gets one dataset-named folder per
    input. The existing BIDS layout already adds that folder in
    :func:`resolve_output_roots`.
    """
    layout = normalize_output_layout(output_layout)
    if derivatives_output is None:
        if layout == "literal":
            raise ValueError("output_layout='literal' requires derivatives_output.")
        return None
    if layout == "literal" and multiple_datasets:
        dataset_name = os.path.basename(os.path.normpath(dataset_path))
        return os.path.join(derivatives_output, dataset_name)
    return derivatives_output


def output_roots(
    dataset_path: str,
    external_derivatives_root: str | None,
    output_layout: str = "bids",
) -> tuple[str, str]:
    """The output root and the folder that contains ``MEEGqc``, computed only.

    ``bids`` preserves the existing behavior. With an external output, it
    writes to ``<output>/<dataset>/derivatives/MEEGqc``.

    ``literal`` treats the supplied output as the derivatives folder itself,
    so the result is ``<output>/MEEGqc``. Multi-dataset callers pass a
    dataset-specific output produced by :func:`dataset_derivatives_output`.

    Creates nothing: use :func:`resolve_output_roots` before writing.
    """
    layout = normalize_output_layout(output_layout)
    if external_derivatives_root is None:
        if layout == "literal":
            raise ValueError("output_layout='literal' requires derivatives_output.")
        output_root = dataset_path
        derivatives_root = os.path.join(output_root, DERIVATIVES_FOLDER)
    elif layout == "bids":
        dataset_name = os.path.basename(os.path.normpath(dataset_path))
        output_root = os.path.join(external_derivatives_root, dataset_name)
        derivatives_root = os.path.join(output_root, DERIVATIVES_FOLDER)
    else:
        output_root = external_derivatives_root
        derivatives_root = output_root
    return output_root, derivatives_root


def resolve_output_roots(
    dataset_path: str,
    external_derivatives_root: str | None,
    output_layout: str = "bids",
) -> tuple[str, str]:
    """:func:`output_roots`, with the folders created, ready for writing (the
    external folder's description is the analysis's to write:
    :func:`ensure_root_description`)."""
    layout = normalize_output_layout(output_layout)
    output_root, derivatives_root = output_roots(
        dataset_path, external_derivatives_root, layout)
    os.makedirs(derivatives_root, exist_ok=True)
    return output_root, derivatives_root


def ensure_root_description(analysis: "Analysis") -> None:
    """Seed an analysis's external output folder with the raw dataset's
    description, where the analysis's layout puts one.

    With an external output folder, ``<folder>/<dataset>`` stands for the
    dataset and holds ``derivatives/MEEGqc`` (``Analysis.external_root``).
    Nothing MEEGqc does needs the file any more (ancpbids loaded that folder
    for the subject report until roadmap 2.2 step 5); the MEEGqc layout keeps
    it because earlier versions wrote it, the BIDS layout writes none
    (decision D5). It is the raw dataset's own (its bytes), or a minimal one
    when that cannot be read; an existing one is left as it is. Written
    through :func:`meg_qc.outputs.write`. The description of MEEGqc's output
    is a different file: :func:`meg_qc.derivative_description.write_description`."""
    from .files import found_for, write  # files imports this module
    from .kinds import NotInLayout

    if analysis.external_root is None:
        return
    try:
        destination = found_for(analysis, "external_root_description").path
    except NotInLayout:
        return
    if destination.exists():
        return
    try:
        content = (Path(analysis.dataset) / DESCRIPTION_FILE).read_bytes()
    except OSError:
        content = {"Name": Path(os.path.normpath(analysis.external_root)).name, "BIDSVersion": "1.8.0"}
    try:
        write(analysis, "external_root_description", content)
    except OSError:
        pass


# --------------------------------------------------------------------------- #
# Profiles and the analysis folder
# --------------------------------------------------------------------------- #
def timestamp_analysis_id() -> str:
    """A new profile identifier, the time now (``20261126_031500``): the one a
    "new-profile" run without an identifier gets (one for every dataset of a
    run)."""
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _scan_profile_dir(profiles_root: str) -> List[Tuple[str, float]]:
    """Scan one profiles directory and return ``(name, mtime)`` pairs sorted by mtime desc.

    A hidden folder (its name starts with a dot: a conversion's staging
    folder, a tool's cache) is not a profile. Returns an empty list when the
    directory does not exist.
    """
    if not os.path.isdir(profiles_root):
        return []
    candidates = []
    for entry in os.listdir(profiles_root):
        full = os.path.join(profiles_root, entry)
        if os.path.isdir(full) and not entry.startswith("."):
            try:
                mtime = os.path.getmtime(full)
            except OSError:
                mtime = 0.0
            candidates.append((entry, mtime))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates


def list_analysis_profiles(
    dataset_path: str,
    external_derivatives_root: Optional[str] = None,
    output_layout: str = "bids",
) -> List[str]:
    """List available MEGqc profile IDs for one dataset.

    Profiles are discovered under ``derivatives/MEEGqc/profiles/<analysis_id>``.
    Returned IDs are sorted by latest modification time first.

    When an external derivatives root is provided **both** the external output
    location and the original dataset's derivatives folder are searched.
    External profiles take precedence; original-dataset profiles are appended
    for any IDs not already found in the external location.

    This makes profile mode work correctly for Scenario C: the user ran
    calculation without an external path (so profiles live inside the original
    BIDS dataset) but now wants to direct plotting reports to an external
    output path.  Without this dual search the GUI "Load profiles" dialog shows
    nothing and ``resolve_analysis_root`` raises ``FileNotFoundError``.

    Reads only: no folder is created to list it.
    """
    _, derivatives_root = output_roots(
        dataset_path,
        external_derivatives_root,
        output_layout=output_layout,
    )
    primary_profiles_root = profiles_folder(os.path.join(derivatives_root, MEEGQC_FOLDER))
    candidates = _scan_profile_dir(primary_profiles_root)

    # Also search the original dataset when an external path is set and the two
    # locations differ (covers the case where calc ran without --derivatives_output).
    if external_derivatives_root is not None:
        original_profiles_root = profiles_folder(
            os.path.join(dataset_path, DERIVATIVES_FOLDER, MEEGQC_FOLDER)
        )
        if os.path.abspath(original_profiles_root) != os.path.abspath(primary_profiles_root):
            original_candidates = _scan_profile_dir(original_profiles_root)
            existing_names = {name for name, _ in candidates}
            for name, mtime in original_candidates:
                if name not in existing_names:
                    candidates.append((name, mtime))
            candidates.sort(key=lambda item: item[1], reverse=True)

    return [name for name, _ in candidates]


LEGACY_DERIVATIVES_HINT = (
    f"Outputs written by MEEGqc 1.0.7 or earlier found: they are in a folder named '{OLD_MEEGQC_FOLDER}', "
    "which the reports and the Global Quality Index of this version do not read. Convert them first with "
    f"`{CONVERT_COMMAND} <that folder> --to meegqc --in-place`: the folder becomes "
    f"'{DERIVATIVES_FOLDER}/{MEEGQC_FOLDER}' in today's form, every value kept (without --in-place the "
    "converted copy is written beside it). Or run the calculation again."
)


def has_only_legacy_derivatives(
    dataset_path: str,
    external_derivatives_root: Optional[str] = None,
    output_layout: str = "bids",
) -> bool:
    """Return True if old-style ('Meg_QC') derivatives exist but no new ('MEEGqc') ones.

    Lets the CLI and GUI show a clear, actionable message when a user tries to
    build reports from derivatives produced by a pre-BIDS-rename MEEGqc version.
    Reads only: nothing is created to answer.
    """
    try:
        _output_root, derivatives_root = output_roots(
            dataset_path,
            external_derivatives_root,
            output_layout=output_layout,
        )
    except Exception:
        return False
    bases = [derivatives_root]
    if dataset_path:
        # Also the in-dataset derivatives tree (external/Scenario-C layouts).
        bases.append(os.path.join(dataset_path, DERIVATIVES_FOLDER))
    legacy = any(os.path.isdir(os.path.join(b, OLD_MEEGQC_FOLDER)) for b in bases)
    current = any(os.path.isdir(os.path.join(b, MEEGQC_FOLDER)) for b in bases)
    return legacy and not current


def resolve_analysis_root(
    dataset_path: str,
    external_derivatives_root: Optional[str] = None,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    create_if_missing: bool = False,
    output_layout: str = "bids",
    *,
    missing_ok: bool = False,
) -> Tuple[str, str, str, Optional[str], List[str]]:
    """Resolve output roots plus profile-specific MEGqc folder.

    Without ``create_if_missing`` nothing is created or written: the folders
    are only named (a check that refuses to report must leave an output
    folder as it found it). ``missing_ok`` names a ``reuse-profile`` folder
    that is not there yet, as ``create_if_missing`` would make it.

    Returns
    -------
    tuple
        ``(output_root, derivatives_root, megqc_root, resolved_analysis_id, analysis_segments)``
        where ``analysis_segments`` is ``[]`` in non-profile mode and
        ``["profiles", resolved_analysis_id]`` otherwise.
    """
    mode = str(analysis_mode or NON_PROFILE).strip().lower()
    if mode not in ANALYSIS_MODES:
        raise ValueError(
            f"Invalid analysis_mode '{analysis_mode}'. Supported modes: "
            f"{', '.join(sorted(ANALYSIS_MODES))}."
        )

    roots = resolve_output_roots if create_if_missing else output_roots
    output_root, derivatives_root = roots(
        dataset_path,
        external_derivatives_root,
        output_layout=output_layout,
    )
    non_profile_root = os.path.join(derivatives_root, MEEGQC_FOLDER)
    if mode == NON_PROFILE:
        if create_if_missing:
            os.makedirs(non_profile_root, exist_ok=True)
        return output_root, derivatives_root, non_profile_root, None, []

    profiles_root = profiles_folder(non_profile_root)
    if create_if_missing:
        os.makedirs(profiles_root, exist_ok=True)

    resolved_id = analysis_id.strip() if isinstance(analysis_id, str) and analysis_id.strip() else None
    available = list_analysis_profiles(
        dataset_path,
        external_derivatives_root,
        output_layout=output_layout,
    )
    resolved_id = _profile_id(mode, resolved_id, available, profiles_root, create_if_missing or missing_ok)

    profile_root = os.path.join(profiles_root, str(resolved_id))
    if create_if_missing:
        os.makedirs(profile_root, exist_ok=True)

    analysis_segments = [PROFILES_FOLDER, str(resolved_id)]
    return output_root, derivatives_root, profile_root, resolved_id, analysis_segments


def _profile_id(mode: str, given: Optional[str], available: List[str], profiles_root: str, new_ok: bool) -> str:
    """The profile a profile mode names: ``new-profile`` the given id or a new
    one (the time now), ``latest-profile`` the newest there is,
    ``reuse-profile`` the given id, which must be there unless ``new_ok``
    (it is being made)."""
    if mode == "new-profile":
        return given or timestamp_analysis_id()
    if mode == "latest-profile":
        if not available:
            raise FileNotFoundError(
                f"No analysis profiles found under {profiles_root}. "
                "Use analysis_mode='new-profile' to create one, or 'non-profile'."
            )
        return available[0]
    if not given:
        raise ValueError("analysis_mode='reuse-profile' requires analysis_id.")
    if given not in available and not new_ok:
        raise FileNotFoundError(
            f"Profile '{given}' not found under {profiles_root}."
        )
    return given


@dataclass(frozen=True)
class Analysis:
    """One analysis's folders: where it writes, where its calculation is read,
    and the folders around them. Values only; travels to worker processes."""

    #: ``<M>``: where this run writes.
    root: Path
    #: Where its calculation is read: ``root``, or the dataset's own ``<M>``
    #: when reports go to an external folder that holds no calculation
    #: ("Scenario C", decision D4).
    source: Path
    #: The raw dataset.
    dataset: Path
    #: The file layout ``write`` uses: a calculation's ``output_format``, the
    #: layout the outputs are in for any other step (:func:`analysis_for`).
    layout: str = DEFAULT_OUTPUT_FORMAT
    #: The MEEGqc folder above a profile's folder; None in non-profile mode.
    holder: Optional[Path] = None
    #: ``<out>/<dataset>`` of an external BIDS-style output folder.
    external_root: Optional[Path] = None
    #: The profile id; None in non-profile mode.
    profile: Optional[str] = None


def analysis_for(dataset_path, derivatives_output=None, output_layout: str = "bids",
                 analysis_mode: str = NON_PROFILE, analysis_id: Optional[str] = None,
                 *, output_format: Optional[str] = None, create: bool = False,
                 calculation: bool = False) -> Analysis:
    """The analysis of one dataset, by the rule of :func:`resolve_analysis_root`
    (``create`` is its ``create_if_missing``: the folders are made, and the
    external folder's description is written where the analysis's layout
    has one, :func:`ensure_root_description`; without ``create`` nothing is
    written).

    ``source`` follows the reports' rule: with an output folder given
    (``derivatives_output``) and no ``calculation`` there, the calculation is
    read from the dataset's own MEEGqc folder of the same profile. A
    calculation run (``calculation=True``) reads only its own folder: what it
    computed before and its settings snapshots are where it writes.

    ``layout``: ``output_format`` when given (a calculation's choice,
    :func:`output_format_named`); else the layout the outputs it adds to are
    in (``source``'s, then ``root``'s, :func:`meg_qc.outputs.files.held`), so
    the GQI, the reports and the summaries follow the calculation; the
    default when neither holds any. With ``create``, a run that would write
    one layout into a folder holding another is refused before anything is
    made (:class:`MixedLayouts`, :func:`meg_qc.outputs.formats.refuse`).
    """
    dataset, given = os.fspath(dataset_path), None if derivatives_output is None else os.fspath(derivatives_output)
    output_root, _derivatives, megqc_root, resolved_id, segments = resolve_analysis_root(
        dataset, given, analysis_mode, analysis_id, output_layout=output_layout, missing_ok=create)
    root = Path(megqc_root)
    judged = _judged()
    source = root
    if not calculation and derivatives_output is not None and not holds_calculation(root):
        source = Path(dataset_path, DERIVATIVES_FOLDER, MEEGQC_FOLDER, *segments)
    holder = holding_meegqc_folder(megqc_root)
    external = None
    if derivatives_output is not None and normalize_output_layout(output_layout) == "bids":
        external = Path(output_root)
    from .files import LAYOUTS, MEEGQC_FOLDER_FILES  # files imports this module

    layout = formats.layout_for(output_format, (source, root), judged, tuple(LAYOUTS))
    analysis = Analysis(root=root, source=source, dataset=Path(dataset_path), layout=layout,
                        holder=Path(holder) if holder else None, external_root=external,
                        profile=resolved_id)
    if create:
        formats.refuse(analysis, judged, LAYOUTS, MEEGQC_FOLDER_FILES, chosen=output_format is not None)
        resolve_analysis_root(dataset, given, analysis_mode, resolved_id or analysis_id,
                              create_if_missing=True, output_layout=output_layout)
        ensure_root_description(analysis)
    return analysis


def _judged() -> "formats.Judged":
    """The layouts each folder holds (:func:`meg_qc.outputs.files.held`),
    judged once per folder."""
    from .files import held  # files imports this module

    return formats.Judged(held)


def results_folders() -> Tuple[str, ...]:
    """The names of the folders the layouts put every recording's results in
    (each layout's ``RESULTS_FOLDER``: ``calculation`` in the MEEGqc and the
    BIDS layout), each once."""
    from .files import LAYOUTS  # files imports this module

    return tuple(dict.fromkeys(layout.RESULTS_FOLDER for layout in LAYOUTS.values()))


def holds_calculation(folder) -> bool:
    """True when the analysis folder ``folder`` holds a calculation, in any
    layout (:func:`results_folders`). Names only: nothing below is listed."""
    return any((Path(folder) / name).is_dir() for name in results_folders())


def results_depth() -> int:
    """How many folders a recording's results lie below the results folder,
    in the layout that nests them deepest (:func:`results_folders`): 3 in the
    MEEGqc and the BIDS layout (``calculation/sub-X/ses-Y/<mod>/``, the BIDS
    layout's ``.../motion/``; 1.2.0's ``calculation/<mod>/sub-X/ses-Y/`` as
    deep). Asked of the layouts, so a layout nesting deeper is searched as
    deep."""
    from .files import LAYOUTS, Recording  # files imports this module; Recording is names'
    from .kinds import IN_RECORDING_FOLDER, NotInLayout

    recording = Recording((("sub", "x"), ("ses", "y"), ("task", "z")), "meg")
    values = {"ch": "Mag", "source": "x", "metric": "ECG"}
    deepest = 0
    for layout in LAYOUTS.values():
        for name in IN_RECORDING_FOLDER:
            try:
                parts = layout.relpath(name, recording, values).split("/")
            except (NotInLayout, KeyError, ValueError):
                continue
            if parts[0] == layout.RESULTS_FOLDER:
                deepest = max(deepest, len(parts) - 2)
    return deepest


# --------------------------------------------------------------------------- #
# The analyses near a recording (the QC Viewer's search)
# --------------------------------------------------------------------------- #
#: The names a MEEGqc folder has had: today's, and the one up to 1.0.7.
_MEEGQC_FOLDERS = (MEEGQC_FOLDER, OLD_MEEGQC_FOLDER)


def _dataset_of(raw_file: Path) -> Optional[Path]:
    """The dataset of a raw recording: the nearest folder above it holding a
    ``dataset_description.json``; else the folder above its outermost
    ``sub-<label>`` folder; None when neither is there."""
    above = list(raw_file.parents)
    for folder in above:
        if (folder / DESCRIPTION_FILE).is_file():
            return folder
    subjects = [i for i, folder in enumerate(above) if folder.name.startswith("sub-")]
    if subjects and subjects[-1] + 1 < len(above):
        return above[subjects[-1] + 1]
    return None


def _same_folder(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return Path(a).resolve() == Path(b).resolve()


def _analysis_at(root: Path, dataset: Optional[Path]) -> Analysis:
    """The :class:`Analysis` whose folder is ``root``, spelled as given: a
    profile when ``root`` is in a ``profiles`` folder; its external output
    folder when it sits in the ``derivatives`` of a folder other than the
    dataset; in the layout its outputs are in."""
    profile = root.name if root.parent.name == PROFILES_FOLDER else None
    holder = root.parent.parent if profile is not None else None
    outside = (holder if holder is not None else root).parent
    in_derivatives = outside.name == DERIVATIVES_FOLDER
    if dataset is None:
        dataset = outside.parent if in_derivatives else outside
    external = None
    if in_derivatives and not _same_folder(outside.parent, dataset):
        external = outside.parent
    from .files import LAYOUTS  # files imports this module

    layout = formats.layout_read((root,), _judged(), tuple(LAYOUTS))
    return Analysis(root=root, source=root, dataset=Path(dataset), layout=layout,
                    holder=holder, external_root=external, profile=profile)


def _profiles_in(holder: Path, dataset: Optional[Path]) -> List[Analysis]:
    """The profiles of a MEEGqc folder that hold a calculation, newest first
    (the order of :func:`list_analysis_profiles`)."""
    profiles = holder / PROFILES_FOLDER
    out = []
    for name, _mtime in _scan_profile_dir(os.fspath(profiles)):
        if holds_calculation(profiles / name):
            out.append(_analysis_at(profiles / name, dataset))
    return out


def _held_by(holder: Path, dataset: Optional[Path]) -> List[Analysis]:
    """The analyses of a MEEGqc folder: itself when it holds a calculation
    (non-profile), then its profiles."""
    own = [_analysis_at(holder, dataset)] if holds_calculation(holder) else []
    return own + _profiles_in(holder, dataset)


def _analyses_at(folder: Path, dataset: Optional[Path]) -> List[Analysis]:
    """The analyses a folder given by the user is in or holds.

    In: the folder is an analysis's calculation folder or a folder below it
    (``<mod>``, ``sub-X``, ``ses-Y``, as deep as :func:`results_depth`). Holds: the folder is an analysis folder
    (``MEEGqc`` or a profile's), a ``profiles`` folder, a ``derivatives``
    folder, a dataset, or an output folder given to the calculation: the
    external BIDS-style one (``<folder>/<dataset>/derivatives/MEEGqc``) or a
    literal one (``<folder>/MEEGqc``, ``<folder>/<dataset>/MEEGqc`` for
    several datasets)."""
    names = results_folders()
    for above in [folder, *folder.parents][:results_depth() + 1]:
        if above.name in names and above.parent != above:
            return [_analysis_at(above.parent, dataset)]
    if folder.name == PROFILES_FOLDER:
        return _profiles_in(folder.parent, dataset)
    holders = [folder]
    holders += [folder / name for name in _MEEGQC_FOLDERS]
    holders += [folder / DERIVATIVES_FOLDER / name for name in _MEEGQC_FOLDERS]
    if dataset is not None:
        holders += [folder / dataset.name / DERIVATIVES_FOLDER / name for name in _MEEGQC_FOLDERS]
        holders += [folder / dataset.name / name for name in _MEEGQC_FOLDERS]
    out = []
    for holder in holders:
        if holder.is_dir():
            out += _held_by(holder, dataset)
    return out


def _unique(analyses: List[Analysis]) -> List[Analysis]:
    """``analyses`` without a second one of the same folder (the first kept)."""
    seen, out = set(), []
    for analysis in analyses:
        try:
            key = analysis.root.resolve()
        except OSError:
            key = analysis.root
        if key not in seen:
            seen.add(key)
            out.append(analysis)
    return out


def analyses_near(raw_file, extra_roots: Sequence = ()) -> List[Analysis]:
    """The analyses that may hold MEEGqc's results of the raw recording
    ``raw_file``: the ONE search for them, Qt-free (the QC Viewer runs it on
    a worker thread).

    Searched, in this order: the dataset's own ``derivatives/MEEGqc`` (when
    it holds a calculation) and its profiles, newest first; an old
    ``derivatives/Meg_QC`` folder (up to 1.0.7) the same way; then each
    folder in ``extra_roots``, which may be a folder given to the calculation
    as its output (the external BIDS-style or the literal layout), a MEEGqc
    or profile folder, or a folder inside an analysis's calculation (see
    :func:`_analyses_at`). Only analysis folders that hold a ``calculation``
    folder are returned, each once, spelled from the folders given (no path
    is resolved, CROSS_PLATFORM_RULES 1.5). ``raw_file`` None: the extra
    roots only. Which of them holds the recording is for :func:`meg_qc.outputs.scan`
    to say; nothing here reads a file name below ``calculation``."""
    dataset = _dataset_of(Path(raw_file)) if raw_file is not None else None
    found: List[Analysis] = []
    if dataset is not None:
        for name in _MEEGQC_FOLDERS:
            holder = dataset / DERIVATIVES_FOLDER / name
            if holder.is_dir():
                found += _held_by(holder, dataset)
    for root in extra_roots:
        found += _analyses_at(Path(root), dataset)
    return _unique(found)


def analyses_in(folder) -> List[Analysis]:
    """The analyses a folder given by the user is in or holds (an analysis
    folder, a profile, a MEEGqc folder with its profiles, a dataset, an
    output folder: see :func:`_analyses_at`), each once, spelled from
    ``folder``. Only analysis folders that hold a calculation; ``[]`` when
    there is none."""
    return _unique(_analyses_at(Path(folder), None))
