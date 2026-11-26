"""Where an analysis folder is: the MEEGqc folder, profiles, the external and
literal output folders, and how each path is written into an output.

An analysis writes into ONE folder (``<M>``): ``<dataset>/derivatives/MEEGqc``
(in the dataset), ``<out>/<dataset>/derivatives/MEEGqc`` (an external
BIDS-style folder) or ``<out>/MEEGqc`` (literal), and in profile mode
``.../MEEGqc/profiles/<id>`` below that. :func:`analysis_for` gives it as one
:class:`Analysis`; :func:`resolve_analysis_root` is the rule it follows.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from .kinds import CALCULATION, DESCRIPTION_FILE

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
    """:func:`output_roots`, with the folders created and, for an external
    BIDS layout, a ``dataset_description.json`` written, ready for writing."""
    layout = normalize_output_layout(output_layout)
    output_root, derivatives_root = output_roots(
        dataset_path, external_derivatives_root, layout)
    os.makedirs(derivatives_root, exist_ok=True)

    # External BIDS layout: <folder>/<dataset> stands for the dataset (see
    # ensure_root_description). Literal layout is intentionally just an
    # output folder and should not be made to look like a BIDS dataset.
    if external_derivatives_root is not None and layout == "bids":
        ensure_root_description(output_root, dataset_path)

    return output_root, derivatives_root


def ensure_root_description(output_root: str, dataset_path: str) -> None:
    """Seed an external output root with the raw dataset's description.

    With an external output folder, ``<folder>/<dataset>`` stands for the
    dataset and holds ``derivatives/MEEGqc``. Nothing MEEGqc does needs the
    file any more (ancpbids loaded that folder for the subject report until
    roadmap 2.2 step 5); the MEEGqc layout keeps it because earlier versions
    wrote it (decision D5). It is the raw dataset's own (copied), or a
    minimal one when that cannot be read. The description of MEEGqc's output
    is a different file: :func:`meg_qc.derivative_description.write_description`."""
    destination = os.path.join(output_root, DESCRIPTION_FILE)
    if os.path.exists(destination):
        return

    source = os.path.join(dataset_path, DESCRIPTION_FILE)
    if os.path.exists(source):
        try:
            shutil.copy2(source, destination)
            return
        except OSError:
            pass

    stub = {
        "Name": os.path.basename(os.path.normpath(output_root)),
        "BIDSVersion": "1.8.0",
    }
    try:
        with open(destination, "w", encoding="utf-8") as file:
            json.dump(stub, file, indent=2)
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

    Returns an empty list when the directory does not exist.
    """
    if not os.path.isdir(profiles_root):
        return []
    candidates = []
    for entry in os.listdir(profiles_root):
        full = os.path.join(profiles_root, entry)
        if os.path.isdir(full):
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
    "Incompatible derivatives detected. This MEEGqc version writes BIDS-compliant "
    "derivative names under 'derivatives/MEEGqc' (the folder was previously named "
    "'derivatives/Meg_QC', and some metric file names were not BIDS-valid). "
    "Derivatives produced by an older MEEGqc version cannot be used to build "
    "reports. Please re-run the CALCULATION module first to regenerate the "
    "derivatives, then generate the reports."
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
) -> Tuple[str, str, str, Optional[str], List[str]]:
    """Resolve output roots plus profile-specific MEGqc folder.

    Without ``create_if_missing`` nothing is created or written: the folders
    are only named (a check that refuses to report must leave an output
    folder as it found it).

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

    if mode == "new-profile":
        resolved_id = resolved_id or timestamp_analysis_id()
    elif mode == "reuse-profile":
        if not resolved_id:
            raise ValueError("analysis_mode='reuse-profile' requires analysis_id.")
        if resolved_id not in available and not create_if_missing:
            raise FileNotFoundError(
                f"Profile '{resolved_id}' not found under {profiles_root}."
            )
    elif mode == "latest-profile":
        if available:
            resolved_id = available[0]
        else:
            raise FileNotFoundError(
                f"No analysis profiles found under {profiles_root}. "
                "Use analysis_mode='new-profile' to create one, or 'non-profile'."
            )

    profile_root = os.path.join(profiles_root, str(resolved_id))
    if create_if_missing:
        os.makedirs(profile_root, exist_ok=True)

    analysis_segments = [PROFILES_FOLDER, str(resolved_id)]
    return output_root, derivatives_root, profile_root, resolved_id, analysis_segments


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
    #: The file layout ``write`` uses ("meegqc"; the output_format setting of
    #: roadmap 2.5 will choose it).
    layout: str = "meegqc"
    #: The MEEGqc folder above a profile's folder; None in non-profile mode.
    holder: Optional[Path] = None
    #: ``<out>/<dataset>`` of an external BIDS-style output folder.
    external_root: Optional[Path] = None
    #: The profile id; None in non-profile mode.
    profile: Optional[str] = None


def analysis_for(dataset_path, derivatives_output=None, output_layout: str = "bids",
                 analysis_mode: str = NON_PROFILE, analysis_id: Optional[str] = None,
                 *, create: bool = False, calculation: bool = False) -> Analysis:
    """The analysis of one dataset, by the rule of :func:`resolve_analysis_root`
    (``create`` is its ``create_if_missing``, and the folders and the external
    root's description it writes are written here too; without ``create``
    nothing is written).

    ``source`` follows the reports' rule: with an output folder given
    (``derivatives_output``) and no ``calculation`` there, the calculation is
    read from the dataset's own MEEGqc folder of the same profile. A
    calculation run (``calculation=True``) reads only its own folder: what it
    computed before and its settings snapshots are where it writes.
    """
    output_root, _derivatives, megqc_root, resolved_id, segments = resolve_analysis_root(
        os.fspath(dataset_path),
        None if derivatives_output is None else os.fspath(derivatives_output),
        analysis_mode,
        analysis_id,
        create_if_missing=create,
        output_layout=output_layout,
    )
    root = Path(megqc_root)
    source = root
    if not calculation and derivatives_output is not None and not (root / CALCULATION).is_dir():
        source = Path(dataset_path, DERIVATIVES_FOLDER, MEEGQC_FOLDER, *segments)
    holder = holding_meegqc_folder(megqc_root)
    external = None
    if derivatives_output is not None and normalize_output_layout(output_layout) == "bids":
        external = Path(output_root)
    return Analysis(root=root, source=source, dataset=Path(dataset_path),
                    holder=Path(holder) if holder else None, external_root=external,
                    profile=resolved_id)
