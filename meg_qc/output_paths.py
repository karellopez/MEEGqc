"""Output path handling shared by calculation and plotting."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

OUTPUT_LAYOUTS = ("bids", "literal")

#: The folder of MEEGqc's output, in the derivatives folder (or, in the
#: literal layout, in the output folder). It is the BIDS derivative dataset.
MEEGQC_FOLDER = "MEEGqc"
#: The folder in it that holds one folder per profile id.
PROFILES_FOLDER = "profiles"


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
        derivatives_root = os.path.join(output_root, "derivatives")
    elif layout == "bids":
        dataset_name = os.path.basename(os.path.normpath(dataset_path))
        output_root = os.path.join(external_derivatives_root, dataset_name)
        derivatives_root = os.path.join(output_root, "derivatives")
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

    # External BIDS layout is loaded as a dataset during report generation.
    # Literal layout is intentionally just an output folder and should not be
    # made to look like a BIDS dataset.
    if external_derivatives_root is not None and layout == "bids":
        ensure_root_description(output_root, dataset_path)

    return output_root, derivatives_root


def derivative_scope(output_layout: str, *segments: str) -> str:
    """Return the ANCPBIDS query scope for the selected layout."""
    prefix = ["derivatives"] if normalize_output_layout(output_layout) == "bids" else []
    return os.path.join(*prefix, MEEGQC_FOLDER, *segments)


@contextmanager
def derivative_write_context(
    dataset,
    derivative,
    output_root: str,
    output_layout: str,
) -> Iterator[None]:
    """Temporarily point an ANCPBIDS derivative at its selected output root."""
    layout = normalize_output_layout(output_layout)
    original_base = getattr(dataset, "base_dir_", None)
    original_name = getattr(dataset, "name", None)
    original_parent = getattr(derivative, "parent_object_", None)

    dataset.base_dir_ = output_root
    if layout == "literal":
        # ANCPBIDS normally places derivatives below a fixed ``derivatives``
        # parent. Reparenting only for the write makes ``MEEGqc`` land directly
        # below output_root while leaving the in-memory dataset graph unchanged.
        derivative.parent_object_ = dataset
        dataset.name = os.path.basename(os.path.normpath(output_root))

    try:
        yield
    finally:
        derivative.parent_object_ = original_parent
        dataset.base_dir_ = original_base
        dataset.name = original_name


def ensure_root_description(output_root: str, dataset_path: str) -> None:
    """Seed an external output root with the raw dataset's description.

    With an external output folder, ``<folder>/<dataset>`` stands for the
    dataset and holds ``derivatives/MEEGqc``; ancpbids loads it as a dataset
    and needs its description to choose the BIDS schema. It is the raw
    dataset's own (copied), or a minimal one when that cannot be read. The
    description of MEEGqc's output is a different file:
    :func:`meg_qc.derivative_description.write_description`."""
    destination = os.path.join(output_root, "dataset_description.json")
    if os.path.exists(destination):
        return

    source = os.path.join(dataset_path, "dataset_description.json")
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
