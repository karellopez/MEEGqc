"""The folders of MEEGqc's outputs by name, and :class:`Analysis`, the
folders of one analysis.

These are what every part of :mod:`meg_qc.outputs` needs to name a place
before it can say anything about it: :mod:`.files` names, finds, reads and
writes files in an analysis folder, and :mod:`.location` says where an
analysis folder is and finds the analyses a folder holds (by asking
:mod:`.files` which layout their files are in). Values only; this module
imports nothing of the package but :mod:`.formats`' default layout.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .formats import DEFAULT_OUTPUT_FORMAT

#: The folder of MEEGqc's output, in the derivatives folder (or, in the
#: literal layout, in the output folder). It is the BIDS derivative dataset.
MEEGQC_FOLDER = "MEEGqc"
#: The same folder as versions up to 1.0.7 named it.
OLD_MEEGQC_FOLDER = "Meg_QC"
#: The folder in it that holds one folder per profile id.
PROFILES_FOLDER = "profiles"
#: The derivatives folder of a BIDS dataset.
DERIVATIVES_FOLDER = "derivatives"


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
    #: layout the outputs are in for any other step
    #: (:func:`meg_qc.outputs.location.analysis_for`).
    layout: str = DEFAULT_OUTPUT_FORMAT
    #: The MEEGqc folder above a profile's folder; None in non-profile mode.
    holder: Optional[Path] = None
    #: ``<out>/<dataset>`` of an external BIDS-style output folder.
    external_root: Optional[Path] = None
    #: The profile id; None in non-profile mode.
    profile: Optional[str] = None
