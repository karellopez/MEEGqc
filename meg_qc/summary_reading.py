"""What the dataset reports read of the summaries: an analysis's summaries
made ready first (:func:`prepare`: what is missing or of another form is
written, outputs of earlier versions included), then a modality's read
(:func:`read_dataset`, a :class:`DatasetView`), each number exactly as
written (:func:`meg_qc.summaries.numbers`).

The dataset QA, dataset QC and multi-dataset reports compute nothing from
the metric tables: they read these. Above the summaries
(:mod:`meg_qc.summaries`), which never import it.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from meg_qc.outputs import Analysis, Found, Inventory, Recording, listed_as, read, scan, select
from meg_qc.summaries import Summarized, numbers, read_muscle_profile, summarize
from meg_qc.summary_gqi2 import TEXT_COLUMNS as GQI2_TEXTS

def prepare(analysis: Analysis, *, n_jobs: int = 1, log: Callable[[str], None] = print,
            who: str = "") -> Summarized:
    """Make an analysis's summaries ready for its reports: what
    :func:`summarize` finds missing or out of date (outputs of an earlier
    version, a recording computed again) is written first, where the
    calculation is (``analysis.source``: the reports may go to another
    folder, the summaries go with the results they summarize), and said in
    the log (``who``: the report, as its log lines start). A report calls
    this before it reads (:func:`read_dataset`)."""
    done = summarize(replace(analysis, root=Path(analysis.source)), log=log, n_jobs=n_jobs)
    lead = f"___MEGqc___: {who}: " if who else "___MEGqc___: "
    if done.recordings:
        log(f"{lead}summarized {len(done.recordings)} recording(s) first: their summaries were missing "
            "or out of date (outputs of an earlier version, or computed again).")
    for modality, reason in done.datasets:
        log(f"{lead}built the {modality.upper()} dataset summaries first ({reason}).")
    return done


def calculation_inventory(analysis: Analysis) -> Inventory:
    """The files of the calculation an analysis's reports read (in
    ``analysis.source``), with the summaries :func:`prepare` wrote."""
    return scan(replace(analysis, root=Path(analysis.source)))


# --------------------------------------------------------------------------- #
# What the dataset reports read
# --------------------------------------------------------------------------- #
#: The text columns of DatasetRecordings (every other column is a number).
_RECORDING_TEXTS = ("run_key", "subject", "session", "task", "run", "condition", "acquisition", "recording",
                    "processing", "channel_type", "condition_label", "system", "units", "metrics",
                    "aperiodic_method", "ecg_signal_source",
                    "eog_signal_source", "ecg_signal_source_label", "eog_signal_source_label",
                    "plugin_references", "plugin_agreement", "meegqc_version", "settings_sha256") + GQI2_TEXTS


@dataclass
class RecordingView:
    """A recording's summaries as the dataset reports read them (each
    number exactly as written, :func:`numbers`; None: not written)."""

    #: Its Summary (JSON).
    summary: dict
    #: ChannelSummary, EpochSummary and PSDProfile.
    channels: Optional[pd.DataFrame] = None
    epochs: Optional[pd.DataFrame] = None
    psd: Optional[pd.DataFrame] = None
    #: MuscleProfile: (channel type scored, first second, highest z-score of each second).
    muscle: Optional[Tuple[str, int, np.ndarray]] = None


@dataclass
class DatasetView:
    """A modality's summaries as the dataset reports read them: the
    dataset's, and its recordings' where a figure draws each recording's
    values (the channels and epochs of every recording, its PSD and
    muscle profiles)."""

    modality: str
    #: DatasetRecordings: one row per recording and channel type, in the
    #: reports' order; numbers as numbers, texts as written.
    recordings: pd.DataFrame
    #: DatasetChannels and DatasetMuscleProfile (None: not written).
    channels: Optional[pd.DataFrame]
    muscle: Optional[pd.DataFrame]
    #: The task matrices, by (task, matrix): Dataset{STDs,PtPsManual}.
    matrices: Dict[Tuple[str, str], pd.DataFrame]
    #: DatasetSummaryIndex.
    index: dict
    #: Each recording's summaries, by its name (DatasetRecordings' run_key).
    by_recording: Dict[str, RecordingView]
    #: Every file read, in the order they are listed (:func:`meg_qc.outputs.listed_as`).
    files: Tuple[Found, ...]


def _numbers_except(found: Found, texts: Iterable[str]) -> pd.DataFrame:
    table = read(found, verbatim=True)
    return numbers(table, [c for c in table.columns if c not in set(texts)])


def recordings_table(inventory: Inventory, modality: str) -> Optional[pd.DataFrame]:
    """A modality's DatasetRecordings (numbers as numbers, texts as written),
    or None when it has none."""
    found = select(inventory, "dataset_recordings", modality=modality)
    return _numbers_except(found[0], _RECORDING_TEXTS) if found else None


def read_dataset(inventory: Inventory, modality: str) -> Optional[DatasetView]:
    """A modality's summaries (:class:`DatasetView`), or None when it has no
    dataset summaries. Reads only: the caller makes them ready first
    (:func:`prepare`)."""
    index = select(inventory, "dataset_summary_index", modality=modality)
    tables = select(inventory, "dataset_recordings", modality=modality)
    if not index or not tables:
        return None
    files = [index[0], tables[0]]
    recordings = recordings_table(inventory, modality)
    channels = select(inventory, "dataset_channels", modality=modality)
    muscle = select(inventory, "dataset_muscle_profile", modality=modality)
    files += channels[:1] + muscle[:1]
    matrices = _matrices(inventory, modality, files)
    by_recording = _recording_views(inventory, modality, recordings, files)
    return DatasetView(
        modality=modality,
        recordings=recordings,
        channels=_numbers_except(channels[0], ("task", "type", "name", "units")) if channels else None,
        muscle=_numbers_except(muscle[0], ("scope", "task", "type")) if muscle else None,
        matrices=matrices,
        index=read(index[0]),
        by_recording=by_recording,
        files=tuple(sorted(files, key=lambda f: (listed_as(f), str(f.path)))),
    )


def _matrices(inventory: Inventory, modality: str, files: List[Found]) -> Dict[Tuple[str, str], pd.DataFrame]:
    """The modality's task matrices, by (task, matrix), each file read added
    to ``files``."""
    matrices = {}
    for found in select(inventory, "dataset_matrix", modality=modality):
        matrices[(found.param("task") or "", found.param("matrix"))] = _numbers_except(
            found, ("type", "name", "statistic", "units"))
        files.append(found)
    return matrices


#: A recording's summary tables a report reads, with their text columns and
#: the :class:`RecordingView` field each is read into.
_RECORDING_TABLES = (("channel_summary", ("name", "type", "lobe", "units"), "channels"),
                     ("epoch_summary", ("type", "units"), "epochs"),
                     ("psd_profile", ("type",), "psd"))


def _recording_views(inventory: Inventory, modality: str, recordings: pd.DataFrame,
                     files: List[Found]) -> Dict[str, RecordingView]:
    """Each recording's summaries (:class:`RecordingView`) of the recordings
    DatasetRecordings lists, in its order, each file read added to ``files``."""
    summaries_of = {f.recording.stem: f for f in select(inventory, "recording_summary")
                    if f.recording.modality == modality}
    of_recording: Dict[Tuple[str, Recording], Found] = {}
    for found in inventory.found:
        if found.kind in ("channel_summary", "epoch_summary", "psd_profile", "muscle_profile"):
            of_recording[(found.kind, found.recording)] = found
    by_recording: Dict[str, RecordingView] = {}
    for stem in dict.fromkeys(recordings["run_key"].astype(str)):
        summary = summaries_of.get(stem)
        if summary is not None:
            by_recording[stem] = _recording_view(summary, of_recording, files)
    return by_recording


def _recording_view(summary: Found, of_recording: Dict[Tuple[str, Recording], Found],
                    files: List[Found]) -> RecordingView:
    """One recording's summaries: its Summary (``summary``) and the tables
    of it in ``of_recording``, each file read added to ``files``."""
    rec = summary.recording
    view = RecordingView(summary=read(summary))
    files.append(summary)
    for kind, texts, attribute in _RECORDING_TABLES:
        found = of_recording.get((kind, rec))
        if found is not None:
            setattr(view, attribute, _numbers_except(found, texts))
            files.append(found)
    found = of_recording.get(("muscle_profile", rec))
    if found is not None:
        view.muscle = read_muscle_profile(found)
        files.append(found)
    return view


def provenance_note(recordings: pd.DataFrame, dataset: str = "this dataset") -> str:
    """One sentence when a dataset's recordings were computed by different
    MEEGqc versions or with different settings (DatasetRecordings'
    ``meegqc_version`` and ``settings_sha256``), naming how many recordings
    each computed; an empty string when one version and one settings
    snapshot computed them all (``dataset``: how the sentence names the
    dataset). Settings are named by the first 8 characters of the SHA-256
    of their snapshot (``shasum -a 256``)."""
    if recordings is None or recordings.empty:
        return ""
    by_recording = recordings.drop_duplicates(subset=["run_key"])

    def text(value) -> str:
        return "" if pd.isna(value) or str(value).strip() in ("", "n/a") else str(value)

    groups: Dict[Tuple[str, str], int] = defaultdict(int)
    for version, settings in zip(by_recording["meegqc_version"], by_recording["settings_sha256"]):
        groups[(text(version), text(settings))] += 1
    if len(groups) < 2:
        return ""
    parts = []
    for (version, settings), n in sorted(groups.items(), key=lambda item: (-item[1], item[0])):
        by = f"MEEGqc {version}" if version else "an unrecorded MEEGqc version"
        with_ = f"settings {settings[:8]}" if settings else "unrecorded settings"
        parts.append(f"{n} recording{'s' if n != 1 else ''} by {by} with {with_}")
    return (f"The recordings of {dataset} were computed by different MEEGqc versions or settings: "
            + "; ".join(parts) + ".")
