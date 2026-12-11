"""The datasets a command or the GUI gives a run: their paths, the settings,
subjects and workers of each, where each one's outputs are, and the
outputs a run refuses (those of MEEGqc 1.0.7 or earlier, decision D3).

What the dispatchers of :mod:`meg_qc.test` share: the calculation, the
reports and the GQI each take one dataset or several, with per-dataset
overrides given as ``<dataset>::<value>`` on the command line.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import meg_qc
from meg_qc.outputs.location import (
    NON_PROFILE, dataset_derivatives_output, normalize_output_layout, validate_literal_dataset_names,
)


def installation_dir() -> str:
    """The folder MEEGqc is installed in (the package's own)."""
    return os.path.dirname(os.path.abspath(meg_qc.__file__))


def default_config_paths(install_dir: str) -> Dict[str, str]:
    """The package's settings files: ``internal`` and the user's default ``user``."""
    internal = os.path.join(install_dir, "settings", "settings_internal.ini")
    user = os.path.join(install_dir, "settings", "settings.ini")
    return {"internal": os.path.normpath(internal), "user": os.path.normpath(user)}


def normalize_dataset_paths(ds_paths: Union[Sequence[str], str]) -> List[str]:
    """One dataset path or several, as a list."""
    if isinstance(ds_paths, str):
        return [ds_paths]
    return [str(p) for p in ds_paths]


# --------------------------------------------------------------------------- #
# Subjects and settings, per dataset
# --------------------------------------------------------------------------- #
def resolve_sub_list(subs: Optional[Sequence[str]]) -> Union[str, List[str]]:
    """The subjects given (``--subs``), or ``"all"`` when none is."""
    if not subs:
        return "all"
    cleaned = [s.strip() for s in subs if str(s).strip()]
    return cleaned if cleaned else "all"


def _parse_subs_token(token: str) -> Union[str, List[str]]:
    value = str(token).strip()
    if not value or value.lower() == "all":
        return "all"
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return parts if parts else "all"


def _dataset_entry(raw: str, option: str, form: str) -> Tuple[str, str]:
    """``<dataset>::<value>`` of ``option`` split in two, the dataset's path
    stripped; a ValueError naming the ``form`` when it has no ``::``, and the
    entry too when it names no dataset (checked before the path is
    normalized, which makes an empty path ".")."""
    entry = str(raw)
    if "::" not in entry:
        raise ValueError(f"Each {option} entry must follow {form}")
    ds_part, value = entry.split("::", 1)
    if not ds_part.strip():
        raise ValueError(f'The {option} entry "{entry}" names no dataset: give it as {form}.')
    return ds_part.strip(), value


def parse_subs_per_dataset_entries(
    entries: Optional[Sequence[str]],
) -> Optional[Dict[str, Union[str, List[str]]]]:
    """``--subs_per_dataset``: the subjects of each dataset named, by its normalized path."""
    if not entries:
        return None
    parsed: Dict[str, Union[str, List[str]]] = {}
    for raw in entries:
        ds_path, subs_part = _dataset_entry(raw, "--subs_per_dataset", "<dataset_path>::<all|sub1,sub2,...>")
        parsed[os.path.normpath(ds_path)] = _parse_subs_token(subs_part)
    return parsed or None


def parse_config_per_dataset_entries(
    entries: Optional[Sequence[str]],
) -> Optional[Dict[str, str]]:
    """``--config_per_dataset``: the settings file of each dataset named, by its normalized path."""
    if not entries:
        return None
    parsed: Dict[str, str] = {}
    form = "<dataset_path>::<path/to/settings.ini>"
    for raw in entries:
        ds_part, cfg_part = _dataset_entry(raw, "--config_per_dataset", form)
        cfg_path = cfg_part.strip()
        if not cfg_path:
            raise ValueError(f'The --config_per_dataset entry "{raw}" names no settings file: give it as {form}.')
        parsed[os.path.normpath(ds_part)] = cfg_path
    return parsed or None


def resolve_dataset_config_path(
    dataset_path: str,
    default_config_file_path: str,
    global_config_file_path: Optional[str] = None,
    config_per_dataset: Optional[Dict[str, str]] = None,
) -> str:
    """The settings file of one dataset: its own, else the one given for all, else the default."""
    if config_per_dataset:
        if dataset_path in config_per_dataset:
            return config_per_dataset[dataset_path]
        norm_key = os.path.normpath(dataset_path)
        if norm_key in config_per_dataset:
            return config_per_dataset[norm_key]
    if global_config_file_path:
        return global_config_file_path
    return default_config_file_path


def resolve_dataset_sub_list(
    dataset_path: str,
    default_sub_list: Union[str, List[str]],
    dataset_subs: Optional[Dict[str, Union[str, List[str]]]] = None,
) -> Union[str, List[str]]:
    """The subjects of one dataset: its own, else those given for all."""
    if not dataset_subs:
        return default_sub_list
    if dataset_path in dataset_subs:
        return dataset_subs[dataset_path]
    return dataset_subs.get(os.path.normpath(dataset_path), default_sub_list)


def resolve_dataset_njobs(
    dataset_path: str,
    default_njobs: int,
    dataset_njobs: Optional[Dict[str, int]] = None,
) -> int:
    """The workers of one dataset: its own, else those given for all."""
    if not dataset_njobs:
        return int(default_njobs)
    if dataset_path in dataset_njobs:
        return int(dataset_njobs[dataset_path])
    norm_map = {os.path.normpath(k): int(v) for k, v in dataset_njobs.items()}
    return int(norm_map.get(os.path.normpath(dataset_path), default_njobs))


# --------------------------------------------------------------------------- #
# Where each dataset's outputs are, for the steps that read them
# --------------------------------------------------------------------------- #
class LegacyOutputs(Exception):
    """The reports or the Global Quality Index refused the outputs of MEEGqc
    1.0.7 or earlier (decision D3), after :func:`refuse_legacy` logged why
    and how to convert them: their commands, and the GUI's worker process,
    then end with :attr:`exit_status`."""

    #: The exit status of a process that ends here (its lines said why).
    exit_status = 1


def refuse_legacy(datasets, outputs, output_layout: str, logger) -> None:
    """Log the lines of :func:`meg_qc.outputs.released.legacy_refusal` and
    raise :class:`LegacyOutputs` when there are any."""
    from meg_qc.outputs.released import legacy_refusal

    lines = legacy_refusal(datasets, outputs, output_layout)
    for line in lines:
        logger(line)
    if lines:
        raise LegacyOutputs(lines[0])


def dataset_outputs(ds_list: List[str], derivatives_output: Optional[str],
                    output_layout: str) -> Tuple[str, Dict[str, Optional[str]]]:
    """The output layout (``output_layout`` checked) and the output folder of
    each dataset (:func:`meg_qc.outputs.location.dataset_derivatives_output`);
    a ValueError for literal datasets whose names clash."""
    output_layout = normalize_output_layout(output_layout)
    validate_literal_dataset_names(ds_list, output_layout)
    outputs = {
        ds: dataset_derivatives_output(
            derivatives_output,
            ds,
            output_layout,
            multiple_datasets=len(ds_list) > 1,
        )
        for ds in ds_list
    }
    return output_layout, outputs


def read_outputs(ds_list: List[str], derivatives_output: Optional[str], output_layout: str,
                 logger: Callable[[str], None]) -> Tuple[str, Dict[str, Optional[str]]]:
    """:func:`dataset_outputs` of a step that reads them (the reports, the
    GQI): outputs of MEEGqc 1.0.7 or earlier (a ``Meg_QC`` folder) are
    refused, with how to convert them first (:class:`LegacyOutputs`)."""
    output_layout, outputs = dataset_outputs(ds_list, derivatives_output, output_layout)
    refuse_legacy(ds_list, outputs, output_layout, logger)
    return output_layout, outputs


#: The steps that only read an analysis, by how their log lines start: what
#: the refusal of ``new-profile`` without an id names, and what they do.
READERS = {"Plotting": ("plotting", "read-only plotting"), "GQI": ("GQI", "read-only GQI regeneration")}


def read_mode(analysis_mode: str, analysis_id: Optional[str], logger: Callable[[str], None],
              who: str) -> Tuple[str, Optional[str]]:
    """The analysis mode and id a step that only reads uses (``who``, of
    :data:`READERS`): ``new-profile`` (a calculation's, which writes) is
    ``reuse-profile`` with the profile id given, and refused without one."""
    effective_mode = str(analysis_mode or NON_PROFILE).strip().lower()
    if effective_mode != "new-profile":
        return effective_mode, analysis_id
    step, reading = READERS[who]
    if not analysis_id:
        raise ValueError(
            f"analysis_mode='new-profile' requires --analysis_id for {step}. "
            "Use analysis_mode='reuse-profile'|'latest-profile'|'non-profile'."
        )
    logger(f"[{who}] analysis_mode='new-profile' mapped to 'reuse-profile' for {reading}.")
    return "reuse-profile", analysis_id
