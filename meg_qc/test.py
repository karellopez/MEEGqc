import argparse
import contextlib
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from meg_qc.calculation.resource_budget import (
    DEFAULT_EXPANSION, DEFAULT_GUARD_LEVEL, DEFAULT_MEM_FRACTION, GUARD_LEVELS,
    WORKER_GB, level_values,
)


def _memory_guard_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """The memory-guard keyword arguments of the dispatchers, from the CLI.

    ``--memory-guard LEVEL`` sets all three numbers for this machine; any of
    ``--mem-fraction``, ``--mem-reserve-gb`` or ``--assume-expansion`` given
    explicitly overrides its value. ``off`` switches the guard off.
    """
    level = getattr(args, "memory_guard", DEFAULT_GUARD_LEVEL)
    enabled = level != "off"
    fraction, reserve, expansion = level_values(
        level if enabled else DEFAULT_GUARD_LEVEL)
    given = {
        "mem_fraction": getattr(args, "mem_fraction", None),
        "mem_reserve_gb": getattr(args, "mem_reserve_gb", None),
        "assume_expansion": getattr(args, "assume_expansion", None),
    }
    return {
        "memory_guard": enabled,
        "mem_fraction": fraction if given["mem_fraction"] is None else given["mem_fraction"],
        "mem_reserve_gb": reserve if given["mem_reserve_gb"] is None else given["mem_reserve_gb"],
        "assume_expansion": (expansion if given["assume_expansion"] is None
                             else given["assume_expansion"]),
    }

from meg_qc.timing import Laps, Run, end_log_with_timings, format_duration, use_duration_format
from meg_qc.plotting.report_flags import add_report_options, report_options_from
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.derivative_description import write_description
from meg_qc.logs import utf8_console
from meg_qc.outputs import LAYOUTS, Analysis, analysis_for, find, scan
from meg_qc.outputs.kinds import IN_RECORDING_FOLDER
from meg_qc.outputs.location import (
    NON_PROFILE,
    MixedLayouts,
    dataset_derivatives_output,
    normalize_output_layout,
    timestamp_analysis_id,
    validate_literal_dataset_names,
)


class LegacyOutputs(Exception):
    """The reports or the Global Quality Index refused the outputs of MEEGqc
    1.0.7 or earlier (decision D3), after :func:`_refuse_legacy` logged why
    and how to convert them: their commands, and the GUI's worker process,
    then end with :attr:`exit_status`."""

    #: The exit status of a process that ends here (its lines said why).
    exit_status = 1


def _refuse_legacy(datasets, outputs, output_layout: str, logger) -> None:
    """Log the lines of :func:`meg_qc.outputs.released.legacy_refusal` and
    raise :class:`LegacyOutputs` when there are any."""
    from meg_qc.outputs.released import legacy_refusal

    lines = legacy_refusal(datasets, outputs, output_layout)
    for line in lines:
        logger(line)
    if lines:
        raise LegacyOutputs(lines[0])


#: How each plotting log's run is named when it says how long it took.
_REPORT_KINDS = {
    "plotting-subject": "Subject reports",
    "plotting-dataset": "Dataset QA report",
    "plotting-multi": "Multi-dataset QA report",
    "plotting-qc": "Dataset QC report",
    "plotting-qc-multi": "Multi-dataset QC report",
}


def _invocation_name(fallback: str) -> str:
    """Return the command name the user actually typed.

    The console scripts ``run-megqc`` and ``run-meegqc`` (and the other
    pairs) dispatch to the same Python function. The argparse description
    + examples should reflect whichever name the user invoked, so
    ``--help`` is internally consistent. Falls back to *fallback* when
    ``sys.argv[0]`` is empty (e.g. inside a test harness). Every parser is
    given it as ``prog``: Python 3.14's argparse names a program run with
    ``-m`` itself (``python -m meg_qc``) and no longer reads ``sys.argv[0]``.
    """
    if not sys.argv or not sys.argv[0]:
        return fallback
    name = os.path.basename(sys.argv[0])
    if name.lower().endswith(".exe"):
        name = name[:-4]
    return name or fallback


def _plotting_invocation(calc_name: str) -> str:
    """Map ``run-megqc`` -> ``run-megqc-plotting`` (or meeg variant).

    Used inside ``run_megqc()``'s ``--run-all`` help text so it points at
    the alias family the user is already using.
    """
    if calc_name.endswith("-plotting"):
        return calc_name
    return f"{calc_name}-plotting"


PROFILE_MODE_HELP = (
    "Analysis routing mode.\n"
    "  non-profile: the MEEGqc folder itself, derivatives/MEEGqc (<output>/MEEGqc\n"
    "       with --output_layout literal): one analysis, no versions.\n"
    "  new-profile: create/use a profile in that folder, MEEGqc/profiles/<analysis_id>.\n"
    "       If --analysis_id is omitted during calculation, one is auto-generated.\n"
    "       For plotting/GQI, 'new-profile' is read-only only when --analysis_id is\n"
    "       provided (internally mapped to reuse-profile).\n"
    "  reuse-profile: use one explicit existing profile (--analysis_id required).\n"
    "  latest-profile: resolve the most recently modified profile automatically."
)

PROFILE_ID_HELP = (
    "Analysis profile identifier.\n"
    "Required for analysis_mode='reuse-profile'.\n"
    "Optional for 'new-profile' during calculation (auto-generated if omitted).\n"
    "Ignored in non-profile mode."
)


def _megqc_installation_dir() -> str:
    return os.path.abspath(os.path.join(os.path.abspath(__file__), os.pardir))


def _default_config_paths(install_dir: str) -> Dict[str, str]:
    internal = os.path.join(install_dir, "settings", "settings_internal.ini")
    user = os.path.join(install_dir, "settings", "settings.ini")
    return {"internal": os.path.normpath(internal), "user": os.path.normpath(user)}


def _normalize_dataset_paths(ds_paths: Union[Sequence[str], str]) -> List[str]:
    if isinstance(ds_paths, str):
        return [ds_paths]
    return [str(p) for p in ds_paths]


def _resolve_sub_list(subs: Optional[Sequence[str]]) -> Union[str, List[str]]:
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


def _parse_subs_per_dataset_entries(
    entries: Optional[Sequence[str]],
) -> Optional[Dict[str, Union[str, List[str]]]]:
    if not entries:
        return None
    parsed: Dict[str, Union[str, List[str]]] = {}
    for raw in entries:
        if "::" not in str(raw):
            raise ValueError(
                "Each --subs_per_dataset entry must follow "
                "<dataset_path>::<all|sub1,sub2,...>"
            )
        ds_part, subs_part = str(raw).split("::", 1)
        ds_path = ds_part.strip()
        if not ds_path:
            raise ValueError("Dataset path in --subs_per_dataset cannot be empty.")
        parsed[os.path.normpath(ds_path)] = _parse_subs_token(subs_part)
    return parsed or None


def _parse_config_per_dataset_entries(
    entries: Optional[Sequence[str]],
) -> Optional[Dict[str, str]]:
    if not entries:
        return None
    parsed: Dict[str, str] = {}
    for raw in entries:
        if "::" not in str(raw):
            raise ValueError(
                "Each --config_per_dataset entry must follow "
                "<dataset_path>::<path/to/settings.ini>"
            )
        ds_part, cfg_part = str(raw).split("::", 1)
        ds_path = os.path.normpath(ds_part.strip())
        cfg_path = cfg_part.strip()
        if not ds_path:
            raise ValueError("Dataset path in --config_per_dataset cannot be empty.")
        if not cfg_path:
            raise ValueError("Config path in --config_per_dataset cannot be empty.")
        parsed[ds_path] = cfg_path
    return parsed or None


def _resolve_dataset_config_path(
    dataset_path: str,
    default_config_file_path: str,
    global_config_file_path: Optional[str] = None,
    config_per_dataset: Optional[Dict[str, str]] = None,
) -> str:
    if config_per_dataset:
        if dataset_path in config_per_dataset:
            return config_per_dataset[dataset_path]
        norm_key = os.path.normpath(dataset_path)
        if norm_key in config_per_dataset:
            return config_per_dataset[norm_key]
    if global_config_file_path:
        return global_config_file_path
    return default_config_file_path


def _resolve_dataset_sub_list(
    dataset_path: str,
    default_sub_list: Union[str, List[str]],
    dataset_subs: Optional[Dict[str, Union[str, List[str]]]] = None,
) -> Union[str, List[str]]:
    if not dataset_subs:
        return default_sub_list
    if dataset_path in dataset_subs:
        return dataset_subs[dataset_path]
    return dataset_subs.get(os.path.normpath(dataset_path), default_sub_list)


def _resolve_dataset_njobs(
    dataset_path: str,
    default_njobs: int,
    dataset_njobs: Optional[Dict[str, int]] = None,
) -> int:
    if not dataset_njobs:
        return int(default_njobs)
    if dataset_path in dataset_njobs:
        return int(dataset_njobs[dataset_path])
    norm_map = {os.path.normpath(k): int(v) for k, v in dataset_njobs.items()}
    return int(norm_map.get(os.path.normpath(dataset_path), default_njobs))


def run_calculation_dispatch(
    dataset_paths: Union[Sequence[str], str],
    config_file_path: str,
    internal_config_file_path: str,
    sub_list: Union[str, List[str]] = "all",
    n_jobs: int = 1,
    derivatives_output: Optional[str] = None,
    dataset_njobs: Optional[Dict[str, int]] = None,
    dataset_subs: Optional[Dict[str, Union[str, List[str]]]] = None,
    global_config_file_path: Optional[str] = None,
    config_per_dataset: Optional[Dict[str, str]] = None,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    existing_config_policy: str = "provided",
    processed_subjects_policy: str = "skip",
    interactive_prompts: bool = False,
    keep_temp_on_error: bool = False,
    memory_guard: bool = True,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
    mem_reserve_gb: Optional[float] = None,
    assume_expansion: float = DEFAULT_EXPANSION,
    logger: Callable[[str], None] = print,
    output_layout: str = "bids",
    output_format: Optional[str] = None,
) -> List[Analysis]:
    """
    Shared MEGqc calculation dispatcher used by CLI and GUI.

    ``output_format`` (``meegqc`` or ``bids``) chooses the file layout of every
    dataset over its settings file's; None: each settings file's.

    Runs one or multiple datasets sequentially. Within a dataset, ``n_jobs``
    recordings run at once (or ``dataset_njobs`` overrides when provided),
    lowered by the memory guard when they would not fit in RAM unless
    ``memory_guard`` is False. ``mem_reserve_gb=None`` means the default
    level's reserve on this machine.

    Returns the analyses written into, one per dataset: where the results
    are (``Analysis.root``: the MEEGqc folder, or its profile's folder).

    The datasets are one run: the last dataset's log records the whole run's
    elapsed time beside its datasets' (:class:`meg_qc.timing.Run`).
    """
    from meg_qc.calculation.meg_qc_pipeline import make_derivative_meg_qc

    use_duration_format()
    ds_list = _normalize_dataset_paths(dataset_paths)
    if not ds_list:
        raise ValueError("No dataset paths provided for calculation.")
    output_layout = normalize_output_layout(output_layout)
    validate_literal_dataset_names(ds_list, output_layout)
    analysis_mode = str(analysis_mode or NON_PROFILE).strip().lower()
    if analysis_mode == NON_PROFILE:
        logger(
            "[Calculation] analysis_mode='non-profile' writes into the MEEGqc folder itself. "
            "Use a profile mode (new-profile/reuse-profile/latest-profile) for "
            "sensitivity-analysis runs, each in MEEGqc/profiles/<analysis_id>."
        )

    # Share one generated profile ID across datasets for analysis_mode='new-profile'.
    calc_analysis_id = analysis_id
    if analysis_mode == "new-profile" and not calc_analysis_id:
        calc_analysis_id = timestamp_analysis_id()
        logger(f"[Calculation] Generated shared analysis_id: {calc_analysis_id}")

    run = Run(len(ds_list))
    analyses: List[Analysis] = []
    for idx, dataset_path in enumerate(ds_list, start=1):
        dataset_output = dataset_derivatives_output(
            derivatives_output,
            dataset_path,
            output_layout,
            multiple_datasets=len(ds_list) > 1,
        )
        used_njobs = _resolve_dataset_njobs(dataset_path, n_jobs, dataset_njobs)
        used_subs = _resolve_dataset_sub_list(dataset_path, sub_list, dataset_subs)
        used_config = _resolve_dataset_config_path(
            dataset_path=dataset_path,
            default_config_file_path=config_file_path,
            global_config_file_path=global_config_file_path,
            config_per_dataset=config_per_dataset,
        )
        subs_label = "all" if used_subs == "all" else ",".join(used_subs)
        logger(
            f"[Calculation] Dataset {idx}/{len(ds_list)} started: {dataset_path} "
            f"(n_jobs={used_njobs}, subs={subs_label}, config={used_config})"
        )
        ds_start = time.time()
        written = make_derivative_meg_qc(
            default_config_file_path=used_config,
            internal_config_file_path=internal_config_file_path,
            ds_paths=dataset_path,
            sub_list=used_subs,
            n_jobs=used_njobs,
            derivatives_base=dataset_output,
            analysis_mode=analysis_mode,
            analysis_id=calc_analysis_id,
            existing_config_policy=existing_config_policy,
            processed_subjects_policy=processed_subjects_policy,
            memory_guard=memory_guard,
            mem_fraction=mem_fraction,
            mem_reserve_gb=mem_reserve_gb,
            assume_expansion=assume_expansion,
            interactive_prompts=interactive_prompts,
            keep_temp_on_error=keep_temp_on_error,
            output_layout=output_layout,
            run=run,
            output_format=output_format,
        )
        analyses.extend(written or [])
        logger(
            f"[Calculation] Dataset {idx}/{len(ds_list)} finished in "
            f"{format_duration(time.time() - ds_start)}: {dataset_path}"
        )

    logger(f"[Calculation] All datasets finished: {run.sentence()}.")
    return analyses


def _normalize_plot_modes(
    *,
    qa_subject: bool = False,
    qa_dataset: bool = False,
    qa_multi_dataset: bool = False,
    qc_dataset: bool = False,
    qc_multi_dataset: bool = False,
    qa_all: bool = False,
    qc_all: bool = False,
    all_modes: bool = False,
) -> Dict[str, bool]:
    if qa_all or all_modes:
        qa_subject = True
        qa_dataset = True
        qa_multi_dataset = True
    if qc_all or all_modes:
        qc_dataset = True
        qc_multi_dataset = True
    if not any([qa_subject, qa_dataset, qa_multi_dataset, qc_dataset, qc_multi_dataset]):
        qa_subject = True
    return {
        "qa_subject": bool(qa_subject),
        "qa_dataset": bool(qa_dataset),
        "qa_multi_dataset": bool(qa_multi_dataset),
        "qc_dataset": bool(qc_dataset),
        "qc_multi_dataset": bool(qc_multi_dataset),
    }


def validate_plot_request(
    *,
    dataset_paths: Sequence[str],
    qa_subject: bool,
    qa_dataset: bool,
    qa_multi_dataset: bool,
    qc_dataset: bool,
    qc_multi_dataset: bool,
    input_tsv: Optional[str],
    output_report: Optional[str],
) -> None:
    n_datasets = len(dataset_paths)
    if n_datasets < 1:
        raise ValueError("At least one dataset is required in --inputdata.")
    if qa_multi_dataset and n_datasets < 2:
        raise ValueError("--qa-multi-dataset requires at least two datasets in --inputdata.")
    if qc_multi_dataset and n_datasets < 2:
        raise ValueError("--qc-multi-dataset requires at least two datasets in --inputdata.")

    if input_tsv:
        if not qc_dataset:
            raise ValueError("--input_tsv is only valid with --qc-dataset.")
        if n_datasets != 1:
            raise ValueError("--input_tsv is only valid with --qc-dataset and a single dataset.")
        if qc_multi_dataset:
            raise ValueError("--input_tsv cannot be combined with --qc-multi-dataset.")

    if output_report:
        enabled_modes = [
            ("qa_subject", qa_subject),
            ("qa_dataset", qa_dataset),
            ("qa_multi_dataset", qa_multi_dataset),
            ("qc_dataset", qc_dataset),
            ("qc_multi_dataset", qc_multi_dataset),
        ]
        enabled_count = sum(1 for _, on in enabled_modes if on)
        if enabled_count != 1:
            raise ValueError(
                "--output_report is only allowed when exactly one plotting mode is selected."
            )
        if qa_subject:
            raise ValueError(
                "--output_report is not used by --qa-subject, which writes one "
                "report per subject. Use it with --qa-dataset, "
                "--qa-multi-dataset, --qc-dataset, or --qc-multi-dataset."
            )
        if qa_dataset and n_datasets != 1:
            raise ValueError(
                "--output_report with --qa-dataset is only supported for a "
                "single dataset; several datasets would write to one path."
            )
        if qc_dataset and n_datasets != 1:
            raise ValueError(
                "--output_report with --qc-dataset is only supported for a single dataset."
            )


def _has_calculation_results(analysis: Analysis) -> bool:
    """True when the calculation wrote at least one recording's results for
    this analysis, where the reports read them (``analysis.source``: the
    dataset's own calculation when reports go to an output folder that holds
    none), in whatever layout they are."""
    return any(f.kind in IN_RECORDING_FOLDER for f in scan(analysis).found)


def _why_nothing_was_calculated(analysis: Analysis) -> str:
    errors = find(analysis, "subject_errors")
    if errors:
        return f"no recording could be calculated; why each one failed: {errors[0].path}"
    return "it has no calculated results."


def run_plotting_dispatch(
    dataset_paths: Union[Sequence[str], str],
    derivatives_output: Optional[str] = None,
    output_report: Optional[str] = None,
    attempt: Optional[int] = None,
    input_tsv: Optional[str] = None,
    njobs: int = 1,
    qa_subject: bool = False,
    qa_dataset: bool = False,
    qa_multi_dataset: bool = False,
    qc_dataset: bool = False,
    qc_multi_dataset: bool = False,
    qa_all: bool = False,
    qc_all: bool = False,
    all_modes: bool = False,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    logger: Callable[[str], None] = print,
    output_layout: str = "bids",
    report_options: ReportOptions = ReportOptions(),
) -> Dict[str, bool]:
    """
    Shared plotting dispatcher used by CLI and GUI.

    Each report writes its log and timings; together they are one run, whose
    last log records the whole run's elapsed time beside its reports'
    (:class:`meg_qc.timing.Run`). ``report_options`` (the defaults: today's
    reports) is handed to every report builder, which reads the options it
    uses (:mod:`meg_qc.plotting.report_options`).

    Returns the normalized mode dictionary used for execution.
    """
    from meg_qc.plotting.meg_qc_plots import make_plots_meg_qc
    from meg_qc.plotting.meg_qc_dataset_plots import make_dataset_plots_meg_qc
    from meg_qc.plotting.meg_qc_multi_dataset_plots import make_multi_dataset_plots_meg_qc
    from meg_qc.plotting.meg_qc_dataset_qc_plots import (
        make_dataset_qc_plots_meg_qc,
        make_dataset_qc_plots_multi_meg_qc,
    )
    use_duration_format()
    # Its number of steps (each kind of report for each dataset, and those
    # across datasets) is known once the datasets are checked (below).
    run = Run(0, noun="step", name="Reports")
    ds_list = _normalize_dataset_paths(dataset_paths)
    output_layout = normalize_output_layout(output_layout)
    validate_literal_dataset_names(ds_list, output_layout)
    dataset_outputs = {
        ds: dataset_derivatives_output(
            derivatives_output,
            ds,
            output_layout,
            multiple_datasets=len(ds_list) > 1,
        )
        for ds in ds_list
    }

    # Refuse to build reports from the outputs of MEEGqc 1.0.7 or earlier (a
    # 'Meg_QC' folder) and say how to convert them first (decision D3):
    # LegacyOutputs, exit status 1 for the command.
    _refuse_legacy(ds_list, dataset_outputs, output_layout, logger)

    effective_mode = str(analysis_mode or NON_PROFILE).strip().lower()
    effective_id = analysis_id
    if effective_mode == NON_PROFILE:
        logger(
            "[Plotting] analysis_mode='non-profile' selected. "
            "Profile mode is recommended for reproducible comparative runs."
        )
    # 'new-profile' is a calculation/write mode. For plotting reads, map it to
    # 'reuse-profile' when an explicit profile ID is provided.
    if effective_mode == "new-profile":
        if effective_id:
            effective_mode = "reuse-profile"
            logger("[Plotting] analysis_mode='new-profile' mapped to 'reuse-profile' for read-only plotting.")
        else:
            raise ValueError(
                "analysis_mode='new-profile' requires --analysis_id for plotting. "
                "Use analysis_mode='reuse-profile'|'latest-profile'|'non-profile'."
            )
    modes = _normalize_plot_modes(
        qa_subject=qa_subject,
        qa_dataset=qa_dataset,
        qa_multi_dataset=qa_multi_dataset,
        qc_dataset=qc_dataset,
        qc_multi_dataset=qc_multi_dataset,
        qa_all=qa_all,
        qc_all=qc_all,
        all_modes=all_modes,
    )
    # "all"/preset modes should run everything that is valid for current input.
    # For single-dataset runs, multi-dataset modes are automatically disabled.
    if len(ds_list) < 2:
        if modes["qa_multi_dataset"]:
            logger("Skipping QA multi-dataset mode: at least two datasets are required.")
        if modes["qc_multi_dataset"]:
            logger("Skipping QC multi-dataset mode: at least two datasets are required.")
        modes["qa_multi_dataset"] = False
        modes["qc_multi_dataset"] = False
    validate_plot_request(
        dataset_paths=ds_list,
        qa_subject=modes["qa_subject"],
        qa_dataset=modes["qa_dataset"],
        qa_multi_dataset=modes["qa_multi_dataset"],
        qc_dataset=modes["qc_dataset"],
        qc_multi_dataset=modes["qc_multi_dataset"],
        input_tsv=input_tsv,
        output_report=output_report,
    )

    if not any([qa_subject, qa_dataset, qa_multi_dataset, qc_dataset, qc_multi_dataset, qa_all, qc_all, all_modes]):
        logger("No QA/QC plotting mode selected; defaulting to --qa-subject.")

    from meg_qc import logs as meegqc_logs

    calculated = []
    roots: Dict[str, Analysis] = {}
    for ds in ds_list:
        # Only named first: a dataset that cannot be reported leaves the
        # output folder as it found it.
        try:
            analysis = analysis_for(ds, dataset_outputs[ds], output_layout, effective_mode, effective_id)
        except FileNotFoundError as exc:
            logger(f"No reports for {ds}: {exc}")
            continue
        # The folder that holds the MEEGqc folder (derivatives/, or the
        # literal output folder).
        derivatives_root = (analysis.holder or analysis.root).parent
        logger(
            "Using derivatives from: "
            f"{derivatives_root} (analysis_root={analysis.root}, "
            f"analysis_id={analysis.profile or 'none, non-profile'})"
        )
        if _has_calculation_results(analysis):
            calculated.append(ds)
            roots[ds] = analysis_for(ds, dataset_outputs[ds], output_layout, effective_mode, effective_id,
                                     create=True)
        else:
            logger(f"No reports for {ds}: {_why_nothing_was_calculated(analysis)}")

    # A dataset whose every recording failed (or that was never calculated)
    # has nothing to plot. Reports used to stop the whole run there with a
    # FileNotFoundError traceback, which is also what Run ALL showed.
    if not calculated:
        logger("Nothing to plot: no dataset has calculated results.")
        return {}
    if len(calculated) < len(ds_list):
        ds_list = calculated
        if len(ds_list) < 2 and (modes["qa_multi_dataset"] or modes["qc_multi_dataset"]):
            logger("Skipping the multi-dataset reports: fewer than two datasets "
                   "have calculated results.")
            modes["qa_multi_dataset"] = False
            modes["qc_multi_dataset"] = False

    run.expected = (len(ds_list) * (int(modes["qa_subject"]) + int(modes["qa_dataset"]) + int(modes["qc_dataset"]))
                    + int(modes["qa_multi_dataset"]) + int(modes["qc_multi_dataset"]))

    def _name(ds):
        return os.path.basename(os.path.normpath(ds))

    @contextlib.contextmanager
    def logged(ds, kind):
        """The plotting log of a dataset (logs/<time>_<kind>.log; a
        multi-dataset report's in the first dataset's logs), ending with how
        long the report took: its timings, one step of the run. The block
        puts its subjects' reports, the units it timed, in ``timed``; any
        other kind of log made 1 report."""
        label = _REPORT_KINDS.get(kind, kind)
        multi = kind.endswith("multi")
        with meegqc_logs.run_log(roots[ds], kind, {"Dataset": ds, "Jobs": njobs}) as log_file:
            clock = Laps()
            timed = {"units": [], "workers": None}
            yield log_file, timed
            if not multi:
                write_description(roots[ds], label[:1].lower() + label[1:])
            print(f"___MEGqc___: {label} took {format_duration(clock.elapsed())}.")
            name = ", ".join(_name(d) for d in ds_list) if multi else _name(ds)
            end_log_with_timings(roots[ds], log_file, timed["units"], span=clock.span(), name=name,
                                 level="datasets" if multi else "dataset", workers=timed["workers"],
                                 unit="report", made=None if kind == "plotting-subject" else "1 report",
                                 run=run, part=label if multi else f"{label}, {name}")

    if modes["qa_subject"]:
        for ds in ds_list:
            logger(f"Running QA subject plotting for dataset: {ds}")
            with logged(ds, "plotting-subject") as (log_file, timed):
                timed["units"] = make_plots_meg_qc(
                    ds,
                    n_jobs=njobs,
                    derivatives_base=dataset_outputs[ds],
                    analysis_mode=effective_mode,
                    analysis_id=effective_id,
                    output_layout=output_layout,
                    report_options=report_options,
                ) or []
                timed["workers"] = njobs if njobs > 0 else os.cpu_count()

    if modes["qa_dataset"]:
        for ds in ds_list:
            logger(f"Running QA plotting for dataset: {ds}")
            with logged(ds, "plotting-dataset"):
                make_dataset_plots_meg_qc(
                    ds,
                    derivatives_base=dataset_outputs[ds],
                    n_jobs=njobs,
                    analysis_mode=effective_mode,
                    analysis_id=effective_id,
                    output_report_path=output_report,
                    output_layout=output_layout,
                    report_options=report_options,
                )

    # The multi-dataset reports log into the first dataset's logs.
    if modes["qa_multi_dataset"]:
        logger("Running QA multi-dataset plotting...")
        derivatives_bases = [dataset_outputs[ds] for ds in ds_list]
        with logged(ds_list[0], "plotting-multi"):
            make_multi_dataset_plots_meg_qc(
                dataset_paths=ds_list,
                derivatives_bases=derivatives_bases,
                output_report_path=output_report,
                n_jobs=njobs,
                analysis_mode=effective_mode,
                analysis_id=effective_id,
                output_layout=output_layout,
                report_options=report_options,
            )

    if modes["qc_dataset"]:
        if len(ds_list) == 1:
            logger(f"Running QC plotting for dataset: {ds_list[0]}")
            with logged(ds_list[0], "plotting-qc"):
                make_dataset_qc_plots_meg_qc(
                    dataset_path=ds_list[0],
                    input_tsv=input_tsv,
                    output_html=output_report,
                    attempt=attempt,
                    derivatives_base=dataset_outputs[ds_list[0]],
                    analysis_mode=effective_mode,
                    analysis_id=effective_id,
                    output_layout=output_layout,
                    report_options=report_options,
                    n_jobs=njobs,
                )
        else:
            if input_tsv:
                raise ValueError(
                    "--input_tsv is not supported when --qc-dataset is used with multiple datasets."
                )
            for ds in ds_list:
                logger(f"Running QC plotting for dataset: {ds}")
                with logged(ds, "plotting-qc"):
                    make_dataset_qc_plots_meg_qc(
                        dataset_path=ds,
                        input_tsv=None,
                        output_html=None,
                        attempt=attempt,
                        derivatives_base=dataset_outputs[ds],
                        analysis_mode=effective_mode,
                        analysis_id=effective_id,
                        output_layout=output_layout,
                        report_options=report_options,
                        n_jobs=njobs,
                    )

    if modes["qc_multi_dataset"]:
        logger("Running QC multi-dataset plotting...")
        with logged(ds_list[0], "plotting-qc-multi"):
            make_dataset_qc_plots_multi_meg_qc(
                dataset_paths=ds_list,
                output_html=output_report,
                attempt=attempt,
                derivatives_base=derivatives_output,
                analysis_mode=effective_mode,
                analysis_id=effective_id,
                output_layout=output_layout,
                report_options=report_options,
                n_jobs=njobs,
            )

    if run.parts:
        logger(f"[Plotting] All reports finished: {run.sentence()}.")
    return modes


def _refused_by_layout(parser: argparse.ArgumentParser, dispatch: Callable, **kwargs):
    """``dispatch(**kwargs)``; a run that would mix two file layouts in one
    folder stops with the sentence that says so (exit status 2, as for a
    wrong argument, without the usage: no argument is wrong), not a
    traceback."""
    try:
        return dispatch(**kwargs)
    except MixedLayouts as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")


def run_megqc():
    """
    Main entry point for launching the MEEGqc calculation pipeline from CLI.
    Supports one or multiple datasets via --inputdata.

    Reachable as either ``run-megqc`` or ``run-meegqc``; both dispatch
    here. ``--help`` adapts its prose to the invocation name.
    """
    utf8_console()
    cmd = _invocation_name("run-megqc")
    plot_cmd = _plotting_invocation(cmd)
    dataset_path_parser = argparse.ArgumentParser(
        prog=cmd,
        description=(
            "Command-line argument parser for MEEGqc calculation.\n"
            "--inputdata (required): one or more BIDS dataset paths.\n"
            "--config (optional): path to a config file.\n"
            "--subs (optional): list of subject IDs (defaults to all).\n"
            "--n_jobs (optional): recordings processed in parallel.\n"
            "--derivatives_output (optional): external derivatives parent folder.\n"
            "--output_format (optional): the file layout, meegqc (default) or bids.\n"
            "Results go into the MEEGqc folder: <dataset>/derivatives/MEEGqc, or the one\n"
            "under --derivatives_output (see --output_layout); with a profile mode into\n"
            "MEEGqc/profiles/<analysis_id>. Each run writes its log there:\n"
            "logs/<date>_<time>_calculation.log."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )

    dataset_path_parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help=(
            "Path(s) to the root of one or more BIDS MEG datasets.\n"
            "Examples:\n"
            "  --inputdata /path/to/dataset\n"
            "  --inputdata /path/to/ds1 /path/to/ds2"
        ),
    )

    dataset_path_parser.add_argument(
        "--config",
        type=str,
        required=False,
        help=(
            "Path to one global INI config file for all datasets.\n"
            "Optional: if omitted, package default settings.ini is used."
        ),
    )
    dataset_path_parser.add_argument(
        "--config_per_dataset",
        nargs="+",
        type=str,
        required=False,
        help=(
            "Optional per-dataset config overrides.\n"
            "Format per entry: <dataset_path>::<path/to/settings.ini>\n"
            "Entries override --config for the matching dataset."
        ),
    )

    dataset_path_parser.add_argument(
        "--subs",
        nargs="+",
        type=str,
        required=False,
        help=(
            "List of subject IDs to process.\n"
            "Optional: if omitted, all subjects are processed."
        ),
    )
    dataset_path_parser.add_argument(
        "--subs_per_dataset",
        nargs="+",
        type=str,
        required=False,
        help=(
            "Optional per-dataset subject overrides.\n"
            "Format per entry: <dataset_path>::<all|sub1,sub2,...>\n"
            "Example:\n"
            "  --subs_per_dataset \\\n"
            "    /path/ds1::001,002 \\\n"
            "    /path/ds2::all\n"
            "Unlisted datasets fallback to --subs (or all)."
        ),
    )

    dataset_path_parser.add_argument(
        "--n_jobs",
        type=int,
        required=False,
        default=1,
        help=(
            "Number of recordings processed in parallel.\n"
            "Default is 1. Use -1 to utilize all available CPU cores.\n"
            "The memory guard (--memory-guard) may run fewer at once when\n"
            "they would not fit in RAM; the log says how many it allowed."
        ),
    )

    dataset_path_parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional external parent folder for derivatives. "
            "Per-dataset subfolders are created automatically."
        ),
    )
    dataset_path_parser.add_argument(
        "--output_layout",
        choices=["bids", "literal"],
        default="bids",
        help=(
            "External output layout. 'bids' (default) writes to "
            "<output>/<dataset>/derivatives/MEEGqc. 'literal' writes to "
            "<output>/MEEGqc; multi-dataset runs add one dataset folder."
        ),
    )
    dataset_path_parser.add_argument(
        "--output_format",
        choices=tuple(LAYOUTS),
        default=None,
        help=(
            "The file layout of the outputs, over output_format in the settings file\n"
            "(by default the settings file's: meegqc in the package's settings):\n"
            "  meegqc: the MEEGqc layout, what earlier versions wrote and tools such as\n"
            "          CBRAIN read.\n"
            "  bids:   the BIDS layout: calculation/ is a BIDS derivative dataset, with\n"
            "          the files BIDS defines (channels, events, physio, head motion)\n"
            "          beside MEEGqc's tables.\n"
            "Not --output_layout, which says where the MEEGqc folder sits. A folder that\n"
            "holds one layout is never written in the other."
        ),
    )
    dataset_path_parser.add_argument(
        "--analysis_mode",
        type=str,
        choices=["non-profile", "new-profile", "reuse-profile", "latest-profile"],
        metavar="MODE",
        default=NON_PROFILE,
        help=PROFILE_MODE_HELP,
    )
    dataset_path_parser.add_argument(
        "--analysis_id",
        type=str,
        required=False,
        help=PROFILE_ID_HELP,
    )
    dataset_path_parser.add_argument(
        "--existing_config_policy",
        type=str,
        choices=["provided", "latest_saved", "stop"],
        default="provided",
        help=(
            "Policy when settings snapshots already exist in selected profile: "
            "provided (default), latest_saved, stop."
        ),
    )
    dataset_path_parser.add_argument(
        "--processed_subjects_policy",
        type=str,
        choices=["skip", "rerun", "stop"],
        default="skip",
        help=(
            "Policy for subjects already processed in selected profile/config: "
            "skip (default), rerun, stop."
        ),
    )
    dataset_path_parser.add_argument(
        "--memory-guard",
        choices=["off", *GUARD_LEVELS],
        default=DEFAULT_GUARD_LEVEL,
        metavar="LEVEL",
        help=(
            "How strictly to limit parallel recordings to what fits in RAM: "
            "off, " + ", ".join(GUARD_LEVELS) + f" (default {DEFAULT_GUARD_LEVEL}). "
            "Each level sets the three numbers below; any of them given "
            "explicitly overrides the level. 'off' runs --n_jobs recordings "
            "at once whatever the memory."
        ),
    )
    dataset_path_parser.add_argument(
        "--mem-fraction",
        type=float,
        default=None,
        help=(
            "Share of currently available RAM this run may use, 0-1 "
            "(balanced: 0.5)."
        ),
    )
    dataset_path_parser.add_argument(
        "--mem-reserve-gb",
        type=float,
        default=None,
        help=(
            "RAM always left free, in GB (balanced: 12.5%% of total RAM, at "
            "most 32)."
        ),
    )
    dataset_path_parser.add_argument(
        "--assume-expansion",
        type=float,
        default=None,
        help=(
            "Assumed RAM per recording, as a multiple of its data in memory "
            "(8 bytes per sample of every channel, as MNE holds it), above "
            f"the {WORKER_GB:g} GB every worker holds (balanced: "
            f"{DEFAULT_EXPANSION:g}, measured on MEG and EEG recordings of every "
            "format). Raise it if the guard is letting runs grow too large "
            "for your data."
        ),
    )
    dataset_path_parser.add_argument(
        "--keep-temp-on-error",
        action="store_true",
        help=(
            "Keep intermediate .tmp files when a dataset run errors, useful "
            "for debugging failed preprocessing."
        ),
    )
    dataset_path_parser.add_argument(
        "--run-all",
        action="store_true",
        dest="run_all_reports",
        help=(
            f"After calculation finishes, run all QA and QC plotting modes in one shot "
            f"(equivalent to {plot_cmd} --all)."
        ),
    )
    # Backward-compatible alias retained for existing scripts.
    dataset_path_parser.add_argument(
        "--run_all_reports",
        action="store_true",
        dest="run_all_reports",
        help=argparse.SUPPRESS,
    )
    # Reuse plotting-scope semantics for --run-all.
    dataset_path_parser.add_argument("--qa-subject", action="store_true", help="Run subject-level QA plotting after --run-all.")
    dataset_path_parser.add_argument("--qa-dataset", action="store_true", help="Run dataset-level QA plotting after --run-all.")
    dataset_path_parser.add_argument("--qa-multi-dataset", action="store_true", help="Run QA multi-dataset plotting after --run-all.")
    dataset_path_parser.add_argument("--qa-all", action="store_true", help="Enable all QA plotting scopes after --run-all.")
    dataset_path_parser.add_argument("--qc-dataset", action="store_true", help="Run QC dataset plotting after --run-all.")
    dataset_path_parser.add_argument("--qc-multi-dataset", action="store_true", help="Run QC multi-dataset plotting after --run-all.")
    dataset_path_parser.add_argument("--qc-all", action="store_true", help="Enable all QC plotting scopes after --run-all.")
    dataset_path_parser.add_argument("--all", action="store_true", help="Enable all QA+QC plotting scopes after --run-all.")
    add_report_options(dataset_path_parser, "How the reports of --run-all are built.")

    args = dataset_path_parser.parse_args()
    if args.analysis_mode in ("reuse", "reuse-profile") and not args.analysis_id:
        dataset_path_parser.error("analysis_mode='reuse-profile' requires --analysis_id.")
    try:
        use_duration_format()
    except ValueError as exc:
        dataset_path_parser.error(str(exc))

    install_dir = _megqc_installation_dir()
    cfg_paths = _default_config_paths(install_dir)

    print("MEEGqc installation directory:", install_dir)
    print("Datasets to process:", args.inputdata)

    sub_list = _resolve_sub_list(args.subs)
    if sub_list != "all":
        print("Subjects to process:", sub_list)
    try:
        subs_per_dataset = _parse_subs_per_dataset_entries(args.subs_per_dataset)
        config_per_dataset = _parse_config_per_dataset_entries(args.config_per_dataset)
    except ValueError as exc:
        dataset_path_parser.error(str(exc))
        return
    if subs_per_dataset:
        print("Per-dataset subject overrides enabled:")
        for ds_key, ds_subs in subs_per_dataset.items():
            label = "all" if ds_subs == "all" else ",".join(ds_subs)
            print(f"  - {ds_key} -> {label}")

    config_file_path = cfg_paths["user"]
    global_config_file_path = args.config
    if global_config_file_path:
        print(f"Global config selected: {global_config_file_path}")
    else:
        print(f"Using package default config: {config_file_path}")
    if config_per_dataset:
        print("Per-dataset config overrides enabled:")
        for ds_key, cfg_path in config_per_dataset.items():
            print(f"  - {ds_key} -> {cfg_path}")

    if args.run_all_reports:
        # If no explicit scope flags are provided, execute all QA+QC scopes.
        requested_any_scope = any([
            args.qa_subject,
            args.qa_dataset,
            args.qa_multi_dataset,
            args.qc_dataset,
            args.qc_multi_dataset,
            args.qa_all,
            args.qc_all,
            args.all,
        ])
        print(f"Running MEEGqc calculation + plotting with n_jobs={args.n_jobs}")
        _refused_by_layout(
            dataset_path_parser,
            run_all_dispatch,
            dataset_paths=args.inputdata,
            config_file_path=config_file_path,
            internal_config_file_path=cfg_paths["internal"],
            sub_list=sub_list,
            calc_n_jobs=args.n_jobs,
            plot_njobs=args.n_jobs,
            derivatives_output=args.derivatives_output,
            output_layout=args.output_layout,
            dataset_subs=subs_per_dataset,
            global_config_file_path=global_config_file_path,
            config_per_dataset=config_per_dataset,
            analysis_mode=args.analysis_mode,
            analysis_id=args.analysis_id,
            existing_config_policy=args.existing_config_policy,
            processed_subjects_policy=args.processed_subjects_policy,
            **_memory_guard_kwargs(args),
            interactive_prompts=False,
            keep_temp_on_error=args.keep_temp_on_error,
            qa_subject=args.qa_subject,
            qa_dataset=args.qa_dataset,
            qa_multi_dataset=args.qa_multi_dataset,
            qc_dataset=args.qc_dataset,
            qc_multi_dataset=args.qc_multi_dataset,
            qa_all=args.qa_all,
            qc_all=args.qc_all,
            all_modes=(args.all or not requested_any_scope),
            logger=print,
            output_format=args.output_format,
            report_options=report_options_from(args),
        )
        return

    print(f"Running MEEGqc calculation with n_jobs={args.n_jobs}")
    analyses = _refused_by_layout(
        dataset_path_parser,
        run_calculation_dispatch,
        dataset_paths=args.inputdata,
        config_file_path=config_file_path,
        internal_config_file_path=cfg_paths["internal"],
        sub_list=sub_list,
        n_jobs=args.n_jobs,
        derivatives_output=args.derivatives_output,
        output_layout=args.output_layout,
        dataset_subs=subs_per_dataset,
        global_config_file_path=global_config_file_path,
        config_per_dataset=config_per_dataset,
        analysis_mode=args.analysis_mode,
        analysis_id=args.analysis_id,
        existing_config_policy=args.existing_config_policy,
        processed_subjects_policy=args.processed_subjects_policy,
        **_memory_guard_kwargs(args),
        interactive_prompts=False,
        keep_temp_on_error=args.keep_temp_on_error,
        logger=print,
        output_format=args.output_format,
    )
    # Where the calculation wrote: the MEEGqc folder, or its profile's folder.
    for analysis in analyses or []:
        print(f"Results are available under: {analysis.root}")


def get_config():
    """
    Copies the default config file (settings.ini) to the user-specified target directory.
    Allows the user to customize the config before running MEEGqc.

    Reachable as either ``get-megqc-config`` or ``get-meegqc-config``;
    both dispatch here.
    """
    utf8_console()
    target_directory_parser = argparse.ArgumentParser(
        prog=_invocation_name("get-megqc-config"),
        description="parser for MEEGqc get_config: "
                    "--target_directory (mandatory) path/to/directory to store the config"
    )
    target_directory_parser.add_argument(
        "--target_directory",
        type=str,
        required=True,
        help="Path to which the default MEEGqc config file (settings.ini) will be copied."
    )
    target_directory_parser.add_argument(
        "--filename",
        type=str,
        required=False,
        default="settings.ini",
        help="Optional filename for the copied config (default: settings.ini).",
    )
    args = target_directory_parser.parse_args()
    destination_directory = os.path.join(args.target_directory, args.filename)
    print("Destination directory for config:", destination_directory)

    path_to_megqc_installation = _megqc_installation_dir()
    print("MEEGqc installation directory:", path_to_megqc_installation)

    config_file_path = os.path.join(path_to_megqc_installation, "settings", "settings.ini")
    print("Source of default config file:", config_file_path)

    from meg_qc.plugins.registry import plugins, with_plugin_sections
    with open(config_file_path, "r", encoding="utf-8") as src:
        text = with_plugin_sections(src.read())
    with open(destination_directory, "w", encoding="utf-8") as dst:
        dst.write(text)
    print("The config file has been copied to " + destination_directory)
    sections = [f"[{p.settings_section}] ({p.label})" for p in plugins() if p.settings_section]
    if sections:
        print("Including the settings of installed plugins: " + ", ".join(sections))


def get_plots():
    """
    Unified plotting entry point for QA/QC report generation.

    This command supports explicit QA and QC modes with one-shot execution.
    It can run subject-level, dataset-level, and multi-dataset reports depending
    on provided flags and number of datasets. Returns the exit status: 1 when
    it refused outputs of MEEGqc 1.0.7 or earlier (the lines say how to
    convert them), else None (0).
    """
    utf8_console()
    cmd = _invocation_name("run-megqc-plotting")
    dataset_path_parser = argparse.ArgumentParser(
        prog=cmd,
        description=(
            f"MEEGqc plotting dispatcher for QA/QC reports.\n\n"
            f"Use explicit flags to choose report scope:\n"
            f"  QA flags: --qa-subject, --qa-dataset, --qa-multi-dataset, --qa-all\n"
            f"  QC flags: --qc-dataset, --qc-multi-dataset, --qc-all\n"
            f"  Combined: --all (runs QA+QC in one shot)\n\n"
            f"Examples:\n"
            f"  Subject QA (single dataset):\n"
            f"    {cmd} --inputdata /path/ds --qa-subject\n\n"
            f"  Group QA (single dataset):\n"
            f"    {cmd} --inputdata /path/ds --qa-dataset\n\n"
            f"  Multi-sample QA (2+ datasets):\n"
            f"    {cmd} --inputdata /path/ds1 /path/ds2 --qa-multi-dataset\n\n"
            f"  Group QC with selected attempt:\n"
            f"    {cmd} --inputdata /path/ds --qc-dataset --attempt 2\n\n"
            f"  All QA+QC reports (one shot):\n"
            f"    {cmd} --inputdata /path/ds1 /path/ds2 --all"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    dataset_path_parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help="Path(s) to one or more BIDS MEG datasets.",
    )
    dataset_path_parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help=(
            "Optional external derivatives parent folder. For single-dataset "
            "modes, dataset-specific derivatives are resolved from this root."
        ),
    )
    dataset_path_parser.add_argument(
        "--output_layout",
        choices=["bids", "literal"],
        default="bids",
        help=(
            "External output layout. 'bids' (default) keeps a BIDS root; "
            "'literal' reads and writes MEEGqc directly below the supplied path."
        ),
    )
    dataset_path_parser.add_argument(
        "--analysis_mode",
        type=str,
        choices=["non-profile", "new-profile", "reuse-profile", "latest-profile"],
        metavar="MODE",
        default=NON_PROFILE,
        help=PROFILE_MODE_HELP,
    )
    dataset_path_parser.add_argument(
        "--analysis_id",
        type=str,
        required=False,
        help=PROFILE_ID_HELP,
    )
    dataset_path_parser.add_argument(
        "--output_report",
        type=str,
        required=False,
        help=(
            "Optional explicit report path, allowed when exactly one of --qa-dataset "
            "(one dataset), --qa-multi-dataset, --qc-dataset (one dataset) or "
            "--qc-multi-dataset is selected. One rule for every report: a file path "
            "(report.html) puts each modality's report beside it as report_meg.html "
            "and report_eeg.html (the QC reports also write the report of both "
            "modalities at the path itself); a folder takes each report under its "
            "usual name. With --split-output each report is the folder named like "
            "its file (report_meg/)."
        ),
    )
    dataset_path_parser.add_argument(
        "--attempt",
        type=int,
        required=False,
        help=(
            "QC only: attempt number used to select "
            "desc-GlobalQualityIndexAttempt<n>_<meg|eeg>.tsv when --input_tsv is not given."
        ),
    )
    dataset_path_parser.add_argument(
        "--input_tsv",
        type=str,
        required=False,
        help=(
            "QC only: a GQI table (desc-GlobalQualityIndexAttempt<n>_<meg|eeg>.tsv) to draw "
            "the report from, instead of the analysis's latest or --attempt one. "
            "Allowed only with --qc-dataset and a single dataset."
        ),
    )
    dataset_path_parser.add_argument(
        "-njobs",
        "--njobs",
        type=int,
        default=1,
        required=False,
        help="Parallel workers for supported QA plotting tasks (1=sequential, -1=all cores).",
    )
    dataset_path_parser.add_argument(
        "--qa-subject",
        action="store_true",
        help="Run subject-level QA plotting for each selected dataset.",
    )
    dataset_path_parser.add_argument(
        "--qa-dataset",
        action="store_true",
        help="Run dataset-level QA report for each selected dataset.",
    )
    dataset_path_parser.add_argument(
        "--qa-multi-dataset",
        action="store_true",
        help="Run one multi-dataset QA report across selected datasets (requires >=2 datasets).",
    )
    dataset_path_parser.add_argument(
        "--qa-all",
        action="store_true",
        help="Run all QA modes valid for the provided datasets.",
    )
    dataset_path_parser.add_argument(
        "--qc-dataset",
        action="store_true",
        help=(
            "Run dataset-level QC report(s). For one dataset, uses --input_tsv "
            "or --attempt when provided; otherwise selects latest attempt."
        ),
    )
    dataset_path_parser.add_argument(
        "--qc-multi-dataset",
        action="store_true",
        help="Run one multi-dataset QC report across selected datasets (requires >=2 datasets).",
    )
    dataset_path_parser.add_argument(
        "--qc-all",
        action="store_true",
        help="Run all QC modes valid for the provided datasets.",
    )
    dataset_path_parser.add_argument(
        "--all",
        action="store_true",
        help="Run all QA and QC modes valid for the provided datasets in one shot.",
    )
    add_report_options(dataset_path_parser)
    args = dataset_path_parser.parse_args()

    try:
        run_plotting_dispatch(
            dataset_paths=args.inputdata,
            derivatives_output=args.derivatives_output,
            output_layout=args.output_layout,
            output_report=args.output_report,
            attempt=args.attempt,
            input_tsv=args.input_tsv,
            njobs=args.njobs,
            qa_subject=args.qa_subject,
            qa_dataset=args.qa_dataset,
            qa_multi_dataset=args.qa_multi_dataset,
            qc_dataset=args.qc_dataset,
            qc_multi_dataset=args.qc_multi_dataset,
            qa_all=args.qa_all,
            qc_all=args.qc_all,
            all_modes=args.all,
            analysis_mode=args.analysis_mode,
            analysis_id=args.analysis_id,
            logger=print,
            report_options=report_options_from(args),
        )
    except LegacyOutputs as exc:
        return exc.exit_status  # the lines that say why and how to convert were printed
    except ValueError as exc:
        dataset_path_parser.error(str(exc))


def run_gqi_dispatch(
    dataset_paths: Union[Sequence[str], str],
    default_config_file_path: str,
    derivatives_output: Optional[str] = None,
    global_config_file_path: Optional[str] = None,
    config_per_dataset: Optional[Dict[str, str]] = None,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    logger: Callable[[str], None] = print,
    output_layout: str = "bids",
) -> None:
    """Shared dispatcher for GQI regeneration over one or multiple datasets.
    Each dataset's GQI log ends with its timings; the last one records the
    whole run's elapsed time (:class:`meg_qc.timing.Run`)."""
    from meg_qc.calculation.metrics.summary_report_GQI import generate_gqi_summary
    use_duration_format()
    ds_list = _normalize_dataset_paths(dataset_paths)
    if not ds_list:
        raise ValueError("No dataset paths provided for GQI.")
    output_layout = normalize_output_layout(output_layout)
    validate_literal_dataset_names(ds_list, output_layout)
    dataset_outputs = {
        ds: dataset_derivatives_output(
            derivatives_output,
            ds,
            output_layout,
            multiple_datasets=len(ds_list) > 1,
        )
        for ds in ds_list
    }

    # As the reports (decision D3): LegacyOutputs, exit status 1.
    _refuse_legacy(ds_list, dataset_outputs, output_layout, logger)

    effective_mode = str(analysis_mode or NON_PROFILE).strip().lower()
    effective_id = analysis_id
    if effective_mode == "new-profile":
        if effective_id:
            effective_mode = "reuse-profile"
            logger("[GQI] analysis_mode='new-profile' mapped to 'reuse-profile' for read-only GQI regeneration.")
        else:
            raise ValueError(
                "analysis_mode='new-profile' requires --analysis_id for GQI. "
                "Use analysis_mode='reuse-profile'|'latest-profile'|'non-profile'."
            )

    cfg_paths = {
        ds: _resolve_dataset_config_path(
            dataset_path=ds,
            default_config_file_path=default_config_file_path,
            global_config_file_path=global_config_file_path,
            config_per_dataset=config_per_dataset,
        )
        for ds in ds_list
    }
    # Every settings file first, with the reader the calculation uses: one
    # that cannot be read stops the run with a sentence that says why,
    # before any folder or log is made (it used to stop with KeyError
    # 'ch_types' after making the first dataset's MEEGqc folder and log).
    from meg_qc.calculation.meg_qc_pipeline import _read_settings
    for cfg_path in dict.fromkeys(cfg_paths.values()):
        _read_settings(cfg_path)

    run = Run(len(ds_list), name="Global Quality Index")
    for idx, dataset_path in enumerate(ds_list, start=1):
        cfg_path = cfg_paths[dataset_path]
        analysis = analysis_for(dataset_path, dataset_outputs[dataset_path], output_layout,
                                effective_mode, effective_id, create=True)
        logger(
            f"[GQI] Dataset {idx}/{len(ds_list)} started: {dataset_path} "
            f"(config={cfg_path}, analysis_id={analysis.profile or 'none, non-profile'})"
        )
        ds_start = time.time()
        from meg_qc import logs as meegqc_logs
        with meegqc_logs.run_log(analysis, "gqi", {"Dataset": dataset_path, "Settings": cfg_path}) as log_file:
            clock = Laps()
            generate_gqi_summary(analysis, cfg_path)
            end_log_with_timings(analysis, log_file, [], span=clock.span(),
                                 name=os.path.basename(os.path.normpath(dataset_path)), made="1 GQI attempt",
                                 run=run)
        logger(
            f"[GQI] Dataset {idx}/{len(ds_list)} finished in "
            f"{format_duration(time.time() - ds_start)}: {dataset_path}"
        )
    logger(f"[GQI] All datasets finished: {run.sentence()}.")


def run_all_dispatch(
    dataset_paths: Union[Sequence[str], str],
    config_file_path: str,
    internal_config_file_path: str,
    sub_list: Union[str, List[str]] = "all",
    calc_n_jobs: int = 1,
    plot_njobs: int = 1,
    derivatives_output: Optional[str] = None,
    dataset_njobs: Optional[Dict[str, int]] = None,
    dataset_subs: Optional[Dict[str, Union[str, List[str]]]] = None,
    global_config_file_path: Optional[str] = None,
    config_per_dataset: Optional[Dict[str, str]] = None,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    existing_config_policy: str = "provided",
    processed_subjects_policy: str = "skip",
    interactive_prompts: bool = False,
    keep_temp_on_error: bool = False,
    qa_subject: bool = False,
    qa_dataset: bool = False,
    qa_multi_dataset: bool = False,
    qc_dataset: bool = False,
    qc_multi_dataset: bool = False,
    qa_all: bool = False,
    qc_all: bool = False,
    all_modes: bool = True,
    memory_guard: bool = True,
    mem_fraction: float = DEFAULT_MEM_FRACTION,
    mem_reserve_gb: Optional[float] = None,
    assume_expansion: float = DEFAULT_EXPANSION,
    logger: Callable[[str], None] = print,
    output_layout: str = "bids",
    output_format: Optional[str] = None,
    report_options: ReportOptions = ReportOptions(),
) -> None:
    """Run MEGqc calculation (incl. GQI) and then all QA/QC plotting modes,
    the calculation in the file layout ``output_format`` (None: the settings
    file's); the reports follow it, built with ``report_options`` (the
    defaults: today's reports).

    This helper is shared by CLI and GUI so that "run all" behavior is
    consistent and auditable from one entry point.
    """
    analysis_mode = str(analysis_mode or NON_PROFILE).strip().lower()
    effective_analysis_id = analysis_id
    if analysis_mode == "new-profile" and not effective_analysis_id:
        # Run-all needs one shared profile ID for both calculation and plotting.
        effective_analysis_id = timestamp_analysis_id()
        logger(f"[Run ALL] Generated shared analysis_id: {effective_analysis_id}")
    plotting_mode = "reuse-profile" if analysis_mode == "new-profile" else analysis_mode

    run_calculation_dispatch(
        dataset_paths=dataset_paths,
        config_file_path=config_file_path,
        internal_config_file_path=internal_config_file_path,
        sub_list=sub_list,
        n_jobs=calc_n_jobs,
        derivatives_output=derivatives_output,
        output_layout=output_layout,
        dataset_njobs=dataset_njobs,
        dataset_subs=dataset_subs,
        global_config_file_path=global_config_file_path,
        config_per_dataset=config_per_dataset,
        analysis_mode=analysis_mode,
        analysis_id=effective_analysis_id,
        existing_config_policy=existing_config_policy,
        processed_subjects_policy=processed_subjects_policy,
        interactive_prompts=interactive_prompts,
        keep_temp_on_error=keep_temp_on_error,
        memory_guard=memory_guard,
        mem_fraction=mem_fraction,
        mem_reserve_gb=mem_reserve_gb,
        assume_expansion=assume_expansion,
        logger=logger,
        output_format=output_format,
    )
    run_plotting_dispatch(
        dataset_paths=dataset_paths,
        derivatives_output=derivatives_output,
        output_layout=output_layout,
        njobs=plot_njobs,
        qa_subject=qa_subject,
        qa_dataset=qa_dataset,
        qa_multi_dataset=qa_multi_dataset,
        qc_dataset=qc_dataset,
        qc_multi_dataset=qc_multi_dataset,
        qa_all=qa_all,
        qc_all=qc_all,
        all_modes=all_modes,
        analysis_mode=plotting_mode,
        analysis_id=effective_analysis_id,
        logger=logger,
        report_options=report_options,
    )


def run_gqi():
    """Recalculate Global Quality Index reports using existing metrics.
    Returns the exit status: 1 when it refused outputs of MEEGqc 1.0.7 or
    earlier (the lines say how to convert them), else None (0)."""
    utf8_console()
    parser = argparse.ArgumentParser(
        prog=_invocation_name("globalqualityindex"),
        description="Recompute Global Quality Index using previously calculated metrics"
    )
    parser.add_argument(
        "--inputdata",
        nargs="+",
        type=str,
        required=True,
        help="One or more BIDS dataset paths.",
    )
    parser.add_argument(
        "--config",
        type=str,
        required=False,
        help="Optional global config file for all datasets.",
    )
    parser.add_argument(
        "--config_per_dataset",
        nargs="+",
        type=str,
        required=False,
        help=(
            "Optional per-dataset config overrides.\n"
            "Format per entry: <dataset_path>::<path/to/settings.ini>"
        ),
    )
    parser.add_argument(
        "--derivatives_output",
        type=str,
        required=False,
        help="Optional folder to store derivatives outside the BIDS dataset",
    )
    parser.add_argument(
        "--output_layout",
        choices=["bids", "literal"],
        default="bids",
        help=(
            "External output layout. 'bids' (default) writes a BIDS derivatives "
            "tree; 'literal' uses the supplied path directly."
        ),
    )
    parser.add_argument(
        "--analysis_mode",
        type=str,
        choices=["non-profile", "new-profile", "reuse-profile", "latest-profile"],
        metavar="MODE",
        default=NON_PROFILE,
        help=PROFILE_MODE_HELP,
    )
    parser.add_argument(
        "--analysis_id",
        type=str,
        required=False,
        help=PROFILE_ID_HELP,
    )
    args = parser.parse_args()
    if args.analysis_mode in ("reuse", "reuse-profile") and not args.analysis_id:
        parser.error("analysis_mode='reuse-profile' requires --analysis_id.")
    try:
        use_duration_format()
    except ValueError as exc:
        parser.error(str(exc))

    install_path = _megqc_installation_dir()
    default_config = os.path.join(install_path, "settings", "settings.ini")
    try:
        config_per_dataset = _parse_config_per_dataset_entries(args.config_per_dataset)
    except ValueError as exc:
        parser.error(str(exc))
        return

    try:
        _refused_by_layout(
            parser,
            run_gqi_dispatch,
            dataset_paths=args.inputdata,
            default_config_file_path=default_config,
            derivatives_output=args.derivatives_output,
            output_layout=args.output_layout,
            global_config_file_path=args.config,
            config_per_dataset=config_per_dataset,
            analysis_mode=args.analysis_mode,
            analysis_id=args.analysis_id,
            logger=print,
        )
    except LegacyOutputs as exc:
        return exc.exit_status  # the lines that say why and how to convert were printed


def _say_absent(absent) -> None:
    """Say which summarized recordings lack the digitization or the aperiodic
    slope (computed by an earlier MEEGqc): ``Summarized.absent``."""
    for part in ("digitization", "aperiodic slope"):
        lacking = [name for name, parts in absent if part in parts]
        if lacking:
            print(f"___MEGqc___:   {len(lacking)} recording(s) have no {part}, e.g. {lacking[0]}: "
                  "computed by an earlier MEEGqc, so their summaries hold none (compute them again "
                  "to have it).")


def run_summarize(argv: Optional[Sequence[str]] = None) -> int:
    """``meegqc-summarize``: write the summaries an analysis folder lacks
    (outputs of earlier versions, or a run that stopped before its end),
    from its metric files, without computing any metric
    (:func:`meg_qc.summaries.summarize`). Returns the exit status: 0 when
    every recording was summarized, 1 when a folder holds no calculation or a
    recording could not be summarized."""
    utf8_console()
    parser = argparse.ArgumentParser(
        prog=_invocation_name("meegqc-summarize"),
        description=(
            "Write the per-recording and dataset summaries of MEEGqc outputs that lack them "
            "(written by an earlier version, or by a run that stopped before its end), from "
            "the metric files already there. No metric is computed, and nothing else in the "
            "folder changes."),
    )
    parser.add_argument(
        "folders", nargs="+", metavar="FOLDER",
        help=("A MEEGqc folder (derivatives/MEEGqc, with or without profiles), one profile's "
              "folder, a dataset or an output folder given to the calculation."),
    )
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Write every recording's summaries again, also those already written.",
    )
    args = parser.parse_args(argv)
    try:
        use_duration_format()
    except ValueError as exc:
        parser.error(str(exc))

    from meg_qc import summaries
    from meg_qc.outputs import analyses_in

    status = 0
    clock = Laps()
    for folder in args.folders:
        analyses = analyses_in(folder)
        if not analyses:
            print(f"___MEGqc___: {folder} holds no MEEGqc calculation: nothing to summarize.")
            status = 1
            continue
        for analysis in analyses:
            start = time.time()
            done = summaries.summarize(analysis, rebuild=args.rebuild)
            print(f"___MEGqc___: {analysis.root}: {len(done.recordings)} recording(s) summarized, "
                  f"{len(done.files)} file(s) written in {format_duration(time.time() - start)}.")
            for modality, reason in done.datasets:
                print(f"___MEGqc___:   dataset summaries ({modality}) written: {reason}.")
            if not done.recordings and not done.datasets:
                print("___MEGqc___:   every summary was up to date.")
            _say_absent(done.absent)
            if done.failed:
                status = 1
                for name, why in done.failed:
                    print(f"___MEGqc___:   {name} could not be summarized: {why}")
    print(f"___MEGqc___: Summaries finished in {format_duration(clock.elapsed())}.")
    return status


def run_convert_layout(argv: Optional[Sequence[str]] = None) -> int:
    """``meegqc-convert-layout``: convert a MEEGqc folder (with its profiles)
    or one profile's folder from one file layout to the other
    (:func:`meg_qc.outputs.convert.convert`). Returns the exit status: 0
    converted (or in that layout already), 1 a difference or an error
    stopped it (nothing was put in place) or the folder holds no output, 2
    it was refused before anything was written."""
    utf8_console()
    parser = argparse.ArgumentParser(
        prog=_invocation_name("meegqc-convert-layout"),
        description=(
            "Convert MEEGqc outputs from one file layout to the other (the MEEGqc layout, which every "
            "release writes, or the BIDS layout). The converted folder is written into a temporary "
            "folder first and checked: every file is read in both layouts and must hold the same values. "
            "Only then is it put in place. Without --output or --in-place the original is not touched."),
    )
    parser.add_argument(
        "folder", metavar="FOLDER",
        help=("A MEEGqc folder (derivatives/MEEGqc, or <output>/MEEGqc), converted with all its profiles, "
              "or one profile's folder (derivatives/MEEGqc/profiles/<id>)."))
    parser.add_argument(
        "--to", required=True, choices=tuple(LAYOUTS),
        help="The layout to convert to: meegqc (the MEEGqc layout) or bids (the BIDS layout).")
    where = parser.add_mutually_exclusive_group()
    where.add_argument(
        "--output", metavar="DIR",
        help=("Write the converted copy into DIR, as DIR/MEEGqc, which every command reads with "
              "--derivatives_output DIR --output_layout literal. Without --output or --in-place the copy "
              "is written beside FOLDER, as <FOLDER>-<layout> (a profile <id>-<layout>)."))
    where.add_argument(
        "--in-place", action="store_true",
        help=("Replace FOLDER with its converted copy: written beside it first and checked, then put in "
              "its place; a failure leaves FOLDER as it was."))
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Say what would be converted, made, copied and left out, and where; write nothing.")
    args = parser.parse_args(argv)
    try:
        use_duration_format()
    except ValueError as exc:
        parser.error(str(exc))

    from meg_qc.outputs import convert

    try:
        done = convert.convert(args.folder, args.to, output=args.output, in_place=args.in_place,
                               dry_run=args.dry_run)
    except convert.Refused as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")
    except convert.SwapFailed as exc:
        print(f"___MEGqc___: The conversion stopped: {exc}")
        return 1
    except OSError as exc:
        print(f"___MEGqc___: The conversion stopped ({type(exc).__name__}: {exc}); nothing was put in place.")
        return 1
    return done.status
