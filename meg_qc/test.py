"""The functions of MEEGqc's console scripts and the dispatchers the GUI
shares with them.

``pyproject.toml`` names the console scripts' functions here (``run-meegqc``
:func:`run_megqc`, ``run-meegqc-plotting`` :func:`get_plots`,
``get-meegqc-config`` :func:`get_config`, ``globalqualityindex``
:func:`run_gqi`, ``meegqc-summarize`` :func:`run_summarize`,
``meegqc-convert-layout`` :func:`run_convert_layout`, and their ``megqc``
names), and the GUI calls the dispatchers (:func:`run_calculation_dispatch`,
:func:`run_plotting_dispatch`, :func:`run_gqi_dispatch`,
:func:`run_all_dispatch`) in a worker process. What they do is in
:mod:`meg_qc.commands`: each command line (:mod:`~meg_qc.commands.parsers`),
the datasets a run is given (:mod:`~meg_qc.commands.datasets`) and the
reports a plotting run builds (:mod:`~meg_qc.commands.reports`).
"""
import argparse
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from meg_qc import logs
from meg_qc.calculation.resource_budget import DEFAULT_EXPANSION, DEFAULT_MEM_FRACTION
from meg_qc.commands import reports
from meg_qc.commands.datasets import (
    LegacyOutputs, default_config_paths, installation_dir, normalize_dataset_paths,
    parse_config_per_dataset_entries, parse_subs_per_dataset_entries, read_mode, read_outputs,
    resolve_dataset_config_path, resolve_dataset_njobs, resolve_dataset_sub_list, resolve_sub_list,
)
from meg_qc.commands.parsers import (
    calculation_parser, config_parser, convert_layout_parser, gqi_parser, memory_guard_kwargs, plotting_parser,
    summarize_parser,
)
from meg_qc.logs import utf8_console
from meg_qc.outputs import Analysis, analysis_for
from meg_qc.outputs.location import (
    NON_PROFILE,
    MixedLayouts,
    dataset_derivatives_output,
    normalize_output_layout,
    timestamp_analysis_id,
    validate_literal_dataset_names,
)
from meg_qc.plotting.report_flags import report_options_from
from meg_qc.plotting.report_options import ReportOptions
from meg_qc.report.modes import asked_any, reportable
from meg_qc.timing import Laps, Run, end_log_with_timings, format_duration, use_duration_format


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


# --------------------------------------------------------------------------- #
# The dispatchers (the command lines and the GUI)
# --------------------------------------------------------------------------- #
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
    ds_list = normalize_dataset_paths(dataset_paths)
    if not ds_list:
        raise ValueError("No dataset paths provided for calculation.")
    output_layout = normalize_output_layout(output_layout)
    validate_literal_dataset_names(ds_list, output_layout)
    analysis_mode, calc_analysis_id = _calculation_mode(analysis_mode, analysis_id, logger)

    run = Run(len(ds_list))
    analyses: List[Analysis] = []
    for idx, dataset_path in enumerate(ds_list, start=1):
        dataset_output = dataset_derivatives_output(
            derivatives_output,
            dataset_path,
            output_layout,
            multiple_datasets=len(ds_list) > 1,
        )
        used_njobs = resolve_dataset_njobs(dataset_path, n_jobs, dataset_njobs)
        used_subs = resolve_dataset_sub_list(dataset_path, sub_list, dataset_subs)
        used_config = resolve_dataset_config_path(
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


def _calculation_mode(analysis_mode: str, analysis_id: Optional[str],
                      logger: Callable[[str], None]) -> Tuple[str, Optional[str]]:
    """The analysis mode of a calculation, said when it writes into the
    MEEGqc folder itself, and the profile id every dataset of the run shares
    (one made now for ``new-profile`` without one)."""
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
    return analysis_mode, calc_analysis_id


def run_plotting_dispatch(
    dataset_paths: Union[Sequence[str], str],
    derivatives_output: Optional[str] = None,
    output_report: Optional[str] = None,
    attempt: Optional[int] = None,
    input_tsv: Optional[str] = None,
    njobs: int = 1,
    subject_report: bool = False,
    dataset_report: bool = False,
    multi_dataset_report: bool = False,
    all_reports: bool = False,
    build_dataset_reports: bool = True,
    analysis_mode: str = NON_PROFILE,
    analysis_id: Optional[str] = None,
    logger: Callable[[str], None] = print,
    output_layout: str = "bids",
    report_options: ReportOptions = ReportOptions(),
) -> Dict[str, bool]:
    """
    Shared plotting dispatcher used by CLI and GUI: the reports of decision 16
    (:mod:`meg_qc.report.modes`), the subject reports when none is asked.

    Each report writes its log and timings; together they are one run, whose
    last log records the whole run's elapsed time beside its reports'
    (:class:`meg_qc.timing.Run`). ``report_options`` (the defaults: today's
    reports) is handed to every report builder, which reads the options it
    uses (:mod:`meg_qc.plotting.report_options`). ``build_dataset_reports``:
    the multi-dataset report builds the dataset reports it links to that are
    missing or older than their calculation first (False: it lists them with
    the command that builds them).

    Returns the reports built, as {"subject": bool, "dataset": bool, "multi": bool}.
    """
    use_duration_format()
    # Its number of steps (each kind of report for each dataset, and those
    # across datasets) is known once the datasets are checked (below).
    run = Run(0, noun="step", name="Reports")
    ds_list = normalize_dataset_paths(dataset_paths)
    # Refuse to build reports from the outputs of MEEGqc 1.0.7 or earlier (a
    # 'Meg_QC' folder) and say how to convert them first (decision D3):
    # LegacyOutputs, exit status 1 for the command.
    output_layout, dataset_outputs = read_outputs(ds_list, derivatives_output, output_layout, logger)
    # 'new-profile' is a calculation/write mode. For plotting reads, it is
    # 'reuse-profile' when an explicit profile ID is provided.
    effective_mode, effective_id = read_mode(analysis_mode, analysis_id, logger, "Plotting")
    if effective_mode == NON_PROFILE:
        logger(
            "[Plotting] analysis_mode='non-profile' selected. "
            "Profile mode is recommended for reproducible comparative runs."
        )
    modes = reports.requested_modes(ds_list, (subject_report, dataset_report, multi_dataset_report, all_reports),
                                    input_tsv, output_report, logger)
    calculated, roots = reportable(ds_list, dataset_outputs, output_layout, effective_mode, effective_id, logger)

    # A dataset whose every recording failed (or that was never calculated)
    # has nothing to plot. Reports used to stop the whole run there with a
    # FileNotFoundError traceback, which is also what Run ALL showed.
    if not calculated:
        logger("Nothing to plot: no dataset has calculated results.")
        return {}
    ds_list, modes = reports.calculated_only(ds_list, calculated, modes, logger)
    run.expected = len(ds_list) * (int(modes.subject) + int(modes.dataset)) + int(modes.multi)

    built = reports.ReportRun(ds_list, roots, dataset_outputs, run, njobs, effective_mode, effective_id,
                              output_layout, report_options, output_report, attempt, input_tsv, logger)
    if modes.subject:
        reports.subject_reports(built)
    if modes.dataset:
        reports.dataset_reports(built)
    # The dataset reports the multi-dataset report links to that are missing or older than their calculation are
    # built first unless asked not to.
    if modes.multi:
        reports.multi_report(built, build_dataset_reports and not modes.dataset)

    if run.parts:
        logger(f"[Plotting] All reports finished: {run.sentence()}.")
    return {"subject": modes.subject, "dataset": modes.dataset, "multi": modes.multi}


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
    ds_list = normalize_dataset_paths(dataset_paths)
    if not ds_list:
        raise ValueError("No dataset paths provided for GQI.")
    # As the reports (decision D3): LegacyOutputs, exit status 1.
    output_layout, dataset_outputs = read_outputs(ds_list, derivatives_output, output_layout, logger)
    effective_mode, effective_id = read_mode(analysis_mode, analysis_id, logger, "GQI")

    cfg_paths = {
        ds: resolve_dataset_config_path(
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
    from meg_qc.calculation.settings_reading import _read_settings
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
        with logs.run_log(analysis, "gqi", {"Dataset": dataset_path, "Settings": cfg_path}) as log_file:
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
    subject_report: bool = False,
    dataset_report: bool = False,
    multi_dataset_report: bool = False,
    all_reports: bool = True,
    build_dataset_reports: bool = True,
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
        subject_report=subject_report,
        dataset_report=dataset_report,
        multi_dataset_report=multi_dataset_report,
        all_reports=all_reports,
        build_dataset_reports=build_dataset_reports,
        analysis_mode=plotting_mode,
        analysis_id=effective_analysis_id,
        logger=logger,
        report_options=report_options,
    )


# --------------------------------------------------------------------------- #
# The console scripts
# --------------------------------------------------------------------------- #
def _refused_by_layout(parser: argparse.ArgumentParser, dispatch: Callable, **kwargs):
    """``dispatch(**kwargs)``; a run that would mix two file layouts in one
    folder stops with the sentence that says so (exit status 2, as for a
    wrong argument, without the usage: no argument is wrong), not a
    traceback."""
    try:
        return dispatch(**kwargs)
    except MixedLayouts as exc:
        parser.exit(2, f"{parser.prog}: error: {exc}\n")


def _parsed(parser: argparse.ArgumentParser, argv: Optional[Sequence[str]] = None, *,
            reuse_needs_id: bool = False) -> argparse.Namespace:
    """``parser``'s arguments (``argv``, else the command line's), the user's
    duration format read (a wrong one stops the command with the sentence that
    says so). With ``reuse_needs_id``, ``reuse-profile`` without
    ``--analysis_id`` is refused."""
    args = parser.parse_args(argv)
    if reuse_needs_id and args.analysis_mode in ("reuse", "reuse-profile") and not args.analysis_id:
        parser.error("analysis_mode='reuse-profile' requires --analysis_id.")
    try:
        use_duration_format()
    except ValueError as exc:
        parser.error(str(exc))
    return args


def run_megqc():
    """
    Main entry point for launching the MEEGqc calculation pipeline from CLI.
    Supports one or multiple datasets via --inputdata.

    Reachable as either ``run-megqc`` or ``run-meegqc``; both dispatch
    here. ``--help`` adapts its prose to the invocation name.
    """
    utf8_console()
    cmd = _invocation_name("run-megqc")
    parser = calculation_parser(cmd, _plotting_invocation(cmd))
    args = _parsed(parser, reuse_needs_id=True)
    request = _calculation_request(parser, args)

    if args.run_all_reports:
        print(f"Running MEEGqc calculation + plotting with n_jobs={args.n_jobs}")
        _refused_by_layout(
            parser,
            run_all_dispatch,
            **request,
            calc_n_jobs=args.n_jobs,
            plot_njobs=args.n_jobs,
            subject_report=args.subject_report,
            dataset_report=args.dataset_report,
            multi_dataset_report=args.multi_report,
            all_reports=args.all_reports or not asked_any(args),
            build_dataset_reports=not args.no_dataset_reports,
            report_options=report_options_from(args),
        )
        return

    print(f"Running MEEGqc calculation with n_jobs={args.n_jobs}")
    analyses = _refused_by_layout(parser, run_calculation_dispatch, **request, n_jobs=args.n_jobs)
    # Where the calculation wrote: the MEEGqc folder, or its profile's folder.
    for analysis in analyses or []:
        print(f"Results are available under: {analysis.root}")


def _calculation_request(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Dict[str, object]:
    """What ``run-meegqc`` hands its dispatcher, the calculation's or Run
    ALL's, from its command line (said as it is read): the datasets, the
    settings, the subjects, where it writes, the policies and the memory
    guard."""
    install_dir = installation_dir()
    cfg_paths = default_config_paths(install_dir)

    print("MEEGqc installation directory:", install_dir)
    print("Datasets to process:", args.inputdata)

    sub_list = resolve_sub_list(args.subs)
    if sub_list != "all":
        print("Subjects to process:", sub_list)
    try:
        subs_per_dataset = parse_subs_per_dataset_entries(args.subs_per_dataset)
        config_per_dataset = parse_config_per_dataset_entries(args.config_per_dataset)
    except ValueError as exc:
        parser.error(str(exc))
    _say_overrides("Per-dataset subject overrides enabled:", subs_per_dataset)

    config_file_path = cfg_paths["user"]
    global_config_file_path = args.config
    if global_config_file_path:
        print(f"Global config selected: {global_config_file_path}")
    else:
        print(f"Using package default config: {config_file_path}")
    _say_overrides("Per-dataset config overrides enabled:", config_per_dataset)

    return dict(
        dataset_paths=args.inputdata,
        config_file_path=config_file_path,
        internal_config_file_path=cfg_paths["internal"],
        sub_list=sub_list,
        derivatives_output=args.derivatives_output,
        output_layout=args.output_layout,
        dataset_subs=subs_per_dataset,
        global_config_file_path=global_config_file_path,
        config_per_dataset=config_per_dataset,
        analysis_mode=args.analysis_mode,
        analysis_id=args.analysis_id,
        existing_config_policy=args.existing_config_policy,
        processed_subjects_policy=args.processed_subjects_policy,
        **memory_guard_kwargs(args),
        interactive_prompts=False,
        keep_temp_on_error=args.keep_temp_on_error,
        logger=print,
        output_format=args.output_format,
    )


def _say_overrides(heading: str, overrides: Optional[Dict[str, Union[str, List[str]]]]) -> None:
    """The per-dataset overrides given, one line each (a list of subjects
    joined by commas), under ``heading``; nothing when there are none."""
    if overrides:
        print(heading)
        for ds_key, value in overrides.items():
            label = value if isinstance(value, str) else ",".join(value)
            print(f"  - {ds_key} -> {label}")


def get_config():
    """
    Copies the default config file (settings.ini) to the user-specified target directory.
    Allows the user to customize the config before running MEEGqc.

    Reachable as either ``get-megqc-config`` or ``get-meegqc-config``;
    both dispatch here.
    """
    utf8_console()
    args = config_parser(_invocation_name("get-megqc-config")).parse_args()
    destination_directory = os.path.join(args.target_directory, args.filename)
    print("Destination directory for config:", destination_directory)

    path_to_megqc_installation = installation_dir()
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
    convert them) or built nothing (no dataset given has calculated outputs:
    the lines say why), else None (0).
    """
    utf8_console()
    parser = plotting_parser(_invocation_name("run-megqc-plotting"))
    args = parser.parse_args()

    try:
        built = run_plotting_dispatch(
            dataset_paths=args.inputdata,
            derivatives_output=args.derivatives_output,
            output_layout=args.output_layout,
            output_report=args.output_report,
            attempt=args.attempt,
            input_tsv=args.input_tsv,
            njobs=args.njobs,
            subject_report=args.subject_report,
            dataset_report=args.dataset_report,
            multi_dataset_report=args.multi_report,
            all_reports=args.all_reports,
            build_dataset_reports=not args.no_dataset_reports,
            analysis_mode=args.analysis_mode,
            analysis_id=args.analysis_id,
            logger=print,
            report_options=report_options_from(args),
        )
    except LegacyOutputs as exc:
        return exc.exit_status  # the lines that say why and how to convert were printed
    except ValueError as exc:
        parser.error(str(exc))
    # a request that builds nothing fails: the lines above said why
    return None if built else 1


def run_gqi():
    """Recalculate Global Quality Index reports using existing metrics.
    Returns the exit status: 1 when it refused outputs of MEEGqc 1.0.7 or
    earlier (the lines say how to convert them), else None (0)."""
    utf8_console()
    parser = gqi_parser(_invocation_name("globalqualityindex"))
    args = _parsed(parser, reuse_needs_id=True)

    default_config = os.path.join(installation_dir(), "settings", "settings.ini")
    try:
        config_per_dataset = parse_config_per_dataset_entries(args.config_per_dataset)
    except ValueError as exc:
        parser.error(str(exc))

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
    args = _parsed(summarize_parser(_invocation_name("meegqc-summarize")), argv)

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
            status = max(status, _summarized(analysis, args.rebuild))
    print(f"___MEGqc___: Summaries finished in {format_duration(clock.elapsed())}.")
    return status


def _summarized(analysis: Analysis, rebuild: bool) -> int:
    """Summarize one analysis (:func:`meg_qc.summaries.summarize`) and say
    what was done; 1 when a recording could not be summarized, else 0."""
    from meg_qc import summaries

    start = time.time()
    done = summaries.summarize(analysis, rebuild=rebuild)
    print(f"___MEGqc___: {analysis.root}: {len(done.recordings)} recording(s) summarized, "
          f"{len(done.files)} file(s) written in {format_duration(time.time() - start)}.")
    for modality, reason in done.datasets:
        print(f"___MEGqc___:   dataset summaries ({modality}) written: {reason}.")
    if not done.recordings and not done.datasets:
        print("___MEGqc___:   every summary was up to date.")
    _say_absent(done.absent)
    for name, why in done.failed:
        print(f"___MEGqc___:   {name} could not be summarized: {why}")
    return 1 if done.failed else 0


def run_convert_layout(argv: Optional[Sequence[str]] = None) -> int:
    """``meegqc-convert-layout``: convert a MEEGqc folder (with its profiles)
    or one profile's folder from one file layout to the other
    (:func:`meg_qc.outputs.convert.convert`). Returns the exit status: 0
    converted (or in that layout already), 1 a difference or an error
    stopped it (nothing was put in place) or the folder holds no output, 2
    it was refused before anything was written."""
    utf8_console()
    parser = convert_layout_parser(_invocation_name("meegqc-convert-layout"))
    args = _parsed(parser, argv)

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
