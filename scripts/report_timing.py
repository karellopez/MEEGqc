#!/usr/bin/env python
"""How long each MEEGqc report takes to build, how large it is, and which of
its sections cost the time and the bytes (roadmap M3.1).

    python scripts/report_timing.py measure --inputdata DS [DS ...]
        --outputs DIR --work DIR --label NAME [--tree DIR]
        [--scopes subject_report,dataset_report,multi_dataset_report]
        [--options "--parts psd --float32-traces --split-output"]
    python scripts/report_timing.py table RESULT.json [--out table.md]
    python scripts/report_timing.py compare BEFORE.json AFTER.json [--out diff.md]

``measure`` builds every report the plotting makes for computed MEEGqc
outputs: for each dataset its subject reports and its dataset report, and with
two datasets or more the multi-dataset report across them (QA and QC in one at
every level since decision 16, 3.3c3: the scopes ``subject_report``,
``dataset_report`` and ``multi_dataset_report``, the arguments of
:func:`meg_qc.test.run_plotting_dispatch`; a tree made before takes the old
scopes ``qa_subject``, ``qa_dataset`` or ``qc_dataset`` (one report since
3.3c2), ``qa_multi_dataset`` and ``qc_multi_dataset``). ``--outputs`` is the ``--derivatives_output`` the datasets were
computed with (``<outputs>/<dataset>/derivatives/MEEGqc``). The outputs are
first copied to ``<work>/out_<label>`` (an APFS clone on macOS, no space
taken), so the reports are written there and the computed outputs stay as
they are; the same copy keeps the reports for later comparisons
(``scripts/compare_outputs.py --strict-order <work>/out_<a>/... <work>/out_<b>/...``
masks the ``out_<label>`` folder). Each scope runs in its own child process
(one job, so every report is built in that process): its peak resident
memory is its own.

Nothing is added to MEEGqc to measure it. The child process wraps MEEGqc's
functions from outside (every module attribute holding the function is
replaced by a timer around it) and records, per report:

* its wall time (the function that makes it: ``subject_reports`` for a
  subject's reports, meg_qc.report.build; ``make_dataset_reports`` for a
  dataset's report, meg_qc.report.dataset_build; the scope's ``make_*``
  function for the others), its peak
  resident memory (the process's peak, ``getrusage``'s ``ru_maxrss``, when
  the process built that report alone; a subject report's sampled every
  5 ms while it is built, beside the subjects built before it in the same
  process, and the process's ``ru_maxrss`` when it rose while the report was
  built) and its HTML size;
* per tab and per section as the reader sees them (the top tabs, and the
  ``<section>`` panels inside a dataset-level tab): the time of the functions
  that build that section (a section builder's time inside a tab, the tab's
  own time outside every section) and its share of the HTML bytes: its own
  markup plus the figure payloads it refers to (``data-payload-id``);
* where the time went, each moment counted once for the innermost of: reading
  and computing (reading outputs, aggregating), building figures (the
  ``plot_*`` functions and figure makers), figures into the page (each
  figure's controls and its JSON payload), writing the file, and the rest
  (page text).

``table`` writes a result as a markdown table (report, section, seconds, MB,
peak GB); ``compare`` writes two results side by side with the differences.
``measure`` writes ``<work>/<label>.json`` and ``<work>/<label>.md``.

``--options`` builds the reports with report options: their flags as both
commands take them (:mod:`meg_qc.plotting.report_options`, one string; none:
the defaults, today's reports), recorded in the result. A split report (the
option ``--split-output``) is its folder: its size is every file's in it
(its pages and plotly.js), its sections those of its pages. ``--njobs`` is
the plotting's number of jobs (default 1, the measurement's one job): it
bounds the processes a dataset's MEG and EEG reports, or the dataset reports
a multi-dataset report builds first, are built in (and, in a tree before
3.3c3, with ``--build-tabs-side-by-side``, a dataset-level report's tabs;
sections built in those processes are timed there, not here). Every report also records the
peak of its process and the processes it started together
(``tree_peak_bytes``): their resident memory summed at the same moment,
sampled every :data:`SAMPLE_SECONDS` (5 ms; the processes started are
listed again every :data:`CHILDREN_SECONDS`, 1 s, as listing them reads
every process of the system: 4 ms on macOS), and never below the two peaks
``getrusage`` gives exactly (``ru_maxrss``): the process's own and that of
the largest of the processes it started and waited for, each a lower bound
of the peak of them all (a short peak between two samples is missed by the
sampling, never by these; the result keeps both, ``rusage_self_bytes`` and
``rusage_children_bytes``, beside the sampled ``sampled_tree_peak_bytes``).

``--tree`` measures another source tree (a frozen copy, ``git archive`` of a
commit): MEEGqc is imported from it through PYTHONPATH, with its own version
(the way ``scripts/golden_runs.py`` runs a tree). The child processes run in
a folder without MEEGqc in it and with ``MEEGQC_SETTINGS_DIR`` in the work
folder.
"""
from __future__ import annotations

import argparse
import html as html_module
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[1]
#: Each scope is the plotting dispatch's argument that builds its reports: today's (decision 16, 3.3c3), measured
#: by default, and those of the commits before (QA and QC flags of their own), for measuring a tree made before.
SCOPES = ("subject_report", "dataset_report", "multi_dataset_report")
OLD_SCOPES = ("qa_subject", "qa_dataset", "qc_dataset", "qa_multi_dataset", "qc_multi_dataset")
MULTI_SCOPES = ("multi_dataset_report", "qa_multi_dataset", "qc_multi_dataset")
SUBJECT_SCOPES = ("subject_report", "qa_subject")
SCOPE_LABELS = {
    "subject_report": "subject report",
    "dataset_report": "dataset report",
    "multi_dataset_report": "multi-dataset report",
    "qa_subject": "subject QA",
    "qa_dataset": "dataset report",
    "qc_dataset": "dataset report",
    "qa_multi_dataset": "multi-dataset QA",
    "qc_multi_dataset": "multi-dataset QC",
}
MB = 1_000_000
GB = 1_000_000_000
#: How often the memory of a report's process and of the processes it
#: started is sampled (seconds).
SAMPLE_SECONDS = 0.005
#: How often the processes it started are listed again (seconds): listing
#: them reads every process of the system (about 4 ms on macOS). Measured
#: (3.1i) on CamCAN's dataset QA report (18.9 s with no sampling): every 5 ms
#: with the list every 1 s costs no time beyond the noise, every 0.25 s
#: about 0.4 s, and 3.1h's form (every 50 ms, the list each time) 1.3 s.
CHILDREN_SECONDS = 1.0
#: How the peak memory is measured, as the tables say it.
PEAK_NOTE = (f"Peak GB: the process's peak resident memory (getrusage ru_maxrss) when it built the report alone; "
             f"a subject report's sampled every {SAMPLE_SECONDS * 1000:g} ms while it was built, and the process's "
             f"ru_maxrss when it rose meanwhile. Peak GB with its processes: the resident memory of the process "
             f"and of the processes it started, summed at one moment, sampled every {SAMPLE_SECONDS * 1000:g} ms "
             f"(those processes listed again every {CHILDREN_SECONDS:g} s), and never below the two "
             f"exact peaks getrusage gives (ru_maxrss of the process itself and of the largest process it "
             f"started and waited for), each a lower bound of it.")

# ---------------------------------------------------------------------------
# What a report's sections weigh (pure: read from the page alone)
# ---------------------------------------------------------------------------

_TAB_BUTTON = re.compile(
    rb"<button class=['\"]tab-btn[^'\"]*['\"] data-target=['\"]([^'\"]+)['\"]>(.*?)</button>", re.S)
_PAYLOAD = re.compile(rb"<script id=['\"]([^'\"]+)['\"] type=['\"]application/json['\"]>", re.S)
_PAYLOAD_REF = re.compile(rb"data-payload-id=['\"]([^'\"]+)['\"]")
_H2 = re.compile(rb"<h2[^>]*>(.*?)</h2>", re.S)
_TAG = re.compile(rb"<script\b[^>]*>.*?</script>|<(/?)(div|section)\b", re.S)

PAGE_FRAME = "(page frame)"
TAB_REST = "(rest of the tab)"


def _text(raw: bytes) -> str:
    """Markup to the text a reader sees (tags dropped, entities read)."""
    return html_module.unescape(re.sub(r"<[^>]+>", "", raw.decode("utf-8", "replace"))).strip()


def _element_end(page: bytes, start: int, tag: bytes) -> int:
    """The index just after the element ``tag`` opened at ``start`` closes
    (nested elements of the same tag counted; script contents skipped)."""
    depth = 0
    for match in _TAG.finditer(page, start):
        if match.group(2) != tag:
            continue
        depth += -1 if match.group(1) else 1
        if depth == 0:
            return page.index(b">", match.start()) + 1
    return len(page)


def _payload_sizes(page: bytes) -> Dict[str, int]:
    """Each figure payload's size in bytes (its whole script element), by id."""
    sizes: Dict[str, int] = {}
    for match in _PAYLOAD.finditer(page):
        end = page.find(b"</script>", match.end())
        end = len(page) if end < 0 else end + len(b"</script>")
        sizes[match.group(1).decode()] = end - match.start()
    return sizes


def _weight(page: bytes, start: int, end: int, payloads: Dict[str, int], taken: set) -> int:
    """Bytes of ``page[start:end]`` plus the payloads it refers to (each
    counted once in the page: ``taken`` holds those already counted)."""
    total = end - start
    for ref in _PAYLOAD_REF.finditer(page, start, end):
        pid = ref.group(1).decode()
        if pid in payloads and pid not in taken:
            taken.add(pid)
            total += payloads[pid]
    return total


def _top_level(page: bytes, start: int, end: int, tag: bytes) -> List[tuple]:
    """The ``tag`` elements directly inside ``page[start:end]`` (not nested
    in another of them): (start, end) pairs."""
    found = []
    opener = re.compile(rb"<" + tag + rb"\b")
    pos = start
    while True:
        match = opener.search(page, pos, end)
        if not match:
            return found
        stop = min(_element_end(page, match.start(), tag), end)
        found.append((match.start(), stop))
        pos = stop


#: The subject report since M3.3 (meg_qc.report.page): its pages, the headings of their subsections, its specs
#: and the figures that name them.
_REPORT_GENERATOR = b'<meta name="generator" content="MEEGqc">'
_REPORT_PAGE = re.compile(rb'<section class="page" id="page-[^"]+"[^>]*data-title="([^"]*)"')
_REPORT_HEAD = re.compile(rb'<div class="section-head" id="[^"]+"><h2>(.*?)</h2>')
_REPORT_SPEC = re.compile(rb'<script type="application/json" id="s-(\d+)">')
_REPORT_REF = re.compile(rb'data-spec="(\d+)"')


def _report_sizes(page: bytes) -> dict:
    """:func:`section_sizes` of a subject report of M3.3: its pages as the tabs (each page's markup and the specs
    of its figures), their subsections as the sections; the frame (the menu, the style, the scripts, plotly.js,
    the shared values) the rest."""
    specs: Dict[bytes, int] = {}
    for match in _REPORT_SPEC.finditer(page):
        end = page.find(b"</script>", match.end())
        end = len(page) if end < 0 else end + len(b"</script>")
        specs[match.group(1)] = end - match.start()
    taken: set = set()

    def weight(start: int, end: int) -> int:
        total = end - start
        for ref in _REPORT_REF.finditer(page, start, end):
            if ref.group(1) in specs and ref.group(1) not in taken:
                taken.add(ref.group(1))
                total += specs[ref.group(1)]
        return total

    starts = list(_REPORT_PAGE.finditer(page))
    tabs = []
    for k, m in enumerate(starts):
        end = starts[k + 1].start() if k + 1 < len(starts) else page.find(b"</main>", m.start())
        heads = list(_REPORT_HEAD.finditer(page, m.start(), end))
        sections = []
        for j, h in enumerate(heads):
            s_end = heads[j + 1].start() if j + 1 < len(heads) else end
            sections.append({"section": _text(h.group(1)), "bytes": weight(h.start(), s_end)})
        rest = weight(m.start(), heads[0].start() if heads else end)
        if sections:
            sections.append({"section": TAB_REST, "bytes": rest})
        tabs.append({"tab": _text(m.group(1)), "bytes": sum(x["bytes"] for x in sections) if sections else rest,
                     "sections": sections})
    return {"bytes": len(page), "tabs": tabs, "frame": len(page) - sum(t["bytes"] for t in tabs)}


def section_sizes(page: bytes) -> dict:
    """What each part of a report page weighs, as the reader sees the parts.

    Returns ``{"bytes": total, "tabs": [{"tab", "bytes", "sections":
    [{"section", "bytes"}]}], "frame": bytes}``: the top tabs (the
    ``tab-btn`` buttons and the ``tab-content`` they open), in each the
    ``<section>`` panels with their heading (``<h2>``), and the page frame:
    styles, scripts, the Plotly bundle and payloads no tab refers to. A
    section's bytes are its markup plus the figure payloads it refers to;
    the tab's rest (markup outside its sections) is the section
    ``(rest of the tab)``. The parts add up to the page. A subject report
    since M3.3: :func:`_report_sizes`."""
    if _REPORT_GENERATOR in page[:4000]:
        return _report_sizes(page)
    payloads = _payload_sizes(page)
    taken: set = set()
    tabs = []
    for button in _TAB_BUTTON.finditer(page):
        target, label = button.group(1), _text(button.group(2))
        opened = re.search(rb"<div id=['\"]" + re.escape(target) + rb"['\"]", page)
        if not opened:
            continue
        start, end = opened.start(), _element_end(page, opened.start(), b"div")
        sections, inside = [], 0
        for s_start, s_end in _top_level(page, start, end, b"section"):
            heading = _H2.search(page, s_start, s_end)
            weight = _weight(page, s_start, s_end, payloads, taken)
            inside += s_end - s_start
            sections.append({"section": _text(heading.group(1)) if heading else "(untitled section)",
                             "bytes": weight})
        rest = _weight(page, start, end, payloads, taken) - inside
        if sections:
            sections.append({"section": TAB_REST, "bytes": rest})
        tabs.append({"tab": label, "bytes": rest + sum(s["bytes"] for s in sections if s["section"] != TAB_REST),
                     "sections": sections})
    in_tabs = sum(tab["bytes"] for tab in tabs)
    return {"bytes": len(page), "tabs": tabs, "frame": len(page) - in_tabs}


# ---------------------------------------------------------------------------
# Results: the table and the comparison (pure)
# ---------------------------------------------------------------------------

def _rows(result: dict) -> List[dict]:
    """One row per report (its totals) and per section of it."""
    rows = []
    for scope in result.get("scopes", []):
        for report in scope.get("reports", []):
            name = report["report"]
            rows.append({"report": name, "section": "", "seconds": report.get("seconds"),
                         "bytes": report.get("html_bytes"), "peak": report.get("peak_bytes"),
                         "tree_peak": report.get("tree_peak_bytes")})
            for section in report.get("sections", []):
                rows.append({"report": name, "section": section_key(section),
                             "seconds": section.get("seconds"), "bytes": section.get("bytes"), "peak": None,
                             "tree_peak": None})
    return rows


def section_key(section: dict) -> str:
    """A section's name in tables: ``tab > section`` (the tab alone when
    the tab has no sections)."""
    tab, name = section.get("tab", ""), section.get("section", "")
    return f"{tab} > {name}" if name else tab


def _fmt(value, scale: float, digits: int) -> str:
    return "" if value is None else f"{value / scale:.{digits}f}"


def table(result: dict) -> str:
    """A result as a markdown table: report, section, seconds, MB, peak GB
    (a report's own row holds its totals; then its sections)."""
    lines = [f"# Report build times and sizes: {result.get('label', '')}", "",
             f"Tree: {result.get('tree', '')} ({result.get('commit', '')}). "
             f"Datasets: {', '.join(result.get('datasets', []))}.", "",
             PEAK_NOTE, "",
             "| Report | Section | Seconds | MB | Peak GB | Peak GB with its processes |",
             "|---|---|---:|---:|---:|---:|"]
    for row in _rows(result):
        report = f"**{row['report']}**" if not row["section"] else ""
        section = "total" if not row["section"] else row["section"]
        lines.append(f"| {report} | {section} | {_fmt(row['seconds'], 1, 1)} | "
                     f"{_fmt(row['bytes'], MB, 2)} | {_fmt(row['peak'], GB, 2)} | "
                     f"{_fmt(row.get('tree_peak'), GB, 2)} |")
    lines += ["", "Where the time went, per report (seconds; the pages it built, each call):", "",
              "| Report | " + " | ".join(CATEGORIES) + " | pages built |", "|---|" + "---:|" * (len(CATEGORIES) + 1)]
    for scope in result.get("scopes", []):
        for report in scope.get("reports", []):
            spent = report.get("categories", {})
            pages = " + ".join(_fmt(s, 1, 1) for s in report.get("pages", []))
            lines.append(f"| {report['report']} | "
                         + " | ".join(_fmt(spent.get(c), 1, 1) for c in CATEGORIES) + f" | {pages} |")
    return "\n".join(lines) + "\n"


def _change(before, after) -> str:
    if before is None or after is None:
        return ""
    if before == 0:
        return "" if after == 0 else "new"
    return f"{100.0 * (after - before) / before:+.1f} %"


def compare(before: dict, after: dict) -> str:
    """Two results side by side: per report and section, seconds, MB and
    peak GB before and after, with the change in percent. A row on one side
    only is shown with blanks on the other."""
    old = {(r["report"], r["section"]): r for r in _rows(before)}
    new = {(r["report"], r["section"]): r for r in _rows(after)}
    keys = list(old) + [k for k in new if k not in old]
    lines = [f"# Report build times and sizes: {before.get('label', '')} -> {after.get('label', '')}", "",
             "| Report | Section | s before | s after | change | MB before | MB after | change | "
             "peak GB before | peak GB after | with its processes before | with its processes after |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key in keys:
        a, b = old.get(key, {}), new.get(key, {})
        report, section = key
        lines.append(
            f"| {'**' + report + '**' if not section else ''} | {section or 'total'} | "
            f"{_fmt(a.get('seconds'), 1, 1)} | {_fmt(b.get('seconds'), 1, 1)} | "
            f"{_change(a.get('seconds'), b.get('seconds'))} | "
            f"{_fmt(a.get('bytes'), MB, 2)} | {_fmt(b.get('bytes'), MB, 2)} | "
            f"{_change(a.get('bytes'), b.get('bytes'))} | "
            f"{_fmt(a.get('peak'), GB, 2)} | {_fmt(b.get('peak'), GB, 2)} | "
            f"{_fmt(a.get('tree_peak'), GB, 2)} | {_fmt(b.get('tree_peak'), GB, 2)} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Instrumentation (in the child process; imports MEEGqc)
# ---------------------------------------------------------------------------

CATEGORIES = ("reading and computing", "building figures", "figures into the page", "writing the file",
              "page text and the rest")

#: Functions whose time is reading outputs and computing what is drawn.
READING = {"accumulators_of", "accumulators_from_summaries", "prepare", "read_dataset", "scan", "read",
           "report_inputs", "report_metrics", "_resolve_inputs", "_load_one_dataset_bundle",
           "_collect_sample_bundle", "_attach_signal_provenance", "_prepare_table", "calculation_inventory",
           "gqi_of", "latest_settings_snapshot", "_combine_accumulators", "_run_rows_dataframe"}
READING_PATTERN = re.compile(r"^_(aggregate|pooled)_")
#: Functions that put a built figure into the page (controls, JSON payload).
INTO_PAGE = {"figure_to_div", "register_lazy_figure", "_register_lazy_plotly_figure",
             "_figure_to_div", "_register_lazy_figure"}  # (the last two: their names before M3.1a)
#: Functions that build figures.
FIGURES_PATTERN = re.compile(r"^_?(plot|boxplot)|^_?make_\w*figure|^build_metric_derivatives_from_tsv$")
#: Functions that write a report or a log of it.
WRITING = {"write", "write_page", "write_folder", "write_report", "_write_combined_report", "write_metric_log"}

#: The function that builds one report of each scope: its call is the report.
UNIT_FUNCTIONS = {
    "subject_report": "subject_reports",
    "dataset_report": "make_dataset_reports",
    "multi_dataset_report": "make_multi_dataset_reports",
    "qa_subject": "subject_reports",
    "qa_dataset": "make_dataset_reports",
    "qc_dataset": "make_dataset_reports",
    "qa_multi_dataset": "make_multi_dataset_plots_meg_qc",
    "qc_multi_dataset": "make_dataset_qc_plots_multi_meg_qc",
}
#: Functions that build one page (its tabs, then the page around them): each
#: call's seconds are listed per report (a report may build a page it does
#: not write).
PAGE_BUILDERS = {"_build_report_html", "_build_multi_dataset_report_html", "one_file", "folder_pages"}
#: Functions that build a top tab, and how its label is found: the argument
#: of that name, or a fixed label.
TAB_BUILDERS = {
    "_build_tab_content": ("arg", "tab_name"),
    "_tab_content": ("arg", "top_tab"),
    "build_settings_tab_html": ("label", "Settings"),
}
#: Functions that build a section inside a tab (a name like
#: ``_build_..._section``), with the section's name when its HTML has no
#: ``<h2>`` heading.
SECTION_PATTERN = re.compile(r"^_build_\w*section")
SECTION_BUILDERS = {
    "_reference_provenance_html": "ECG/EOG signal provenance",
    "_qc_provenance_section_html": "ECG/EOG signal provenance",
    "_summary_table_html": "Cohort QC overview",
    "_metric_tab_content": "QC metrics details",
}


def category_of(name: str) -> Optional[str]:
    """The category a function's time counts in (None: it is not timed by
    itself)."""
    if name in WRITING:
        return "writing the file"
    if name in INTO_PAGE:
        return "figures into the page"
    if name in READING or READING_PATTERN.match(name):
        return "reading and computing"
    if FIGURES_PATTERN.match(name):
        return "building figures"
    return None


@dataclass
class _Unit:
    """One report being built: its timers."""
    name: str
    start: float
    wall_start: float
    end: float = 0.0
    wall_end: float = 0.0
    peak: int = 0
    #: The peak of this process and the processes it started, their resident memory summed at one moment.
    tree_peak: int = 0
    #: The process's peak (``ru_maxrss``) when the report was started.
    rusage_before: int = 0
    #: Its peak as sampled (before ``ru_maxrss`` is taken into account).
    sampled_peak: int = 0
    categories: Dict[str, float] = field(default_factory=dict)
    sections: List[dict] = field(default_factory=list)
    pages: List[float] = field(default_factory=list)


class Recorder:
    """The timers of one child process. Time is counted once per moment:
    in the innermost category, in the innermost tab, in the outermost section
    builder of that tab."""

    def __init__(self):
        self.units: List[_Unit] = []
        self.unit: Optional[_Unit] = None
        self.stack: List[str] = []
        self.mark = time.perf_counter()
        self.tab: Optional[str] = None
        self.tab_start = 0.0
        self.tab_in_sections = 0.0
        self.section_depth = 0
        self.missing: List[str] = []
        #: The scope's peak of this process and the processes it started, summed at one moment.
        self.tree_peak = 0

    def _flush(self) -> None:
        now = time.perf_counter()
        if self.unit is not None:
            category = self.stack[-1] if self.stack else CATEGORIES[-1]
            self.unit.categories[category] = self.unit.categories.get(category, 0.0) + now - self.mark
        self.mark = now

    def enter_category(self, category: str) -> None:
        self._flush()
        self.stack.append(category)

    def leave_category(self) -> None:
        self._flush()
        self.stack.pop()

    def start_unit(self, name: str) -> Optional[_Unit]:
        if self.unit is not None:
            return None
        self._flush()
        self.unit = _Unit(name=name, start=self.mark, wall_start=time.time(), rusage_before=_max_rss())
        return self.unit

    def end_unit(self, unit: Optional[_Unit]) -> None:
        if unit is None:
            return
        self._flush()
        unit.end, unit.wall_end = self.mark, time.time()
        unit.sampled_peak = unit.peak
        peak = _max_rss()
        if peak > unit.rusage_before:
            # The process's peak rose while this report was built: that peak was this report's.
            unit.peak = max(unit.peak, peak)
        unit.tree_peak = max(unit.tree_peak, unit.peak)
        self.units.append(unit)
        self.unit = None

    def add_section(self, tab: str, section: str, seconds: float) -> None:
        if self.unit is not None:
            self.unit.sections.append({"tab": tab, "section": section, "seconds": seconds})


def _bound(func, args, kwargs) -> dict:
    import inspect
    try:
        return dict(inspect.signature(func).bind_partial(*args, **kwargs).arguments)
    except (TypeError, ValueError):
        return {}


def _tab_label(func, how, args, kwargs) -> str:
    kind, what = how
    if kind == "label":
        return what
    return str(_bound(func, args, kwargs).get(what, ""))


def _heading(result) -> Optional[str]:
    if not isinstance(result, str):
        return None
    found = re.search(r"<h2[^>]*>(.*?)</h2>", result, re.S)
    return _text(found.group(1).encode()) if found else None


def _wrap(func, recorder: Recorder, scope: str):
    """A timer around ``func`` doing what its name asks of the recorder."""
    import functools
    name = func.__name__
    unit_function = UNIT_FUNCTIONS[scope]
    category = category_of(name)
    tab_how = TAB_BUILDERS.get(name)
    section_name = SECTION_BUILDERS.get(name) if name in SECTION_BUILDERS else (
        "" if SECTION_PATTERN.match(name) else None)

    @functools.wraps(func)
    def timed(*args, **kwargs):
        unit = None
        if name == unit_function:
            label = name
            if scope in SUBJECT_SCOPES:
                label = f"sub-{_bound(func, args, kwargs).get('subject', '')}"
            unit = recorder.start_unit(label)
        own_tab = tab_how is not None and recorder.tab is None
        if own_tab:
            recorder.tab = _tab_label(func, tab_how, args, kwargs)
            recorder.tab_start, recorder.tab_in_sections = time.perf_counter(), 0.0
        own_section = section_name is not None and recorder.tab is not None and not own_tab \
            and recorder.section_depth == 0
        recorder.section_depth += 1 if own_section else 0
        started = time.perf_counter()
        if category:
            recorder.enter_category(category)
        result = None
        try:
            result = func(*args, **kwargs)
        finally:
            if category:
                recorder.leave_category()
            spent = time.perf_counter() - started
            if own_section:
                recorder.section_depth -= 1
                recorder.tab_in_sections += spent
                recorder.add_section(recorder.tab, _heading(result) or section_name or name, spent)
            if name in PAGE_BUILDERS and recorder.unit is not None:
                recorder.unit.pages.append(spent)
            if own_tab:
                rest = time.perf_counter() - recorder.tab_start - recorder.tab_in_sections
                recorder.add_section(recorder.tab, "" if not recorder.tab_in_sections else TAB_REST, rest)
                recorder.tab = None
            recorder.end_unit(unit)
        return result

    timed.__report_timing_original__ = func
    return timed


def _wanted(name: str, scope: str) -> bool:
    return (name == UNIT_FUNCTIONS[scope] or name in TAB_BUILDERS or name in SECTION_BUILDERS or name in PAGE_BUILDERS
            or bool(SECTION_PATTERN.match(name)) or category_of(name) is not None)


def instrument(recorder: Recorder, scope: str) -> int:
    """Replace every module attribute of meg_qc holding a wanted function
    by its timer (one timer per function, whatever its names). Returns how
    many functions are timed."""
    import importlib
    import types
    for module in ("meg_qc.test", "meg_qc.outputs", "meg_qc.summaries", "meg_qc.report.build", "meg_qc.report.page",
                   "meg_qc.report.dataset_build", "meg_qc.report.dataset", "meg_qc.report.multi_build",
                   "meg_qc.report.multi",
                   # a tree made before 3.3c3 built its multi-dataset reports here
                   "meg_qc.plotting.meg_qc_dataset_plots", "meg_qc.plotting.meg_qc_dataset_qc_plots",
                   "meg_qc.plotting.meg_qc_multi_dataset_plots"):
        try:
            importlib.import_module(module)
        except ImportError:
            continue   # a module this tree does not have (yet, or any more)
    timers: Dict[int, object] = {}
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("meg_qc") or module is None:
            continue
        for attr, value in list(vars(module).items()):
            if not isinstance(value, types.FunctionType) or not value.__module__.startswith("meg_qc"):
                continue
            if not _wanted(value.__name__, scope):
                continue
            if id(value) not in timers:
                timers[id(value)] = _wrap(value, recorder, scope)
            setattr(module, attr, timers[id(value)])
    timed_names = {getattr(t, "__name__", "") for t in timers.values()}
    recorder.missing = [name for name in [UNIT_FUNCTIONS[scope]] if name not in timed_names]
    return len(timers)


def _sample_memory(recorder: Recorder, stop) -> None:
    """Every :data:`SAMPLE_SECONDS`, the process's resident memory into the
    report being built (its peak), and with the resident memory of every
    process it started (its descendants, listed again every
    :data:`CHILDREN_SECONDS`) added, at that moment, into the report's and
    the scope's peak of them all."""
    try:
        import psutil
        process = psutil.Process()
    except Exception:
        return
    descendants, listed = [], None
    while not stop.wait(SAMPLE_SECONDS):
        if listed is None or time.monotonic() - listed >= CHILDREN_SECONDS:
            descendants, listed = _descendants(process), time.monotonic()
        own = process.memory_info().rss
        together = own + _rss_of(descendants)
        recorder.tree_peak = max(recorder.tree_peak, together)
        unit = recorder.unit
        if unit is not None:
            unit.peak = max(unit.peak, own)
            unit.tree_peak = max(unit.tree_peak, together)


def _descendants(process) -> list:
    """Every process ``process`` started (and they started), now."""
    import psutil
    try:
        return process.children(recursive=True)
    except psutil.Error:
        return []


def _rss_of(processes) -> int:
    """The resident memory of ``processes``, now; one that ended meanwhile
    counts nothing."""
    import psutil
    total = 0
    for each in processes:
        try:
            total += each.memory_info().rss
        except psutil.Error:
            continue
    return total


def _descendants_rss(process) -> int:
    """The resident memory of every process ``process`` started (and they
    started), now."""
    return _rss_of(_descendants(process))


def _max_rss(children: bool = False) -> int:
    """The peak resident memory in bytes of this process, or with
    ``children`` of the largest process it started and waited for
    (``getrusage``'s ``ru_maxrss``: macOS gives bytes, Linux KiB; Windows
    has no ``resource``: its peak working set, and 0 for the children)."""
    try:
        import resource
    except ImportError:
        if children:
            return 0
        import psutil
        return int(getattr(psutil.Process().memory_info(), "peak_wset", 0))
    peak = resource.getrusage(resource.RUSAGE_CHILDREN if children else resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def child(spec: dict) -> int:
    """Build one scope's reports, timed; write what was measured."""
    import threading
    recorder = Recorder()
    n_timed = instrument(recorder, spec["scope"])
    from meg_qc.test import run_plotting_dispatch
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_memory, args=(recorder, stop), daemon=True)
    sampler.start()
    started, wall_started = time.perf_counter(), time.time()
    error = None
    options = {}
    if spec.get("options"):
        import shlex
        from meg_qc.plotting.report_flags import add_report_options, report_options_from
        parser = argparse.ArgumentParser()
        add_report_options(parser)
        options["report_options"] = report_options_from(parser.parse_args(shlex.split(spec["options"])))
    try:
        run_plotting_dispatch(spec["datasets"], derivatives_output=spec["outputs"], njobs=spec.get("njobs", 1),
                              **{spec["scope"]: True}, **options)
    except BaseException as exc:  # recorded, then the child fails
        error = f"{type(exc).__name__}: {exc}"
    stop.set()
    sampler.join()
    own, children = _max_rss(), _max_rss(children=True)
    result = {
        "scope": spec["scope"], "seconds": time.perf_counter() - started, "wall_start": wall_started,
        "peak_bytes": own, "tree_peak_bytes": max(recorder.tree_peak, own, children),
        "sampled_tree_peak_bytes": recorder.tree_peak, "rusage_self_bytes": own, "rusage_children_bytes": children,
        "timed_functions": n_timed,
        "missing": recorder.missing, "error": error,
        "units": [{"name": u.name, "seconds": u.end - u.start, "wall_start": u.wall_start,
                   "wall_end": u.wall_end, "peak_bytes": u.peak, "sampled_peak_bytes": u.sampled_peak,
                   "tree_peak_bytes": u.tree_peak,
                   "categories": u.categories,
                   "sections": u.sections, "pages": u.pages} for u in recorder.units],
    }
    Path(spec["result"]).write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 1 if error else 0


# ---------------------------------------------------------------------------
# Measuring (the parent)
# ---------------------------------------------------------------------------

def _clone(source: Path, dest: Path) -> None:
    """``source`` copied to ``dest`` (an APFS clone on macOS)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        if subprocess.run(["cp", "-cR", str(source), str(dest)], capture_output=True).returncode == 0:
            return
        shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(source, dest, symlinks=True)


def _tree_environment(tree: Optional[Path], work: Path, label: str) -> dict:
    env = dict(os.environ)
    env["MEEGQC_SETTINGS_DIR"] = str(work / "settings" / label)
    env["PYTHONUNBUFFERED"] = "1"
    if tree is not None:
        sys.path.insert(0, str(REPO / "scripts"))
        from golden_runs import version_folder
        env["PYTHONPATH"] = os.pathsep.join([str(version_folder(tree, work, label)), str(tree)])
    return env


def _commit(tree: Optional[Path]) -> str:
    folder = tree or REPO
    done = subprocess.run(["git", "-C", str(folder), "rev-parse", "--short", "HEAD"], capture_output=True,
                          text=True)
    if done.returncode == 0 and (tree is None or (Path(folder) / ".git").exists()):
        dirty = subprocess.run(["git", "-C", str(folder), "status", "--porcelain", "--", "meg_qc"],
                               capture_output=True, text=True).stdout.strip()
        return done.stdout.strip() + (" with changes" if dirty else "")
    return "a frozen tree"


def _reports_written(root: Path, since: float) -> List[Path]:
    return sorted(p for p in root.rglob("*.html") if "reports" in p.parts and p.stat().st_mtime >= since - 1)


def files_of_unit(scope: str, unit: dict, files: Sequence[Path]) -> List[Path]:
    """The report files one unit wrote: a subject's in its ``sub-<label>``
    folder, the others those written while it ran."""
    if scope in SUBJECT_SCOPES:
        return [f for f in files if unit["name"] in Path(f).parts]
    return [f for f in files if unit["wall_start"] <= Path(f).stat().st_mtime <= unit["wall_end"] + 0.5]


def timed_sections(entries: Sequence[dict]) -> Dict[tuple, float]:
    """The seconds recorded per (tab, section), summed over the calls that
    built them (a tab drawn run by run is several calls); each tab also gets
    its total under (tab, "")."""
    timed: Dict[tuple, float] = {}
    for entry in entries:
        keys = [(entry["tab"], entry["section"])] + ([(entry["tab"], "")] if entry["section"] else [])
        for key in keys:
            timed[key] = timed.get(key, 0.0) + entry["seconds"]
    return timed


def report_sections(pages: Sequence[dict], entries: Sequence[dict]) -> List[dict]:
    """A report's rows: the page frame, then each tab (its bytes, and the
    seconds of everything that built it) followed by its sections, from the
    pages' :func:`section_sizes` and the recorded ``entries``; what was timed
    but drew nothing on a page (a tab without a figure) comes last, without
    bytes."""
    timed = timed_sections(entries)
    rows = [{"tab": PAGE_FRAME, "section": "", "bytes": sum(p["frame"] for p in pages), "seconds": None}]
    shown = set()
    for page in pages:
        for tab in page["tabs"]:
            rows.append({"tab": tab["tab"], "section": "", "bytes": tab["bytes"],
                         "seconds": timed.get((tab["tab"], ""))})
            shown.add((tab["tab"], ""))
            for section in tab["sections"]:
                key = (tab["tab"], section["section"])
                rows.append({"tab": tab["tab"], "section": section["section"], "bytes": section["bytes"],
                             "seconds": timed.get(key)})
                shown.add(key)
    for key, seconds in timed.items():
        if key not in shown:
            rows.append({"tab": key[0], "section": key[1], "bytes": None, "seconds": seconds})
            shown.add(key)
    return rows


def split_folder_extra(files: Sequence[Path]) -> int:
    """The bytes of a split report's folders that are not its pages (what each holds once: plotly.js, and since
    3.3c1 the style sheet with the typefaces and the script): a folder holding ``index.html``."""
    folders = {Path(f).parent for f in files if (Path(f).parent / "index.html").is_file()}
    return sum(p.stat().st_size for folder in folders for p in folder.iterdir() if p.suffix != ".html")


def _report_entry(scope: str, unit: dict, files: List[Path], root: Path, dataset: str) -> dict:
    pages = [section_sizes(path.read_bytes()) for path in files]
    sizes = sum(page["bytes"] for page in pages) + split_folder_extra(files)
    sections = report_sections(pages, unit["sections"])
    name = (f"{dataset} {unit['name']} {SCOPE_LABELS[scope]}" if scope in SUBJECT_SCOPES
            else f"{dataset} {SCOPE_LABELS[scope]}")
    return {"report": name, "unit": unit["name"], "files": [str(p.relative_to(root)) for p in files],
            "seconds": unit["seconds"], "peak_bytes": unit["peak_bytes"], "sampled_peak_bytes": unit.get("sampled_peak_bytes", unit["peak_bytes"]),
            "tree_peak_bytes": unit.get("tree_peak_bytes"), "html_bytes": sizes, "categories": unit["categories"], "pages": unit.get("pages", []),
            "sections": sections}


def measure(args) -> int:
    work = Path(args.work).absolute()
    out = work / f"out_{args.label}"
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new --label")
    datasets = [Path(d).absolute() for d in args.inputdata]
    names = [d.name for d in datasets]
    for name in names:
        _clone(Path(args.outputs) / name, out / name)
    tree = Path(args.tree).absolute() if args.tree else None
    env = _tree_environment(tree, work, args.label)
    cwd = work / "cwd" / args.label
    cwd.mkdir(parents=True, exist_ok=True)
    logs = work / "logs" / args.label
    logs.mkdir(parents=True, exist_ok=True)
    scopes = [s for s in args.scopes.split(",") if s]
    options = args.options or ""
    result = {"tool": "scripts/report_timing.py", "label": args.label, "tree": str(tree or REPO),
              "commit": _commit(tree), "python": sys.version.split()[0], "datasets": names, "options": options,
              "njobs": args.njobs,
              "outputs": str(out), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "scopes": []}
    runs = []
    for scope in scopes:
        if scope in MULTI_SCOPES:
            if len(datasets) >= 2:
                runs.append((scope, datasets))
        else:
            runs.extend((scope, [d]) for d in datasets)
    for scope, which in runs:
        tag = f"{scope}_{'_'.join(d.name for d in which) if len(which) == 1 else 'all'}"
        spec = {"scope": scope, "datasets": [str(d) for d in which], "outputs": str(out),
                "result": str(logs / f"{tag}.json"), "options": options, "njobs": args.njobs}
        started = time.time()
        with open(logs / f"{tag}.log", "w") as log:
            done = subprocess.run([sys.executable, str(Path(__file__).absolute()), "_child", json.dumps(spec)],
                                  cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
        seconds = time.time() - started
        measured = json.loads(Path(spec["result"]).read_text()) if Path(spec["result"]).exists() else {}
        files = _reports_written(out / which[0].name, started)
        reports = []
        for unit in measured.get("units", []):
            mine = files_of_unit(scope, unit, files)
            reports.append(_report_entry(scope, unit, mine, out, which[0].name if len(which) == 1 else "all"))
        if len(reports) == 1 and measured.get("peak_bytes"):
            # The process built this report alone: its peak is the report's.
            reports[0]["peak_bytes"] = measured["peak_bytes"]
            reports[0]["tree_peak_bytes"] = measured.get("tree_peak_bytes")
        result["scopes"].append({"scope": scope, "datasets": [d.name for d in which], "returncode": done.returncode,
                                 "process_seconds": seconds, "seconds": measured.get("seconds"),
                                 "peak_bytes": measured.get("peak_bytes"),
                                 "tree_peak_bytes": measured.get("tree_peak_bytes"),
                                 "sampled_tree_peak_bytes": measured.get("sampled_tree_peak_bytes"),
                                 "rusage_self_bytes": measured.get("rusage_self_bytes"),
                                 "rusage_children_bytes": measured.get("rusage_children_bytes"),
                                 "error": measured.get("error"),
                                 "missing": measured.get("missing"), "log": str(logs / f"{tag}.log"),
                                 "reports": reports})
        print(f"[{args.label}] {tag}: rc={done.returncode} {seconds:.1f} s, "
              f"{sum(r['html_bytes'] for r in reports) / MB:.1f} MB", flush=True)
    result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (work / f"{args.label}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (work / f"{args.label}.md").write_text(table(result), encoding="utf-8")
    print(f"Wrote {work / (args.label + '.json')} and {work / (args.label + '.md')}.")
    return 0 if all(s["returncode"] == 0 for s in result["scopes"]) else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["_child"]:
        return child(json.loads(argv[1]))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure", help="build and measure every report")
    m.add_argument("--inputdata", nargs="+", required=True, help="the datasets (BIDS folders)")
    m.add_argument("--outputs", required=True, help="the --derivatives_output they were computed with")
    m.add_argument("--work", required=True, help="where the copies, logs and results go")
    m.add_argument("--label", required=True, help="names this measurement (out_<label>, <label>.json)")
    m.add_argument("--tree", help="a source tree to measure (default: the MEEGqc this Python imports)")
    m.add_argument("--scopes", default=",".join(SCOPES))
    m.add_argument("--options", default="",
                   help="the report options' flags, one string (\"--sections psd --split-output\")")
    m.add_argument("--njobs", type=int, default=1,
                   help="the plotting's number of jobs (default 1)")
    t = sub.add_parser("table", help="a result as a markdown table")
    t.add_argument("result")
    t.add_argument("--out")
    c = sub.add_parser("compare", help="two results side by side")
    c.add_argument("before")
    c.add_argument("after")
    c.add_argument("--out")
    args = ap.parse_args(argv)
    if args.command == "measure":
        return measure(args)
    if args.command == "table":
        text = table(json.loads(Path(args.result).read_text()))
    else:
        text = compare(json.loads(Path(args.before).read_text()), json.loads(Path(args.after).read_text()))
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
