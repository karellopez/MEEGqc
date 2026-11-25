"""Every folder and file name of an analysis folder is defined once, in
meg_qc/outputs (MEEGQC_NEXT_ROUND_PLAN M2.2, section 5).

Outside meg_qc/outputs, no string in the code may name ``calculation``,
``summary_reports``, ``group_metrics``, ``reports``, ``.progress`` or
``.tmp`` as a path segment (the whole string, or a part between slashes or
backslashes), nor hold ``global_quality_index_`` or ``_desc-`` anywhere.
Docstrings and comments are text and are not read; an f-string counts as
one string. What still names them (the callers migrated in steps 3 to 9 of
roadmap 2.2) is listed in ALLOWED with its count: a new one fails, and so does
one fewer, which is the reminder to shrink the list.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SEGMENTS = ("calculation", "summary_reports", "group_metrics", "reports", ".progress", ".tmp")
ANYWHERE = ("global_quality_index_", "_desc-")

#: (file, name) -> how many strings of that file name it. Shrinks as each
#: step of roadmap 2.2 moves a caller onto meg_qc.outputs.
ALLOWED = {
    ("meg_qc/calculation/initial_meg_qc.py", ".tmp"): 3,
    ("meg_qc/calculation/meg_qc_pipeline.py", ".progress"): 1,
    ("meg_qc/calculation/meg_qc_pipeline.py", ".tmp"): 1,
    ("meg_qc/calculation/meg_qc_pipeline.py", "_desc-"): 1,
    ("meg_qc/calculation/meg_qc_pipeline.py", "calculation"): 10,
    ("meg_qc/calculation/metrics/summary_report_GQI.py", "_desc-"): 2,
    ("meg_qc/calculation/metrics/summary_report_GQI.py", "calculation"): 1,
    ("meg_qc/calculation/metrics/summary_report_GQI.py", "global_quality_index_"): 2,
    ("meg_qc/calculation/metrics/summary_report_GQI.py", "group_metrics"): 1,
    ("meg_qc/calculation/metrics/summary_report_GQI.py", "summary_reports"): 1,
    ("meg_qc/calculation/recording_progress.py", ".progress"): 1,
    ("meg_qc/calculation/references.py", ".tmp"): 2,
    ("meg_qc/miscellaneous/GUI/qc_viewer/annotation_manager.py", "_desc-"): 2,
    ("meg_qc/miscellaneous/GUI/qc_viewer/content_panel.py", "calculation"): 1,
    ("meg_qc/miscellaneous/GUI/qc_viewer/timeseries_widget.py", "calculation"): 13,
    ("meg_qc/plotting/meg_qc_dataset_plots.py", "_desc-"): 2,
    ("meg_qc/plotting/meg_qc_dataset_plots.py", "calculation"): 2,
    ("meg_qc/plotting/meg_qc_dataset_plots.py", "reports"): 1,
    ("meg_qc/plotting/meg_qc_dataset_qc_plots.py", "calculation"): 1,
    ("meg_qc/plotting/meg_qc_dataset_qc_plots.py", "group_metrics"): 3,
    ("meg_qc/plotting/meg_qc_dataset_qc_plots.py", "reports"): 1,
    ("meg_qc/plotting/meg_qc_dataset_qc_plots.py", "summary_reports"): 3,
    ("meg_qc/plotting/meg_qc_multi_dataset_plots.py", "calculation"): 2,
    ("meg_qc/plotting/meg_qc_multi_dataset_plots.py", "reports"): 1,
    ("meg_qc/plotting/meg_qc_plots.py", "_desc-"): 7,
    ("meg_qc/plotting/meg_qc_plots.py", "calculation"): 6,
    ("meg_qc/plotting/meg_qc_plots.py", "group_metrics"): 2,
    ("meg_qc/plotting/meg_qc_plots.py", "reports"): 1,
    ("meg_qc/plotting/meg_qc_plots.py", "summary_reports"): 1,
    ("meg_qc/plotting/reference_sources.py", "_desc-"): 3,
    ("meg_qc/run_megqc.py", "calculation"): 1,
    ("meg_qc/test.py", "calculation"): 1,
}


def names_in(text: str):
    """The names of :data:`SEGMENTS` and :data:`ANYWHERE` a string uses."""
    used = [name for name in SEGMENTS
            if re.search(rf"(?:^|[/\\]){re.escape(name)}(?:$|[/\\])", text)]
    return used + [name for name in ANYWHERE if name in text]


def strings_of(source: str):
    """Every string of the code (an f-string as one, its values as \\0),
    leaving out docstrings and other strings standing alone as statements."""
    tree = ast.parse(source)
    left_out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            left_out.add(id(node.value))
        if isinstance(node, ast.JoinedStr):
            left_out.update(id(v) for v in node.values)
    for node in ast.walk(tree):
        if id(node) in left_out:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value
        elif isinstance(node, ast.JoinedStr):
            yield "".join(v.value if isinstance(v, ast.Constant) else "\0" for v in node.values)


def found_in(root: Path) -> Counter:
    counts = Counter()
    for path in sorted((root / "meg_qc").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if rel.startswith("meg_qc/outputs/"):
            continue
        for text in strings_of(path.read_text(encoding="utf-8")):
            for name in names_in(text):
                counts[(rel, name)] += 1
    return counts


def test_folder_and_file_names_are_named_only_in_meg_qc_outputs():
    counts = found_in(REPO)
    new = {key: n for key, n in counts.items() if n > ALLOWED.get(key, 0)}
    fewer = {key: (n, counts.get(key, 0)) for key, n in ALLOWED.items() if counts.get(key, 0) < n}
    assert not new, ("these strings name an output folder or file outside meg_qc/outputs; ask "
                     f"meg_qc.outputs for the path instead: {new}")
    assert not fewer, f"fewer than ALLOWED (allowed, found): shrink ALLOWED to match: {fewer}"


def test_the_rule_reads_paths_not_prose():
    assert names_in("calculation") == ["calculation"]
    assert names_in("x/calculation/meg") == ["calculation"]
    assert names_in("C:\\out\\reports") == ["reports"]
    assert names_in("\0/summary_reports") == ["summary_reports"]
    assert names_in("Run the calculation first, then the reports.") == []
    assert names_in(".\0.\0.tmp") == []  # a temporary file's suffix, not the folder
    assert names_in("\0_desc-STDs_meg.tsv") == ["_desc-"]
    assert names_in("global_quality_index_\0") == ["global_quality_index_"]
    assert list(strings_of('"""doc: calculation/"""\nx = "calculation"\ny = f"{a}/reports"\n')) == \
        ["calculation", "\0/reports"]
