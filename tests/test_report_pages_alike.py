"""What the report pages show the same way in every report (M3.1c items 9
and 10; 3.1a's defects b and c, found when the pages' copies became one):
sub-tab labels written as text, and a figure's control button without a
label named by its number. Each page is built empty: its script is the same
whatever it shows."""
from __future__ import annotations

import re

import pandas as pd

from meg_qc.plotting import (meg_qc_dataset_plots, meg_qc_dataset_qc_plots, meg_qc_multi_dataset_plots,
                             meg_qc_plots)
from meg_qc.plotting.report_page import subtabs_html


def _pages() -> dict:
    return {
        "subject": meg_qc_plots._build_subject_report_html(subject="sub-01", dataset_name="ds", metrics_payload={},
                                                           overview_payload=[], summary_payload=[]),
        "dataset QA": meg_qc_dataset_plots._build_report_html("ds", {}, {}),
        "dataset QC": meg_qc_dataset_qc_plots._build_report_html("ds", pd.DataFrame(), [], "", {}, {},
                                                                 allowed_tabs=[]),
        "multi-dataset QA": meg_qc_multi_dataset_plots._build_multi_dataset_report_html([], []),
    }


def _render_external_controls(page: str) -> str:
    """The page's ``renderExternalControls``, its blank lines left out (the
    pages differ in them only)."""
    start = page.index("      function renderExternalControls(plotEl, controls, kind) {")
    body = page[start:page.index("\n      }\n", start) + len("\n      }\n")]
    return "\n".join(line for line in body.splitlines() if line.strip())


def test_an_unnamed_control_button_is_named_by_its_number_in_every_page():
    """Item 10: the subject page labeled a button without a label '' (an
    empty button) and read the active button as
    ``Number.isFinite(group && group.active)``; the dataset-level pages
    gave its number and ``Number.isFinite(Number(group.active))``. One
    function in every page now, the dataset-level pages'."""
    functions = {name: _render_external_controls(page) for name, page in _pages().items()}
    for name, function in functions.items():
        assert "bEl.textContent = String((btn && btn.label) || String(idx + 1));" in function, name
        assert "const activeIdx = Number.isFinite(Number(group.active)) ? Number(group.active) : 0;" in function
        assert "|| '');" not in function, name
    assert len(set(functions.values())) == 1, "one function in every page"


def test_sub_tab_labels_are_written_as_text_in_every_report():
    """Item 9: the dataset-level reports wrote a sub-tab's label as HTML (a
    label with ``<`` or ``&`` broke the page), the subject report escaped
    it; every report escapes it now, with the subject report's call."""
    group = subtabs_html("g", [("rest <1> & co", "<p>panel</p>"), ("b", "<p>other</p>")], level=2)
    assert re.findall(r"<button class='subtab-btn[^']*'[^>]*>(.*?)</button>", group) == ["rest &lt;1&gt; &amp; co",
                                                                                        "b"]
    assert "<p>panel</p>" in group  # the panel's HTML is the page's own
    # A dataset-level report's labels: the multi-dataset QC report's tabs by dataset.
    rows = []
    for dataset in ("ds <1> & co", "ds2"):
        for subject in ("sub-01", "sub-02"):
            rows.append({"subject": subject, "task": "rest", "GQI": 90.0, "modality": "eeg", "dataset": dataset,
                         **{f"{metric}_ts_{flag}_channels_eeg_percentage": 1.0 for metric in ("STD", "PTP")
                            for flag in ("noisy", "flat")}})
    df = meg_qc_dataset_qc_plots._prepare_table(pd.DataFrame(rows))
    section = meg_qc_dataset_qc_plots._build_summary_distributions_section_qc(df, view="eeg", view_label="EEG")
    labels = re.findall(r"<button class='subtab-btn[^']*' data-tab-group='qc-summary-dist-eeg'[^>]*>(.*?)</button>",
                        section)
    assert labels == ["Pooled sample", "Dataset means", "ds &lt;1&gt; &amp; co", "ds2"]
