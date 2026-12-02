"""Report rendering: subject and dataset QA / QC reports (run-meegqc-plotting)."""
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata


def _explained(pages) -> int:
    """Every figure of the subject pages has its help line (M3.2a, tests/fixtures/explained_pages.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "explained_pages", Path(__file__).resolve().parents[1] / "fixtures" / "explained_pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.assert_explained(pages)


def _calc(cli, ds, cfg):
    r = cli(["run-meegqc", "--inputdata", str(ds), "--config", str(cfg), "--n_jobs", "1"])
    assert r.returncode == 0, r.stdout[-3000:]
    return ds / "derivatives" / "MEEGqc"


def test_subject_and_dataset_qa_reports(one_meg, isolated_dataset, full_config, cli):
    ds = isolated_dataset(one_meg[1])
    root = _calc(cli, ds, full_config)
    r = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--qa-subject", "--qa-dataset"])
    assert r.returncode == 0, r.stdout[-3000:]
    reports = root / "reports"
    subj = list(reports.glob("sub-*/*/*subjectQaReport*.html"))
    assert subj, "no subject QA report"
    assert all(h.stat().st_size > 1000 for h in subj)
    assert _explained(subj) > 0
    assert list(reports.glob("desc-datasetQaReport_*.html")), "no dataset QA report"


def test_qc_dataset_report(one_meg, isolated_dataset, full_config, cli):
    ds = isolated_dataset(one_meg[1])
    root = _calc(cli, ds, full_config)
    r = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--qc-dataset"])
    assert r.returncode == 0, r.stdout[-3000:]
    assert list((root / "reports").glob("desc-datasetQcReport*_*.html")), "no dataset QC report"


def test_eeg_subject_qa_report(one_eeg, isolated_dataset, full_config, cli):
    ds = isolated_dataset(one_eeg[1])
    root = _calc(cli, ds, full_config)
    r = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--qa-subject"])
    assert r.returncode == 0, r.stdout[-3000:]
    eeg_pages = list((root / "reports").glob("sub-*/eeg/*subjectQaReport*.html"))
    assert eeg_pages, "no EEG subject QA report"
    assert _explained(eeg_pages) > 0


def _files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


@pytest.mark.parametrize("profile", [None, "p1"], ids=["non-profile", "profile"])
def test_reports_into_a_folder_apart_from_the_calculation(one_meg, isolated_dataset, fast_config, cli,
                                                          tmp_path, profile):
    """Scenario C (decision D4): calculated in the dataset, the subject,
    dataset QA and dataset QC reports go into another folder, from the
    command line. Until 2.2 it refused: "it has no calculated results"
    (finding F2), and wrote into that folder while refusing."""
    ds = isolated_dataset(one_meg[1])
    calc_mode = ["--analysis_mode", "new-profile", "--analysis_id", profile] if profile else []
    r = cli(["run-meegqc", "--inputdata", str(ds), "--config", str(fast_config), "--n_jobs", "1", *calc_mode])
    assert r.returncode == 0, r.stdout[-3000:]
    inside = ds / "derivatives" / "MEEGqc"
    before = _files(inside)
    out = tmp_path / "reports_out"
    plot_mode = (["--analysis_mode", "reuse-profile", "--analysis_id", profile] if profile
                 else ["--analysis_mode", "non-profile"])
    r = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--derivatives_output", str(out),
             "--qa-subject", "--qa-dataset", "--qc-dataset", *plot_mode])
    assert r.returncode == 0, r.stdout[-3000:]
    assert "No reports for" not in r.stdout and "Nothing to plot" not in r.stdout, r.stdout[-3000:]
    root = out / ds.name / "derivatives" / "MEEGqc"
    if profile:
        root = root / "profiles" / profile
    reports = root / "reports"
    assert list(reports.glob("sub-*/meg/*_desc-subjectQaReport_meg.html")), _files(out)
    assert (reports / "desc-datasetQaReport_meg.html").is_file(), _files(out)
    assert list(reports.glob("desc-datasetQcReportAttempt*_meg.html")), _files(out)
    # The calculation's folder is left as it was.
    assert _files(inside) == before


def _compare_outputs():
    import importlib.util
    import sys
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "compare_outputs.py"
    spec = importlib.util.spec_from_file_location("compare_outputs_realdata", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["compare_outputs_realdata"] = module
    spec.loader.exec_module(module)
    return module


def test_the_report_options_of_3_1f_on_a_real_recording(one_meg, isolated_dataset, full_config, cli, tmp_path):
    """M3.1f on a real recording: with --split-output every report is a folder (index.html, a page per other
    tab, plotly.js once) found by the outputs package; with --sections only the sections asked for are built
    and the page names the others; with --stimulus-as-events every stimulus channel drawn as a line is a step
    line through its change points from which every sample of the stimulus table is rebuilt exactly."""
    import numpy as np
    import pandas as pd
    from meg_qc.outputs import Analysis, scan
    from meg_qc.outputs.formats import SPLIT_KINDS
    from meg_qc.outputs.split_reports import is_split
    compare = _compare_outputs()
    ds = isolated_dataset(one_meg[1])
    root = _calc(cli, ds, full_config)
    r = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--qa-subject", "--qa-dataset", "--qc-dataset",
             "--split-output", "--sections", "stimulus,psd", "--stimulus-as-events"])
    assert r.returncode == 0, r.stdout[-3000:]
    reports = root / "reports"
    assert not list(reports.rglob("*Report*.html")), "no report as a single file"
    found = [f for f in scan(Analysis(root=root, source=root, dataset=ds)).found if f.kind in SPLIT_KINDS]
    assert {f.kind for f in found} == {"subject_report", "dataset_qa_report", "dataset_qc_report"}
    assert all(is_split(f) and f.path.is_file() for f in found)
    for f in found:
        page = compare.split_page(f.path.parent)
        assert "this report leaves out" in page and "--sections psd,stimulus" in page
    subject = next(f for f in found if f.kind == "subject_report").path.parent
    page = compare.split_page(subject)
    tabs = re.findall(r"<button class='tab-btn[^']*' data-target='[^']+'>([^<]*)</button>", page)
    assert tabs == ["Overview", "PSD", "Stimulus", "QC summary", "Settings"]
    tables = sorted(root.rglob("*_desc-stimulus_meg.tsv"))
    assert tables, "the recording has a stimulus table"
    table = pd.read_csv(tables[0], sep="\t")
    if table.columns[0] != "time" and table.iloc[:, 0].equals(pd.Series(table.index)):
        table = table.drop(columns=table.columns[0])  # an index column, as the report drops it
    lines = 0
    for payload in compare.payloads_as_drawn(page):
        data = payload["figure"]["data"]
        if len(data) == 1 and (data[0].get("line") or {}).get("shape") == "hv":
            name = data[0]["name"]
            x = np.asarray(compare._decode(data[0]["x"]), dtype=float)
            y = np.asarray(compare._decode(data[0]["y"]), dtype=float)
            at = np.searchsorted(x, table["time"].to_numpy(dtype=float), side="right") - 1
            assert np.array_equal(y[at], table[name].to_numpy(dtype=float), equal_nan=True), name
            lines += 1
    lines_expected = sum(1 for col in table.columns if col != "time"
                         and not 1 < len(table[col][table[col] > 0].unique()) <= 30)
    assert lines == lines_expected
