"""The reports' figures of head motion (subject and dataset reports) and a
reference plugin's component table (the subject report's: meg_qc.report.figures.artifacts,
M3.3). Synthetic derivative tables, no test data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meg_qc import summary_values
from meg_qc.outputs import read
from meg_qc.report.figures import artifacts as X
from meg_qc.report.figures.common import decoded


def _motion_table(path, *, displacement, fd, origin_z=-60.0):
    n = len(displacement)
    df = pd.DataFrame({
        "t": np.arange(n, dtype=float),
        "x": np.zeros(n), "y": np.zeros(n), "z": np.asarray(displacement, dtype=float),
        "rot_x": np.zeros(n), "rot_y": np.zeros(n), "rot_z": np.linspace(0, 1, n),
        "displacement": displacement, "rotation": np.linspace(0, 1, n), "fd": fd,
        "origin_x": np.zeros(n), "origin_y": np.zeros(n), "origin_z": np.full(n, origin_z),
    })
    for key, value in (("displacement_threshold_mm", 5.0), ("fd_threshold_mm", 1.0),
                       ("fd_radius_mm", 50.0), ("source", "CTF continuous head localization")):
        df[key] = [value] + [None] * (n - 1)
    df.to_csv(path, sep="\t", index=False)
    return path


def _read(found):
    """A table as the subject report reads it (meg_qc.report.reading: a pandas index column left out)."""
    df = read(found)
    return df.drop(columns=[c for c in df.columns if str(c).startswith("Unnamed:")])


def test_the_head_page_shows_motion_with_its_thresholds(tmp_path, found_file):
    path = _motion_table(tmp_path / "sub-01_task-rest_desc-HeadMotion_meg.tsv",
                         displacement=[0, 1, 2, 6, 6], fd=[0, 1, 1, 4, 0])
    df = _read(found_file(path))
    s = X.head_displacement(df, help="head_displacement")
    lines = [shape for shape in s["layout"]["shapes"] if shape.get("name") == "qc"]
    assert sorted(round(shape["y0"], 3) for shape in lines) == [1.0, 5.0]      # both threshold lines, QC
    assert [shape["yref"] for shape in lines] == ["y", "y2"]
    assert list(decoded(s["data"][0]["y"])) == [0, 1, 2, 6, 6] and list(decoded(s["data"][1]["y"])) == [0, 1, 1, 4, 0]
    assert X.first_value(df, "source") == "CTF continuous head localization"
    assert len(X.head_translation_rotation(df)["data"]) == 6                    # x, y, z and 3 rotations


def test_other_tables_give_no_head_motion_figure(tmp_path, found_file):
    other = tmp_path / "sub-01_task-rest_desc-STDs_meg.tsv"
    pd.DataFrame({"a": [1]}).to_csv(other, sep="\t", index=False)
    df = _read(found_file(other))
    assert X.head_displacement(df) is None and X.head_translation_rotation(df) is None
    assert X.head_fit_quality(df) is None


def test_the_localisation_quality_is_plotted_in_millimetres(tmp_path, found_file):
    path = tmp_path / "sub-01_task-rest_desc-Head_meg.tsv"
    pd.DataFrame({"t": [0, 1, 2], "q1": 0, "q2": 0, "q3": 0, "x": 0, "y": 0, "z": 0.04,
                  "gof": [0.99, 0.995, 0.999], "err": [0.001, 0.0005, 0.0007], "v": 0}).to_csv(
        path, sep="\t")                                  # with a pandas index column
    s = X.head_fit_quality(_read(found_file(path)))
    assert list(decoded(s["data"][1]["y"])) == pytest.approx([1.0, 0.5, 0.7])


def test_the_component_table_is_a_heatmap_with_the_used_components_marked(tmp_path, found_file):
    path = tmp_path / "sub-01_task-rest_desc-ECGcomponentsmegnet_meg.tsv"
    pd.DataFrame({"source": "megnet", "source_label": "MEGnet", "component": [0, 1, 2],
                  "class": ["cardiac", "brain or other", "blink"],
                  "p_brain": [0.05, 0.9, 0.2], "p_blink": [0.02, 0.05, 0.7],
                  "p_cardiac": [0.9, 0.03, 0.05], "p_saccade": [0.03, 0.02, 0.05],
                  "used_for": ["ECG", None, "EOG"]}).to_csv(path, sep="\t", index=False)
    s = X.components(_read(found_file(path)))
    heat = s["data"][0]
    assert heat["y"] == ["brain", "blink", "cardiac", "saccade"]
    assert heat["x"] == ["0  (ECG)", "1", "2  (EOG)"]
    assert "MEGnet" in heat["hovertemplate"]
    assert decoded(heat["z"]).shape == (4, 3)


def test_the_component_table_belongs_to_its_plugin():
    from meg_qc.plotting.reference_sources import plugin_source_of_name
    assert plugin_source_of_name("sub-01_task-rest_desc-ECGcomponentsmegnet_meg.tsv") == "megnet"
    assert plugin_source_of_name("sub-01_task-rest_desc-ECGchannel_meg.tsv") is None


def test_the_dataset_report_reads_each_recordings_head_motion(tmp_path, found_file):
    path = _motion_table(tmp_path / "sub-01_task-a_desc-HeadMotion_meg.tsv",
                         displacement=[0, 2, 3], fd=[0, 2, 0.5])
    out = summary_values.head_motion_summary(found_file(path))
    assert out["head_max_displacement"] == 3
    assert out["head_fd_mean"] == pytest.approx(1.25)
    assert out["head_fd_percent"] == pytest.approx(50.0)
    assert out["head_origin_z"] == pytest.approx(-60.0)


@pytest.mark.parametrize("threshold", ["absent", [None, None, None]])
def test_a_table_without_its_fd_threshold_has_no_share_above_one(tmp_path, found_file, threshold):
    """Q2a's defect 2: a HeadMotion table without ``fd_threshold_mm`` (outputs of other versions or layouts) raised
    AttributeError, and one whose column held no number was counted against 1 mm, a value it never named. Both read
    the threshold as absent: no share of seconds above it; every other value as from a table with one."""
    path = _motion_table(tmp_path / "sub-01_task-a_desc-HeadMotion_meg.tsv", displacement=[0, 2, 3], fd=[0, 2, 0.5])
    df = pd.read_csv(path, sep="\t")
    df = df.drop(columns="fd_threshold_mm") if threshold == "absent" else df.assign(fd_threshold_mm=threshold)
    df.to_csv(path, sep="\t", index=False)
    out = summary_values.head_motion_summary(found_file(path))
    assert np.isnan(out["head_fd_percent"]) and np.isnan(summary_values.head_fd_threshold(df))
    assert out["head_fd_mean"] == pytest.approx(1.25) and out["head_max_displacement"] == 3
    assert out["head_origin_z"] == pytest.approx(-60.0)


def test_a_table_without_framewise_displacement_has_none_of_its_values(tmp_path, found_file):
    path = _motion_table(tmp_path / "sub-01_task-a_desc-HeadMotion_meg.tsv", displacement=[0, 2, 3], fd=[0, 2, 0.5])
    pd.read_csv(path, sep="\t").drop(columns="fd").to_csv(path, sep="\t", index=False)
    out = summary_values.head_motion_summary(found_file(path))
    assert np.isnan(out["head_fd_mean"]) and np.isnan(out["head_fd_percent"]) and out["head_max_displacement"] == 3


def _fixture(name: str):
    """A module of tests/fixtures, loaded once."""
    import importlib.util
    import sys
    from pathlib import Path

    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "fixtures" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def test_the_head_page_says_why_a_recording_has_no_share_above_the_threshold(tmp_path):
    """Where the subject report shows head motion (its QC results): the share for a recording whose table names its
    threshold, the reason for one whose table does not; each as its stored summary holds it."""
    import html
    import json

    from meg_qc import summaries
    from meg_qc.outputs import path_for, scan, select
    from meg_qc.plotting.report_options import ReportOptions
    from meg_qc.report.build import subject_reports
    from meg_qc.report.pages_artifacts import NO_FD_THRESHOLD

    analysis = _fixture("subject_analysis").analysis(tmp_path / "ds", gqi_attempts=0, summaries=False)
    tables = sorted(select(scan(analysis), "head_motion"), key=lambda f: f.recording.stem)
    assert len(tables) > 1
    lacking = tables[0]
    pd.read_csv(lacking.path, sep="\t").drop(columns="fd_threshold_mm").to_csv(lacking.path, sep="\t", index=False)
    summaries.summarize(analysis)
    subject_reports("01", analysis, "ds", ReportOptions(), ["meg"])
    report = _fixture("explained_pages").read_report(path_for(analysis, "subject_report", subject="01", modality="meg"))
    said = html.unescape(report.card("head-num").html)
    assert said.count(NO_FD_THRESHOLD) == 1
    shares = {f.recording: json.loads(f.path.read_text())["recording_values"]["head_fd_percent"]
              for f in select(scan(analysis), "recording_summary") if f.recording.modality == "meg"}
    assert [rec for rec, share in shares.items() if share is None] == [lacking.recording]
    assert all(f"{share:.1f} %" in said for share in shares.values() if share is not None)


def _recordings(rows):
    """Dataset report recordings (meg_qc.report.dataset_reading.Recording) from rows of DatasetRecordings."""
    from meg_qc.report.dataset_reading import Recording
    out = {}
    for row in rows:
        r = out.setdefault(row["run_key"], Recording(row["run_key"], row.get("subject", "01"), "rest",
                                                     {"sub": row.get("subject", "01")}, {}, {}))
        r.rows[row.get("channel_type", "mag")] = row
    return list(out.values())


def test_runs_far_from_their_subjects_usual_position_stand_out():
    from meg_qc.report.dataset_reading import head_from_usual
    rows = pd.DataFrame({
        "run_key": ["a", "a", "b", "c", "d"], "subject": ["01", "01", "01", "01", "02"],
        "channel_type": ["mag", "grad", "mag", "mag", "mag"],
        "head_max_displacement": [1.0, 1.0, 2.0, 1.5, 0.5],
        "head_origin_x": [0.0, 0.0, 0.0, 10.0, 0.0], "head_origin_y": 0.0,
        "head_origin_z": [-60.0, -60.0, -60.0, -60.0, -50.0],
    })
    from_usual = head_from_usual(_recordings(rows.to_dict("records")))
    assert sorted(from_usual) == ["a", "b", "c", "d"]              # one value per recording
    assert from_usual["a"] == 0 and from_usual["c"] == 10
    assert np.isnan(from_usual["d"])                               # a subject's only recording


def test_the_dataset_report_says_how_far_a_plugin_agreed_with_the_recordings(tmp_path, found_file):
    from meg_qc.report.dataset_reading import plugin_agreements
    paths = {}
    for i, (prec, rec) in enumerate(((0.98, 0.95), (0.90, 0.85))):
        path = tmp_path / f"sub-0{i}_desc-ECGchannelmegnet_meg.tsv"
        pd.DataFrame({"MEGnet_ECG": [1.0, 2.0], "agreement_precision": [prec, None],
                      "agreement_recall": [rec, None]}).to_csv(path, sep="\t", index=False)
        paths[i] = found_file(path)
    rows = pd.DataFrame({
        "run_key": ["a", "a", "b"],
        "plugin_agreement": [summary_values.plugin_agreement({"ECGchannelmegnet": paths[0], "ECGs": paths[0]}),
                             summary_values.plugin_agreement({"ECGchannelmegnet": paths[0]}),
                             summary_values.plugin_agreement({"ECGchannelmegnet": paths[1]})],
    })
    assert rows.loc[0, "plugin_agreement"] == "megnet:ECG:0.9800:0.9500"
    ((source, kind, n, prec, rec, low),) = plugin_agreements(_recordings(rows.to_dict("records")))
    assert (source, kind, n) == ("megnet", "ECG", 2)        # one per recording
    assert prec == pytest.approx(0.94) and rec == pytest.approx(0.90) and low == pytest.approx(0.85)


def test_a_second_at_the_threshold_is_not_above_it_and_text_cells_are_no_numbers(tmp_path, found_file):
    """The share counts the seconds ABOVE the threshold (one at it is not); a cell of text in the threshold or the
    framewise displacement (as a table of another version may hold) is no number, never an error."""
    path = _motion_table(tmp_path / "sub-01_task-a_desc-HeadMotion_meg.tsv", displacement=[0, 1, 2], fd=[0, 1.0, 2.0])
    assert summary_values.head_motion_summary(found_file(path))["head_fd_percent"] == pytest.approx(50.0)
    df = pd.read_csv(path, sep="\t").astype({"fd_threshold_mm": object, "fd": object})
    df.loc[0, "fd_threshold_mm"], df.loc[1, "fd"] = "none given", "none given"
    df.to_csv(path, sep="\t", index=False)
    out = summary_values.head_motion_summary(found_file(path))
    assert np.isnan(out["head_fd_percent"]) and out["head_fd_mean"] == pytest.approx(2.0)
