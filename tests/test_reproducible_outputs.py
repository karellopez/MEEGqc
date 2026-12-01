"""Two runs of the same data write the same outputs, the dataset report
combines recordings channel by channel, and no output holds a native absolute
path (M1 1.14: findings F1, F3, F6 and decision D11)."""
import base64
import json
import os
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation import initial_meg_qc as imq
from meg_qc.calculation import meg_qc_pipeline as pipeline
from meg_qc.calculation.metrics import summary_report_GQI as gqi
from meg_qc import summaries
from meg_qc.calculation.objects import QC_channel
from meg_qc.outputs import Analysis, scan
from meg_qc.outputs.location import stored_path
from meg_qc.plotting import lazy_figures
from meg_qc.plotting import meg_qc_dataset_plots as dsp
from meg_qc.plotting import universal_plots as up
from meg_qc.plotting.meg_qc_plots import METRIC_ORDER, in_report_order
from meg_qc.summaries import amplitude_scale_unit, run_records

SETTINGS = Path(__file__).resolve().parents[1] / "meg_qc" / "settings" / "settings.ini"

# --------------------------------------------------------------------------- #
# F1: the dataset report averages per-channel values by channel NAME
# --------------------------------------------------------------------------- #
#: Where each channel sits; the same in every recording.
POSITIONS = {
    "MEG0111": (0.00, 0.10, 0.05), "MEG0121": (0.05, 0.08, 0.06), "MEG0131": (0.08, 0.02, 0.07),
    "MEG0141": (-0.05, 0.08, 0.06), "MEG0211": (-0.08, 0.02, 0.07),
    "MEG0112": (0.00, 0.11, 0.05), "MEG0122": (0.05, 0.09, 0.06), "MEG0132": (0.08, 0.03, 0.07),
}


def _std_table(root: Path, run_key: str, rows) -> Path:
    """A desc-STDs table of recording ``run_key``, in its calculation folder
    of the analysis folder ``root``: ``rows`` is a list of (name, type,
    [epoch values])."""
    records = []
    for name, ch_type, epochs in rows:
        x, y, z = POSITIONS[name]
        rec = {"Name": name, "Type": ch_type, "Lobe": "All", "Lobe Color": "#123456",
               "Sensor_location_0": x, "Sensor_location_1": y, "Sensor_location_2": z,
               "STD all": float(np.mean(epochs))}
        rec.update({f"STD epoch_{i}": v for i, v in enumerate(epochs)})
        records.append(rec)
    parts = run_key.split("_")
    folder = root.joinpath("calculation", parts[0], *[q for q in parts if q.startswith("ses-")], "meg")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run_key}_desc-STDs_meg.tsv"
    pd.DataFrame(records).to_csv(path, sep="\t", index=False)
    return path


def _records(tmp_path: Path, tables) -> dict:
    """The dataset report's records of an analysis holding ``tables``
    ({run key: rows}), found as the report finds them (one scan)."""
    root = tmp_path / "MEEGqc"
    for run_key, rows in tables.items():
        _std_table(root, run_key, rows)
    return run_records(scan(Analysis(root=root, source=root, dataset=tmp_path)))


def _accumulators(tmp_path: Path, n_jobs: int = 1) -> dict:
    """What the dataset report draws of the analysis in ``tmp_path``, per
    channel type: read from its summaries, made first as a report makes them."""
    root = tmp_path / "MEEGqc"
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    summaries.prepare(analysis, n_jobs=n_jobs, log=lambda line: None)
    return dsp.accumulators_of(analysis)[0]


#: Recording A lists its channels in one order; recording B in another, and
#: B has a channel A lacks (MEG0211).
A_ROWS = [("MEG0111", "mag", [1.0, 3.0]), ("MEG0121", "mag", [10.0, 30.0]),
          ("MEG0131", "mag", [100.0, 300.0]), ("MEG0141", "mag", [1000.0, 3000.0])]
B_ROWS = [("MEG0141", "mag", [5000.0, 7000.0]), ("MEG0211", "mag", [8.0, 8.0]),
          ("MEG0131", "mag", [500.0, 700.0]), ("MEG0121", "mag", [50.0, 70.0]),
          ("MEG0111", "mag", [5.0, 7.0])]


@pytest.fixture
def two_recordings(tmp_path):
    records = _records(tmp_path, {"sub-01_task-rest": A_ROWS, "sub-02_task-rest": B_ROWS})
    assert sorted(records) == ["sub-01_task-rest_meg", "sub-02_task-rest_meg"]
    return records


def _median_per_channel(rows):
    scale, _ = amplitude_scale_unit("mag")
    return {name: float(np.median(np.asarray(epochs) * scale)) for name, _, epochs in rows}


def _by_name(payload):
    return dict(zip(payload.layout.names, payload.values))


def test_the_dataset_topography_averages_each_channel_by_its_name(two_recordings, tmp_path):
    acc = _accumulators(tmp_path)["mag"]
    (cond,) = acc.std_topomap_by_condition
    payload = acc.std_topomap_by_condition[cond]
    a, b = _median_per_channel(A_ROWS), _median_per_channel(B_ROWS)
    values = _by_name(payload)
    for name in a:
        assert values[name] == pytest.approx((a[name] + b[name]) / 2, rel=1e-12), name
    # A channel in one recording only: its own value, and the payload says
    # it is the mean of one recording; never another channel's value.
    assert values["MEG0211"] == pytest.approx(b["MEG0211"], rel=1e-12)
    recordings = dict(zip(payload.layout.names, payload.recordings))
    assert recordings == {"MEG0111": 2, "MEG0121": 2, "MEG0131": 2, "MEG0141": 2, "MEG0211": 1}
    # Each channel keeps its own position.
    for name, x, y in zip(payload.layout.names, payload.layout.x, payload.layout.y):
        assert (x, y) == POSITIONS[name][:2], name


def test_a_channel_missing_from_some_recordings_is_said_in_the_figure(two_recordings, tmp_path):
    acc = _accumulators(tmp_path)["mag"]
    payload = next(iter(acc.std_topomap_by_condition.values()))
    fig = dsp.plot_topomap_if_available(payload, title="t", color_title="c")
    hover = " ".join(str(t.text) for t in fig.data if getattr(t, "text", None) is not None)
    assert "MEG0211 (mean of 1 of 2 recordings)" in hover
    assert "MEG0111 (mean" not in hover
    assert "1 channel(s) are missing from some recordings" in dsp._coverage_sentence(payload)


def _decoded(obj):
    """A figure's JSON with plotly's typed arrays ({dtype, bdata}) as lists."""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            arr = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=np.dtype(obj["dtype"]))
            if obj.get("shape"):
                arr = arr.reshape([int(n) for n in str(obj["shape"]).split(",")])
            return arr.tolist()
        return {k: _decoded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decoded(v) for v in obj]
    return obj


def _heatmap_rows_shown(acc) -> dict:
    """What the dataset report's channel-by-epoch map shows: the values of
    each row, by the channel name the row is labeled with."""
    lazy_figures.start_page()
    dsp._build_global_qa_section(acc, "MAG", "fT", False)
    for payload_json in lazy_figures.LAZY_PLOT_PAYLOADS.values():
        figure = _decoded(json.loads(payload_json.replace("<\\/", "</")))["figure"]
        for trace in figure["data"]:
            if trace.get("type") == "heatmap":
                return {row[0]: values for row, values in zip(trace["customdata"], trace["z"])}
    raise AssertionError("the report shows no channel-by-epoch map")


def test_the_channel_by_epoch_map_labels_and_combines_rows_by_channel(two_recordings, tmp_path):
    acc = _accumulators(tmp_path)["mag"]
    shown = _heatmap_rows_shown(acc)
    scale, _ = amplitude_scale_unit("mag")
    a = {n: np.asarray(e) * scale for n, _, e in A_ROWS}
    b = {n: np.asarray(e) * scale for n, _, e in B_ROWS}
    assert sorted(shown) == sorted(b)
    for name, values in shown.items():
        # The default view is the median over recordings: of two, their mean.
        expected = (a[name] + b[name]) / 2 if name in a else b[name]
        np.testing.assert_allclose(values, expected, rtol=1e-12, err_msg=name)


def _same(a, b, where="") -> None:
    """``a`` and ``b`` hold the same values, bit for bit (arrays, NaN
    included), in the same order."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=where)
    elif hasattr(a, "__dataclass_fields__"):
        assert type(a) is type(b), where
        for name in a.__dataclass_fields__:
            _same(getattr(a, name), getattr(b, name), f"{where}.{name}")
    elif isinstance(a, dict):
        assert list(a) == list(b), where
        for key in a:
            _same(a[key], b[key], f"{where}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{i}]")
    elif isinstance(a, float) and np.isnan(a):
        assert isinstance(b, float) and np.isnan(b), where
    else:
        assert a == b, where


def test_one_and_three_jobs_give_the_same_report(tmp_path):
    """Recordings are added in ONE order whatever the number of jobs (1.14
    finding (e)): with subjects whose labels are prefixes of each other, in
    another channel order each, with values whose sums depend on the order
    they are taken in. The jobs make the summaries a report needs (outputs
    of an earlier version): the same files, the same report."""
    rng = np.random.default_rng(3)
    names = ["MEG0111", "MEG0121", "MEG0131", "MEG0141", "MEG0211"]
    tables = {}
    for sub in ("1", "10", "2", "100"):
        for task in ("rest", "task"):
            order = rng.permutation(names)[: int(rng.integers(3, 6))]
            tables[f"sub-{sub}_task-{task}"] = [
                (str(name), "mag", list(rng.lognormal(0.0, 1.0, 4) * 1e-13)) for name in order]
    _records(tmp_path, tables)
    one = _accumulators(tmp_path, n_jobs=1)
    files = {p: p.read_bytes() for p in sorted((tmp_path / "MEEGqc").rglob("*Summary*"))}
    root = tmp_path / "MEEGqc"
    summaries.summarize(Analysis(root=root, source=root, dataset=tmp_path), rebuild=True, n_jobs=3,
                        log=lambda line: None)
    assert {p: p.read_bytes() for p in sorted(root.rglob("*Summary*"))} == files
    three = dsp.accumulators_of(Analysis(root=root, source=root, dataset=tmp_path))[0]
    _same(one, three, "accumulators")

    def payloads(acc):
        """The figures of the global QA section (topographies, channel by
        epoch maps: what the merge of 1.2.0 combined differently), of the MAG
        and the combined tab. The rest of a report is drawn from the same
        accumulators, compared in full above."""
        lazy_figures.start_page()
        dsp._build_global_qa_section(acc["mag"], "MAG", "fT", False)
        dsp._build_global_qa_section(dsp._combine_accumulators(acc), "Combined (mag+grad)", "fT", True)
        return dict(lazy_figures.LAZY_PLOT_PAYLOADS)

    first, second = payloads(one), payloads(three)
    assert first and first == second
    # The one order: by run key, so sub-10 and sub-100 come before sub-1_.
    rows = [row.run_key for row in one["mag"].run_rows]
    assert rows == sorted(f"{key}" for key in tables)


def test_a_table_at_the_top_of_the_calculation_folder_is_no_recording(tmp_path):
    """The trap the design found for 2.3: a dataset-level table in
    ``calculation/`` named like a recording's (``task-Z_desc-..._meg.tsv``)
    was taken for a recording with run key ``task-Z``."""
    records = _records(tmp_path, {"sub-01_task-rest": A_ROWS})
    root = tmp_path / "MEEGqc"
    for name in ("task-rest_desc-STDs_meg.tsv", "task-rest_desc-DatasetMatrix_meg.tsv",
                 "sub-01_task-rest_desc-STDs_meg.tsv"):
        (root / "calculation" / name).write_text("Name\tType\nMEG0111\tmag\n")
    inventory = scan(Analysis(root=root, source=root, dataset=tmp_path))
    assert "calculation/task-rest_desc-STDs_meg.tsv" in inventory.unknown
    found = run_records(inventory)
    assert sorted(found) == sorted(records) == ["sub-01_task-rest_meg"]
    assert found["sub-01_task-rest_meg"].found["STDs"].relpath == \
        "calculation/sub-01/meg/sub-01_task-rest_desc-STDs_meg.tsv"


def test_mag_and_grad_of_one_recording_are_stacked_together(tmp_path, report_reference):
    """The combined view puts every recording's GRAD rows at the same rows,
    also for a recording without MAG channels: the MAG rows hold the MAG
    recordings' values, the GRAD rows every recording's, by channel name;
    the same maps as stacking each recording's MAG and GRAD first (the
    report before 2.3b)."""
    records = _records(tmp_path, {
        "sub-01_task-rest": [("MEG0111", "mag", [1.0, 1.0]), ("MEG0121", "mag", [2.0, 2.0]),
                             ("MEG0112", "grad", [3.0, 3.0]), ("MEG0122", "grad", [4.0, 4.0])],
        "sub-02_task-rest": [("MEG0122", "grad", [40.0, 40.0]), ("MEG0112", "grad", [30.0, 30.0])]})
    combined = dsp._combine_accumulators(_accumulators(tmp_path))
    (cond,) = combined.std_channels_by_condition
    names = combined.std_channels_by_condition[cond]
    assert names == ["mag_MEG0111", "mag_MEG0121", "grad_MEG0112", "grad_MEG0122"]
    median = combined.std_heatmap_variants_by_condition[cond]["Median"]
    mag_scale, _ = amplitude_scale_unit("mag")
    grad_scale, _ = amplitude_scale_unit("grad")
    np.testing.assert_allclose(median[:2, 0], [1.0 * mag_scale, 2.0 * mag_scale])
    np.testing.assert_allclose(median[2:4, 0], [16.5 * grad_scale, 22.0 * grad_scale])
    assert combined.std_epochs_by_condition[cond] == {"sub-01_task-rest": 2, "sub-02_task-rest": 2}
    R = report_reference
    old = R._combine_accumulators(R.accumulators_from_tables(records))
    variants = R._heatmap_variants_by_condition_from_acc(
        old.std_heatmap_runs_by_condition, old.std_heatmap_by_condition, old.std_heatmap_sum_by_condition,
        old.std_heatmap_count_by_condition, old.std_heatmap_upper_by_condition)[cond]
    for label, matrix in variants.items():
        np.testing.assert_array_equal(combined.std_heatmap_variants_by_condition[cond][label], matrix, label)


# --------------------------------------------------------------------------- #
# F3: rows, metrics and figures in a fixed order
# --------------------------------------------------------------------------- #
_LOBE_SCRIPT = textwrap.dedent("""
    import json
    from meg_qc.calculation.initial_meg_qc import sort_channels_by_lobe
    from meg_qc.calculation.objects import QC_channel
    lobes = ["Right Frontal", "Left Frontal", "Right Temporal", "Left Temporal",
             "Right Parietal", "Left Parietal", "Right Occipital", "Left Occipital",
             "Right Central", "Left Central"]
    chans = [QC_channel(name=f"MEG{i:04d}", type="mag", lobe=lobe) for i, lobe in enumerate(lobes)]
    out = sort_channels_by_lobe({"mag": chans})
    print(json.dumps([[lobe, [ch.name for ch in chs]] for lobe, chs in out["mag"].items()]))
""")


def test_the_tables_rows_come_in_the_same_order_whatever_the_hash_seed():
    """The rows of every per-channel table follow the lobes; their order came
    from a set, so from string hashing, and changed with every run."""
    orders = set()
    for seed in ("0", "1", "2", "3", "4", "5"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", _LOBE_SCRIPT], env=env, check=True,
                             capture_output=True, text=True).stdout.strip().splitlines()[-1]
        orders.add(out)
    assert len(orders) == 1, f"{len(orders)} different row orders"
    lobes = [lobe for lobe, _ in json.loads(orders.pop())]
    # By the region (second word), ties in the order the lobes first appear.
    assert lobes == ["Right Central", "Left Central", "Right Frontal", "Left Frontal",
                     "Right Occipital", "Left Occipital", "Right Parietal", "Left Parietal",
                     "Right Temporal", "Left Temporal"]


def test_other_systems_color_each_channel_the_same_way_every_time():
    def colors(seed):
        random.seed(seed)
        chans = {"mag": [QC_channel(name=f"CH{i:03d}", type="mag") for i in range(12)]}
        out, _ = imq.assign_channels_properties(chans, "KIT")
        return [(ch.name, ch.lobe_color) for ch in out["mag"]]
    first = colors(1)
    assert first == colors(2)
    assert len({color for _, color in first}) > 1, "channels still get different colors"


def test_the_report_lists_its_metrics_in_its_own_order():
    shuffled = ["SimpleMetrics", "EOGs", "STDs", "RawInfo", "PSDs", "STDs", "Head", "ReportStrings"]
    assert in_report_order(shuffled) == ["STDs", "PSDs", "EOGs", "Head",
                                         "RawInfo", "ReportStrings", "SimpleMetrics"]
    assert in_report_order(reversed(METRIC_ORDER)) == list(METRIC_ORDER)


def _channel_table(tmp_path: Path) -> Path:
    rows = []
    for i in range(30):
        lobe = ["Left Frontal", "Right Frontal", "Left Temporal"][i % 3]
        row = {"Name": f"MEG{i:04d}", "Type": "mag", "Lobe": lobe, "Lobe Color": f"#{i:02d}{i:02d}aa",
               "STD all": 1e-12 * (i + 1)}
        row.update({f"STD epoch_{e}": 1e-12 * (i + 1 + e) for e in range(3)})
        row.update({f"PSD_Hz_{f}": 1e-24 * (i + f) for f in (1.0, 2.0, 3.0)})
        rows.append(row)
    path = tmp_path / "sub-01_task-rest_desc-STDs_meg.tsv"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path


def test_the_same_figure_is_drawn_the_same_way_twice(tmp_path, found_file):
    """The dots' jitter and the traces' shuffle come from a generator seeded
    by the figure, not from the global one."""
    path = found_file(_channel_table(tmp_path))

    def dots(seed):
        random.seed(seed)
        (deriv,) = up.boxplot_all_time_csv(path, ch_type="mag", what_data="stds")
        return [(t.name, tuple(t.y)) for t in deriv.content.data if t.type == "scatter"]

    def traces(seed):
        random.seed(seed)
        fig = up.plot_ch_df_as_lines_by_lobe_csv(path, "psd", [1.0, 2.0, 3.0], "mag")
        return [t.name for t in fig.data]

    assert dots(1) == dots(2)
    assert len({y for _, y in dots(1)}) > 1, "the dots are still spread around the box"
    assert traces(1) == traces(2)
    assert traces(1) != sorted(traces(1)), "the traces are still mixed"


def test_lines_by_lobe_of_a_metric_it_does_not_know_name_it_and_draw_nothing(tmp_path, found_file, capsys):
    """M3.1c item 6: an unknown metric printed "No proper column in df! Check
    the metric!" and went on with no column prefix (an UnboundLocalError on
    the first channel of the type). It says which metric, and gives what it
    gives when it has nothing to draw: None, which its callers handle."""
    path = found_file(_channel_table(tmp_path))
    assert up.plot_ch_df_as_lines_by_lobe_csv(path, "std", [1.0, 2.0, 3.0], "mag") is None
    assert capsys.readouterr().out == ("___MEGqc___: No lines by lobe of the metric 'std': it knows psd, ecg, eog, "
                                       "smoothed_ecg and smoothed_eog.\n")
    assert up.plot_ch_df_as_lines_by_lobe_csv(path, "psd", [1.0, 2.0, 3.0], "grad") is None  # nothing to draw


def test_the_noise_pie_has_no_slice_for_a_rounding_remainder(tmp_path, found_file, monkeypatch):
    """The noise pie's parts add up to 100 % by construction (the main signal
    is the rest), but in their last digits the sum can land just above: from
    Python 3.12 on, sum() adds floats with compensation, and these numbers of
    ds_meg_example_2's sub-CC321025 (magnetometers, as pandas 3.1 reads them)
    left 1.4e-14 %, drawn as a slice "other frequencies: 0 fT/√Hz". Given in
    memory, whatever a parser makes of them; before 3.12 the rest is 0."""
    table = pd.DataFrame({
        "noisy_freqs_mag": [15.0, 20.0, 50.0, 100.0],
        "noise_ampl_mag": [6.557651272715852e-13, 3.0785838329846617e-13, 4.054644487448699e-12,
                           4.329374679628363e-13],
        "noise_ampl_relative_to_signal_mag": [0.05447617567144697, 0.025574625232471702,
                                              0.33683024027601466, 0.03596528174290561],
        "total_amplitude_mag": [1.2037649838465012e-11, None, None, None]})
    rel = table["noise_ampl_relative_to_signal_mag"].tolist()
    if sys.version_info >= (3, 12):
        assert 100 - sum(rel + [1 - sum(rel)]) * 100 > 0, "the numbers no longer leave a remainder"
    path = tmp_path / "sub-01_task-rest_desc-PSDnoiseMag_meg.tsv"
    path.write_text("")
    monkeypatch.setattr(up, "read", lambda found: table.copy())
    (derivative,) = up.plot_pie_chart_freq_csv(found_file(path), "mag", "noise")
    names = [label.split(":")[0] for label in derivative.content.data[0].labels]
    assert names == ["15.0 Hz noise", "20.0 Hz noise", "50.0 Hz noise", "100.0 Hz noise", "Main signal"]


def test_the_recordings_info_table_is_the_same_html_every_time(tmp_path, found_file):
    """MNE gives the sections of its Info table random ids; the subject report
    replaces them by ids derived from the recording, the same in every run."""
    from meg_qc.plotting import meg_qc_plots
    info = mne.create_info(["MEG0111", "MEG0112"], 1000.0, ["mag", "grad"])
    path = tmp_path / "sub-01_task-rest_desc-RawInfo_meg.fif"
    mne.io.write_info(path, info)
    first = meg_qc_plots._safe_load_raw_info_html(found_file(path))
    assert first and first == meg_qc_plots._safe_load_raw_info_html(found_file(path))
    ids = set(meg_qc_plots._UUID.findall(first))
    assert ids, "MNE's table still names its sections"
    other = meg_qc_plots.stable_element_ids(info._repr_html_(), "sub-02_task-rest_desc-RawInfo_meg.fif")
    assert not ids & set(meg_qc_plots._UUID.findall(other)), "two recordings on one page keep apart"


# --------------------------------------------------------------------------- #
# F6: paths written into outputs are relative and POSIX
# --------------------------------------------------------------------------- #
def test_a_stored_path_is_relative_to_its_root_and_posix(tmp_path):
    ds = tmp_path / "ds"
    (ds / "sub-01" / "meg").mkdir(parents=True)
    events = ds / "sub-01" / "meg" / "sub-01_task-rest_events.tsv"
    events.write_text("onset\n")
    assert stored_path(events, ds) == "sub-01/meg/sub-01_task-rest_events.tsv"
    assert stored_path(str(events), str(ds)) == "sub-01/meg/sub-01_task-rest_events.tsv"
    # Outside the root, or no root: the file name, never the absolute path.
    assert stored_path(tmp_path / "elsewhere" / "my.ini", ds) == "my.ini"
    assert stored_path(events, None) == "sub-01_task-rest_events.tsv"


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need a privilege on Windows")
def test_a_root_given_through_a_link_still_contains_its_files(tmp_path):
    ds = tmp_path / "ds"
    (ds / "sub-01").mkdir(parents=True)
    link = tmp_path / "through-a-link"
    link.symlink_to(ds, target_is_directory=True)
    assert link.resolve() != link
    assert stored_path(ds / "sub-01" / "x_events.tsv", link) == "sub-01/x_events.tsv"
    assert stored_path(link / "sub-01" / "x_events.tsv", ds) == "sub-01/x_events.tsv"



@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links need a privilege on Windows")
def test_a_file_that_is_a_link_keeps_its_place_in_the_dataset(tmp_path):
    """DataLad and git-annex datasets (OpenNeuro's) store every file as a link
    into .git/annex/objects; the stored path names the file where the dataset
    has it, not where its content is kept."""
    ds = tmp_path / "ds"
    content = ds / ".git" / "annex" / "objects" / "ab" / "KEY"
    content.parent.mkdir(parents=True)
    content.write_text("onset\tduration\n")
    events = ds / "sub-01" / "meg" / "sub-01_task-x_events.tsv"
    events.parent.mkdir(parents=True)
    events.symlink_to(Path("../../.git/annex/objects/ab/KEY"))
    assert events.resolve() == content.resolve()
    assert stored_path(events, ds) == "sub-01/meg/sub-01_task-x_events.tsv"

def _events_dataset(tmp_path):
    ds = tmp_path / "ds"
    meg = ds / "sub-01" / "meg"
    meg.mkdir(parents=True)
    (meg / "sub-01_task-rest_events.tsv").write_text(
        "onset\tduration\tvalue\ttrial_type\n1.0\t0\t2\tstandard\n2.5\t0\t3\tdeviant\n")
    raw = mne.io.RawArray(np.zeros((1, 500)), mne.create_info(["MEG0111"], 100.0, "mag"), verbose=False)
    return ds, meg / "sub-01_task-rest_meg.fif", raw


def test_the_event_summary_names_the_events_table_inside_the_dataset(tmp_path):
    ds, recording, raw = _events_dataset(tmp_path)
    info = imq.bids_events_info(str(recording), raw, str(ds))
    assert info["tsv_path"] == "sub-01/meg/sub-01_task-rest_events.tsv"
    assert info["total_events"] == 2 and info["event_ids"] == [2, 3]
    assert info["id_to_trial_type"] == {2: "standard", 3: "deviant"}
    assert imq.bids_events_info(str(recording), raw)["tsv_path"] == "sub-01_task-rest_events.tsv"


def _event_summary(folder: Path, tsv_path: str) -> Path:
    data = {"event_summary": {"source": "bids_tsv", "count_after_merge": {"2": 1, "3": 1}},
            "epoch_onset_times_s": [1.0, 2.5], "sfreq": 100.0,
            "stim_channel_event_counts": {"STI101": {"2": 1}},
            "bids_events_info": {"tsv_path": tsv_path, "total_events": 2, "id_counts": {"2": 1, "3": 1},
                                 "id_to_trial_type": {"2": "standard", "3": "deviant"},
                                 "event_onsets_s": [1.0, 2.5], "event_ids": [2, 3]}}
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "sub-01_task-rest_desc-EventSummary_meg.json"
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("tsv_path", [
    "/Users/someone/data/ds/sub-01/meg/sub-01_task-rest_events.tsv",  # 1.2.0, macOS
    "C:\\Users\\someone\\ds\\sub-01\\meg\\sub-01_task-rest_events.tsv",  # 1.2.0, Windows
    "sub-01/meg/sub-01_task-rest_events.tsv",  # 1.14 on
])
def test_every_reader_of_the_event_summary_reads_both_forms(tmp_path, tsv_path, found_file):
    from meg_qc.miscellaneous.GUI.qc_viewer.annotation_manager import AnnotationManager
    path = _event_summary(tmp_path / "calc", tsv_path)
    found = AnnotationManager().load([found_file(path)])
    assert found.bids_event_onsets == [1.0, 2.5] and found.bids_event_ids == [2, 3]
    derivs = up.plot_stim_events_comparison_table(found_file(path))
    assert any("BIDS events.tsv summary" in str(d.content.layout.title.text) for d in derivs)


def test_the_manifest_names_the_settings_snapshot_and_the_given_file(tmp_path):
    root = tmp_path / "MEEGqc"
    (root / "config").mkdir(parents=True)
    users = tmp_path / "home" / "my settings.ini"
    users.parent.mkdir()
    users.write_text("[DEFAULT]\n")
    stamp = "Date20261125Time101010"
    (root / "config" / f"desc-UsedSettings{stamp}_settings.ini").write_text("[DEFAULT]\n")
    common = dict(analysis_mode="non-profile", existing_config_policy="provided",
                  processed_subjects_policy="skip")
    analysis = Analysis(root=root, source=root, dataset=tmp_path)
    pipeline._write_profile_manifest(analysis, config_file_path=str(users), settings_stamp=stamp, **common)
    manifest = json.loads((root / "profile_manifest.json").read_text())
    assert manifest["config_file_path"] == f"config/desc-UsedSettings{stamp}_settings.ini"
    assert manifest["config_file_name"] == "my settings.ini"
    assert manifest["config_sha1"]
    # No snapshot on disk: the given file by name only, never its absolute path.
    pipeline._write_profile_manifest(analysis, config_file_path=str(users), settings_stamp=None, **common)
    manifest = json.loads((root / "profile_manifest.json").read_text())
    assert manifest["config_file_path"] == "my settings.ini"


@pytest.mark.parametrize("config_file_path", [
    "/Users/someone/settings.ini",  # 1.2.0
    "config/desc-UsedSettingsDate20261125Time101010_settings.ini",  # 1.14 on
])
def test_the_manifest_is_read_in_both_forms(tmp_path, config_file_path):
    from meg_qc import derivative_description as dd
    raw = tmp_path / "ds"
    raw.mkdir()
    (raw / "dataset_description.json").write_text(json.dumps({"Name": "Study", "BIDSVersion": "1.9.0"}))
    root = tmp_path / "MEEGqc"
    root.mkdir()
    (root / "profile_manifest.json").write_text(json.dumps({
        "analysis_mode": "non-profile", "timestamp": "2026-01-01T10:00:00",
        "config_file_path": config_file_path, "meg_qc_version": "1.2.0"}))
    from meg_qc.outputs import Analysis
    dd.write_description(Analysis(root=root, source=root, dataset=raw), "calculation")
    versions = [e["Version"] for e in json.loads((root / "dataset_description.json").read_text())["GeneratedBy"]]
    assert versions[0] == "1.2.0"


# --------------------------------------------------------------------------- #
# D11: the GQI table's rows in recording order
# --------------------------------------------------------------------------- #
def _simple_metrics(folder: Path, name: str):
    chans = {f"MEG{i:04d}": [0.1 * i, 0.0] for i in range(4)}
    data = {
        "STD": {"STD_all_time_series": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PTP_MANUAL": {"ptp_manual_all": {"mag": {"percent_of_noisy_ch": 10.0, "percent_of_flat_ch": 0.0}}},
        "PSD": {"PSD_global": {"mag": {"details": {"50.0": {
            "percent_of_this_noise_ampl_relative_to_all_signal_global": 5.0}}}}},
        "ECG": {"all_channels_ranked_by_ECG_contamination_level": {"mag": chans}, "description": "ECG"},
        "EOG": {"all_channels_ranked_by_EOG_contamination_level": {"mag": chans}, "description": "EOG"},
        "MUSCLE": {},
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_desc-SimpleMetrics_meg.json").write_text(json.dumps(data))


@pytest.mark.parametrize("reverse", [False, True], ids=["listed in order", "listed backwards"])
def test_the_gqi_table_lists_the_recordings_in_order(tmp_path, monkeypatch, reverse):
    raw = tmp_path / "ds"
    raw.mkdir()
    (raw / "dataset_description.json").write_text(json.dumps({"Name": "Study", "BIDSVersion": "1.9.0"}))
    calc = tmp_path / "MEEGqc" / "calculation"
    names = ["sub-02_task-rest", "sub-01_ses-2_task-rest", "sub-01_ses-1_task-rest", "sub-03_task-a"]
    for name in names:
        sub = name.split("_")[0]
        ses = [p for p in name.split("_") if p.startswith("ses-")]
        _simple_metrics(calc.joinpath(sub, *ses, "meg"), name)
    # Whatever order the file system lists them in.
    real_scandir = os.scandir
    monkeypatch.setattr(os, "scandir", lambda path: sorted(real_scandir(path), key=lambda e: e.name,
                                                            reverse=reverse))
    root = tmp_path / "MEEGqc"
    gqi.generate_gqi_summary(Analysis(root=root, source=root, dataset=raw), str(SETTINGS))
    table = pd.read_csv(tmp_path / "MEEGqc" / "summary_reports" / "group_metrics" / "meg"
                        / "desc-GlobalQualityIndexAttempt1_meg.tsv", sep="\t", dtype=str,
                        keep_default_na=False)
    got = list(zip(table["subject"], table["session"], table["task"]))
    assert got == sorted(got) == [("sub-01", "1", "rest"), ("sub-01", "2", "rest"),
                                  ("sub-02", "", "rest"), ("sub-03", "", "a")]
