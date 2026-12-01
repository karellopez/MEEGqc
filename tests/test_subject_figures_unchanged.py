"""3.1b: the subject report's figures built and put into its page faster,
every byte as before.

* A subject's report of one modality takes its recordings' entries as they
  are; it took a deep copy of each, which went through every figure's JSON
  and plotly's checks again (a third of a subject report's time).
* A stimulus channel's labels and hover texts are numpy arrays of objects;
  as lists, plotly checked them one element at a time."""

from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

from meg_qc.calculation.objects import QC_derivative
from meg_qc.plotting import lazy_figures as lf
from meg_qc.plotting import meg_qc_plots
from meg_qc.plotting import universal_plots as up


def _stimulus_table(path):
    rng = np.random.default_rng(4)
    n = 3000
    ids = np.zeros(n, dtype=int)
    ids[rng.choice(n, 400, replace=False)] = rng.choice([1, 2, 5], 400)
    pd.DataFrame({"time": np.arange(n) / 1000.0, "STI101": ids, "STI001": (np.arange(n) % 500 == 0).astype(int),
                  "STI301": np.arange(n) % 97}).to_csv(path, sep="\t", index=False)
    return path


def _std_table(path, n_channels=6, n_epochs=12):
    rng = np.random.default_rng(0)
    rows = []
    for c in range(n_channels):
        row = {"Name": f"MEG{c:04d}", "Type": "mag", "Lobe": "Left Frontal", "Lobe Color": "#1f77b4",
               "System": "TRIUX", "Sensor_location_0": 0.0, "Sensor_location_1": 0.0, "Sensor_location_2": 0.0,
               "Time series": np.nan, "STD all": 4e-13}
        row.update({f"STD epoch_{e}": float(rng.uniform(2e-13, 6e-13)) for e in range(n_epochs)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, sep="\t")
    return path


def test_a_stimulus_channel_s_figure_is_as_with_lists(tmp_path, found_file):
    table = found_file(_stimulus_table(tmp_path / "sub-01_task-rest_desc-stimulus_meg.tsv"))
    derivs = up.plot_stim_csv(table)
    assert [d.name for d in derivs] == ["Stimulus - STI101", "Stimulus - STI001", "Stimulus - STI301"]
    fig = derivs[0].content
    assert {type(tr.y) for tr in fig.data} == {np.ndarray} and len(fig.data) == 3
    before = go.Figure(layout=fig.layout)  # its traces as built with lists
    for tr in fig.data:
        props = tr.to_plotly_json()
        props.update(y=list(props["y"]), text=list(props["text"]))
        before.add_trace(go.Scatter(props))
    assert all(isinstance(tr.y, tuple) and isinstance(tr.text, tuple) for tr in before.data)
    data = [json.dumps(f.to_plotly_json()["data"], cls=PlotlyJSONEncoder) for f in (fig, before)]
    assert data[0] == data[1]
    lf.start_page()
    expected = meg_qc_plots._register_lazy_plotly_figure(before)
    expected_payload = lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"]
    lf.start_page()
    assert meg_qc_plots._register_lazy_plotly_figure(fig) == expected
    assert lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"] == expected_payload


def test_a_report_takes_its_recordings_entries_as_they_are(tmp_path, found_file):
    """The entries are not copied, and a figure block is the same from a
    figure as from the deep copy the report made of it before 3.1b."""
    std = found_file(_std_table(tmp_path / "sub-01_task-rest_desc-STDs_meg.tsv"), "std_per_channel")
    stim = found_file(_stimulus_table(tmp_path / "sub-01_task-rest_desc-stimulus_meg.tsv"))
    derivs = up.boxplot_epoched_xaxis_channels_csv(std, "mag", "stds") + up.plot_stim_csv(stim)
    derivs.append(QC_derivative(content=up.add_log_buttons(go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))),
                                name="log", content_type="plotly"))
    entries = {"STD": [{"run_label": "a", "derivatives": derivs}, {"run_label": "b", "derivatives": []}]}
    filtered = meg_qc_plots._filter_payload_by_runs(entries, {"a"})
    assert dict(filtered) == {"STD": [entries["STD"][0]]} and filtered["STD"][0] is entries["STD"][0]
    for deriv in derivs:
        lf.start_page()
        expected = meg_qc_plots._plot_block_from_derivative(copy.deepcopy(deriv))
        expected_payload = lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"]
        lf.start_page()
        assert meg_qc_plots._plot_block_from_derivative(deriv) == expected, deriv.name
        assert lf.LAZY_PLOT_PAYLOADS["lazy-payload-1"] == expected_payload, deriv.name
