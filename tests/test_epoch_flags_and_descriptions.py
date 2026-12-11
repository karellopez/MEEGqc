"""The tables of flagged epochs and the descriptions of what MEEGqc's tables
and reports hold (MEEGQC_NEXT_ROUND_PLAN M3.0b items 1 to 5), without data:
small synthetic channels x epochs tables through the function both the STD
and the peak-to-peak metric call."""
from __future__ import annotations

import ast
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.metrics.STD_meg_qc import get_noisy_flat_std_ptp_epochs, make_dict_local_std_ptp
from meg_qc.outputs import columns

REPO = Path(__file__).resolve().parents[1]
#: Six channels x five epochs; MEG0 far above its mean in epoch 2.
_VALUES = np.random.default_rng(0).random((6, 5))
_VALUES[0, 2] = 5.0


def _tables(metric: str):
    df = pd.DataFrame(_VALUES, index=[f"MEG{i}" for i in range(6)])
    ratio, noisy, flat = get_noisy_flat_std_ptp_epochs(df, "mag", metric, 1.2, 0.5, 70.0)
    return ratio.content, noisy.content, flat.content


# --------------------------------------------------------------------------- #
# Item 1: the mean column of the tables of flagged epochs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("metric", ["std", "ptp"])
def test_the_mean_of_a_flag_table_is_the_share_of_flagged_epochs(metric):
    """It was the channel's mean STD (or PtP) cast to bool with the flags,
    so True (1.0 with pandas 2) for every channel. Both metrics make these
    tables with one function."""
    ratio, noisy, flat = _tables(metric)
    for table in (noisy, flat):
        flags = table.iloc[:6, :5].to_numpy(dtype=float)
        assert table["mean"].dtype == float
        np.testing.assert_array_equal(table["mean"].to_numpy()[:6], flags.mean(axis=1))
        assert table["mean"].iloc[6:].isna().all(), "empty in the summary rows"
        assert list(table.columns) == [0, 1, 2, 3, 4, "mean"]
    assert noisy.loc["MEG0", "mean"] == 0.2 and noisy["mean"].min() < 1.0 and flat["mean"].min() == 0.0
    # The ratio table's mean is the channel's mean, as before.
    np.testing.assert_allclose(ratio["mean"].to_numpy(), _VALUES.mean(axis=1))
    # As a table file: a number per channel, empty in the summary rows.
    text = io.StringIO()
    noisy.to_csv(text, sep="\t")
    lines = text.getvalue().splitlines()
    assert lines[1].split("\t")[-1] == "0.2" and lines[-1].split("\t")[-1] == ""


def test_what_the_simple_metrics_and_the_summaries_take_from_a_flag_table_is_unchanged():
    """The flags, the summary rows and the epochs' verdicts (the GQI's
    input, through the simple metrics) do not depend on the mean column."""
    _ratio, noisy, flat = _tables("std")
    assert noisy.loc["noisy < 70.0 perc"].iloc[:5].tolist() == [False] * 5
    assert noisy.loc["number noisy channels"].iloc[:5].tolist() == [2, 2, 4, 1, 3]
    params = {"allow_percent_noisy_flat_epochs": 70.0, "noisy_channel_multiplier": 1.2, "flat_multiplier": 0.5}
    local = make_dict_local_std_ptp(params, noisy, flat, 70.0)
    assert [e["epoch"] for e in local["details"]] == [0, 1, 2, 3, 4]
    assert local["total_num_noisy_ep"] == 0 and local["total_num_flat_ep"] == 0


def test_the_flag_tables_are_made_without_a_pandas_warning():
    """M3.0c (b): the three summary rows were set into the boolean flag
    tables (``.loc[<row>] = np.nan``), which pandas deprecates (pandas 3's
    Pandas4Warning, an error in pandas 4). The tables are objects from the
    start and hold what they held: a flag per channel and epoch, then the
    count, the percent and the epoch's verdict."""
    df = pd.DataFrame(_VALUES, index=[f"MEG{i}" for i in range(6)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _ratio, noisy, flat = get_noisy_flat_std_ptp_epochs(df, "mag", "std", 1.2, 0.5, 70.0)
    text = io.StringIO()
    noisy.content.to_csv(text, sep="\t")
    assert text.getvalue().splitlines() == _NOISY_TABLE
    for table in (noisy.content, flat.content):
        assert [str(table[c].dtype) for c in table.columns] == ["object"] * 5 + ["float64"]
        assert {type(v) for v in table.iloc[:6, :5].to_numpy().ravel()} <= {bool, np.bool_}


#: The table of noisy epochs of _VALUES, as the function wrote it before M3.0c.
_NOISY_TABLE = [
    '\t0\t1\t2\t3\t4\tmean',
    'MEG0\tFalse\tFalse\tTrue\tFalse\tFalse\t0.2',
    'MEG1\tTrue\tFalse\tFalse\tFalse\tTrue\t0.4',
    'MEG2\tTrue\tFalse\tTrue\tFalse\tTrue\t0.6',
    'MEG3\tFalse\tTrue\tFalse\tFalse\tFalse\t0.2',
    'MEG4\tFalse\tFalse\tTrue\tTrue\tTrue\t0.6',
    'MEG5\tFalse\tTrue\tTrue\tFalse\tFalse\t0.4',
    'number noisy channels\t2\t2\t4\t1\t3\t',
    '% noisy channels\t33.3\t33.3\t66.7\t16.7\t50.0\t',
    'noisy < 70.0 perc\tFalse\tFalse\tFalse\tFalse\tFalse\t',
]


# --------------------------------------------------------------------------- #
# Items 1, 2, 4, 5: the column descriptions say what the columns hold
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind, adjective", [("std_noisy_epochs", "noisy"), ("std_flat_epochs", "flat"),
                                             ("ptp_noisy_epochs", "noisy"), ("ptp_flat_epochs", "flat")])
def test_a_flag_table_s_description_says_what_its_mean_and_summary_rows_hold(kind, adjective):
    """Item 1: the mean described as the share of flagged epochs (it said
    "True for every channel"); item 2: the row ``noisy < <N> perc`` holds
    True when MORE than N percent of the channels are flagged, the opposite
    of what its name suggests (row name and values kept)."""
    mean = columns.description(kind, "mean")
    assert mean.startswith(f"Share of the epochs (0 to 1) in which the channel is {adjective}")
    rows = columns.description(kind, "")
    assert f"{adjective} < <N> perc" in rows and "True when MORE than N percent" in rows
    assert f"epoch_too_{adjective}" in rows and "less-than sign" in rows
    assert "when more than the allowed percent of channels were" in columns.description(kind, "3")


def test_the_muscle_total_is_described_as_the_samples_it_counts():
    """Item 4: the GQI table's Muscle_events_total is the number of scored
    samples (value kept: GQI 1's input)."""
    text = columns.description("gqi_table", "Muscle_events_total")
    assert text.startswith("Number of samples the muscle z-score was computed at")
    assert "not a number of events" in text and "GQI_muscle_pct" in text


@pytest.mark.parametrize("column, where", [("Time series", "the recording itself"),
                                           ("Muscle", "Muscle table (desc-Muscle)"),
                                           ("Head", "Head and HeadMotion tables")])
@pytest.mark.parametrize("kind", ["channel_table", "std_per_channel", "ptp_per_channel", "psd_per_channel"])
def test_the_columns_no_metric_fills_say_so_and_where_the_value_is(kind, column, where):
    """Item 5: kept (the output contract), described as not filled by this
    version, with where the value is instead."""
    text = columns.description(kind, column)
    assert text.startswith("Empty: not filled by this version") and where in text


# --------------------------------------------------------------------------- #
# Item 3: what the PSD tables hold is an amplitude spectral density
# --------------------------------------------------------------------------- #
def _strings(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def test_no_report_label_calls_the_amplitude_spectrum_power():
    """The PSDs tables hold the amplitude spectral density (the square root
    of the power), and every report figure of them, the mains and harmonics
    shares, the noise percent and the band shares are made from it; the
    labels called it power. (The QC Viewer computes a real power spectrum
    itself, and the muscle metric's sentence is about its own band.)"""
    found = [(path.name, text) for path in sorted((REPO / "meg_qc" / "plotting").glob("*.py"))
             if path.name not in ("explanations.py", "explanations_dataset.py")  # checked below, by sentence
             for text in _strings(path)
             if "relative power" in text.lower() or "power spectral density" in text.lower()]
    assert found == []
    # The figures' explanations (M3.2a) write out the acronym PSD as the power
    # spectral density, and say that what is drawn is the amplitude spectrum.
    from meg_qc.plotting.explanations import EXPLANATIONS, PARTS
    for e in EXPLANATIONS.values():
        for field, _heading in PARTS:
            for sentence in getattr(e, field).split(". "):
                if "power spectral density" in sentence.lower():
                    assert "amplitude" in sentence.lower() and "relative power" not in sentence.lower(), (e.id, field)
    # The aperiodic slope (M3.4) is fitted on a power spectrum of its own
    # (Welch's power spectral density, not the PSDs table's amplitude), so
    # its columns say power and are left out here.
    aperiodic = {"psd_aperiodic"}
    described = [f"{kind}.{column}" for kind, table in columns.COLUMNS.items() for column, text in table.items()
                 if "power" in text and column != "PSD_Hz_{frequency}" and kind not in aperiodic
                 and not column.startswith("aperiodic_")]
    assert described == []


def test_the_summaries_do_not_call_the_amplitude_spectrum_power():
    """M3.0c (c): ``PsdValues.mains`` and ``noise_power_percent`` were
    described as a share of power; both are shares of the amplitude
    spectrum."""
    modules = sorted(p for p in (REPO / "meg_qc").glob("*.py") if p.name.startswith(("summaries", "summary_")))
    assert len(modules) > 1
    assert [p.name for p in modules if "of power" in p.read_text(encoding="utf-8").lower()] == []


def test_the_dataset_report_s_psd_profile_is_labelled_as_what_it_shows():
    from meg_qc.report.figures.groups import band_profile
    freqs = np.arange(1.0, 101.0)
    quantiles = {"x": freqs, **{q: np.full(freqs.shape, 100.0) for q in ("q05", "q25", "q50", "q75", "q95")}}
    figure = band_profile({"rest": quantiles}, ["rest"], "Frequency (Hz)", "Amplitude spectral density (fT/√Hz)",
                          "fT/√Hz")
    assert figure["layout"]["yaxis"]["title"]["text"] == "Amplitude spectral density (fT/√Hz)"


def test_the_std_metric_s_docstring_names_the_parameters_it_takes():
    """M3.1d item 5 (3.1c's defect a): the docstring described a ``data :
    mne.io.Raw`` parameter the function takes as ``data_path``."""
    import inspect
    import re

    from meg_qc.calculation.metrics import STD_meg_qc as std

    doc = inspect.getdoc(std.STD_meg_qc)
    parameters = doc.split("Parameters\n----------", 1)[1].split("Returns\n-------", 1)[0]
    named = re.findall(r"(?m)^(\w+) : ", parameters)
    assert named == list(inspect.signature(std.STD_meg_qc).parameters)
