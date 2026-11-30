"""A recording sampled below ``downsample_to_hz`` (most EEG: 500, 256 or
250 Hz) is analyzed at its own rate, never upsampled to the 1000 Hz the
default settings ask for (M3.0d).

A bundle EEG recording (EEGLAB, 1000 Hz) is written twice, each as a BIDS
dataset of one recording in FIF (MNE has no EEGLAB writer): as recorded,
and resampled with MNE to 500 Hz. Both are computed with the common metrics;
the 500 Hz one is not resampled and says so, has a table for every metric
the 1000 Hz one has, and no file of its run says its data are at 1000 Hz.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

mne = pytest.importorskip("mne")
pd = pytest.importorskip("pandas")

pytestmark = pytest.mark.realdata

#: The source recording: a dataset of the bundle and its file name without ``_eeg.set``.
SOURCE = ("ds_eeg_example_1", "sub-01/ses-eeg/eeg/sub-01_ses-eeg_task-action_run-01")
#: The fields and columns that hold a sampling rate in MEEGqc's files.
RATE_KEYS = ("sfreq", "SamplingFrequency", "fs", "sampling_frequency")


def write_dataset(folder: Path, raw, source: Path) -> Path:
    """A BIDS dataset of one EEG recording, ``raw`` as
    ``sub-01/eeg/sub-01_task-action_eeg.fif``, with the channels and events
    tables and the sidecar of ``source`` (a path without ``_eeg.set``) at
    ``raw``'s rate."""
    sfreq = raw.info["sfreq"]
    eeg = folder / "sub-01" / "eeg"
    eeg.mkdir(parents=True)
    (folder / "dataset_description.json").write_text(json.dumps({"Name": folder.name, "BIDSVersion": "1.10.0"}))
    stem = eeg / "sub-01_task-action"
    raw.save(f"{stem}_eeg.fif", verbose="error")
    channels = pd.read_csv(f"{source}_channels.tsv", sep="\t", dtype=str, keep_default_na=False)
    channels["sampling_frequency"] = str(sfreq)
    channels["high_cutoff"] = str(raw.info["lowpass"])
    channels.to_csv(f"{stem}_channels.tsv", sep="\t", index=False)
    events = pd.read_csv(f"{source}_events.tsv", sep="\t", keep_default_na=False)
    events["sample"] = (events["onset"].astype(float) * sfreq).round().astype(int)
    events.to_csv(f"{stem}_events.tsv", sep="\t", index=False)
    sidecar = json.loads(Path(f"{source}_eeg.json").read_text())
    sidecar["SamplingFrequency"] = sfreq
    Path(f"{stem}_eeg.json").write_text(json.dumps(sidecar, indent=1))
    return folder


def _run(dataset: Path, config: Path) -> subprocess.CompletedProcess:
    exe = shutil.which("run-meegqc")
    if exe is None:
        pytest.skip("run-meegqc not on PATH (package not installed?)")
    return subprocess.run([exe, "--inputdata", str(dataset), "--config", str(config), "--n_jobs", "1"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)


@pytest.fixture(scope="module")
def computed(bundle, full_config, tmp_path_factory):
    """The 1000 Hz and the 500 Hz dataset, computed: ``{rate: MEEGqc folder}``."""
    if not (bundle / SOURCE[0]).is_dir():
        pytest.skip(f"{SOURCE[0]} not in the MEEGQC_TEST_DATA bundle")
    source = bundle / SOURCE[0] / SOURCE[1]
    raw = mne.io.read_raw_eeglab(f"{source}_eeg.set", preload=True, verbose="error")
    assert raw.info["sfreq"] == 1000.0
    base = tmp_path_factory.mktemp("rates")
    out = {}
    for rate, data in ((1000, raw), (500, raw.copy().resample(500, verbose="error"))):
        dataset = write_dataset(base / f"ds_{rate}", data, source)
        result = _run(dataset, full_config)
        assert result.returncode == 0, result.stdout[-4000:] + "\n--STDERR--\n" + result.stderr[-2000:]
        out[rate] = dataset / "derivatives" / "MEEGqc"
    return out


def _report_strings(meegqc: Path) -> dict:
    (path,) = (meegqc / "calculation").rglob("*_desc-ReportStrings_eeg.json")
    return json.loads(path.read_text())


def _run_log(meegqc: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((meegqc / "logs").glob("*_calculation.log")))


def test_the_500_hz_recording_is_not_resampled_and_says_so(computed):
    sentence = "Data not resampled: its sampling rate, 500 Hz, is below the 1000 Hz asked for."
    assert f"<p>{sentence} </p>" in _report_strings(computed[500])["INITIAL_INFO"]
    assert sentence in _run_log(computed[500])
    already = "Data not resampled: its sampling rate is already the 1000 Hz asked for."
    assert f"<p>{already} </p>" in _report_strings(computed[1000])["INITIAL_INFO"]


def _tables(meegqc: Path) -> dict:
    """The recording's outputs, by their desc label."""
    return {re.search(r"_desc-([A-Za-z0-9]+)_", p.name).group(1): p
            for p in (meegqc / "calculation").rglob("sub-01_task-action_desc-*")}


def test_every_metric_of_the_1000_hz_recording_has_its_tables_at_500_hz(computed):
    at_1000, at_500 = _tables(computed[1000]), _tables(computed[500])
    assert at_1000 and set(at_1000) == set(at_500)
    simple = {rate: json.loads(tables["SimpleMetrics"].read_text())
              for rate, tables in ((1000, at_1000), (500, at_500))}
    ran = [metric for metric, values in simple[1000].items() if values]
    assert {"STD", "PSD", "PTP_MANUAL", "ECG", "EOG", "MUSCLE"} <= set(ran)
    assert [metric for metric in ran if not simple[500][metric]] == []
    # Not empty (tables of samples, a reference channel's trace, are half as long).
    assert [desc for desc, path in at_500.items() if path.suffix == ".tsv" and pd.read_csv(path, sep="\t").empty] == []


def _rates_in(value, key=None):
    """Every rate in a JSON value, by the keys that name one."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _rates_in(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from _rates_in(v, key)
    elif key in RATE_KEYS and isinstance(value, (int, float)):
        yield float(value)


def test_no_file_of_the_500_hz_run_says_its_data_are_at_1000_hz(computed):
    """The settings snapshot asks for 1000 Hz (downsample_to_hz = 1000): a
    setting, not a rate of the data; every rate a file gives is 500 Hz."""
    rates, checked = set(), 0
    for path in computed[500].rglob("*"):
        if not path.is_file():
            continue
        if path.suffix in (".json", ".tsv", ".log", ".txt", ".ini", ".html"):
            text = path.read_text(encoding="utf-8", errors="replace")
            assert not re.search(r"resampled to 1000", text), path.name
        if path.suffix == ".json":
            rates |= set(_rates_in(json.loads(path.read_text(encoding="utf-8"))))
        elif path.suffix == ".tsv":
            table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
            for column in set(table.columns) & set(RATE_KEYS):
                rates |= {float(v) for v in table[column] if v not in ("", "n/a")}
        elif path.name.endswith("_desc-RawInfo_eeg.fif"):
            rates.add(mne.io.read_info(path, verbose="error")["sfreq"])
        else:
            continue
        checked += 1
    assert checked and rates == {500.0}
