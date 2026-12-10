"""A recording computed after one sampled at 250 Hz in the same process is
filtered at the settings' h_freq (M3.0e).

The h_freq lowered to a 250 Hz recording's Nyquist frequency less 1 Hz
(124 Hz) was written into the run's settings, and with one job every
recording is computed in one process with those settings: every later
recording was filtered at 124 Hz. Two bundle recordings (BrainVision EEG)
are copied into one dataset, sub-001 of ds_007262 (250 Hz, computed first)
and sub-CTR009 of ds_007176 (1000 Hz), and computed with one job; sub-CTR009
is also computed alone. Its log says 140 Hz, and every file computed for it
equals the one computed alone.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.realdata

#: The recordings: (bundle dataset, subject folder, sampling rate).
LOW = ("ds_007262", "sub-001", 250.0)
HIGH = ("ds_007176", "sub-CTR009", 1000.0)


def _dataset(folder: Path, bundle: Path, recordings) -> Path:
    folder.mkdir(parents=True)
    (folder / "dataset_description.json").write_text(json.dumps({"Name": folder.name, "BIDSVersion": "1.10.0"}))
    for dataset, subject, _rate in recordings:
        shutil.copytree(bundle / dataset / subject, folder / subject)
    return folder


def _run(dataset: Path, config: Path) -> None:
    exe = shutil.which("run-meegqc")
    if exe is None:
        pytest.skip("run-meegqc not on PATH (package not installed?)")
    result = subprocess.run([exe, "--inputdata", str(dataset), "--config", str(config), "--n_jobs", "1"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    assert result.returncode == 0, result.stdout[-4000:] + "\n--STDERR--\n" + result.stderr[-2000:]


@pytest.fixture(scope="module")
def computed(bundle, full_config, tmp_path_factory):
    """The two-rate dataset and the 1000 Hz recording alone, each computed
    with one job: ``{"mixed": MEEGqc folder, "alone": MEEGqc folder}``."""
    for dataset, subject, _rate in (LOW, HIGH):
        if not (bundle / dataset / subject).is_dir():
            pytest.skip(f"{dataset}/{subject} not in the MEEGQC_TEST_DATA bundle")
    base = tmp_path_factory.mktemp("mixed_rates")
    out = {}
    for name, recordings in (("mixed", (LOW, HIGH)), ("alone", (HIGH,))):
        dataset = _dataset(base / name, bundle, recordings)
        _run(dataset, full_config)
        out[name] = dataset / "derivatives" / "MEEGqc"
    return out


def _recording_logs(meegqc: Path) -> dict:
    """Each recording's log of the run, by its subject."""
    (folder,) = [p for p in (meegqc / "logs").iterdir() if p.is_dir()]
    return {re.match(r"(sub-[^_]+)_", p.name).group(1): p.read_text(encoding="utf-8") for p in folder.glob("*.log")}


def _said(log: str):
    """What the log says of the low-pass edge and the resampling."""
    return [line.split("_eeg  ", 1)[1].strip() for line in log.splitlines()
            if "Nyquist frequency" in line or "-passed at" in line or "resampled" in line]


def test_the_1000_hz_recording_after_the_250_hz_one_is_filtered_at_140_hz(computed):
    logs = _recording_logs(computed["mixed"])
    # One process: the 250 Hz recording first.
    processes = {subject: re.search(r", process (\d+), started (\S+)", log).groups() for subject, log in logs.items()}
    assert processes[LOW[1]][0] == processes[HIGH[1]][0]
    assert processes[LOW[1]][1] <= processes[HIGH[1]][1]
    # 3.3c2n: the high-pass first (the spectral copy), then the low-pass (the amplitude copy).
    assert _said(logs[LOW[1]]) == [
        "Data high-passed at 0.1 Hz.",
        "High frequency for filtering is higher than Nyquist frequency. High frequency was set to Nyquist frequency: "
        "124.0", "Data low-passed at 124.0 Hz.",
        "Data not resampled: its sampling rate, 250 Hz, is below the 1000 Hz asked for."]
    assert _said(logs[HIGH[1]]) == [
        "Data high-passed at 0.1 Hz.", "Data low-passed at 140.0 Hz.",
        "Data not resampled: its sampling rate is already the 1000 Hz asked for."]


def test_every_file_of_the_1000_hz_recording_equals_the_one_computed_alone(computed):
    mixed, alone = (computed[name] / "calculation" / HIGH[1] for name in ("mixed", "alone"))
    files = sorted(p.relative_to(alone) for p in alone.rglob("*") if p.is_file())
    assert len(files) > 20 and files == sorted(p.relative_to(mixed) for p in mixed.rglob("*") if p.is_file())
    assert [str(f) for f in files if (mixed / f).read_bytes() != (alone / f).read_bytes()] == []
