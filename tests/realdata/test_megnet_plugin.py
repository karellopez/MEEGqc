"""MEGnet through its plugin (meg_qc/plugins/megnet), on real recordings.

Skipped when the plugin is not installed: MEEGqc itself no longer depends on
MEGnet. The testbench installs it in every environment
(the ``megnet`` extra: ``meegqc-plugins install megnet``).
"""
from __future__ import annotations

import html
from pathlib import Path

import pytest

from meg_qc.plugins.registry import find

pytestmark = pytest.mark.realdata


def _explained(pages) -> int:
    """Every figure of the subject pages has its help line (M3.2a, tests/fixtures/explained_pages.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "explained_pages", Path(__file__).resolve().parents[1] / "fixtures" / "explained_pages.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.assert_explained(pages)

if find("megnet") is None:
    pytest.skip("the MEGnet plugin is not installed (or MEEGQC_PLUGINS=0)",
                allow_module_level=True)


def test_meegqc_finds_the_plugin():
    from meg_qc.plugins.registry import discover
    named = [f for f in discover(refresh=True) if f.name == "megnet"]
    assert named, discover()
    # The old separate package (meegqc-megnet), if still installed, is listed
    # beside it with a note to remove it; the built-in plugin is the one loaded.
    assert any(f.plugin is not None for f in named), [f.error for f in named]


def test_megnet_is_not_run_on_an_eeg_recording(one_eeg, isolated_dataset, megnet_always_config, cli):
    """It used to start MEGnet's ICA on EEG and fail inside megnet-neuro."""
    ds = isolated_dataset(one_eeg[1])
    r = cli(["run-meegqc", "--inputdata", str(ds), "--config", str(megnet_always_config),
             "--n_jobs", "1"])
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "MEGnet skipped - it needs MEG channels" in out
    assert "Computing MEGnet reference signals" not in out


def test_megnet_is_not_run_on_a_short_recording(one_meg, isolated_dataset, megnet_always_config, cli):
    """The bundle's recordings are 10 s; MEGnet needs two 60 s windows."""
    ds = isolated_dataset(one_meg[1])
    r = cli(["run-meegqc", "--inputdata", str(ds), "--config", str(megnet_always_config),
             "--n_jobs", "1"])
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "MEGnet skipped - it needs at least 105 s of data" in out


def test_megnet_writes_its_references_and_the_report_shows_them(
        megnet_meg_dataset, isolated_dataset, _megnet_config_factory, cli):
    """A long MEG recording: MEGnet's ECG/EOG references are written beside
    the recorded ones (``always``) and named in the report."""
    name, path = megnet_meg_dataset
    ds = isolated_dataset(path)
    r = cli(["run-meegqc", "--inputdata", str(ds), "--config", str(_megnet_config_factory),
             "--n_jobs", "1"])
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"{name}:\n{out[-4000:]}"
    if "MEGnet model weights unavailable" in out:
        pytest.skip("MEGnet's model weights could not be downloaded here")

    calc = ds / "derivatives" / "MEEGqc" / "calculation"
    ecg = list(calc.rglob("*_desc-ECGchannelmegnet_*.tsv"))
    assert ecg, f"{name}: no MEGnet ECG reference written:\n{out[-4000:]}"
    header, first = ecg[0].read_text().splitlines()[:2]
    row = dict(zip(header.split("\t"), first.split("\t")))
    assert row["signal_source"] == "megnet"
    assert row["signal_source_label"] == "MEGnet"
    assert row["synthetic_component_ids"]

    r = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--subject-report"])
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    reports = list((ds / "derivatives" / "MEEGqc" / "reports").rglob("*.html"))
    assert reports
    # the subject report's reference card names the plugin's reference and the ICA components it was made of
    assert any("MEGnet's reference" in html.unescape(p.read_text(encoding="utf-8", errors="replace"))
               and "ICA components used" in p.read_text(encoding="utf-8", errors="replace") for p in reports)
    assert _explained([p for p in reports if "subjectReport" in p.name]) > 0



def test_fallback_does_not_run_megnet_when_the_recorded_references_work(
        megnet_meg_dataset, isolated_dataset, megnet_fallback_config, cli):
    """MEGnet's default: a recording whose own ECG and EOG pass their checks
    never starts MEGnet's ICA, and the report says why."""
    name, path = megnet_meg_dataset
    ds = isolated_dataset(path)
    r = cli(["run-meegqc", "--inputdata", str(ds), "--config", str(megnet_fallback_config),
             "--n_jobs", "1"])
    out = r.stdout + r.stderr
    assert r.returncode == 0, f"{name}:\n{out[-4000:]}"
    assert "Computing MEGnet reference signals" not in out, out[-4000:]
    assert "MEGnet did not run: the recording's own ECG passed its checks (ecg = fallback)." in out
    calc = ds / "derivatives" / "MEEGqc" / "calculation"
    assert not list(calc.rglob("*_desc-ECGchannelmegnet_*.tsv"))
