"""Analysis modes (non-profile / profile) and skip/rerun semantics."""
import json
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

BASE = ["run-meegqc", "--n_jobs", "1"]


def _calc(ds):
    return ds / "derivatives" / "MEEGqc" / "calculation"


def _profiles(ds):
    return ds / "derivatives" / "MEEGqc" / "profiles"


def test_non_profile_writes_under_meegqc_without_profiles(one_meg, isolated_dataset, fast_config, cli):
    ds = isolated_dataset(one_meg[1])
    r = cli([*BASE, "--inputdata", str(ds), "--config", str(fast_config),
             "--analysis_mode", "non-profile"])
    assert r.returncode == 0, r.stdout[-3000:]
    assert _calc(ds).is_dir()
    assert not _profiles(ds).exists()


def test_new_profile_creates_profiles_subfolder(one_meg, isolated_dataset, fast_config, cli):
    ds = isolated_dataset(one_meg[1])
    r = cli([*BASE, "--inputdata", str(ds), "--config", str(fast_config),
             "--analysis_mode", "new-profile", "--analysis_id", "p1"])
    assert r.returncode == 0, r.stdout[-3000:]
    assert (_profiles(ds) / "p1" / "calculation").is_dir()


def test_latest_profile_resolves_newest_profile(one_meg, isolated_dataset, fast_config, cli):
    """latest-profile targets the most recently created profile (here 'p1')."""
    ds = isolated_dataset(one_meg[1])
    r1 = cli([*BASE, "--inputdata", str(ds), "--config", str(fast_config),
              "--analysis_mode", "new-profile", "--analysis_id", "p1"])
    assert r1.returncode == 0, r1.stdout[-3000:]
    r2 = cli(["run-meegqc-plotting", "--inputdata", str(ds), "--subject-report",
              "--analysis_mode", "latest-profile"])
    assert r2.returncode == 0, r2.stdout[-3000:]
    pages = list((_profiles(ds) / "p1" / "reports").glob("sub-*/*/*subjectReport*.html"))
    assert pages, "latest-profile did not render into the newest profile 'p1'"
    assert _explained(pages) > 0


def test_unknown_analysis_mode_is_rejected(one_meg, isolated_dataset, fast_config, cli):
    ds = isolated_dataset(one_meg[1])
    r = cli([*BASE, "--inputdata", str(ds), "--config", str(fast_config),
             "--analysis_mode", "definitely-not-a-mode"])
    assert r.returncode != 0
    assert "invalid choice" in (r.stdout + r.stderr).lower()


def test_skip_skips_processed_subjects_and_rerun_overwrites(one_meg, isolated_dataset, fast_config, cli):
    """Default 'skip' skips already-processed subjects; 'rerun' overwrites, no crash."""
    ds = isolated_dataset(one_meg[1])
    run = [*BASE, "--inputdata", str(ds), "--config", str(fast_config)]

    r1 = cli(run)
    assert r1.returncode == 0
    assert {p.name for p in _calc(ds).glob("sub-*")}, "first run produced no subjects"

    # default re-run (skip): must NOT crash and must NOT reprocess
    r2 = cli(run)
    assert r2.returncode == 0
    assert "FileExistsError" not in (r2.stdout + r2.stderr)
    assert "already processed" in (r2.stdout + r2.stderr).lower()

    # explicit rerun: reprocesses, overwrites cleanly, no FileExistsError
    r3 = cli(run + ["--processed_subjects_policy", "rerun"])
    assert r3.returncode == 0
    assert "FileExistsError" not in (r3.stdout + r3.stderr)


def test_a_resumed_run_summarizes_what_an_earlier_run_left(two_subject_dataset, isolated_dataset, fast_config,
                                                            cli, summary_equality):
    """The first subject computed by a run that wrote no summaries (an
    earlier version), the others by a resumed run: its end summarizes the
    first subject's recordings from their metric files and builds the
    dataset's summaries over every recording."""
    name, path = two_subject_dataset
    ds = isolated_dataset(path)
    subjects = sorted(p.name[len("sub-"):] for p in ds.glob("sub-*") if p.is_dir())
    run = [*BASE, "--inputdata", str(ds), "--config", str(fast_config)]
    assert cli(run + ["--subs", subjects[0]]).returncode == 0
    summary = re.compile(r"_desc-(ChannelSummary|EpochSummary|MuscleProfile|Summary|Dataset[A-Za-z]+)_(meg|eeg)\.")
    removed = [p for p in _calc(ds).rglob("*") if p.is_file() and summary.search(p.name)]
    assert removed, "the first run wrote no summaries"
    for p in removed:
        p.unlink()
    r = cli(run)
    assert r.returncode == 0, r.stdout[-3000:]
    tally = summary_equality.check_calculation(ds / "derivatives" / "MEEGqc", name)
    (index,) = _calc(ds).glob("desc-DatasetSummaryIndex_*.json")
    listed = [entry["recording"] for entry in json.loads(index.read_text())["recordings"]]
    assert any(stem.startswith(f"sub-{subjects[0]}_") for stem in listed), "the first subject's recordings"
    assert any(stem.startswith(f"sub-{subjects[1]}_") for stem in listed), "the resumed run's"
    assert tally.compared["dataset_recordings.std_median"] > 0
