"""Tests for external MEEGqc output layouts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from meg_qc.outputs import analysis_for, find, recording_from_raw, write
from meg_qc.outputs.location import (
    dataset_derivatives_output,
    resolve_output_roots,
    validate_literal_dataset_names,
)

RAW = "sub-01_task-rest_meg.fif"
WRITTEN = "calculation/sub-01/meg/sub-01_task-rest_desc-STDs_meg.tsv"


def _make_dataset(path: Path, name: str = "source") -> Path:
    path.mkdir()
    (path / "dataset_description.json").write_text(
        json.dumps({"Name": name, "BIDSVersion": "1.8.0"}),
        encoding="utf-8",
    )
    return path


def _write_test_derivative(dataset_path: Path, output, layout: str) -> None:
    """One recording's table, written as the calculation writes it, into the
    analysis folder the layout chooses; nothing is written into the dataset
    unless the output is the dataset's own."""
    analysis = analysis_for(dataset_path, None if output is None else str(output), layout, create=True,
                            calculation=True)
    write(analysis, "std_per_channel", pd.DataFrame({"STD": [1.0]}),
          recording=recording_from_raw(RAW))


def test_default_output_stays_inside_dataset(tmp_path):
    dataset_path = _make_dataset(tmp_path / "dataset")

    output_root, derivatives_root = resolve_output_roots(
        str(dataset_path), None, output_layout="bids"
    )

    assert Path(output_root) == dataset_path
    assert Path(derivatives_root) == dataset_path / "derivatives"

    _write_test_derivative(dataset_path, None, "bids")
    assert (dataset_path / "derivatives" / "MEEGqc" / WRITTEN).is_file()


def test_external_bids_layout_keeps_existing_tree(tmp_path):
    dataset_path = _make_dataset(tmp_path / "dataset", name="original")
    external_root = tmp_path / "external"

    output_root, derivatives_root = resolve_output_roots(
        str(dataset_path), str(external_root), output_layout="bids"
    )

    assert Path(output_root) == external_root / dataset_path.name
    assert Path(derivatives_root) == Path(output_root) / "derivatives"

    _write_test_derivative(dataset_path, external_root, "bids")
    # The analysis made for writing gives the folder the raw description.
    copied = json.loads(
        (Path(output_root) / "dataset_description.json").read_text(encoding="utf-8")
    )
    assert copied["Name"] == "original"
    assert (Path(derivatives_root) / "MEEGqc" / WRITTEN).is_file()
    assert not (dataset_path / "derivatives").exists()


def test_literal_layout_uses_requested_folder(tmp_path):
    dataset_path = _make_dataset(tmp_path / "dataset")
    literal_root = tmp_path / "chosen-output"

    output_root, derivatives_root = resolve_output_roots(
        str(dataset_path), str(literal_root), output_layout="literal"
    )

    assert Path(output_root) == literal_root
    assert Path(derivatives_root) == literal_root
    assert not (literal_root / "dataset_description.json").exists()

    _write_test_derivative(dataset_path, literal_root, "literal")
    assert (literal_root / "MEEGqc" / WRITTEN).is_file()
    assert not (literal_root / "derivatives").exists()

    # The reports find what the calculation wrote in the literal folder.
    found = find(analysis_for(dataset_path, str(literal_root), "literal"), "std_per_channel")
    assert [f.relpath for f in found] == [WRITTEN]


def test_literal_multi_dataset_outputs_are_separate(tmp_path):
    output_root = tmp_path / "external"
    first = _make_dataset(tmp_path / "dataset-one", name="first")
    second = _make_dataset(tmp_path / "dataset-two", name="second")

    first_output = dataset_derivatives_output(
        str(output_root), str(first), "literal", multiple_datasets=True
    )
    second_output = dataset_derivatives_output(
        str(output_root), str(second), "literal", multiple_datasets=True
    )

    assert Path(first_output) == output_root / "dataset-one"
    assert Path(second_output) == output_root / "dataset-two"
    assert first_output != second_output

    for dataset_path, dataset_output in (
        (first, first_output),
        (second, second_output),
    ):
        _write_test_derivative(dataset_path, dataset_output, "literal")
        assert (Path(dataset_output) / "MEEGqc" / WRITTEN).is_file()


def test_literal_layout_requires_external_output(tmp_path):
    with pytest.raises(ValueError, match="requires derivatives_output"):
        resolve_output_roots(str(tmp_path / "dataset"), None, "literal")
    with pytest.raises(ValueError, match="^output_layout='literal' requires derivatives_output.$"):
        dataset_derivatives_output(None, str(tmp_path / "dataset"), "literal", multiple_datasets=False)
    assert dataset_derivatives_output(None, str(tmp_path / "dataset"), "bids", multiple_datasets=True) is None
    from meg_qc.outputs.location import has_only_legacy_derivatives
    (tmp_path / "dataset" / "derivatives" / "Meg_QC").mkdir(parents=True)
    assert has_only_legacy_derivatives(str(tmp_path / "dataset"), None, "literal") is False  # no output folder
    assert has_only_legacy_derivatives(str(tmp_path / "dataset"), None, "bids") is True


@pytest.mark.parametrize("command", ["run-meegqc", "run-meegqc-plotting", "globalqualityindex"])
@pytest.mark.parametrize("names", [("shared", "shared"), ("shared", "SHARED")])
def test_literal_rejects_colliding_dataset_names_before_writing(tmp_path, cli, names, command):
    datasets = []
    for parent, name in zip(("study-a", "study-b"), names):
        folder = tmp_path / parent
        folder.mkdir()
        datasets.append(_make_dataset(folder / name))
    output = tmp_path / "external"

    result = cli([
        command, "--inputdata", *map(str, datasets),
        "--derivatives_output", str(output), "--output_layout", "literal",
    ])
    assert result.returncode != 0
    assert "unique dataset directory names" in result.stdout + result.stderr
    assert not output.exists()


def test_literal_python_api_rejects_colliding_names_before_writing(tmp_path):
    from meg_qc.calculation.meg_qc_pipeline import make_derivative_meg_qc

    datasets = []
    for parent in ("study-a", "study-b"):
        folder = tmp_path / parent
        folder.mkdir()
        datasets.append(str(_make_dataset(folder / "shared")))
    output = tmp_path / "external"
    with pytest.raises(ValueError, match="unique dataset directory names"):
        make_derivative_meg_qc(
            "not-read.ini", "not-read-internal.ini", datasets,
            derivatives_base=str(output), output_layout="literal",
        )
    assert not output.exists()


def test_bids_layout_keeps_existing_duplicate_name_behavior():
    validate_literal_dataset_names(["study-a/shared", "study-b/shared"], "bids")


def test_unknown_output_layout_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Invalid output_layout"):
        resolve_output_roots(str(tmp_path / "dataset"), str(tmp_path), "flat")


def test_computing_the_output_path_creates_nothing(tmp_path):
    """Naming where the outputs go creates nothing (the reports' checks name
    an analysis before they decide to write); resolve_output_roots, which
    creates folders, is for writing."""
    from meg_qc.outputs.location import output_roots, resolve_output_roots
    ds, out = tmp_path / "ds", tmp_path / "out"
    for layout in ("bids", "literal"):
        _, root = output_roots(str(ds), str(out), output_layout=layout)
        assert not out.exists() and not ds.exists()
    _, root = resolve_output_roots(str(ds), str(out), output_layout="bids")
    assert Path(root).is_dir()
