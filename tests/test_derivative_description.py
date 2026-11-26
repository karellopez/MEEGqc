"""The description of MEEGqc's output: one writer, a history across versions."""
import json
from pathlib import Path

import pytest

import meg_qc
from meg_qc import derivative_description as dd
from meg_qc.outputs import Analysis
from meg_qc.outputs.location import holding_meegqc_folder


def _analysis(root, dataset) -> Analysis:
    """The analysis in ``root`` (a profile when it is one) of the raw
    dataset ``dataset``."""
    holder = holding_meegqc_folder(root)
    return Analysis(root=Path(root), source=Path(root), dataset=Path(dataset),
                    holder=Path(holder) if holder else None)


@pytest.fixture
def dataset(tmp_path):
    raw = tmp_path / "ds"
    raw.mkdir()
    (raw / "dataset_description.json").write_text(json.dumps({
        "Name": "Logical reasoning study", "BIDSVersion": "1.2.0", "DatasetDOI": "10.18112/openneuro.ds003483.v1.0.2",
        "Authors": ["A. Person"]}))
    return raw


def _written(root):
    return json.loads((root / "dataset_description.json").read_text())


def test_a_new_output_is_described_as_a_derivative(tmp_path, dataset):
    root = tmp_path / "MEEGqc"
    dd.write_description(_analysis(root, dataset), "calculation")
    out = _written(root)
    assert out["DatasetType"] == "derivative" and out["BIDSVersion"] == dd.BIDS_VERSION
    assert out["Name"] == "MEEGqc quality assessment and control of Logical reasoning study"
    assert out["GeneratedBy"] == [{"Name": "MEEGqc", "Version": meg_qc.__version__, "CodeURL": dd.CODE_URL,
                                   "Description": "Written by this version: calculation."}]
    assert out["SourceDatasets"] == [{"DOI": "doi:10.18112/openneuro.ds003483.v1.0.2"}]
    assert "Authors" not in out, "the raw dataset's authors are not the derivative's"


def test_what_one_version_did_is_listed_once(tmp_path, dataset):
    root = tmp_path / "MEEGqc"
    for step in ("calculation", "subject reports", "calculation", "Global Quality Index"):
        dd.write_description(_analysis(root, dataset), step)
    (entry,) = _written(root)["GeneratedBy"]
    assert entry["Description"] == "Written by this version: calculation, subject reports, Global Quality Index."


def test_a_newer_version_adds_an_entry_and_keeps_the_older(tmp_path, dataset, monkeypatch):
    root = tmp_path / "MEEGqc"
    monkeypatch.setattr(meg_qc, "__version__", "1.2.0")
    dd.write_description(_analysis(root, dataset), "calculation")
    monkeypatch.setattr(meg_qc, "__version__", "1.3.0")
    dd.write_description(_analysis(root, dataset), "subject reports")
    versions = [(e["Version"], e["Description"]) for e in _written(root)["GeneratedBy"]]
    assert versions == [("1.2.0", "Written by this version: calculation."),
                        ("1.3.0", "Written by this version: subject reports.")]


def test_an_older_meegqc_description_is_replaced_and_its_version_kept(tmp_path, dataset, monkeypatch):
    """MEEGqc 1.2 let ancpbids write a copy of the raw description, with no
    version; the profile manifest says which version computed the output."""
    root = tmp_path / "MEEGqc"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({
        "name": "dataset_description.json", "extension": None, "Name": "Logical reasoning study",
        "BIDSVersion": "BIDS 1.2.0", "DatasetType": None,
        "GeneratedBy": {"Name": "MEG QC Pipeline", "Version": None}}))
    (root / "profile_manifest.json").write_text(json.dumps({"meg_qc_version": "1.2.0"}))
    monkeypatch.setattr(meg_qc, "__version__", "1.3.0")
    dd.write_description(_analysis(root, dataset), "calculation")
    out = _written(root)
    assert set(out) == {"Name", "BIDSVersion", "DatasetType", "GeneratedBy", "SourceDatasets"}
    assert [e["Version"] for e in out["GeneratedBy"]] == ["1.2.0", "1.3.0"]


def test_the_stub_of_the_older_plotting_is_replaced_with_its_name(tmp_path, dataset):
    """1.2's plotting wrote a stub that says derivative; its name is not MEEGqc's."""
    root = tmp_path / "MEEGqc"
    root.mkdir()
    (root / "dataset_description.json").write_text(json.dumps({
        "Name": "MEG QC Pipeline", "BIDSVersion": "1.0.1", "DatasetType": "derivative",
        "GeneratedBy": [{"Name": "MEG QC Pipeline"}]}))
    dd.write_description(_analysis(root, dataset), "subject reports")
    out = _written(root)
    assert out["Name"] == "MEEGqc quality assessment and control of Logical reasoning study"
    assert [e["Name"] for e in out["GeneratedBy"]] == ["MEEGqc"]


def test_a_name_edited_in_meegqcs_own_description_is_kept(tmp_path, dataset):
    root = tmp_path / "MEEGqc"
    dd.write_description(_analysis(root, dataset), "calculation")
    edited = _written(root)
    edited["Name"] = "Quality of the reasoning study, first wave"
    (root / "dataset_description.json").write_text(json.dumps(edited))
    dd.write_description(_analysis(root, dataset), "subject reports")
    assert _written(root)["Name"] == "Quality of the reasoning study, first wave"


def _profile(tmp_path, analysis_id="p1"):
    return tmp_path / "derivatives" / "MEEGqc" / "profiles" / analysis_id


def test_a_profile_is_described_in_its_folder_and_in_the_meegqc_folder(tmp_path, dataset, monkeypatch):
    """The MEEGqc folder is the derivative dataset (plan section 14): a
    profile's run describes it too, with the history of all its profiles."""
    monkeypatch.setattr(meg_qc, "__version__", "1.3.0")
    p1, p2 = _profile(tmp_path, "p1"), _profile(tmp_path, "p2")
    meegqc = tmp_path / "derivatives" / "MEEGqc"
    dd.write_description(_analysis(p1, dataset), "calculation")
    dd.write_description(_analysis(p2, dataset), "calculation")
    dd.write_description(_analysis(p2, dataset), "subject reports")
    assert _written(p1)["GeneratedBy"][-1]["Description"] == "Written by this version: calculation."
    assert _written(p2)["GeneratedBy"][-1]["Description"] == "Written by this version: calculation, subject reports."
    root = _written(meegqc)
    assert root["DatasetType"] == "derivative" and root["BIDSVersion"] == dd.BIDS_VERSION
    assert root["Name"] == "MEEGqc quality assessment and control of Logical reasoning study"
    assert root["SourceDatasets"] == [{"DOI": "doi:10.18112/openneuro.ds003483.v1.0.2"}]
    assert root["GeneratedBy"] == [{"Name": "MEEGqc", "Version": "1.3.0", "CodeURL": dd.CODE_URL,
                                    "Description": "Written by this version: calculation, subject reports."}]
    monkeypatch.setattr(meg_qc, "__version__", "1.4.0")
    dd.write_description(_analysis(p1, dataset), "Global Quality Index")
    assert [(e["Version"], e["Description"]) for e in _written(meegqc)["GeneratedBy"]] == [
        ("1.3.0", "Written by this version: calculation, subject reports."),
        ("1.4.0", "Written by this version: Global Quality Index.")]
    assert [e["Version"] for e in _written(p2)["GeneratedBy"]] == ["1.3.0"], "p2 was not written by 1.4.0"


def test_an_older_meegqc_description_of_the_meegqc_folder_is_replaced(tmp_path, dataset, monkeypatch):
    """MEEGqc 1.2.0 left ancpbids' copy of the raw description in
    derivatives/MEEGqc in profile mode; the profiles' manifests say which
    versions computed what the folder holds."""
    meegqc = tmp_path / "derivatives" / "MEEGqc"
    old, new = _profile(tmp_path, "old"), _profile(tmp_path, "new")
    for folder, version, when in ((old, "1.1.2", "2026-07-20T10:00:00"), (meegqc / "profiles" / "older", "1.0.8",
                                                                         "2026-06-30T09:00:00")):
        folder.mkdir(parents=True)
        (folder / "profile_manifest.json").write_text(json.dumps({"meg_qc_version": version, "timestamp": when}))
    (meegqc / "dataset_description.json").write_text(json.dumps({
        "name": "dataset_description.json", "extension": None, "uri": None, "contents": None,
        "Name": "Logical reasoning study", "BIDSVersion": "1.2.0", "DatasetType": "raw", "HEDVersion": None,
        "Authors": ["A. Person"], "GeneratedBy": {"Name": "MEG QC Pipeline", "Version": None}}))
    monkeypatch.setattr(meg_qc, "__version__", "1.3.0")
    dd.write_description(_analysis(new, dataset), "calculation")
    root = _written(meegqc)
    assert set(root) == {"Name", "BIDSVersion", "DatasetType", "GeneratedBy", "SourceDatasets"}
    assert root["DatasetType"] == "derivative" and root["Name"].startswith("MEEGqc quality assessment")
    assert [(e["Version"], e["Description"]) for e in root["GeneratedBy"]] == [
        ("1.0.8", "Written by this version: calculation."),
        ("1.1.2", "Written by this version: calculation."),
        ("1.3.0", "Written by this version: calculation.")]
    assert [e["Version"] for e in _written(new)["GeneratedBy"]] == ["1.3.0"], "the new profile was computed by 1.3.0 only"


def test_non_profile_mode_writes_only_the_meegqc_folder(tmp_path, dataset):
    meegqc = tmp_path / "derivatives" / "MEEGqc"
    path = dd.write_description(_analysis(meegqc, dataset), "calculation")
    assert path == meegqc / "dataset_description.json"
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("dataset_description.json")) == [
        "derivatives/MEEGqc/dataset_description.json", "ds/dataset_description.json"]
    assert _written(meegqc)["GeneratedBy"] == [{"Name": "MEEGqc", "Version": meg_qc.__version__, "CodeURL": dd.CODE_URL,
                                                "Description": "Written by this version: calculation."}]
    assert dd.described_folders(_analysis(meegqc, dataset)) == [meegqc]


def test_only_a_profile_folder_has_a_meegqc_folder_above_it(tmp_path):
    from meg_qc.outputs.location import holding_meegqc_folder
    assert Path(holding_meegqc_folder(_profile(tmp_path))) == tmp_path / "derivatives" / "MEEGqc"
    assert Path(holding_meegqc_folder(tmp_path / "out" / "MEEGqc" / "profiles" / "p1")) == tmp_path / "out" / "MEEGqc"
    assert holding_meegqc_folder(tmp_path / "derivatives" / "MEEGqc") is None
    assert holding_meegqc_folder(tmp_path / "profiles" / "MEEGqc") is None, "a literal output folder named profiles"
    assert holding_meegqc_folder(tmp_path / "x" / "profiles" / "p1") is None, "profiles not in a MEEGqc folder"


def test_the_pipeline_puts_a_profile_where_the_description_looks_for_it(tmp_path):
    from meg_qc.outputs.location import holding_meegqc_folder, resolve_analysis_root
    raw = tmp_path / "ds"
    raw.mkdir()
    _, derivatives, profile, _, _ = resolve_analysis_root(str(raw), analysis_mode="new-profile", analysis_id="p1")
    assert Path(holding_meegqc_folder(profile)) == Path(derivatives) / "MEEGqc"
    _, _, non_profile, _, _ = resolve_analysis_root(str(raw), analysis_mode="non-profile")
    assert holding_meegqc_folder(non_profile) is None


def test_without_a_raw_description_the_folder_names_the_source(tmp_path):
    raw = tmp_path / "ds_camcan"
    raw.mkdir()
    dd.write_description(_analysis(tmp_path / "MEEGqc", raw), "calculation")
    out = _written(tmp_path / "MEEGqc")
    assert out["Name"].endswith("of ds_camcan") and "SourceDatasets" not in out


def test_a_source_checkout_without_metadata_reads_its_pyproject(monkeypatch):
    import importlib.metadata as md

    def missing(name):
        raise md.PackageNotFoundError(name)
    monkeypatch.setattr("meg_qc.version", missing)
    import re
    from pathlib import Path
    declared = re.search(r'(?m)^version\s*=\s*"([^"]+)"',
                         (Path(meg_qc.__file__).resolve().parent.parent / "pyproject.toml").read_text()).group(1)
    assert meg_qc._version() == declared
