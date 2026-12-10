"""meg_qc.outputs: the registry of kinds, templates, recordings and names."""

from __future__ import annotations

import ast
import itertools
import subprocess
import sys
from pathlib import Path

import pytest

from meg_qc.outputs import kinds as K
from meg_qc.outputs.names import (
    ENTITY_ORDER,
    UnknownEntity,
    parse_name,
    recording_from_raw,
)

REPO = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# The entity order is ancpbids' order
# --------------------------------------------------------------------------- #
def test_the_entity_order_is_ancpbids_order_for_each_of_its_schemas():
    """Names must be byte-identical to the ones ancpbids wrote (risk R1): each
    schema model orders its own entities the way ENTITY_ORDER does, and
    ENTITY_ORDER has no entity none of them knows."""
    from ancpbids import model_v1_8_0, model_v1_9_0, model_v1_10_0

    union = set()
    for model in (model_v1_8_0, model_v1_9_0, model_v1_10_0):
        theirs = [e.value["name"] for e in model.EntityEnum]
        assert [key for key in ENTITY_ORDER if key in theirs] == theirs, model.__name__
        union |= set(theirs)
    assert set(ENTITY_ORDER) == union


# --------------------------------------------------------------------------- #
# Every desc the calculation writes is a kind of today's
# --------------------------------------------------------------------------- #
#: The values of the parts of a derivative name that are not literal, by the
#: expression the source spells them with. A new expression fails the test
#: below until its values are added here.
_NAME_VALUES = {
    "ch_label": K.CHANNEL_TYPES,                 # ch_type.capitalize()
    "m_or_g.capitalize()": K.CHANNEL_TYPES,
    "metric_label": ("STD", "PtP"),
    "kind": ("ECG", "EOG"),
    "suffix": ("", "megnet"),                    # '' for the recording's own reference
    "src": ("megnet",),                          # a plugin's source name
    "_components_kind": ("ECG", "EOG"),
}
_SKIPPED_TYPES = {"plotly", "matplotlib", "report"}
#: Functions that hand their first argument (or file_name_prefix) on as a
#: derivative's name.
_PREFIX_FUNCTIONS = {"chs_dict_to_csv", "head_pos_to_csv", "save_muscle_to_csv"}
_CONTENT_EXTENSION = {"df": ".tsv", "json": ".json", "info": ".fif"}


def _expand(node):
    """Every name an expression of the source can give."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append([value.value])
            else:
                parts.append(_values_of(ast.unparse(value.value)))
        return ["".join(p) for p in itertools.product(*parts)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [a + b for a in _expand(node.left) for b in _expand(node.right)]
    return _values_of(ast.unparse(node))


def _values_of(expression: str):
    if expression not in _NAME_VALUES:
        pytest.fail(f"a derivative name uses {expression!r}: add its values to _NAME_VALUES")
    return list(_NAME_VALUES[expression])


def _call_name(call: ast.Call):
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _argument(call: ast.Call, position: int, keyword: str):
    for kw in call.keywords:
        if kw.arg == keyword:
            return kw.value
    return call.args[position] if len(call.args) > position else None


def calculation_names():
    """``(desc, content type)`` of every derivative the calculation code
    builds, read from its source."""
    found = set()
    for path in sorted((REPO / "meg_qc" / "calculation").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
            name = _call_name(call)
            if name == "QC_derivative":
                content_type = _argument(call, 2, "content_type")
                kind = content_type.value if isinstance(content_type, ast.Constant) else None
                if kind in _SKIPPED_TYPES:
                    continue
                expression = _argument(call, 1, "name")
                if isinstance(expression, ast.Name) and expression.id == "file_name_prefix":
                    continue  # given by the callers of _PREFIX_FUNCTIONS
                found |= {(desc, kind) for desc in _expand(expression)}
            elif name in _PREFIX_FUNCTIONS:
                expression = _argument(call, 0 if name != "chs_dict_to_csv" else 1, "file_name_prefix")
                if expression is not None and not (isinstance(expression, ast.Name)):
                    found |= {(desc, "df") for desc in _expand(expression)}
    return found


def test_every_desc_the_calculation_writes_is_a_kind_of_today():
    names = calculation_names()
    # 11 per-type files x 3 channel types, 26 others (Drift, 3.3c2n; FamilyMeasures, M4); a new one: add it
    assert len(names) == 59
    covered = set()
    for desc, content_type in sorted(names):
        found = K.kind_for_desc(desc)
        assert found is not None, f"no kind for the desc {desc!r} the calculation writes"
        kind, values = found
        assert kind.name in K.IN_RECORDING_FOLDER
        assert kind.extension == _CONTENT_EXTENSION[content_type], desc
        assert K.fill(kind.desc, values) == desc
        covered.add(kind.name)
    # ...and every kind of a recording's folder is written by a metric, but
    # the summaries of its results (meg_qc.summaries writes them).
    assert covered == set(K.IN_RECORDING_FOLDER) - set(K.RECORDING_SUMMARIES)
    assert K.IN_RECORDING_FOLDER[-len(K.RECORDING_SUMMARIES):] == K.RECORDING_SUMMARIES


def test_kind_for_desc_examples():
    assert K.kind_for_desc("NoisyEpochsOnSTDBaseMag") == (K.kind("std_noisy_epochs"), {"ch": "Mag"})
    assert K.kind_for_desc("ECGchannel") == (K.kind("ecg_reference"), {"source": ""})
    assert K.kind_for_desc("ECGchannelmegnet") == (K.kind("ecg_reference"), {"source": "megnet"})
    assert K.kind_for_desc("EOGcomponentsmegnet") == (K.kind("reference_components"),
                                                      {"metric": "EOG", "source": "megnet"})
    assert K.kind_for_desc("Head")[0].name == "head_positions"
    assert K.kind_for_desc("HeadMotion")[0].name == "head_motion"
    assert K.kind_for_desc("NoisyEpochsOnSTDBaseMeg") is None
    # Released versions' names are not today's...
    assert K.kind_for_desc("Noisy_epochs_on_std_base_mag") is None
    assert K.kind_for_desc("ptp_amplitude_annots_grad") is None
    # ...but are read.
    assert K.kind_for_old_desc("Noisy_epochs_on_std_base_mag") == (K.kind("std_noisy_epochs"), {"ch": "Mag"})
    assert K.kind_for_old_desc("abs_ampl_eeg") == (K.kind("psd_absolute_amplitude"), {"ch": "Eeg"})
    assert K.kind_for_old_desc("ampl_by_Nfreq_grad") == (K.kind("psd_amplitude_by_nfreq"), {"ch": "Grad"})
    assert K.kind_for_old_desc("ptp_amplitude_annots_grad")[0].name == "ptp_auto_annotations"


def test_the_source_of_a_name_is_a_plugin_name():
    from meg_qc.plugins.api import NAME_PATTERN

    assert f"^{K.PATTERNS['source']}$" == NAME_PATTERN.pattern
    assert K.PATTERNS["plugin"] == K.PATTERNS["source"]


def test_kind_names_are_unique_and_every_kind_is_well_formed():
    names = [k.name for k in K.KINDS]
    assert len(names) == len(set(names))
    for k in K.KINDS:
        assert k.level in K.LEVELS and k.form in K.FORMS, k.name
        for template in ((k.desc,) if k.desc else ()) + k.aliases:
            spelled = {"ch" if p == "ch_low" else p for p in K.placeholders(template)}
            assert spelled <= set(k.params), (k.name, template)
    with pytest.raises(KeyError, match="no output kind named 'nope'"):
        K.kind("nope")


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #
def test_fill_leaves_out_an_optional_part_without_its_value():
    assert K.fill("ECGchannel[{source}]", {"source": ""}) == "ECGchannel"
    assert K.fill("ECGchannel[{source}]", {}) == "ECGchannel"
    assert K.fill("ECGchannel[{source}]", {"source": "megnet"}) == "ECGchannelmegnet"
    assert K.fill("datasetQcReport[Attempt{attempt}]", {"attempt": 2}) == "datasetQcReportAttempt2"
    assert K.fill("logs/{started}_{run}[-{n}].log", {"started": "2026-11-25_193347", "run": "gqi"}) \
        == "logs/2026-11-25_193347_gqi.log"
    with pytest.raises(KeyError, match="needs a value for 'ch'"):
        K.fill("PSDwaves{ch}", {})


def test_a_compiled_template_matches_exactly_the_names_it_gives():
    regex = K.compiled("global_quality_index_{attempt}/x_desc-A{attempt}_{mod}.json")
    found = regex.fullmatch("global_quality_index_3/x_desc-A3_meg.json")
    assert K.values_of(found) == {"attempt": "3", "mod": "meg"}
    assert regex.fullmatch("global_quality_index_3/x_desc-A4_meg.json") is None  # one value, twice
    assert K.compiled("NoisyEpochsOnSTDBase{ch}").fullmatch("NoisyEpochsOnSTDBasemag") is None
    old = K.compiled("Noisy_epochs_on_std_base_{ch_low}").fullmatch("Noisy_epochs_on_std_base_grad")
    assert K.values_of(old) == {"ch": "Grad"}  # spelled as today's names


def test_generations():
    """Today's form (subject first, no split) is a generation of its own, not
    released yet, so no release belongs to it; 1.1.1 to 1.2.0 wrote the
    modality first and the split names."""
    assert K.CURRENT == "M2.4" and K.GENERATIONS[-2] == K.SPLIT_NAMES_UNTIL == "1.1.1"
    assert [K.generation_of(r) for r in ("<=0.6.2", "0.6.4", "0.7.9", "0.9.5", "1.0.7", "1.0.8",
                                         "1.1.0", "1.1.1", "1.2.0", "2.4.0")] == \
        ["0.6.1", "0.6.1", "0.7.0", "0.9.0", "0.9.0", "1.0.8", "1.0.8", "1.1.1", "1.1.1", "1.1.1"]


# --------------------------------------------------------------------------- #
# Recordings and names
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw, stem", [
    ("/data/sub-009/ses-1/meg/sub-009_ses-1_task-deduction_run-1_meg.fif", "sub-009_ses-1_task-deduction_run-1"),
    ("sub-01_ses-eeg_task-action_run-01_eeg.set", "sub-01_ses-eeg_task-action_run-01"),  # run-01 verbatim
    # A split recording is one recording: its name holds no split (14e).
    ("sub-M87100058_ses-01_task-pst_run-1_split-01_meg.fif", "sub-M87100058_ses-01_task-pst_run-1"),
    ("sub-M87100058_ses-01_task-pst_run-1_split-02_meg.fif", "sub-M87100058_ses-01_task-pst_run-1"),
    ("/data/sub-A2004/meg/sub-A2004_task-auditory_meg.ds/", "sub-A2004_task-auditory"),  # a CTF folder
    (Path("sub-01_task-rest_acq-x_proc-sss_meg.fif"), "sub-01_task-rest_acq-x_proc-sss"),
])
def test_a_recording_is_named_after_its_raw_file(raw, stem):
    rec = recording_from_raw(raw, "meg")
    assert rec.stem == stem
    assert rec.subject == stem.split("_")[0][4:]


def test_a_recording_keeps_the_raw_labels_verbatim_in_entity_order():
    """The labels are the raw name's, character for character (``run-01``
    stays ``run-01``, where ancpbids typed it as the number 1 and the
    calculation used to put the label back), in ENTITY_ORDER; ``proc`` and
    ``recording`` kept (they mark other data), ``split`` not (one recording)."""
    for raw, labels in (
            ("sub-01_ses-02_task-rest_acq-x_run-01_proc-sss_split-01_recording-a_meg.fif",
             {"sub": "01", "ses": "02", "task": "rest", "acq": "x", "run": "01", "proc": "sss", "recording": "a"}),
            ("sub-CC320904_task-smt_meg.fif", {"sub": "CC320904", "task": "smt"}),
            ("sub-01_run-007_task-x_meg.fif", {"sub": "01", "task": "x", "run": "007"})):
        rec = recording_from_raw(raw, "meg")
        assert dict(rec.entities) == labels
        assert [k for k, _ in rec.entities] == [k for k in ENTITY_ORDER if k in labels]


def test_without_a_modality_a_recording_takes_its_raw_suffix():
    """What the calculation knows before it has read the recording."""
    assert recording_from_raw("/d/sub-01/meg/sub-01_task-rest_meg.fif").modality == "meg"
    assert recording_from_raw("sub-01_task-rest_eeg.vhdr").modality == "eeg"
    assert recording_from_raw("/d/sub-01_task-rest_meg.ds/").modality == "meg"
    assert recording_from_raw("sub-01_task-rest_meg.fif", "eeg").modality == "eeg"
    with pytest.raises(ValueError, match="neither _meg nor _eeg"):
        recording_from_raw("sub-01_task-rest_bold.nii.gz")


def test_an_entity_no_schema_knows_is_refused_with_a_sentence():
    with pytest.raises(UnknownEntity) as caught:
        recording_from_raw("sub-01_foo-1_meg.fif", "meg")
    assert isinstance(caught.value, KeyError)
    assert "'foo' is not a BIDS entity" in str(caught.value)


def test_session_and_no_split():
    rec = recording_from_raw("sub-1_ses-a_task-t_run-2_split-02_meg.fif", "meg")
    assert rec.session == "a" and rec.entity("run") == "2" and rec.entity("acq") is None
    assert rec.entity("split") is None and rec.stem == "sub-1_ses-a_task-t_run-2"
    assert rec == recording_from_raw("sub-1_ses-a_task-t_run-2_meg.fif", "meg")
    assert recording_from_raw("sub-1_task-t_meg.fif", "meg").session is None


def test_entity_order_and_split_of_a_name():
    from meg_qc.outputs.names import has_split, in_order
    assert in_order([("sub", "1"), ("task", "x"), ("run", "1"), ("split", "01")])
    assert not in_order([("sub", "1"), ("split", "01"), ("run", "1")])
    assert not in_order([("sub", "1"), ("foo", "1")]) and not in_order([("sub", "1"), ("sub", "2")])
    assert has_split([("sub", "1"), ("split", "01")]) and not has_split([("sub", "1")])


@pytest.mark.parametrize("name, parts", [
    ("sub-009_ses-1_task-deduction_run-1_desc-STDs_meg.tsv",
     ((("sub", "009"), ("ses", "1"), ("task", "deduction"), ("run", "1")), "STDs", "meg", ".tsv")),
    ("sub-009_desc-Noisy_epochs_on_std_base_mag_meg.tsv",
     ((("sub", "009"),), "Noisy_epochs_on_std_base_mag", "meg", ".tsv")),
    ("desc-GlobalQualityIndexAttempt1_meg.tsv", ((), "GlobalQualityIndexAttempt1", "meg", ".tsv")),
    ("desc-UsedSettingsDate20261125Time193347_settings.ini",
     ((), "UsedSettingsDate20261125Time193347", "settings", ".ini")),
    ("sub-01_task-rest_eeg.log", ((("sub", "01"), ("task", "rest")), None, "eeg", ".log")),
])
def test_parse_name(name, parts):
    found = parse_name(name)
    assert (found.entities, found.desc, found.suffix, found.extension) == parts


@pytest.mark.parametrize("name", [".DS_Store", "excluded_subjects", "sub-009", "sub-009_desc-_meg.tsv",
                                  "global_quality_index_1.ini", "sub-0 9_meg.tsv"])
def test_parse_name_refuses_what_is_not_such_a_name(name):
    assert parse_name(name) is None


# --------------------------------------------------------------------------- #
# Qt-free, ancpbids-free
# --------------------------------------------------------------------------- #
_BLOCKED = """
import sys
class _Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("PyQt6", "PyQt5", "PySide6", "PySide2"):
            raise ImportError("blocked by the test: " + name)
        return None
sys.meta_path.insert(0, _Block())
import meg_qc.outputs
from meg_qc.outputs import files, kinds, layout_bids, layout_meegqc, location, names
heavy = sorted(m for m in sys.modules
               if m.split(".")[0] in ("PyQt6", "PyQt5", "PySide6", "PySide2", "ancpbids", "mne", "pandas"))
print(heavy)
"""


def test_outputs_imports_with_qt_blocked_and_imports_no_qt_mne_pandas_or_ancpbids():
    done = subprocess.run([sys.executable, "-c", _BLOCKED], capture_output=True, text=True,
                          cwd=REPO, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "[]"


def test_no_module_of_outputs_names_ancpbids_in_its_code():
    for path in (REPO / "meg_qc" / "outputs").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(m.split(".")[0] == "ancpbids" for m in modules), path.name
