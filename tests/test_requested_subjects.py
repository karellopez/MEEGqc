"""Which requested subjects a dataset has (M3.0d): those it lacks are named,
never taken for subjects already processed. The run's messages are pinned
in test_calculation_run_text."""
import pytest

from meg_qc.calculation.meg_qc_pipeline import check_sub_list, requested_subjects

AVAILABLE = ["01", "02", "03"]


@pytest.mark.parametrize("sub_list, found, missing", [
    ("all", ["01", "02", "03"], []),
    ("02", ["02"], []),
    ("99", [], ["99"]),
    ("sub-01", [], ["sub-01"]),
    (["03", "01"], ["03", "01"], []),
    (["99", "02", "98"], ["02"], ["99", "98"]),
    (["98", "99"], [], ["98", "99"]),
    ([2, 0], ["03", "01"], []),
    ([], [], []),
])
def test_found_and_missing(sub_list, found, missing):
    assert requested_subjects(sub_list, AVAILABLE) == (found, missing)


class _Dataset:
    def __init__(self, subjects):
        self.subjects = subjects

    def query_entities(self, scope=None):
        assert scope == "raw"
        return {"subject": self.subjects} if self.subjects else None


def test_none_found_is_said_and_nothing_is_returned(capsys):
    assert check_sub_list(["98", "99"], _Dataset(["02", "01"])) is None
    assert capsys.readouterr().out.splitlines() == [
        "___MEGqc___:  Could NOT find these subs in your data set. Check the subject IDs: ['98', '99']",
        "___MEGqc___:  None of the requested subjects is in this data set: nothing was computed for it.",
    ]


def test_some_found(capsys):
    assert check_sub_list(["99", "01"], _Dataset(["02", "01"])) == ["01"]
    assert capsys.readouterr().out.splitlines() == [
        "___MEGqc___:  Could NOT find these subs in your data set. Check the subject IDs: ['99']",
        "___MEGqc___:  Requested subjects found in your data set: ['01'] Only these subjects will be processed.",
        "___MEGqc___:  Requested sub_list to process:  ['01']",
    ]


def test_all_found_and_no_subject(capsys):
    assert check_sub_list("all", _Dataset(["02", "01"])) == ["01", "02"]
    assert check_sub_list("all", _Dataset([])) is None
    assert capsys.readouterr().out.splitlines() == [
        "___MEGqc___:  Requested sub_list to process:  ['01', '02']",
        "___MEGqc___:  No subjects with recordings found in this data set.",
    ]
