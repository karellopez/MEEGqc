"""M3.1i: the report options as JSON (meg_qc.plotting.report_options_json),
as the GUI sends them to the process that builds the reports; the part
selectors (M3.3) go as lists, checked when read."""
from __future__ import annotations

import dataclasses
import json

import pytest

from meg_qc.plotting import report_options_json as rj
from meg_qc.plotting.report_options import OPTIONS, ReportOptions


def _changed(option) -> ReportOptions:
    """ReportOptions with ``option`` given a value other than its default."""
    default = getattr(ReportOptions(), option.name)
    value = ("psd", "subject.std.map") if isinstance(default, tuple) else not default
    return dataclasses.replace(ReportOptions(), **{option.name: value})


@pytest.mark.parametrize("option", OPTIONS, ids=[o.name for o in OPTIONS])
def test_every_option_goes_through_json_and_back(option):
    options = _changed(option)
    text = json.dumps(rj.to_json(options))
    assert rj.from_json(json.loads(text)) == options
    assert rj.to_json(rj.from_json(json.loads(text))) == json.loads(text)


def test_the_json_names_each_option_by_its_field_the_selectors_in_their_order():
    every = ReportOptions(**{o.name: True for o in OPTIONS if not o.metavar},
                          parts=("std", "ecg", "events"), skip_parts=("flags",), add_parts=("per_dataset",))
    data = rj.to_json(every)
    assert list(data) == [f.name for f in dataclasses.fields(ReportOptions)]
    assert data["parts"] == ["std", "ecg", "events"] and data["skip_parts"] == ["flags"]
    assert rj.to_json(ReportOptions())["parts"] == []
    assert rj.from_json(data) == every and rj.from_json({}) == ReportOptions()


@pytest.mark.parametrize("data, words", [
    ({"an_option_no_longer_there": True}, "unknown report option an_option_no_longer_there"),
    ({"trace_envelope": "yes"}, "trace_envelope is true or false"),
    ({"trace_envelope": 1}, "trace_envelope is true or false"),
    ({"parts": "psd"}, "parts is a list of part selectors"),
    ({"parts": ["psd", 3]}, "parts is a list of part selectors"),
    ({"skip_parts": ["psd", "spectrum"]}, "skip_parts: .*spectrum"),
])
def test_what_is_no_report_option_is_refused_with_a_sentence(data, words):
    with pytest.raises(ValueError, match=words):
        rj.from_json(data)
