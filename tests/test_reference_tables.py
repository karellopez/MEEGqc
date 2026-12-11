"""The rule every reader of an ECG or EOG reference table follows
(meg_qc.reference_tables): an EOG table whose first ``carries_blinks`` is
False holds no blink, whether it is read from a file (text) or held as the
calculation made it (a bool); a table without the column holds the events it
lists. The BIDS layout's events file and GQI 2's Ocular family read it alike."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from meg_qc.calculation.gqi2.physiology import reference_of
from meg_qc.calculation.objects import QC_derivative
from meg_qc.reference_tables import no_blink_events


def _eog(first) -> pd.DataFrame:
    return pd.DataFrame({"event_indexes": [10, 20, 30], "fs": [100.0, None, None],
                         "signal_source": ["recorded", None, None], "carries_blinks": [first, None, None]})


@pytest.mark.parametrize("first, expected", [
    (False, True), (np.bool_(False), True), ("False", True),        # held by the calculation, read from a file
    (True, False), (np.bool_(True), False), ("True", False), ("", False), (None, False),
])
def test_an_eog_table_holds_no_blink_when_its_first_carries_blinks_is_false(first, expected):
    assert no_blink_events("EOG", _eog(first)) is expected


def test_a_table_without_the_column_or_rows_and_an_ecg_table_hold_their_events():
    assert no_blink_events("EOG", _eog(False).drop(columns="carries_blinks")) is False
    assert no_blink_events("EOG", _eog(False).iloc[:0]) is False
    assert no_blink_events("ECG", _eog(False)) is False


def test_gqi2_reads_the_rule_on_the_table_the_calculation_holds():
    table = _eog(False)
    found = reference_of([QC_derivative(table, "EOGchannel", "df")], "EOG")
    assert found["no_blinks"] is True and list(found["events"]) == [10, 20, 30]
    stored = table.astype(str).replace("None", "")                   # as a file holds it, read verbatim
    assert no_blink_events("EOG", stored) is True
