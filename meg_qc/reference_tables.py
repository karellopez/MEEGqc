"""What a recording's ECG or EOG reference table says, read the same way by
every reader of it.

The calculation writes the reference it analyzed as a table
(``desc-ECGchannel``, ``desc-EOGchannel``: :mod:`meg_qc.calculation.metrics.ECG_EOG_references`),
its first row holding what describes the whole reference. An EOG table whose
``carries_blinks`` is False was written although no EOG channel carries
blinks: the peaks found on the best channel are shown for inspection, and
they are not blinks. Two readers need that rule: the BIDS layout's events
file (:mod:`meg_qc.bids_files`, which writes no blink for them) and GQI 2's
Ocular family (:mod:`meg_qc.calculation.gqi2.measures`, missing for them):
it is written once, here. The table is read from a file (every cell as its
text) or held as the calculation made it (a bool): both say ``False``.

Pure: pandas tables in, an answer out; no module of MEEGqc is imported.
"""
from __future__ import annotations


def no_blink_events(metric: str, table) -> bool:
    """True when the ``metric`` (``ECG`` or ``EOG``) reference ``table`` holds
    no blink: an EOG table whose first ``carries_blinks`` is False. A table
    without the column (an ECG table, a plugin's EOG table, an EOG table
    written before the column was) is read as holding the events it lists,
    as before."""
    if metric != "EOG" or "carries_blinks" not in table or not len(table):
        return False
    return str(table["carries_blinks"].iloc[0]) == "False"
