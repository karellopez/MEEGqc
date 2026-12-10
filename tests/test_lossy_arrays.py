"""M3.1g: long traces drawn as their envelope (the report option ``trace_envelope``,
meg_qc.plotting.lossy_arrays.envelope_indices), as the subject report draws them."""
from __future__ import annotations

import numpy as np
import pytest

from meg_qc.plotting.lossy_arrays import envelope_indices
from meg_qc.plotting.report_options import ENVELOPE_BINS

#: The threshold: a line of more than 2 x ENVELOPE_BINS samples is drawn as its envelope.
THRESHOLD = 2 * ENVELOPE_BINS
#: A long line: its envelope holds fewer points.
LONG = 5 * ENVELOPE_BINS + 3


def _signal(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal(n)) + 5 * np.sin(np.arange(n) / 50.0)


# --------------------------------------------------------------------------- #
# The envelope
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [THRESHOLD + 1, LONG, 123_457])
def test_each_span_keeps_its_lowest_and_highest_sample_and_the_line_its_first_and_last(n):
    y = _signal(n)
    keep = envelope_indices(y)
    assert keep[0] == 0 and keep[-1] == n - 1 and np.all(np.diff(keep) > 0), "in time order, each once"
    edges = (np.arange(ENVELOPE_BINS + 1) * n) // ENVELOPE_BINS
    assert np.all(np.diff(edges) >= 2), "equal spans, each at least two samples"
    for start, stop in zip(edges[:-1], edges[1:]):
        inside = keep[(keep >= start) & (keep < stop)]
        assert y[inside].min() == y[start:stop].min() and y[inside].max() == y[start:stop].max()
        # the first sample of the lowest and of the highest value
        assert {start + int(np.argmin(y[start:stop])), start + int(np.argmax(y[start:stop]))} <= set(inside)
    assert len(keep) <= 2 * ENVELOPE_BINS + 2


def test_a_nan_in_a_span_keeps_its_first_nan_so_the_gap_stays():
    y = _signal(20_000)
    y[1000:1003] = np.nan        # a gap inside a span
    y[5000:9000] = np.nan        # a gap over many spans
    keep = envelope_indices(y)
    edges = (np.arange(ENVELOPE_BINS + 1) * y.size) // ENVELOPE_BINS
    for start, stop in zip(edges[:-1], edges[1:]):
        span = y[start:stop]
        inside = keep[(keep >= start) & (keep < stop)]
        if np.isnan(span).any():
            assert start + int(np.flatnonzero(np.isnan(span))[0]) in inside
        if np.isnan(span).all():
            assert len(inside) == 1
        else:
            drawn = y[inside][~np.isnan(y[inside])]
            assert drawn.min() == np.nanmin(span) and drawn.max() == np.nanmax(span)


# --------------------------------------------------------------------------- #
# Heatmaps in 32-bit floats
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# What a page built with them says
# --------------------------------------------------------------------------- #


