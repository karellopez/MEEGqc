"""Long traces as their envelope, the report option ``trace_envelope`` (M3.1g), which loses something
(:mod:`meg_qc.plotting.report_options`).

A line over time of more than 2 x :data:`~meg_qc.plotting.report_options.ENVELOPE_BINS` samples is drawn through,
for each of ``ENVELOPE_BINS`` equal spans of its samples, the sample with the lowest and the sample with the highest
value, in time order, and its first and last sample (:func:`envelope_indices`): every point drawn is a real sample at
its real time, so a hover shows a true value and every peak and dip stays, but zooming in shows the envelope, not
every sample. A NaN in a span (a gap in the line) keeps its first NaN sample, so the gap stays. The subject report's
long traces are drawn so (:mod:`meg_qc.report.figures.artifacts`).
"""
from __future__ import annotations

import numpy as np

from meg_qc.plotting.report_options import ENVELOPE_BINS


def envelope_indices(values: np.ndarray, bins: int = ENVELOPE_BINS) -> np.ndarray:
    """The samples a line of ``values`` (more than ``2 * bins`` of them) is
    drawn through, in time order: its first and last sample and, for each of
    ``bins`` equal spans of its samples, the first sample with the span's
    lowest value and the first with its highest (NaN left out), and the
    span's first NaN when it holds one."""
    values = np.asarray(values, dtype=float)
    edges = (np.arange(bins + 1) * values.size) // bins
    span = np.repeat(np.arange(bins), np.diff(edges))
    valid = ~np.isnan(values)
    lowest = np.minimum.reduceat(np.where(valid, values, np.inf), edges[:-1])
    highest = np.maximum.reduceat(np.where(valid, values, -np.inf), edges[:-1])
    masks = (valid & (values == lowest[span]), valid & (values == highest[span]), ~valid)
    firsts = [_first_per_span(np.flatnonzero(mask), span) for mask in masks]
    return np.unique(np.concatenate([[0, values.size - 1]] + firsts))


def _first_per_span(indices: np.ndarray, span: np.ndarray) -> np.ndarray:
    """Of sorted sample ``indices``, the first in each span."""
    if not indices.size:
        return indices
    return indices[np.r_[True, span[indices[1:]] != span[indices[:-1]]]]


__all__ = ["ENVELOPE_BINS", "envelope_indices"]
