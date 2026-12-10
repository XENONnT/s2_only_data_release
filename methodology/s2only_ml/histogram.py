"""Binned percentiles, as computed with ``multihist.Histdd.percentile`` in the analysis."""

import numpy as np


def binned_percentile(x, y, x_edges, y_edges, percentile):
    """Per x bin, the centre of the first y bin where the cumulative fraction reaches ``percentile``.

    Same result as ``Histdd(x, y, bins=[x_edges, y_edges]).percentile(percentile, axis=1)``:
    the fraction is accumulated after normalising each x bin, entries
    outside the edges are ignored, and x bins without entries give the first
    y-bin centre.

    :returns: ``(x_centers, values)``, one value per x bin.
    """
    x_edges = np.asarray(x_edges, dtype=np.float64)
    y_edges = np.asarray(y_edges, dtype=np.float64)
    hist, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    total = hist.sum(axis=1, keepdims=True)
    total[total == 0] = 1
    cdf = np.cumsum(hist / total, axis=1)
    index = np.argmax(cdf >= percentile / 100, axis=1)
    y_centers = 0.5 * (y_edges[1:] + y_edges[:-1])
    x_centers = 0.5 * (x_edges[1:] + x_edges[:-1])
    return x_centers, y_centers[index]
