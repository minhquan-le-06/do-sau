"""Mends the shape of a room that a depth model saw a little bent: by right angles, as the app does it, and by a few lengths that a person measured.

The app does the second part in the browser, see static/room.js there. This is the same in Python, so that it can be measured on many photos."""
import numpy as np
from do_sau.room import numbers, straighten, terms, whole  # noqa: F401

from . import geometry

BENDS = np.linspace(-0.3, 0.3, 25)  # what `from_lengths` tries for the third number of `terms`


def lengths_bent(z, focal, centre, a, b):
    """The lengths between places a and b (row, column) in z, for each of BENDS: one row for each."""
    bend, rows = np.log(z / np.nanmedian(z)), []
    ray = geometry.points(np.ones_like(z), focal, centre)
    p, q = (ray[x[:, 0], x[:, 1]] * z[x[:, 0], x[:, 1], None] for x in (a, b))
    for c in BENDS:
        rows.append(np.linalg.norm(p * np.exp(c * bend[a[:, 0], a[:, 1]])[:, None] - q * np.exp(c * bend[b[:, 0], b[:, 1]])[:, None], axis=1))
    return np.array(rows)


def best_bend(ratios, usual=0.1, weight=0.05):
    """Which of BENDS makes the known lengths agree best on one size, large bends being unlikely. `ratios`: found by true, a row for each bend."""
    off = np.log(np.maximum(ratios, 1e-6))
    off = off - np.median(off, axis=1, keepdims=True)
    return int(np.argmin(np.abs(off).sum(1) / weight + 0.5 * (BENDS / usual) ** 2))


def from_lengths(z, focal, centre, ends, metres):
    """The depth in metres, its size and its bend (the third number of `terms`) taken from a few lengths that a person measured.
    `ends`: for each length the row and column of both of its ends in z."""
    whole(z)
    ends = np.asarray(ends)
    if not len(ends):
        raise ValueError("no known length")
    ratios = lengths_bent(z, focal, centre, ends[:, 0], ends[:, 1]) / np.asarray(metres, float)
    k = best_bend(ratios)
    return (z * np.exp(BENDS[k] * np.log(z / np.nanmedian(z))) / np.median(ratios[k])).astype(np.float32)
