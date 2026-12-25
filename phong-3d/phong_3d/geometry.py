"""From depth to points in metres, flat walls among them, and the three things a single photo doesn't tell: focal length, shift, scale.

The app's model promises 1 / distance only up to a scale and a shift: 1 / z = scale * (d + shift), with d from 0 (farthest) to 1.
Without the true shift a room is not just the wrong size: its corners open or close and it gets too deep or too shallow. Its walls stay flat, though:
on a plane 1 / z changes evenly across the photo, and it still does with something added. So a bent wall is the model's own mistake."""
import numpy as np
from do_sau.room import edges, fit_plane, points, walls  # noqa: F401

LENS = 1.2  # focal length in heights of the photo that the app takes for every camera, see places.js


def true_shift(d, z):
    """The shift with which 1 / (d + shift) comes closest to being proportional to the measured z, judged by relative error."""
    good = np.isfinite(z) & (z > 0)
    d, z = d[good].astype(np.float64), z[good].astype(np.float64)
    if len(d) > 20000:
        pick = np.linspace(0, len(d) - 1, 20000).astype(int)
        d, z = d[pick], z[pick]
    weight = np.ones(len(d))
    for _ in range(30):  # least squares that turns into least absolute error, so that a pane of glass doesn't pull at it
        rows = np.stack([d * z, z], 1) * weight[:, None]
        scale, offset = np.linalg.lstsq(rows, weight, rcond=None)[0]
        weight = 1 / np.sqrt(np.maximum(np.abs((scale * d + offset) * z - 1), 1e-3))
    if scale <= 1e-6:  # nothing in common with the measured depth
        return None
    return max(offset / scale, 0.005 - float(d.min()))


def flatness(p):
    """How far the points of one wall are from flat, as a share of its size (the typical distance from its middle, doubled); and which way it faces."""
    normal, middle = fit_plane(p)
    off = p - middle
    bend = np.sqrt(np.mean((off @ normal) ** 2)) / (2 * np.sqrt(np.mean((off**2).sum(1))))
    return bend, normal if normal @ middle < 0 else -normal


def corner(one, other):
    """Degrees between two walls."""
    return float(np.degrees(np.arccos(np.clip(one @ other, -1, 1))))
