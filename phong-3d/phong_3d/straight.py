"""Uses that most walls, floors and ceilings meet at right angles to repair the shape of a room that a depth model saw a little bent.

The repair is one gentle change of the whole room with three numbers: log z' = log z + a * across + b * down + c * log(z / middle).
They are chosen so that surfaces which already stand almost square to each other, or almost side by side, do so exactly, and they pay for being large."""
import itertools

import numpy as np

from . import geometry

NEARLY = 12  # degrees off a right angle, or off parallel, that are taken for the model's mistake and not for a slanted wall
UNSURE = 1.5  # degrees by which a surface found in the photo may really be off
USUAL = (1e-4, 1e-4, 0.06)  # how large the three numbers may well be. On the tuning photos only the third one helped, so the others are all but off
FEW = 400  # points of each surface that take part


def terms(z):
    """The three maps that the three numbers are multiplied with."""
    height, width = z.shape
    across = np.broadcast_to((np.arange(width) + 0.5) / width - 0.5, z.shape)
    down = np.broadcast_to(((np.arange(height) + 0.5) / height - 0.5)[:, None], z.shape)
    return np.stack([across, down, np.log(z / np.nanmedian(z))])


def facing(p):
    """The direction a flat surface faces, from its points."""
    off = p - p.mean(0)
    normal = np.linalg.eigh(off.T @ off)[1][:, 0]
    return normal if normal @ p.mean(0) < 0 else -normal


def numbers(z, focal, centre, usual=USUAL, nearly=NEARLY, unsure=UNSURE):
    """The three numbers, and how many pairs of surfaces they rest on. All zero where the photo shows no two such surfaces."""
    from scipy.optimize import least_squares

    p, maps, some = geometry.points(z, focal, centre), terms(z), []
    for mask in geometry.walls(z, focal, centre):
        places = np.flatnonzero(mask)
        pick = places[np.linspace(0, len(places) - 1, min(FEW, len(places))).astype(int)]
        some.append((p.reshape(-1, 3)[pick], maps.reshape(3, -1)[:, pick]))
    faces = [facing(q) for q, _ in some]
    limit = np.sin(np.radians(nearly))
    square = [(i, j) for i, j in itertools.combinations(range(len(faces)), 2) if abs(faces[i] @ faces[j]) < limit]
    beside = [(i, j) for i, j in itertools.combinations(range(len(faces)), 2) if np.linalg.norm(np.cross(faces[i], faces[j])) < limit]
    if not square:
        return np.zeros(3), 0

    def cost(x):
        now = [facing(q * np.exp(x @ m)[:, None]) for q, m in some]
        off = [now[i] @ now[j] for i, j in square] + [np.linalg.norm(np.cross(now[i], now[j])) for i, j in beside]
        return np.concatenate([np.array(off) / np.radians(unsure), x / np.array(usual)])

    return least_squares(cost, np.zeros(3), loss="soft_l1").x, len(square) + len(beside)


def whole(z):
    if not (np.isfinite(z) & (z > 0)).all():
        raise ValueError("a point without depth")


def straighten(z, focal, centre=(0.5, 0.5), **given):
    """The depth after the repair. Every point of `z` must have a depth above 0, as a model gives it."""
    whole(z)
    x, _ = numbers(z, focal, centre, **given)
    return z * np.exp(np.tensordot(x, terms(z), 1)).astype(np.float32)


BENDS = np.linspace(-0.3, 0.3, 25)  # what `from_lengths` tries for the third number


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
