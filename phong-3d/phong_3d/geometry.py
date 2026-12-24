"""From depth to points in metres, flat walls among them, and the three things a single photo doesn't tell: focal length, shift, scale.

The app's model promises 1 / distance only up to a scale and a shift: 1 / z = scale * (d + shift), with d from 0 (farthest) to 1.
Without the true shift a room is not just the wrong size: its corners open or close and it gets too deep or too shallow. Its walls stay flat, though:
on a plane 1 / z changes evenly across the photo, and it still does with something added. So a bent wall is the model's own mistake."""
import cv2
import numpy as np

LENS = 1.2  # focal length in heights of the photo that the app takes for every camera, see places.js


def points(z, focal, centre=(0.5, 0.5)):
    """A point in space for each point of the photo, right, down and away from the camera. `focal`: across and down, in heights."""
    height, width = z.shape
    across = ((np.arange(width) + 0.5) / width - centre[0]) * (width / height) / focal[0]
    down = ((np.arange(height) + 0.5) / height - centre[1]) / focal[1]
    return np.stack(np.broadcast_arrays(across[None] * z, down[:, None] * z, z), -1)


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


def edges(z, step=0.08, near=3):
    """Where the depth jumps by more than `step` of itself within `near` points, or was not measured."""
    square = np.ones((2 * near + 1, 2 * near + 1), np.uint8)
    known = np.isfinite(z)
    high = cv2.dilate(np.where(known, z, 0).astype(np.float32), square)
    low = cv2.erode(np.where(known, z, 1e6).astype(np.float32), square)
    return ~known | (high > low * (1 + step))


def _fit_plane(p):
    middle = p.mean(0)
    _, vectors = np.linalg.eigh(np.cov((p - middle).T))
    return vectors[:, 0], middle


def walls(z, focal, centre, smallest=0.05, most=6, seed=0):
    """Flat surfaces in a measured room, largest first, as masks: walls, floor, ceiling, table tops. Tried like this: take three points close
    together, see how much of the photo lies on their plane and faces the same way, keep the best, go on with the rest."""
    p = points(z, focal, centre)
    left = ~edges(z, 0.05, 2)
    soft = cv2.blur(np.nan_to_num(p).astype(np.float32), (7, 7))
    reach = 6
    right, below = np.zeros_like(soft), np.zeros_like(soft)
    right[:, reach:-reach] = soft[:, 2 * reach :] - soft[:, : -2 * reach]
    below[reach:-reach] = soft[2 * reach :] - soft[: -2 * reach]
    facing = np.cross(right, below)
    length = np.linalg.norm(facing, axis=-1)
    facing /= np.maximum(length, 1e-9)[..., None]
    left &= (length > 0) & ~cv2.dilate(edges(z, 0.05, 2).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    rng, found = np.random.default_rng(seed), []
    enough = smallest * z.size
    while len(found) < most and left.sum() > enough:
        places = np.argwhere(left)
        some = places[:: max(1, len(places) // 4000)]
        q, n, far = p[some[:, 0], some[:, 1]], facing[some[:, 0], some[:, 1]], z[some[:, 0], some[:, 1]]
        best, count = None, 0
        for i in rng.integers(0, len(some), 150):
            on = (np.abs((q - q[i]) @ n[i]) < 0.015 * far) & (n @ n[i] > 0.94)
            if on.sum() > count:
                best, count = on, on.sum()
        if count < 10:
            break
        normal, middle = _fit_plane(q[best])
        if normal @ n[best].mean(0) < 0:
            normal = -normal
        on = left & (np.abs((p - middle) @ normal) < 0.015 * z) & (facing @ normal > 0.9)
        number, labels, sizes, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        if number < 2:
            break
        largest = 1 + int(np.argmax(sizes[1:, cv2.CC_STAT_AREA]))
        piece = (labels == largest) & on
        if piece.sum() < enough:
            break
        found.append(piece)
        left &= ~on
    return found


def flatness(p):
    """How far the points of one wall are from flat, as a share of its size (the typical distance from its middle, doubled); and which way it faces."""
    normal, middle = _fit_plane(p)
    off = p - middle
    bend = np.sqrt(np.mean((off @ normal) ** 2)) / (2 * np.sqrt(np.mean((off**2).sum(1))))
    return bend, normal if normal @ middle < 0 else -normal


def corner(one, other):
    """Degrees between two walls."""
    return float(np.degrees(np.arccos(np.clip(one @ other, -1, 1))))
