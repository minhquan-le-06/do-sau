"""The room in a photo: flat walls found in a depth map, right angles between them put right, and which way is up.

Everything here is seen from the camera: right, down, away from it. Depth is the distance along that last direction, for every point of the photo.
How well this works is measured in projects/phong-3d."""
import itertools

import cv2
import numpy as np

UP = np.array([0.0, -1.0, 0.0])  # in a photo that was taken level


def points(z, focal, centre=(0.5, 0.5)):
    """A point in space for each point of the photo, right, down and away from the camera. `focal`: across and down, in heights."""
    height, width = z.shape
    across = ((np.arange(width) + 0.5) / width - centre[0]) * (width / height) / focal[0]
    down = ((np.arange(height) + 0.5) / height - centre[1]) / focal[1]
    return np.stack(np.broadcast_arrays(across[None] * z, down[:, None] * z, z), -1)


def edges(z, step=0.08, near=3):
    """Where the depth jumps by more than `step` of itself within `near` points, or was not measured."""
    square = np.ones((2 * near + 1, 2 * near + 1), np.uint8)
    known = np.isfinite(z)
    high = cv2.dilate(np.where(known, z, 0).astype(np.float32), square)
    low = cv2.erode(np.where(known, z, 1e6).astype(np.float32), square)
    return ~known | (high > low * (1 + step))


def fit_plane(p):
    middle = p.mean(0)
    _, vectors = np.linalg.eigh(np.cov((p - middle).T))
    return vectors[:, 0], middle


def walls(z, focal, centre=(0.5, 0.5), smallest=0.05, most=6, seed=0, normals=None):
    """Flat surfaces in a room, largest first, as masks: walls, floor, ceiling, table tops. Tried like this: take three points close
    together, see how much of the photo lies on their plane and faces the same way, keep the best, go on with the rest."""
    p = points(z, focal, centre)
    jump = edges(z, 0.05, 2)
    left = ~jump
    if normals is None:
        soft = cv2.blur(np.nan_to_num(p).astype(np.float32), (7, 7))
        reach = 6
        right, below = np.zeros_like(soft), np.zeros_like(soft)
        right[:, reach:-reach] = soft[:, 2 * reach :] - soft[:, : -2 * reach]
        below[reach:-reach] = soft[2 * reach :] - soft[: -2 * reach]
        facing = np.cross(right, below)
        length = np.linalg.norm(facing, axis=-1)
        facing /= np.maximum(length, 1e-9)[..., None]
    else:
        facing = np.nan_to_num(np.asarray(normals, dtype=np.float32))
        length = np.linalg.norm(facing, axis=-1)
        facing = facing / np.maximum(length, 1e-9)[..., None]
    left &= (length > 0) & ~cv2.dilate(jump.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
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
        normal, middle = fit_plane(q[best])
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


# Most walls, floors and ceilings meet at right angles. A depth model shows them a little bent, and one gentle change of the whole room
# mends most of that: log z' = log z + a * across + b * down + c * log(z / middle). The three numbers are chosen so that surfaces which
# already stand almost square to each other, or almost side by side, do so exactly, and they pay for being large.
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
    """The direction a flat surface faces, from its points: towards the camera."""
    off = p - p.mean(0)
    normal = np.linalg.eigh(off.T @ off)[1][:, 0]
    return normal if normal @ p.mean(0) < 0 else -normal


def numbers(z, focal, centre, some_walls=None, usual=USUAL, nearly=NEARLY, unsure=UNSURE):
    """The three numbers, and how many pairs of surfaces they rest on. All zero where the photo shows no two such surfaces."""
    p, maps, some = points(z, focal, centre), terms(z), []
    for mask in walls(z, focal, centre) if some_walls is None else some_walls:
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
        # Use smooth cross-product components rather than its non-differentiable norm at 0.
        parts = [np.array([now[i] @ now[j] for i, j in square], dtype=np.float64)]
        if beside:
            parts.append(np.concatenate([np.cross(now[i], now[j]) for i, j in beside]))
        return np.concatenate([np.concatenate(parts) / np.radians(unsure), x / np.array(usual)])

    return least(cost, np.array(usual)), len(square) + len(beside)


def least(cost, unit, rounds=40):
    """Where the sum of 2 * (sqrt(1 + r²) - 1) over the numbers r that `cost` gives is least, from 0 on. `unit`: how large each unknown usually is.
    That sum grows like r for large r, so one surface that isn't what it seems pulls only a little. The method is that of Levenberg and Marquardt."""
    total = lambda r: 2 * (np.sqrt(1 + r**2) - 1).sum()
    x, damp = np.zeros(len(unit)), 1e-3
    now = cost(x * unit)
    for _ in range(rounds):
        slopes = np.stack([(cost((x + step) * unit) - cost((x - step) * unit)) / 2e-4 for step in np.eye(len(x)) * 1e-4], 1)
        weight = 1 / np.sqrt(1 + now**2)
        bend, pull = slopes.T @ (slopes * weight[:, None]), slopes.T @ (now * weight)
        diag = np.maximum(np.diag(bend), 1e-12)
        while damp < 1e6:
            try:
                move = np.linalg.solve(bend + damp * np.diag(diag), -pull)
            except np.linalg.LinAlgError:
                damp *= 4
                continue
            new = cost((x + move) * unit)
            if np.isfinite(new).all() and total(new) < total(now):
                break
            damp *= 4
        else:
            break
        x, now, damp = x + move, new, damp / 4
        if np.abs(move).max() < 1e-5:
            break
    return x * unit


def whole(z):
    if not (np.isfinite(z) & (z > 0)).all():
        raise ValueError("a point without depth")


def straighten(z, focal, centre=(0.5, 0.5), some_walls=None, **given):
    """The depth after the repair. Every point of `z` must have a depth above 0, as a model gives it."""
    whole(z)
    x, _ = numbers(z, focal, centre, some_walls, **given)
    return z * np.exp(np.tensordot(x, terms(z), 1)).astype(np.float32)


def upright(z, focal, some_walls, tilted=40):
    """Which way is up, and which way the largest wall faces along the floor. Both of length 1. Floor and ceiling tell the first, or two walls that
    meet, or one wall; a photo that shows none of them counts as taken level. `tilted`: degrees that a camera is held off level at most."""
    p = points(z, focal)
    faces = [(facing(p[mask][:: max(1, mask.sum() // 2000)]), mask.sum()) for mask in some_walls]
    level = [(n if n @ UP > 0 else -n) for n, _ in faces if abs(n @ UP) > np.cos(np.radians(tilted))]  # the largest comes first
    if level:
        up = level[0]
    else:
        up = UP
        crossed = [np.cross(a, b) for (a, _), (b, _) in itertools.combinations(faces, 2)]
        crossed = [c / np.linalg.norm(c) * np.sign(c @ UP) for c in crossed if np.linalg.norm(c) > 0.8 and abs(c @ UP) / np.linalg.norm(c) > np.cos(np.radians(tilted))]
        if crossed:
            up = crossed[0]
        elif faces:
            along = UP - (UP @ faces[0][0]) * faces[0][0]
            up = along / np.linalg.norm(along)
    standing = [n for n, _ in faces if abs(n @ up) < 0.3] or [np.array([0.0, 0.0, -1.0])]
    front = standing[0] - (standing[0] @ up) * up
    return up, front / np.linalg.norm(front)
