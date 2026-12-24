"""Errors of lengths and walls in one photo, with the truth put in the place of one part after the other."""
import itertools

import cv2
import numpy as np

from . import data, geometry

PARTS = ("focal", "shift", "scale")
SPANS = (0.3, 0.6, 1.2, 2.4, 4.8)  # metres
ASKED = {"1 short": (1, 0.3, 0.6), "1 long": (1, 1.5, 3), "3 long": (3, 1.5, 3), "5 long": (5, 1.5, 3)}
REFERENCE = (0.5, 2.5)  # what a person can measure quickly and find in the photo: a table, a door


def pick_lengths(room, each=60, seed=0, close=0.5):
    """Pairs of points of the photo, as many short as long ones, and the metres between them. Not at edges, where the measured depth is unsure too.
    `close`: the share of candidates that lie near each other in the photo. It matters: the errors of a close pair at different depths are large."""
    calm = ~geometry.edges(room.z)
    places = np.argwhere(calm)
    if len(places) < 1000:
        return None
    rng = np.random.default_rng(seed)
    a, b = (places[rng.integers(0, len(places), 60000)] for _ in range(2))
    near = rng.random(60000) < close  # points that are close together in the photo, or hardly any short length would be found
    b[near] = a[near] + rng.integers(-60, 61, (near.sum(), 2))
    inside = (b >= 0).all(1) & (b < room.z.shape).all(1)
    a, b = a[inside], b[inside]
    fine = calm[b[:, 0], b[:, 1]]
    a, b = a[fine], b[fine]
    p = geometry.points(room.z, room.focal, room.centre)
    true = np.linalg.norm(p[a[:, 0], a[:, 1]] - p[b[:, 0], b[:, 1]], axis=1)
    keep = np.concatenate([np.flatnonzero((true >= low) & (true < high))[:each] for low, high in itertools.pairwise(SPANS)])
    if len(keep) < each or ((true[keep] > REFERENCE[0]) & (true[keep] < REFERENCE[1])).sum() < 20:
        return None
    return a[keep], b[keep], true[keep]


def lengths(p, pairs):
    a, b, _ = pairs
    return np.linalg.norm(p[a[:, 0], a[:, 1]] - p[b[:, 0], b[:, 1]], axis=1)


def references(pairs, count=20, seed=1):
    true = pairs[2]
    fit = np.flatnonzero((true > REFERENCE[0]) & (true < REFERENCE[1]))
    return np.random.default_rng(seed).choice(fit, count, replace=False)


def errors(found, pairs, scale):
    """Relative errors of all lengths. `scale`: "one", from a single known length, once for each of 20 of them; "best", from all; "none", metres as they are."""
    true = pairs[2]
    ratio = np.maximum(found, 1e-6) / true
    if scale == "one":
        known = references(pairs)
        off = np.abs(ratio[None] / ratio[known][:, None] - 1)
        off[np.arange(len(known)), known] = np.nan  # the reference itself is no measurement
        return off
    return np.abs(ratio / (np.median(ratio) if scale == "best" else 1) - 1)[None]


def by_references(found, pairs, count, low, high, seed=2):
    """Middle error of all lengths when a person measures `count` lengths between `low` and `high` metres; over 40 such choices."""
    ratio, fit = np.maximum(found, 1e-6) / pairs[2], np.flatnonzero((pairs[2] >= low) & (pairs[2] < high))
    if len(fit) < 10:
        return np.nan
    rng = np.random.default_rng(seed)
    return float(np.median([np.median(np.abs(ratio / np.median(ratio[rng.choice(fit, count, replace=False)]) - 1)) for _ in range(40)]))


def app_distance(raw, shape, shift=None):
    """What the app makes of the model's numbers: distances up to a scale. `shift`: the true one, else the app's own guess."""
    from do_sau import imaging

    d = data.fit(imaging.normalise(raw), shape)
    return 1 / (d + (imaging.beyond(raw) if shift is None else shift)), d


def take_away_bend(z, true, share=0.1):
    """z without its slow drift from the truth: what is left are errors smaller than about a tenth of the photo."""
    known = np.isfinite(true)
    off = np.where(known, np.log(np.maximum(z, 1e-6) / np.where(known, true, 1)), 0).astype(np.float32)
    off = np.where(known, np.clip(off - np.median(off[known]), -0.7, 0.7), 0).astype(np.float32)
    size = share * z.shape[1]
    drift = cv2.GaussianBlur(off, (0, 0), size) / np.maximum(cv2.GaussianBlur(known.astype(np.float32), (0, 0), size), 1e-3)
    return z * np.exp(-drift)


def by_known(room, guess, best, pairs):
    """Errors of the lengths for each choice of what is known, the rest being guessed as the app does."""
    result = {}
    for known in itertools.chain.from_iterable(itertools.combinations(PARTS, n) for n in range(4)):
        z = best if "shift" in known else guess
        p = geometry.points(z, *((room.focal, room.centre) if "focal" in known else ((geometry.LENS,) * 2, (0.5, 0.5))))
        result[known] = errors(lengths(p, pairs), pairs, "best" if "scale" in known else "one")
    return result


def app_room(room, raw):
    """All about one photo and the app's model: errors for every choice of what is known, walls, and where the errors sit."""
    pairs = pick_lengths(room)
    guess, d = app_distance(raw, room.z.shape)
    shift = geometry.true_shift(d, room.z)
    if pairs is None or shift is None:
        return None
    best = 1 / (d + shift)
    lens, plain = (geometry.LENS, geometry.LENS), (0.5, 0.5)
    result = {"errors": by_known(room, guess, best, pairs), "true": pairs[2]}
    # The same with other ways to draw the lengths: all of them anywhere in the photo, or all of them close together.
    others = {close: pick_lengths(room, close=close) for close in (0.0, 1.0)}
    result["drawn"] = {close: by_known(room, guess, best, drawn) for close, drawn in others.items() if drawn}
    drift = take_away_bend(best, room.z)
    result["errors"]["no bend"] = errors(lengths(geometry.points(drift, room.focal, room.centre), pairs), pairs, "best")
    p = geometry.points(best, room.focal, room.centre)
    result["references"] = {name: by_references(lengths(p, pairs), pairs, *how) for name, how in ASKED.items()}
    shapes = {
        "measured": (room.z, room.focal, room.centre),
        "naive": (guess, lens, plain),
        "focal": (guess, room.focal, room.centre),
        "shift": (best, lens, plain),
        "both": (best, room.focal, room.centre),
    }
    result["walls"], result["corners"] = wall_errors(room, shapes)
    result["places"] = by_place(best, room.z)
    result["focal"], result["shift"] = room.focal[1], (shift, float(1 / guess.max() - d.min()))
    result["no hint"] = bool(raw.min() <= 0)  # the app reads the shift off the lowest number, and here that says "endless", as under the sky
    return result


def wall_errors(room, shapes):
    """For each way to make points: how bent each flat surface is, and by how many degrees each right corner is wrong."""
    masks = geometry.walls(room.z, room.focal, room.centre)
    bends, corners, true = {}, {}, None
    for name, shape in shapes.items():
        p = geometry.points(*shape)
        flat = [geometry.flatness(p[mask][:: max(1, mask.sum() // 5000)]) for mask in masks]
        bends[name] = [bend for bend, _ in flat]
        angles = np.array([geometry.corner(a[1], b[1]) for a, b in itertools.combinations(flat, 2)])
        true = angles if true is None else true  # the measured room comes first
        corners[name] = list(np.abs(angles - true)[np.abs(true - 90) < 10])
    return bends, corners


def by_place(z, true):
    """Relative error of the distance, by where in the room the point is, after the best scale."""
    known = np.isfinite(true)
    off = np.abs(z / true / np.median((z / true)[known]) - 1)
    edge = known & geometry.edges(true, near=4)
    third, two = np.percentile(true[known], [33, 67])
    calm = known & ~edge
    return {
        name: (float(np.median(off[place])), float(np.mean(np.minimum(off[place], 1))), float(place.sum() / known.sum()))
        for name, place in {"edge": edge, "near": calm & (true < third), "middle": calm & (true >= third) & (true < two), "far": calm & (true >= two)}.items()
        if place.sum() > 100
    }


def metric_room(room, z, focal=None):
    """A model that gives metres: errors with no help at all, and with one known length. `focal`: its own guess, where it has one."""
    pairs = pick_lengths(room)
    if pairs is None:
        return None
    z = data.fit(z, room.z.shape)
    result = {"true": pairs[2], "errors": {}}
    shapes = {"measured": (room.z, room.focal, room.centre), "both": (z, room.focal, room.centre)}
    if focal is not None:
        shapes["own focal"] = (z, (focal, focal), (0.5, 0.5))
    for name in list(shapes)[1:]:
        found = lengths(geometry.points(*shapes[name]), pairs)
        for scale in ("none", "one", "best"):
            result["errors"][name, scale] = errors(found, pairs, scale)
    result["walls"], result["corners"] = wall_errors(room, shapes)
    result["places"] = by_place(z, room.z)
    result["ratio"] = float(np.nanmedian(z / room.z))
    return result
