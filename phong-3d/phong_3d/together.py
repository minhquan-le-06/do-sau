"""Photos of one room: do the 3D rooms made from each of them agree? And glass: does the model see the pane or what is behind it?"""
import io
import itertools
import pathlib

import numpy as np
from PIL import Image

from . import data, geometry


def read_poses(path):
    """COLMAP's images.txt: for each photo the rotation and shift that take a point of the room into the camera."""
    poses = {}
    lines = [line for line in pathlib.Path(path).read_text().splitlines() if not line.startswith("#")]
    for line in lines[::2]:
        _, w, x, y, z, *shift, _, name = line.split()
        w, x, y, z = map(float, (w, x, y, z))
        turn = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        poses[pathlib.Path(name).stem] = turn, np.array(shift, float)
    return poses


def shared(one, other, pose_one, pose_other, most=4000):
    """Points of the first photo that the second one sees too: places in both, found with the measured depth of both."""
    calm = np.argwhere(~geometry.edges(one.z))
    calm = calm[:: max(1, len(calm) // most)]
    p = geometry.points(one.z, one.focal, one.centre)[calm[:, 0], calm[:, 1]]
    (turn, shift), (turn2, shift2) = pose_one, pose_other
    q = (p - shift) @ turn @ turn2.T + shift2
    height, width = other.z.shape
    ahead = q[:, 2] > 0.1
    calm, q = calm[ahead], q[ahead]
    column = np.floor((q[:, 0] / q[:, 2] * other.focal[0] * height / width + other.centre[0]) * width).astype(int)
    row = np.floor((q[:, 1] / q[:, 2] * other.focal[1] + other.centre[1]) * height).astype(int)
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    calm, q, row, column = calm[inside], q[inside], row[inside], column[inside]
    seen = np.abs(other.z[row, column] / q[:, 2] - 1) < 0.02  # not hidden behind something else
    seen &= ~geometry.edges(other.z)[row, column]
    return calm[seen], np.stack([row, column], 1)[seen]


def disagreement(one, other, z_one, z_other, pose_one, pose_other, places):
    """How far apart the two photos put the same points, as a share of their distance from the camera; and by which factor their sizes differ."""
    a, b = places
    p = geometry.points(z_one, one.focal, one.centre)[a[:, 0], a[:, 1]]
    q = geometry.points(z_other, other.focal, other.centre)[b[:, 0], b[:, 1]]
    p, q = (p - pose_one[1]) @ pose_one[0], (q - pose_other[1]) @ pose_other[0]
    far = one.z[a[:, 0], a[:, 1]]
    ratios = [np.median(z[c[:, 0], c[:, 1]] / room.z[c[:, 0], c[:, 1]]) for z, c, room in ((z_one, a, one), (z_other, b, other))]
    return float(np.median(np.linalg.norm(p - q, axis=1) / far)), float(abs(np.log(ratios[0] / ratios[1])))


def pairs_of_photos(rooms, poses, most=40):
    """Pairs that share at least a fifth of what they show, from different places, spread over the scene."""
    found = []
    for one, other in itertools.combinations(rooms, 2):
        if one.name not in poses or other.name not in poses:
            continue
        places = shared(one, other, poses[one.name], poses[other.name])
        if len(places[0]) > 800:
            found.append((one, other, places))
    return [found[int(i)] for i in np.unique(np.linspace(0, len(found) - 1, min(most, len(found))).round())] if found else []


def read_glass(path, most=None):
    """Rooms made by computer with glass in them (LayeredDepth-Syn): photo, metres to the first surface, metres to the last one behind it."""
    import pyarrow.parquet

    file, count = pyarrow.parquet.ParquetFile(path), 0
    step = max(1, file.metadata.num_rows // most) if most else 1
    for rows in file.iter_batches(10):
        for row in rows.to_pylist():
            count += 1
            if (count - 1) % step:
                continue
            layers = [np.asarray(Image.open(io.BytesIO(row[f"depth_{k}.png"]["bytes"]))).astype(np.float32)[::2, ::2] / 1000 for k in range(1, 9)]
            first, last = layers[0], layers[0].copy()
            for layer in layers[1:]:
                last = np.where((layer > 0) & (layer < 60), layer, last)
            yield row["__key__"], Image.open(io.BytesIO(row["image.png"]["bytes"])).convert("RGB"), first, last


def through_glass(d, first, last, gap=0.15):
    """Where the model puts a pane: 0 on the glass, 1 on what is behind it. The model's scale and shift come from the points without glass.
    Only panes with something at least `gap` of the distance behind them count, or both answers would look the same."""
    first = np.where(first > 0, first, np.nan)
    clear = np.abs(last / first - 1) < 0.01
    glass = last > first * (1 + gap)
    if glass.sum() < 500 or clear.sum() < 5000:
        return None
    known = np.where(clear & ~geometry.edges(first), first, np.nan)
    shift = geometry.true_shift(d, known)
    if shift is None:
        return None
    z = 1 / (d + shift)
    z *= np.nanmedian(known / z)
    where = (1 / first[glass] - 1 / z[glass]) / (1 / first[glass] - 1 / last[glass])
    off = np.abs(z[glass] / first[glass] - 1)
    return {"where": where, "off glass": float(np.median(off)), "off clear": float(np.nanmedian(np.abs(z / known - 1))), "share": float(glass.mean())}
