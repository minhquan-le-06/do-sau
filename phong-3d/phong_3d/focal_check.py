"""Are the focal lengths stated with the data right? `python -m phong_3d.focal_check DATA`.

Most flat surfaces of a room meet at right angles, and only with the true focal length do they come out so. For each source this counts, for
every focal length, how many pairs of measured surfaces meet at 90 degrees, give or take 1.5."""
import itertools
import pathlib
import sys

import numpy as np

from . import data, geometry

TRIED = np.arange(0.6, 2.4, 0.02)


def right_angles(room):
    """One row for each pair of surfaces: is it a right angle at each focal length? Pairs that say nothing about it are left out."""
    normals = []
    p = geometry.points(room.z, (room.focal[0] / room.focal[1], 1.0), room.centre)
    for mask in geometry.walls(room.z, room.focal, room.centre):
        normals.append(geometry._fit_plane(p[mask][:: max(1, mask.sum() // 3000)])[0])
    rows = []
    for a, b in itertools.combinations(normals, 2):
        a, b = (np.stack([n[0] * TRIED, n[1] * TRIED, np.full(len(TRIED), n[2])], 1) for n in (a, b))
        cosine = np.abs((a * b).sum(1)) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
        if np.ptp(cosine) > 0.15:
            rows.append(cosine < np.sin(np.radians(1.5)))
    return rows


def main():
    rooms = data.find_rooms(sys.argv[1], 150)
    for source in sorted({source for _, source, _ in rooms}):
        rows, stated = [], []
        for place in [place for place in rooms if place[1] == source][::3]:
            room = data.read_room(*place)
            rows += right_angles(room)
            stated.append(room.focal[1])
        votes = np.sum(rows, 0)
        print(f"{source}: stated {np.median(stated):.2f}, most right angles at {TRIED[votes.argmax()]:.2f} ({votes.max()} of {len(rows)} pairs)")


if __name__ == "__main__":
    main()
