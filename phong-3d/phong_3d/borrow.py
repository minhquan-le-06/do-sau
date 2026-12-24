"""A quick trial: is the app's model with the shift taken from Metric3D better than either alone? It is not better than Metric3D.
`python -m phong_3d.borrow DATA OUT`.

Per photo the middle error of all lengths, with the true focal length; then the middle over all photos."""
import concurrent.futures
import pathlib
import sys

import numpy as np

from . import data, geometry, measure

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "do-sau"))


def one_photo(job):
    room, raw, metres = data.read_room(*job[:3]), *(np.load(path)[key] for path, key in job[3:])
    guess, d = measure.app_distance(raw, room.z.shape)
    metres, pairs = data.fit(metres, room.z.shape), measure.pick_lengths(room)
    shift = geometry.true_shift(d, metres)  # the shift that fits the other model, not the measured depth
    if pairs is None or shift is None:
        return None
    borrowed = 1 / (d + shift)
    borrowed *= np.median(metres / borrowed)
    middle = lambda z, scale: float(np.nanmedian(measure.errors(measure.lengths(geometry.points(z, room.focal, room.centre), pairs), pairs, scale)))
    return middle(guess, "one"), middle(borrowed, "one"), middle(borrowed, "none"), middle(metres, "one")


def main():
    root, out = map(pathlib.Path, sys.argv[1:3])
    files = lambda source, name: ((out / "app" / source / f"{name}.npz", "raw"), (out / "metric3d" / source / f"{name}.npz", "z"))
    jobs = [(f, s, c, *files(s, f.name)) for f, s, c in data.find_rooms(root) if all(path.exists() for path, _ in files(s, f.name))]
    if not jobs:
        sys.exit("No photo has answers of both models.")
    with concurrent.futures.ProcessPoolExecutor() as pool:
        rows = np.array([row for row in pool.map(one_photo, jobs) if row])
    for name, value in zip(("the app's shift, one known length", "Metric3D's shift, one known length", "Metric3D's shift and size, no known length", "Metric3D alone, one known length"), np.median(rows, 0)):
        print(f"{name}: {value:.1%} ({len(rows)} photos)")


if __name__ == "__main__":
    main()
