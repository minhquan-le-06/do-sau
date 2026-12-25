"""Turns what the kernel brought back into answers like those of predict.py: `python -m phong_3d.unpack large.zip OUT`.

The kernel asked each model in four ways: the frame it was trained on or a snug one of the photo's own shape, each also with the photo mirrored.
Kept are each way of looking once and the means over ways, as OUT/<model>-<way>/, so that steps.py and rooms.py can compare them.

    python -m phong_3d.unpack da3-large.zip OUT

does the same with what others.py wrote: OUT/<model>/, OUT/<model>-alone/ where the model was not told the lens, OUT/<model>-together/ for the
photos of a room shown at once, and OUT/<model>/lenses.json, the focal lengths that the model itself saw in the photos."""
import io
import pathlib
import sys
import zipfile

import numpy as np

from . import data

MIXES = {"base": ("base",), "snug": ("snug",), "base2": ("base", "flip"), "snug2": ("snug", "snugflip"), "all4": ("base", "flip", "snug", "snugflip")}


def read(archive, name):
    """Logarithm of the metres, see `keep` in kernel/shapes.py."""
    return np.cumsum(np.load(io.BytesIO(archive.read(name)))["steps"].astype(np.int32), axis=1) / 2000


def pack(z):
    """0.05 % steps, as differences from point to point: those are small, so they pack well. The photo itself is never kept."""
    longest = max(z.shape)
    if longest > data.WIDTH:
        z = data.fit(z, (round(z.shape[0] * data.WIDTH / longest), round(z.shape[1] * data.WIDTH / longest)))
    return np.diff(np.round(np.log(np.maximum(z, 1e-3)) * 2000).astype(np.int16), axis=1, prepend=np.int16(0))


def others(archive, name, out):
    """See `write` in others.py."""
    photos = [entry for entry in archive.namelist() if entry.endswith(".npz")]
    for photo in photos:
        said = np.load(io.BytesIO(archive.read(photo)))
        depths = {key: np.exp(np.cumsum(said[key].astype(np.int32), axis=1) / 2000).astype(np.float32) for key in said.files if key.startswith("z")}
        rest = {key: said[key] for key in said.files if key not in depths}
        place = photo.removeprefix("together/")
        for key, z in depths.items():
            target = out / (name + key[1:] + ("-together" if place != photo else "")) / place
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, z=z.astype(np.float16), **rest)
    if "lenses.json" in archive.namelist():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "lenses.json").write_bytes(archive.read("lenses.json"))
    return len(photos)


def main():
    source, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    with zipfile.ZipFile(source) as archive:
        if "lenses.json" in archive.namelist():
            print(others(archive, source.stem, out), "answers")
            return
        photos = sorted({name.split("/", 1)[1] for name in archive.namelist()})
        for photo in photos:
            ways = {way: read(archive, f"{way}/{photo}") for way in MIXES["all4"]}
            # The two frames are cut to the photo at whole points, which can differ by a row or a column.
            ways = {way: data.fit(z, ways["base"].shape) for way, z in ways.items()}
            for mix, some in MIXES.items():
                target = out / f"{source.stem}-{mix}" / photo
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez(target, z=np.exp(np.mean([ways[way] for way in some], 0)).astype(np.float16))
    print(len(photos), "photos")


if __name__ == "__main__":
    main()
