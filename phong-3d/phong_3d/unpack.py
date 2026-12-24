"""Turns what the kernel brought back into answers like those of predict.py: `python -m phong_3d.unpack large.zip OUT`.

The kernel asked each model in four ways: the frame it was trained on or a snug one of the photo's own shape, each also with the photo mirrored.
Kept are each way of looking once and the means over ways, as OUT/<model>-<way>/, so that steps.py and rooms.py can compare them."""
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


def main():
    source, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    with zipfile.ZipFile(source) as archive:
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
