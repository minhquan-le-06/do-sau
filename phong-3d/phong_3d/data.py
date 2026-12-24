"""Photos of rooms whose depth was measured, in the form of huggingface.co/datasets/Ruicheng/monocular-geometry-evaluation.

A photo is a folder with image.jpg, depth.png and meta.json. Any other
photo with measured depth can be added in that form."""
import dataclasses
import json
import pathlib

import cv2
import numpy as np
from PIL import Image

# ETH3D has halls, a courtyard and a meadow in one set. These are the ones under a roof, as its authors list them.
ETH3D_INDOOR = ("delivery_area", "kicker", "office", "pipes", "relief", "relief_2", "terrains")
WIDTH = 640  # measured depth is thinned out to this, so that every source has about the same number of points


@dataclasses.dataclass
class Room:
    source: str
    name: str
    scene: str  # photos of one scene resemble each other, so they count together when it comes to certainty
    photo: Image.Image
    z: np.ndarray  # metres along the view, NaN where nothing was measured
    focal: tuple  # across and down, both in heights of the photo
    centre: tuple  # across in widths, down in heights


def read_depth(path):
    """Metres from a 16-bit picture on a logarithmic scale: 0 is unknown, 65535 endlessly far."""
    image = Image.open(path)
    near, far, unit = (float(image.info.get(key, 1)) for key in ("near", "far", "unit"))
    steps = np.asarray(image).astype(np.float64)
    metres = unit * near ** (1 - (steps - 1) / 65533) * far ** ((steps - 1) / 65533)
    metres[(steps == 0) | (steps == 65535)] = np.nan
    return metres.astype(np.float32)


def read_room(folder, source, scene):
    folder = pathlib.Path(folder)
    photo = Image.open(folder / "image.jpg").convert("RGB")
    (fx, _, cx), (_, fy, cy), _ = json.loads((folder / "meta.json").read_text())["intrinsics"]
    z = read_depth(folder / "depth.png")
    if z.shape[1] > WIDTH:  # single points, not means: a mean over the edge of a thing lies in the empty air
        height = round(z.shape[0] * WIDTH / z.shape[1])
        rows = ((np.arange(height) + 0.5) * z.shape[0] / height).astype(int)
        columns = ((np.arange(WIDTH) + 0.5) * z.shape[1] / WIDTH).astype(int)
        z = z[np.ix_(rows, columns)]
    return Room(source, folder.name, scene, photo, z, (fx * photo.width / photo.height, fy), (cx, cy))


def find_rooms(root, most=None):
    """Folders of indoor photos: (folder, source, scene). `most` photos of each source, spread evenly over all of it."""
    root = pathlib.Path(root)
    found = {
        "iBims-1": [(p.parent, p.parent.name) for p in root.glob("iBims-1/*/image.jpg")],
        "NYUv2": [(p.parent, p.parent.name) for p in root.glob("NYUv2/*/image.jpg")],
        "DIODE": [(p.parent, p.parent.parent.name) for p in root.glob("DIODE/val/indoors/*/*/*/image.jpg")],
        "ETH3D": [(p.parent, name) for name in ETH3D_INDOOR for p in root.glob(f"ETH3D/{name}/*/image.jpg")],
    }
    rooms = []
    for source, folders in found.items():
        folders.sort()
        if most and len(folders) > most:
            folders = [folders[int(i)] for i in np.linspace(0, len(folders) - 1, most).round()]
        rooms += [(folder, source, f"{source}/{scene}") for folder, scene in folders]
    return rooms


def find_tablet_rooms(root, sources=("tablet-test", "tablet-tune")):
    """The same for photos from a tablet, see tablet.py. Kept apart, so that results on the four sources stay what they were."""
    found = [(p.parent, source, f"{source}/{p.parent.parent.name}") for source in sources for p in pathlib.Path(root).glob(f"{source}/*/*/image.jpg")]
    return sorted(found, key=lambda job: str(job[0]))


def answer(out, model, folder, source):
    """Where the answer of a model for this photo is kept. Photos of a tablet have only a number, so the room is part of the name."""
    folder = pathlib.Path(folder)
    name = f"{folder.parent.name}-{folder.name}" if source.startswith(("tablet", "walk")) else folder.name
    return pathlib.Path(out) / model / source / f"{name}.npz"


def fit(values, shape):
    """A depth map at another size."""
    return cv2.resize(values.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
