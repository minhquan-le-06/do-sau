"""The second model, for the tab that measures rooms: Metric3D v2 tells depth in metres, once it knows the lens.

It was trained on pictures of one shape, so a photo is put in the middle of such a frame. The files as they come spend more than half of their work
on the empty part of it when the photo is upright. graphs/ holds the same networks with a way to leave most of that out, without their weights:
those stay in the files that were fetched. Made and measured in the folder phong-3d beside this app: phong_3d/lean.py and note 08."""
import dataclasses
import pathlib
import shutil
import threading
import time

import cv2
import numpy as np

from . import lens, model, room

FRAME = 616, 1064  # height and width of the pictures it was trained on
CANONICAL = 1000  # it answers for a camera with a focal length of this many points of that picture
MEAN = np.array([123.675, 116.28, 103.53], np.float32)  # colour of the empty part of the frame. The files take 0 to 255 and do the rest inside
PATCH = 14  # points: the network sees a picture as squares of this size
OWN = 5  # things it keeps track of besides the squares
FEW = 1 / 10  # with less of the frame than this empty there is nothing to win, and all of it stays
MARGIN = 2  # empty squares around the photo that the last part of the network sees as well
GRAPHS = pathlib.Path(__file__).with_name("graphs")
LONGEST = 640  # points along the long side of what the page gets


@dataclasses.dataclass(frozen=True)
class File:
    name: str
    url: str
    sha256: str
    size: int
    # How far off lengths usually are, in percent, with 0, 1, 2 and 3 lengths known, by whether the lens was read or guessed: the middle between
    # 184 photos of four sources and 130 of rooms from a tablet, measured through this app in projects/phong-3d (app.json, results-lean.json).
    off: dict

    def path(self):
        return model.FOLDER / f"{self.name}-{self.sha256[:8]}.onnx"

    def here(self):
        path = self.path()
        return path.exists() and path.stat().st_size == self.size


HOME = "https://huggingface.co/onnx-community/metric3d-vit-"
FILES = {
    "nho": File("metric3d-v2-small", f"{HOME}small/resolve/ee63b95d92d2f629b3e019e88f57eea7c1e97d4b/onnx/model.onnx", "674a665052f01bb2b64687200182f3380f0a462f4b6ef2e51fefd06c84d8ee75", 150_739_433, {"read": [13, 5, 5, 4], "guessed": [13, 6, 6, 5]}),
    "lon": File("metric3d-v2-large", f"{HOME}large/resolve/7d679e55ebc155d3f7c919371f0784080fb5f5bd/onnx/model.onnx", "ff807ca7bd2be264e2b44084987f0f4f27c0ffb3938174ba1f5558b8dbb279a6", 1_649_033_274, {"read": [11, 4, 4, 3], "guessed": [11, 6, 5, 4]}),
}


def squares(top, left, height, width, every):
    """For a photo that lies there in the frame: what the network in graphs/ has to be told, and the part of the frame that it then answers for
    (top, left, height, width in points). Of the empty squares, one in each block of `every` by `every` is kept and counts for the others."""
    down, across = (side // PATCH for side in FRAME)
    rows, columns = np.arange(down), np.arange(across)
    photo = np.outer((rows * PATCH < top + height) & ((rows + 1) * PATCH > top), (columns * PATCH < left + width) & ((columns + 1) * PATCH > left))
    if (~photo).mean() < FEW:
        every, margin = 1, max(FRAME)
    else:
        margin = MARGIN
    kept = photo | np.outer(rows % every == every // 2, columns % every == every // 2)
    y, x = np.nonzero(kept)
    empty = np.flatnonzero(~photo[y, x])
    place = np.zeros(kept.shape, np.int64)  # which of the kept squares speaks for each one: itself, or the closest empty one
    place[kept] = np.arange(len(y))
    lost = np.argwhere(~kept)
    if len(lost):
        place[~kept] = empty[((lost[:, None] - np.stack([y[empty], x[empty]], 1)) ** 2).sum(2).argmin(1)]
    inside = np.argwhere(photo)
    low, high = np.maximum(inside.min(0) - margin, 0) // 2 * 2, np.minimum((inside.max(0) + margin + 2) // 2 * 2, (down, across))  # even, as the last part halves it
    back = place[low[0] : high[0], low[1] : high[1]]
    for_all = np.ones(OWN + len(y), np.float32)
    for_all[OWN + empty] = np.bincount(place[~photo], minlength=len(y))[empty]
    own = np.arange(OWN)
    told = {"keep": np.concatenate([own, OWN + y * across + x]), "back": np.concatenate([own, OWN + back.ravel()]), "grid": np.array(back.shape), "weigh": np.log(for_all)}
    return told, (*(low * PATCH).tolist(), *((high - low) * PATCH).tolist())


def open_lean(path):
    """The network from graphs/ on top of the weights in this file. None when there is none, or this computer can't open it."""
    graph = GRAPHS / f"{path.stem}.onnx"
    if not graph.exists():
        return None
    beside = path.with_name(f"{path.stem}.graph.onnx")  # it has to lie next to the weights
    try:
        if not beside.exists() or beside.read_bytes() != graph.read_bytes():
            shutil.copyfile(graph, beside)
        return model.open_session(beside, hold=False)
    except Exception as error:  # the fetched file alone answers as well, only later
        print(f"  Dùng mô hình đo phòng theo cách thường: {error}", flush=True)
        return None


class MetricModel:
    """Loaded once. Runs one photo at a time."""

    def __init__(self, path):
        self.path = path
        self.session = open_lean(path) or model.open_session(path, hold=False)
        self.every = int(self.session.get_modelmeta().custom_metadata_map.get("every", 0))  # see squares(); 0: the file as it was fetched
        self.lock = threading.Lock()

    def _ask(self, picture, place):
        """The network's answer, and the part of the frame that it is for."""
        told, seen = squares(*place, self.every) if self.every else ({}, (0, 0, *FRAME))
        return self.session.run(["predicted_depth"], {self.session.get_inputs()[0].name: picture, **told})[0].squeeze(), seen

    def look(self, photo):
        """Depth for a lens of 1 photo height, and the seconds it took. For another lens all depths grow with its focal length."""
        pixels = np.asarray(photo)
        high, wide = FRAME
        scale = min(high / pixels.shape[0], wide / pixels.shape[1])
        size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)
        top, left = (high - size[1]) // 2, (wide - size[0]) // 2
        filled = np.broadcast_to(MEAN, (high, wide, 3)).copy()
        filled[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
        picture = filled.transpose(2, 0, 1)[None]
        with self.lock:
            started = time.perf_counter()
            try:
                out, seen = self._ask(picture, (top, left, size[1], size[0]))
            except Exception as error:
                if not self.every:
                    raise
                print(f"  Dùng mô hình đo phòng theo cách thường: {error}", flush=True)
                self.session = None  # or two of them would be in memory
                self.session, self.every = model.open_session(self.path, hold=False), 0
                out, seen = self._ask(picture, (top, left, size[1], size[0]))
            seconds = time.perf_counter() - started
        top, left, high, wide = top - seen[0], left - seen[1], *seen[2:]  # from here on in the part that was answered
        part = np.s_[top * out.shape[0] // high : (top + size[1]) * out.shape[0] // high, left * out.shape[1] // wide : (left + size[0]) * out.shape[1] // wide]
        return np.maximum(out[part].astype(np.float32), 1e-3) * size[1] / CANONICAL, seconds


def build(raw, focal):
    """The room for this lens: depth with its walls put right, up, and the way the main wall faces."""
    height, width = (max(16, round(side * LONGEST / max(raw.shape))) for side in raw.shape)
    z = cv2.resize(raw, (width, height), interpolation=cv2.INTER_LINEAR) * np.float32(focal)
    walls = room.walls(z, (focal, focal))
    z = room.straighten(z, (focal, focal), some_walls=walls)
    return z, *room.upright(z, (focal, focal), walls)


def pack(z):
    """Steps of 0.025 % as whole numbers of 16 bits, lowest byte first. static/room.js undoes it."""
    return np.clip(np.round(np.log(z) * 4000) + 32768, 0, 65535).astype("<u2").tobytes()
