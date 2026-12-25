"""The models of the tab that measures rooms. They tell depth in metres, once they know the lens."""
import dataclasses
import threading
import time

import cv2
import numpy as np

from . import glass, model, room

LONGEST = 640  # points along the long side of what the page gets


def framed(pixels, high, wide, colour, way=cv2.INTER_LINEAR):
    """The photo as large as it fits, in the middle of an empty frame, and where in it: top, left, height, width."""
    scale = min(high / pixels.shape[0], wide / pixels.shape[1])
    size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)
    top, left = (high - size[1]) // 2, (wide - size[0]) // 2
    frame = np.broadcast_to(np.float32(colour), (high, wide, 3)).copy()
    frame[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=way)
    return frame, (top, left, size[1], size[0])


def cut(out, frame, place):
    """The part of an answer for the whole frame that belongs to the photo."""
    (high, wide), (top, left, height, width) = frame, place
    return out[top * out.shape[0] // high : (top + height) * out.shape[0] // high, left * out.shape[1] // wide : (left + width) * out.shape[1] // wide].astype(np.float32)


class Metric3D:
    """Metric3D v2. The file takes colours from 0 to 255 and does the rest inside."""

    FRAME = 616, 1064  # height and width of the pictures it was trained on
    CANONICAL = 1000  # it answers for a camera with a focal length of this many points of that picture
    MEAN = np.array([123.675, 116.28, 103.53], np.float32)  # colour of the empty part of the frame

    def __init__(self, path):
        self.session = model.open_session(path)

    def look(self, photo):
        """Depth for a lens of 1 photo height. For another lens all depths grow with its focal length."""
        filled, place = framed(np.asarray(photo), *self.FRAME, self.MEAN)
        out = self.session.run(["predicted_depth"], {"pixel_values": filled.transpose(2, 0, 1)[None]})[0].squeeze()
        return np.maximum(cut(out, self.FRAME, place), 1e-3) * place[2] / self.CANONICAL


class DepthAnything3:
    """Depth Anything 3, the one that tells metres. It knows the size of things better than Metric3D, and Metric3D knows shapes better."""

    FRAME = 504, 504  # the file takes nothing else. A photo that is pulled to a square comes out up to 15 % too far away
    CANONICAL = 300

    def __init__(self, path):
        self.session = model.open_session(path)

    def look(self, photo):
        filled, place = framed(np.asarray(photo), *self.FRAME, model.MEAN * 255, cv2.INTER_AREA)
        out = self.session.run(["depth"], {"image": ((filled / 255 - model.MEAN) / model.STD).transpose(2, 0, 1)[None]})[0].squeeze()
        return np.maximum(cut(out, self.FRAME, place), 1e-3) * place[2] / self.CANONICAL


@dataclasses.dataclass(frozen=True)
class File:
    name: str
    url: str
    sha256: str
    size: int
    opens: type = Metric3D

    def path(self):
        return model.FOLDER / f"{self.name}-{self.sha256[:8]}.onnx"

    def here(self):
        path = self.path()
        return path.exists() and path.stat().st_size == self.size


@dataclasses.dataclass(frozen=True)
class Kind:
    files: tuple  # the first one says how large the room is
    # How far off lengths usually are, in percent, with 0, 1, 2 and 3 lengths known, by whether the lens was read or guessed: the middle between
    # 184 photos of four sources and 130 of rooms from a tablet, measured through this app in projects/phong-3d (app.json).
    off: dict


HUB = "https://huggingface.co/"
SMALL = File("metric3d-v2-small", f"{HUB}onnx-community/metric3d-vit-small/resolve/ee63b95d92d2f629b3e019e88f57eea7c1e97d4b/onnx/model.onnx", "674a665052f01bb2b64687200182f3380f0a462f4b6ef2e51fefd06c84d8ee75", 150_739_433)
LARGE = File("metric3d-v2-large", f"{HUB}onnx-community/metric3d-vit-large/resolve/7d679e55ebc155d3f7c919371f0784080fb5f5bd/onnx/model.onnx", "ff807ca7bd2be264e2b44084987f0f4f27c0ffb3938174ba1f5558b8dbb279a6", 1_649_033_274)
SIZE = File("depth-anything-3-metric", f"{HUB}Heliosoph/da3metric-large-onnx/resolve/159aa982e543db46b672e196d3658f1d39a258b6/model_fp16.onnx", "aa3cd58f4033728a8078271b248a1f4622ffb0b64802d718514ffd8bddc54e0d", 669_065_321, DepthAnything3)
KINDS = {
    "nho": Kind((SMALL,), {"read": [13, 5, 5, 4], "guessed": [13, 6, 6, 5]}),
    "vua": Kind((SIZE, SMALL), {"read": [0, 0, 0, 0], "guessed": [0, 0, 0, 0]}),
    "lon": Kind((SIZE, LARGE), {"read": [0, 0, 0, 0], "guessed": [0, 0, 0, 0]}),
}


def mean(depths):
    """The middle way between several answers, each brought to the size of the first one before. They err in different places."""
    height, width = max((z.shape for z in depths), key=lambda shape: shape[0] * shape[1])
    first, *others = (np.log(cv2.resize(z, (width, height), interpolation=cv2.INTER_LINEAR)) for z in depths)
    return np.exp(np.mean([first, *(z + np.median(first - z) for z in others)], 0))


class RoomModel:
    """What several networks make of a photo together. Loaded once, and runs one photo at a time."""

    def __init__(self, networks, finder=None):
        self.networks, self.finder = networks, finder  # the finder says where there is glass
        self.lock = threading.Lock()

    def look(self, photo):
        """Depth for a lens of 1 photo height, with panes of glass in their place, and the seconds it took."""
        with self.lock:
            started = time.perf_counter()
            z = mean([network.look(photo) for network in self.networks])
            if self.finder:
                z = glass.put_back(z, self.finder.look(photo, z.shape))
            return z, time.perf_counter() - started


def open_kind(kind, paths):
    return RoomModel([file.opens(path) for file, path in zip(kind.files, paths)], glass.Finder())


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
