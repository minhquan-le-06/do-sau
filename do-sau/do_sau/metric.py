"""The second model, for the tab that measures rooms: Metric3D v2 tells depth in metres, once it knows the lens."""
import dataclasses
import threading
import time

import cv2
import numpy as np

from . import lens, model, room

FRAME = 616, 1064  # height and width of the pictures it was trained on
CANONICAL = 1000  # it answers for a camera with a focal length of this many points of that picture
MEAN = np.array([123.675, 116.28, 103.53], np.float32)  # colour of the empty part of the frame. The files take 0 to 255 and do the rest inside
LONGEST = 640  # points along the long side of what the page gets


@dataclasses.dataclass(frozen=True)
class File:
    name: str
    url: str
    sha256: str
    size: int
    # How far off lengths usually are, in percent, with 0, 1, 2 and 3 lengths known, by whether the lens was read or guessed: the middle between
    # 184 photos of four sources and 130 of rooms from a tablet, measured through this app in projects/phong-3d (app.json).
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


class MetricModel:
    """Loaded once. Runs one photo at a time."""

    def __init__(self, path):
        self.session = model.open_session(path)
        self.lock = threading.Lock()

    def look(self, photo):
        """Depth for a lens of 1 photo height, and the seconds it took. For another lens all depths grow with its focal length."""
        pixels = np.asarray(photo)
        high, wide = FRAME
        scale = min(high / pixels.shape[0], wide / pixels.shape[1])
        size = round(pixels.shape[1] * scale), round(pixels.shape[0] * scale)
        top, left = (high - size[1]) // 2, (wide - size[0]) // 2
        filled = np.broadcast_to(MEAN, (high, wide, 3)).copy()
        filled[top : top + size[1], left : left + size[0]] = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR)
        with self.lock:
            started = time.perf_counter()
            out = self.session.run(["predicted_depth"], {self.session.get_inputs()[0].name: filled.transpose(2, 0, 1)[None]})[0].squeeze()
            seconds = time.perf_counter() - started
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
