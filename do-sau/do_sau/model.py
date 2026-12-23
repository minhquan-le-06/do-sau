"""Depth Anything V2 Small on the CPU: get the file, load it, run it."""
import hashlib
import os
import pathlib
import platform
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image

NAME = "Depth Anything V2 Small"
URL = (
    "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/"
    "4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx"
)
SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
SIZE = 99_060_839
FOLDER = pathlib.Path(os.environ.get("DO_SAU_MODEL_DIR") or pathlib.Path(__file__).resolve().parents[1] / "models")

PATCH = 14
# Length of the short side the model sees. 518 is what it was trained on.
DETAILS = {"nhanh": 252, "vua": 518, "ky": 770}
# A very wide photo would otherwise need several times the memory of a normal one.
MAX_ASPECT = 2.0

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class ModelError(Exception):
    """A problem with the model that the person can read and act on."""


def fetch(folder=FOLDER, url=URL, sha256=SHA256, size=SIZE, progress=lambda share: None, tries=3):
    """Return the path of the model file, downloading it once. An interrupted download continues where it stopped."""
    folder = pathlib.Path(folder)
    target = folder / f"depth-anything-v2-small-{sha256[:8]}.onnx"
    if target.exists() and target.stat().st_size == size:
        return target
    folder.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    problem = None
    for attempt in range(tries):
        if attempt:
            time.sleep(attempt)
        try:
            have = part.stat().st_size if part.exists() else 0
            if have < size:
                _download(url, part, have, size, progress)
            if _sha256(part) == sha256:
                os.replace(part, target)
                return target
            part.unlink()
            problem = "tệp tải về bị hỏng"
        except (OSError, urllib.error.URLError) as error:
            problem = str(getattr(error, "reason", None) or error)
    raise ModelError(
        f"Chưa tải được mô hình ({problem}). Kiểm tra mạng rồi bấm Thử lại. Phần đã tải được giữ nguyên."
    )


def _download(url, part, have, size, progress):
    request = urllib.request.Request(url, headers={"User-Agent": "do-sau"})
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=30) as reply:
        resumed = reply.status == 206
        done = have if resumed else 0
        with open(part, "ab" if resumed else "wb") as file:
            while chunk := reply.read(1 << 18):
                file.write(chunk)
                done += len(chunk)
                progress(min(done / size, 1.0))
    if done < size:
        raise OSError("kết nối bị ngắt giữa chừng")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def input_size(width, height, short_side):
    """Size the model sees: same shape as the photo, short side near `short_side`, both sides multiples of 14."""
    scale = short_side / min(width, height)
    longest = short_side * MAX_ASPECT
    if max(width, height) * scale > longest:
        scale = longest / max(width, height)
    return tuple(max(PATCH, round(side * scale / PATCH) * PATCH) for side in (width, height))


class DepthModel:
    """Loaded once. `predict` may be called from several threads and runs one photo at a time."""

    def __init__(self, path):
        try:
            import onnxruntime
        except ImportError as error:
            raise ModelError(
                "Máy thiếu thư viện để chạy mô hình. Trên Windows, cài Microsoft Visual C++ Redistributable (x64) "
                "từ https://aka.ms/vs/17/release/vc_redist.x64.exe rồi mở lại app. "
                f"Chi tiết: {error}"
            ) from error
        options = onnxruntime.SessionOptions()
        options.log_severity_level = 3
        # Named explicitly, so a GPU build of the library would still run on the CPU here.
        self.session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.lock = threading.Lock()

    @property
    def providers(self):
        return self.session.get_providers()

    def predict(self, photo, detail="vua"):
        """Relative inverse depth (larger is nearer) as float32, and the seconds the network itself took."""
        depth, seconds = self._run(photo, DETAILS[detail])
        if detail == "ky":
            broad, more = self._run(photo, DETAILS["vua"])
            return settle(depth, broad), seconds + more
        return depth, seconds

    def _run(self, photo, short_side):
        size = input_size(*photo.size, short_side)
        pixels = np.asarray(photo.resize(size, Image.Resampling.BICUBIC), np.float32) / 255
        batch = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None]
        with self.lock:
            started = time.perf_counter()
            depth = self.session.run(None, {self.input_name: batch})[0]
            seconds = time.perf_counter() - started
        return depth.squeeze().astype(np.float32), seconds


def settle(fine, broad):
    """The edges of `fine`, made from a large input, on the overall shape of `broad`, made from the usual one.

    On 300 photos with measured depth the large input gave sharper edges but not a truer scene, and on bare walls a worse one.
    So the two are compared as a coarse grid, and `fine` is bent until its grid agrees with that of `broad`."""
    height, width = fine.shape
    broad = cv2.resize(broad, (width, height), interpolation=cv2.INTER_CUBIC)
    spread = float(np.var(fine, dtype=np.float64))
    slope = float(np.mean((fine - fine.mean()) * (broad - broad.mean()), dtype=np.float64)) / spread if spread > 1e-9 else 0.0
    if slope <= 0:  # nothing in common: trust the usual input alone
        return broad
    fine = (fine - fine.mean()) * slope + broad.mean()
    cells = [max(1, round(side * 20 / min(width, height))) for side in (width, height)]
    bend = cv2.resize(broad - fine, cells, interpolation=cv2.INTER_AREA)
    return (fine + cv2.resize(bend, (width, height), interpolation=cv2.INTER_CUBIC)).astype(np.float32)


def cpu_name():
    try:
        if platform.system() == "Windows":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "CPU"
