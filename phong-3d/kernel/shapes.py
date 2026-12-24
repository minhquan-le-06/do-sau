"""Kaggle kernel: Metric3D in three sizes over the bench photos and the tablet photos. Built by kernel/build.py, which puts the package in PACKAGE.

No photo leaves the kernel: only what the models say is kept, as whole numbers of a logarithmic scale."""
import base64
import io
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import zipfile

PACKAGE = "@PACKAGE@"
PLAN = "@PLAN@"
TRY = "@TRY@" == "yes"  # a few photos on the GPU, to see that it works and how fast it is
LONGEST = 3 * 3600  # seconds after which no further model is started
QUICK = "@QUICK@" == "yes"
here = pathlib.Path(os.environ.get("SHAPES_HERE", "/kaggle/working"))
work = pathlib.Path(os.environ.get("SHAPES_TMP", "/tmp/shapes"))
began = time.time()


# With the newest versions the GPU of this kernel (T4) found no way to run a convolution, and everything went on, 100 times slower, on the CPU.
GPU = "onnxruntime-gpu[cuda,cudnn]==1.22.0", "nvidia-cudnn-cu12==9.5.0.50"


def say(*words):
    print(f"[{time.time() - began:.0f} s]", *words, flush=True)


if not QUICK:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *GPU, "rerun-sdk==0.47.0", "av"], check=True)
work.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE))).extractall(work / "code", filter="data")
sys.path.insert(0, str(work / "code"))

import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from phong_3d import data, predict  # noqa: E402

DATA = pathlib.Path(os.environ.get("SHAPES_DATA", work / "data"))
if not QUICK:
    onnxruntime.preload_dlls(directory="")  # the CUDA libraries installed with it, not those of torch
    for name in ("iBims-1",) if TRY else ("iBims-1", "NYUv2", "DIODE", "ETH3D"):
        zipfile.ZipFile(hf_hub_download("Ruicheng/monocular-geometry-evaluation", f"{name}.zip", repo_type="dataset")).extractall(DATA)
    say("bench photos there")
    for more in () if TRY else (("--rooms", "60", "--photos", "5"), ("--rooms", "30", "--photos", "10", "--walk")):
        subprocess.run([sys.executable, "-m", "phong_3d.tablet", str(DATA), "--side-by-side", "4", *more], cwd=work / "code", check=True)
    say("tablet photos there")
jobs = data.find_rooms(DATA, 150) + data.find_tablet_rooms(DATA, ("tablet-test", "tablet-tune", "walk-test", "walk-tune"))
if QUICK or TRY:
    jobs = jobs[:: max(1, len(jobs) // 3)][: 3 if QUICK else 20]
say(len(jobs), "photos")


def keep(archive, name, z, faces):
    """0.05 % steps, as differences from point to point: those are small, so they pack well."""
    height = round(z.shape[0] * 640 / max(z.shape)), round(z.shape[1] * 640 / max(z.shape))
    steps = np.round(np.log(np.maximum(data.fit(z, height), 1e-3)) * 2000).astype(np.int16)
    packed = io.BytesIO()
    small = [data.fit(faces[..., i], (height[0] // 2, height[1] // 2)) for i in range(3)]
    np.savez_compressed(packed, steps=np.diff(steps, axis=1, prepend=np.int16(0)), faces=np.round(np.stack(small, -1) * 127).astype(np.int8))
    archive.writestr(name, packed.getvalue())


for entry in PLAN.split(","):
    model, file, frames = entry.split(":")
    if time.time() - began > LONGEST:
        say("no time left for", model)
        break
    started = time.time()
    path = hf_hub_download(f"onnx-community/metric3d-vit-{model}", file)
    net = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"] if QUICK else ["CUDAExecutionProvider", "CPUExecutionProvider"])
    net.disable_fallback()  # better no answer than one from the CPU after hours
    if not QUICK and net.get_providers()[0] != "CUDAExecutionProvider":
        sys.exit("The GPU is not used")
    half = "float16" in net.get_inputs()[0].type
    say(model, net.get_inputs()[0].type)
    with zipfile.ZipFile(here / f"{model}.zip", "w") as archive:
        for number, (folder, source, scene) in enumerate(jobs):
            room = data.read_room(folder, source, scene)
            photo = np.asarray(room.photo)
            for way in frames.split("+"):
                frame = predict.snug(*room.photo.size) if way.startswith("snug") else predict.TRAINED
                z, faces = predict.ask_metric3d(net, photo, room.focal[1], frame, way.endswith("flip"), half)
                if not np.isfinite(z).all():
                    sys.exit(f"{model} {way} {folder}: not a number")
                keep(archive, f"{way}/{source}/{data.answer('', '', folder, source).stem}.npz", z, faces)
            if number % (5 if TRY else 100) == 0:
                say(model, number)
    del net
    say(model, f"{(time.time() - started) / len(jobs):.2f} s a photo")
say("METRIC=0 done")
