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
WALK = "@WALK@" == "yes"  # the photos for joining instead of the bench
QUICK = "@QUICK@" == "yes"
here = pathlib.Path(os.environ.get("SHAPES_HERE", "/kaggle/working"))
work = pathlib.Path(os.environ.get("SHAPES_TMP", "/tmp/shapes"))
began = time.time()


def say(*words):
    print(f"[{time.time() - began:.0f} s]", *words, flush=True)


if not QUICK:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime-gpu", "rerun-sdk==0.47.0", "av"], check=True)
work.mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE))).extractall(work / "code", filter="data")
sys.path.insert(0, str(work / "code"))

import numpy as np  # noqa: E402
import onnxruntime  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from phong_3d import data, predict  # noqa: E402

DATA = pathlib.Path(os.environ.get("SHAPES_DATA", work / "data"))
if not QUICK:
    import torch  # noqa: F401  its CUDA libraries are the ones onnxruntime finds

    onnxruntime.preload_dlls()
    for name in () if WALK else ("iBims-1", "NYUv2", "DIODE", "ETH3D"):
        zipfile.ZipFile(hf_hub_download("Ruicheng/monocular-geometry-evaluation", f"{name}.zip", repo_type="dataset")).extractall(DATA)
    say("bench photos there")
    subprocess.run([sys.executable, "-m", "phong_3d.tablet", str(DATA), "--side-by-side", "4", *(("--rooms", "30", "--photos", "10", "--walk") if WALK else ("--rooms", "60", "--photos", "5"))], cwd=work / "code", check=True)
    say("tablet photos there")
jobs = data.find_tablet_rooms(DATA, ("walk-test", "walk-tune")) if WALK else data.find_rooms(DATA, 150) + data.find_tablet_rooms(DATA)
if QUICK:
    jobs = jobs[:: max(1, len(jobs) // 3)][:3]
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
    if file.startswith("onnx/model_fp16") and model == "giant2":
        hf_hub_download(f"onnx-community/metric3d-vit-{model}", f"{file}_data")
    path = hf_hub_download(f"onnx-community/metric3d-vit-{model}", file)
    net = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"] if QUICK else ["CUDAExecutionProvider", "CPUExecutionProvider"])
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
            if number % 100 == 0:
                say(model, number)
    del net
say("METRIC=0 done")
