"""Kaggle kernel: Metric3D with and without the work on the empty frame, over the bench photos and the tablet photos. Built by kernel/build.py.

No photo leaves the kernel: only what the model says is kept, as whole numbers of a logarithmic scale."""
import base64
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

PACKAGE = "@PACKAGE@"
TRY = "@TRY@" == "yes"  # a few photos, to see that it works and how fast it is
MODEL = "@MODEL@"
CHOICE = "full", "weigh2", "weigh2-crop2", "weigh4", "weigh4-crop2"  # compared on the photos for choosing
TEST = "full", "weigh2", "weigh2-crop2", "weigh4-crop2"
GPU = "onnxruntime-gpu[cuda,cudnn]==1.22.0", "nvidia-cudnn-cu12==9.5.0.50"  # newer ones found no way to run a convolution on the T4, see shapes.py
here, work = pathlib.Path("/kaggle/working"), pathlib.Path("/tmp/lean")
began = time.time()


def say(*words):
    print(f"[{time.time() - began:.0f} s]", *words, flush=True)


subprocess.run([sys.executable, "-m", "pip", "install", "-q", *GPU, "onnx"], check=True)
(work / "models").mkdir(parents=True, exist_ok=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE))).extractall(work / "code", filter="data")
zipfile.ZipFile(next(pathlib.Path("/kaggle/input").rglob("photos.zip"))).extractall(work / "data")
from huggingface_hub import hf_hub_download  # noqa: E402

full, lean = work / "models" / f"{MODEL}.onnx", work / "models" / f"{MODEL}-lean.onnx"
shutil.copy(hf_hub_download(f"onnx-community/metric3d-vit-{MODEL}", "onnx/model.onnx"), full)
run = lambda *words: [sys.executable, "-m", "phong_3d.lean", *map(str, words)]
subprocess.run(run("make", full, lean), cwd=work / "code", check=True)
say("ready", lean.stat().st_size, "bytes")
for photos, ways, every in (("tablet-tune", CHOICE, 3), ("tune", CHOICE, 8), ("tablet-test", TEST, 1), ("t6", TEST, 1)):
    both = [
        subprocess.Popen(
            run("predict", full, lean, work / "data", work / "out", "--name", MODEL, "--photos", photos, "--every", every * (20 if TRY else 1), "--part", f"{gpu}/2", "--gpu", "--ways", *ways),
            cwd=work / "code", env=os.environ | {"CUDA_VISIBLE_DEVICES": str(gpu)},
        )
        for gpu in range(2)
    ]
    if any(one.wait() for one in both):
        sys.exit(f"{photos} failed")
    say(photos)
    subprocess.run(run("pack", work / "out", here / f"{MODEL}-lean.zip", "--name", MODEL), cwd=work / "code", check=True)  # after each part, so that what is there is kept
say("METRIC=0 done")
