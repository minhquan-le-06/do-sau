"""Kaggle kernel: two small networks that mark glass, one on each GPU, see phong_3d/glass_train.py. Built by kernel/build.py."""
import base64
import io
import os
import pathlib
import subprocess
import sys
import tarfile
import time

PACKAGE = "@PACKAGE@"
TRY = "@TRY@" == "yes"
MINUTES = "2" if TRY else "45"
here, work = pathlib.Path("/kaggle/working"), pathlib.Path("/tmp/glass")
began = time.time()

work.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "onnx", "onnxscript"], check=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE))).extractall(work / "code", filter="data")
environment = os.environ | {"PYTHONPATH": str(work / "code"), "PYTHONUNBUFFERED": "1"}
subprocess.run([sys.executable, "-m", "phong_3d.glass_train", "gather", str(work / "data"), *(["--few"] if TRY else [])], env=environment, check=True)
print(f"[{time.time() - began:.0f} s] ready", flush=True)
running = [
    subprocess.Popen([sys.executable, "-m", "phong_3d.glass_train", "learn", str(work / "data"), kind, str(here / f"glass-{kind.replace('+', '-')}.onnx"), "--minutes", MINUTES], env=environment | {"CUDA_VISIBLE_DEVICES": gpu})
    for gpu, kind in (("0", "made"), ("1", "made+photos"))
]
failed = [process.args[5] for process in running if process.wait()]
print(f"[{time.time() - began:.0f} s] METRIC=0 done, failed:", failed, flush=True)
