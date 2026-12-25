"""Kaggle kernel: other open models over the same photos as before, one on each of the two GPUs at a time. Built by kernel/build.py.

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
TRY = "@TRY@" == "yes"  # a few photos, to see that each model works and how fast it is
LONGEST = 2 * 3600  # seconds after which no further model is started
SINGLE, WALKS = "bench tablet-test tablet-tune", "walk-test walk-tune"
# The ones that matter most come first. With "together" a model also sees all photos of a room at once.
PLAN = [
    ("da3-large", SINGLE, "together"), ("da3-metric", f"{SINGLE} {WALKS}", ""), ("moge3", SINGLE, ""), ("da3-mono", SINGLE, ""), ("anycalib", SINGLE, ""), ("da3-metric-756", SINGLE, ""),
    ("pi3", SINGLE, "together"), ("moge2", SINGLE, ""), ("da3-base", SINGLE, "together"), ("da3-large-756", SINGLE, ""), ("geocalib", SINGLE, ""), ("da3-mono-756", SINGLE, ""),
    ("map-anything", SINGLE, ""), ("da3-small", SINGLE, "together"), ("da3-metric-1008", SINGLE, ""),
]
CODE = {
    "Depth-Anything-3": ("ByteDance-Seed/Depth-Anything-3", "src"),
    "MoGe": ("microsoft/MoGe", ""),
    "map-anything": ("facebookresearch/map-anything", ""),
    "Pi3": ("yyfz/Pi3", ""),
    "AnyCalib": ("javrtg/AnyCalib", ""),
    "GeoCalib": ("cvg/GeoCalib", ""),
}
NEEDED = "omegaconf addict e3nn plyfile trimesh hydra-core python-box natsort orjson kornia jaxtyping timm einops safetensors git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
here, work = pathlib.Path("/kaggle/working"), pathlib.Path("/tmp/others")
began = time.time()


def say(*words):
    print(f"[{time.time() - began:.0f} s]", *words, flush=True)


work.mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *NEEDED.split()], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "uniception==0.1.7"], check=True)
for folder, (repo, _) in CODE.items():
    subprocess.run(["git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}", str(work / "code" / folder)], check=True)
    say(repo, subprocess.run(["git", "rev-parse", "HEAD"], cwd=work / "code" / folder, capture_output=True, text=True).stdout.strip())
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE))).extractall(work / "code" / "own", filter="data")
zipfile.ZipFile(next(pathlib.Path("/kaggle/input").rglob("photos.zip"))).extractall(work / "data")
say("ready")

paths = [str(work / "code" / "own")] + [str(work / "code" / folder / inside) for folder, (_, inside) in CODE.items()]
waiting, running, failed = list(PLAN), {}, []
while waiting or running:
    for gpu in ("0", "1"):
        if gpu in running and running[gpu][1].poll() is not None:
            name, process = running.pop(gpu)
            say(name, "ended with", process.returncode)
            if process.returncode:
                failed.append(name)
                print((work / f"{name}.log").read_text()[-3000:], flush=True)
            else:
                print((work / f"{name}.log").read_text().splitlines()[-1], flush=True)
        if gpu not in running and waiting and time.time() - began < LONGEST:
            name, sets, together = waiting.pop(0)
            command = [sys.executable, "-m", "phong_3d.others", name, str(work / "data"), str(here / f"{name}.zip"), "--device", "cuda", "--sets", *sets.split()]
            command += ["--together", *WALKS.split()] if together else []
            command += ["--few"] if TRY else []
            environment = os.environ | {"CUDA_VISIBLE_DEVICES": gpu, "PYTHONPATH": os.pathsep.join(paths), "TORCH_HOME": str(work / "torch")}
            running[gpu] = name, subprocess.Popen(command, env=environment, stdout=open(work / f"{name}.log", "w"), stderr=subprocess.STDOUT)
    if waiting and not running and time.time() - began >= LONGEST:
        break
    time.sleep(1)
say("METRIC=0 done, failed:", failed, "not started:", [name for name, *_ in waiting])
