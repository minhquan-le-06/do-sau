"""Kaggle kernel without a GPU: puts the bench photos and the tablet photos into its own (private) output, so that kernels with a GPU
need not spend their hours on downloading. Built by kernel/build.py."""
import base64
import io
import pathlib
import shutil
import subprocess
import sys
import tarfile
import zipfile

PACKAGE = "@PACKAGE@"
work, here = pathlib.Path("/tmp/photos"), pathlib.Path("/kaggle/working")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rerun-sdk==0.47.0", "av"], check=True)
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PACKAGE))).extractall(work / "code", filter="data")
sys.path.insert(0, str(work / "code"))

from huggingface_hub import hf_hub_download  # noqa: E402

from phong_3d import data  # noqa: E402

root = work / "data"
for name in ("iBims-1", "NYUv2", "DIODE", "ETH3D"):
    zipfile.ZipFile(hf_hub_download("Ruicheng/monocular-geometry-evaluation", f"{name}.zip", repo_type="dataset")).extractall(root)
    print(name, flush=True)
for more in (("--rooms", "60", "--photos", "5"), ("--rooms", "30", "--photos", "10", "--walk")):
    subprocess.run([sys.executable, "-m", "phong_3d.tablet", str(root), "--side-by-side", "4", *more], cwd=work / "code", check=True)
jobs = data.find_rooms(root, 150) + data.find_tablet_rooms(root, ("tablet-test", "tablet-tune", "walk-test", "walk-tune"))
# One file, not compressed again: thousands of small ones would take long to hand over.
with zipfile.ZipFile(here / "photos.zip", "w") as archive:
    for folder, _, _ in jobs:
        for file in ("image.jpg", "depth.png", "meta.json"):
            archive.write(folder / file, (folder / file).relative_to(root))
shutil.rmtree(work)
print("METRIC=0", len(jobs), "photos")
