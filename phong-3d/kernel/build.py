"""Writes a kernel into a folder: python kernel/build.py shapes|photos|others|glass_train|lean FOLDER owner/slug [quick] [try] [small] [from=owner/slug]. Start it with kaggle kernels push -p FOLDER.

    photos   gathers the photos, without a GPU
    shapes   Metric3D in two sizes and four ways of looking
    others   other open models, see phong_3d/others.py; it takes the photos from the output of a kernel named with from=
    glass_train   teaches networks that mark glass, see phong_3d/glass_train.py
    lean     Metric3D without the work on the empty frame, see phong_3d/lean.py; photos from a kernel named with from=, the large model unless small is said"""
import base64
import io
import json
import pathlib
import sys
import tarfile

here = pathlib.Path(__file__).resolve().parent
FULL = "large:onnx/model.onnx:base+flip+snug+snugflip,small:onnx/model.onnx:base+flip+snug+snugflip"
TRY = "large:onnx/model.onnx:base+snug"
QUICK = "small:onnx/model.onnx:base+snugflip"  # here, without a GPU
# There is a still larger one, giant2, but onnxruntime refuses both of its files (Add_6 adds whole numbers to fractions).

kind, folder, slug, *more = sys.argv[1:]
folder, sources = pathlib.Path(folder), [word.removeprefix("from=") for word in more if word.startswith("from=")]
quick, attempt = "quick" in more, "try" in more
packed = io.BytesIO()
with tarfile.open(fileobj=packed, mode="w:gz") as archive:
    for package in (here.parent / "phong_3d", here.parents[1] / "do-sau" / "do_sau"):
        for file in sorted(package.glob("*.py")):
            archive.add(file, f"{package.name}/{file.name}")
text = (here / f"{kind}.py").read_text(encoding="utf-8")
for mark, value in {"@PACKAGE@": base64.b64encode(packed.getvalue()).decode(), "@PLAN@": QUICK if quick else TRY if attempt else FULL, "@TRY@": "yes" if attempt else "no", "@QUICK@": "yes" if quick else "no", "@MODEL@": "small" if "small" in more else "large"}.items():
    text = text.replace(f'"{mark}"', json.dumps(value))
folder.mkdir(parents=True, exist_ok=True)
(folder / f"{kind}.py").write_text(text, encoding="utf-8")
about = {"id": slug, "title": slug.split("/")[1], "code_file": f"{kind}.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": kind != "photos", "enable_internet": True, "kernel_sources": sources}
(folder / "kernel-metadata.json").write_text(json.dumps(about, indent=1))
