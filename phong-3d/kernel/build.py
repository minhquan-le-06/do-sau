"""Writes the kernel into a folder: python kernel/build.py FOLDER owner/slug [quick] [try]. Start it with kaggle kernels push -p FOLDER."""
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

folder, slug = pathlib.Path(sys.argv[1]), sys.argv[2]
quick, attempt = "quick" in sys.argv[3:], "try" in sys.argv[3:]
packed = io.BytesIO()
with tarfile.open(fileobj=packed, mode="w:gz") as archive:
    for file in sorted((here.parent / "phong_3d").glob("*.py")):
        archive.add(file, f"phong_3d/{file.name}")
text = (here / "shapes.py").read_text(encoding="utf-8")
for mark, value in {"@PACKAGE@": base64.b64encode(packed.getvalue()).decode(), "@PLAN@": QUICK if quick else TRY if attempt else FULL, "@TRY@": "yes" if attempt else "no", "@QUICK@": "yes" if quick else "no"}.items():
    text = text.replace(f'"{mark}"', json.dumps(value))
folder.mkdir(parents=True, exist_ok=True)
(folder / "shapes.py").write_text(text, encoding="utf-8")
about = {"id": slug, "title": slug.split("/")[1], "code_file": "shapes.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True}
(folder / "kernel-metadata.json").write_text(json.dumps(about, indent=1))
