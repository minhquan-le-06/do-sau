"""How well the "Tách nền" tab cuts people out, on 125 portraits with a hand-made matte (P3M-10k, MIT licence). Not run by pytest.

    curl -LO https://huggingface.co/datasets/nobg/P3M-10K/resolve/main/data/P3M_500_NP-00000-of-00001.parquet
    pip install pyarrow
    python -m do_sau --port 8801 --no-browser      in another window
    python tests/score_cutout.py P3M_500_NP-00000-of-00001.parquet <an empty folder> http://127.0.0.1:8801/

Every photo is opened in the page itself, in Chromium (needs Node.js with Playwright), and cut twice: as the tab opens, and after one click on
the point of the person that lies furthest from their edge. Nothing else is touched. Printed for both: the part that the cut-out and the matte have
in common, of all that either of them covers (1 is perfect), and how far the cut-out is from the matte in the band of score_edges.py around the edge."""
import io
import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np
import pyarrow.parquet as parquet
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from do_sau import imaging  # noqa: E402
from score_edges import around  # noqa: E402


def main(file, folder, address):
    folder = pathlib.Path(folder)
    folder.mkdir(exist_ok=True)
    mattes = []
    for number, row in enumerate(parquet.read_table(file).take(list(range(0, 500, 4))).to_pylist()):
        photo, _ = imaging.open_photo(row["image"]["bytes"])
        photo = imaging.shrink(photo, 1280)
        (folder / f"{number}.jpg").write_bytes(imaging.encode(np.asarray(photo), "jpg"))
        matte = np.asarray(Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L").resize(photo.size, Image.Resampling.LANCZOS), np.float32) / 255
        inside = cv2.distanceTransform(cv2.copyMakeBorder((matte > 0.5).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(inside.argmax(), inside.shape)
        (folder / f"{number}.json").write_text(json.dumps([(x + 0.5) / matte.shape[1], (y + 0.5) / matte.shape[0]]))
        mattes.append(matte)
    subprocess.run(["node", pathlib.Path(__file__).with_suffix(".cjs"), folder, address], check=True)
    for way in ("opened", "clicked"):
        common, edge = [], []
        for number, matte in enumerate(mattes):
            cut = np.asarray(Image.open(folder / f"{number}-{way}.png"))[..., 3].astype(np.float32) / 255
            common.append(float(np.minimum(cut, matte).sum() / np.maximum(cut, matte).sum()))
            edge.append(float(np.abs(cut - matte)[around(matte)].mean()))
        common = np.array(common)
        print(f"{way}: in common {np.median(common):.3f} for the middle photo, {np.mean(common):.3f} on average; above 0.9 for {np.mean(common > 0.9):.0%}, "
              f"above 0.95 for {np.mean(common > 0.95):.0%}, below 0.7 for {np.mean(common < 0.7):.0%} of {len(common)} photos; at the edge {np.mean(edge):.3f}")
        print("   the worst:", ", ".join(f"{i} ({common[i]:.2f})" for i in common.argsort()[:12]))


if __name__ == "__main__":
    main(*sys.argv[1:])
