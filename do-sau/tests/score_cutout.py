"""How well the "Tách nền" tab cuts people out, on 125 portraits with a hand-made matte (P3M-10k, MIT licence). Not run by pytest.

    curl -LO https://huggingface.co/datasets/nobg/P3M-10K/resolve/main/data/P3M_500_NP-00000-of-00001.parquet
    pip install pyarrow
    python -m do_sau --port 8801 --no-browser      in another window
    python tests/score_cutout.py P3M_500_NP-00000-of-00001.parquet <an empty folder> http://127.0.0.1:8801/

Every photo is opened in the page itself, in Chromium (needs Node.js with Playwright), and cut twice: as the tab opens, and after one click on
the point of the person that lies furthest from their edge. Nothing else is touched. Printed for both: the part that the cut-out and the matte have
in common, of all that either of them covers (1 is perfect), and how far the cut-out is from the matte in the band of score_edges.py around the edge.

Then the brush mends the clicked photos that have less than 0.9 in common. Nobody paints here: every stroke goes through the middle of the largest wrong
patch, as wide as fits into it. Whoever paints by hand doesn't know the matte, so take it as what the brush can do, not as what people reach."""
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


def through(mask):
    """The longest of the shortest ways through a small mask, by walking twice: [(row, column), ...]."""
    def walk(start):
        seen, queue = {start: None}, [start]
        for row, column in queue:
            for step in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                at = (row + step[0], column + step[1])
                if 0 <= at[0] < mask.shape[0] and 0 <= at[1] < mask.shape[1] and mask[at] and at not in seen:
                    seen[at] = (row, column)
                    queue.append(at)
        return queue[-1], seen

    at, seen = walk(walk(tuple(np.argwhere(mask)[0]))[0])
    way = []
    while at is not None:
        way.append(at)
        at = seen[at]
    return way


def stroke(cut, matte):
    """The next stroke of the brush, as imaging.cutout() takes it: through the largest patch that is missing or too much."""
    patches = []
    for keep, wrong in ((1, (matte > 0.5) & (cut < 0.5)), (0, (matte < 0.5) & (cut > 0.5))):
        count, names, stats, _ = cv2.connectedComponentsWithStats(wrong.astype(np.uint8), connectivity=4)
        if count > 1:
            largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            patches.append((stats[largest, cv2.CC_STAT_AREA], keep, names == largest))
    if not patches:
        return None
    _, keep, patch = max(patches, key=lambda one: one[0])
    height, width = patch.shape
    deep = cv2.distanceTransform(cv2.copyMakeBorder(patch.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)[1:-1, 1:-1]
    size = min(max(round(0.9 * deep.max() / max(patch.shape) / 0.005) * 0.005, 0.005), 0.12)  # the sizes that the page offers
    middle = (deep >= deep.max() * 0.7).astype(np.uint8)[::8, ::8]
    if middle.any():
        _, names, stats, _ = cv2.connectedComponentsWithStats(middle, connectivity=8)
        way = [(8 * row, 8 * column) for row, column in through(names == 1 + stats[1:, cv2.CC_STAT_AREA].argmax())[::3]]
    else:
        way = [np.unravel_index(deep.argmax(), deep.shape)]
    return [keep, size, *(float(share) for row, column in way for share in ((column + 0.5) / width, (row + 0.5) / height))]


def part_in_common(cut, matte):
    return float(np.minimum(cut, matte).sum() / np.maximum(cut, matte).sum())


def mend(cut, matte, strokes):
    """What is in common after each stroke, the first number before any."""
    parts = [part_in_common(cut, matte)]
    for _ in range(strokes):
        mark = stroke(cut, matte)
        if mark:
            painted = imaging._painted(cut.shape, mark[1], mark[2:])
            cut = np.maximum(cut, painted) if mark[0] else np.minimum(cut, 1 - painted)
        parts.append(part_in_common(cut, matte))
    return parts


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
            common.append(part_in_common(cut, matte))
            edge.append(float(np.abs(cut - matte)[around(matte)].mean()))
        common = np.array(common)
        print(f"{way}: in common {np.median(common):.3f} for the middle photo, {np.mean(common):.3f} on average; above 0.9 for {np.mean(common > 0.9):.0%}, "
              f"above 0.95 for {np.mean(common > 0.95):.0%}, below 0.7 for {np.mean(common < 0.7):.0%} of {len(common)} photos; at the edge {np.mean(edge):.3f}")
        print("   the worst:", ", ".join(f"{i} ({common[i]:.2f})" for i in common.argsort()[:12]))
    poor = [number for number in range(len(mattes)) if common[number] < 0.9]
    parts = np.array([mend(np.asarray(Image.open(folder / f"{i}-clicked.png"))[..., 3].astype(np.float32) / 255, mattes[i], 10) for i in poor])
    for strokes in (0, 1, 3, 5, 10):
        now = parts[:, strokes]
        print(f"the {len(poor)} poor ones after {strokes} strokes: in common {np.median(now):.3f} for the middle photo; above 0.9 for {(now > 0.9).sum()}, below 0.7 for {(now < 0.7).sum()}")


if __name__ == "__main__":
    main(*sys.argv[1:])
