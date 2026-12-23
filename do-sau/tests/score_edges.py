"""How well the app finds the edges of things, on 125 portraits with a hand-made matte (P3M-10k, MIT licence). Not run by pytest.

    curl -LO https://huggingface.co/datasets/nobg/P3M-10K/resolve/main/data/P3M_500_NP-00000-of-00001.parquet
    pip install pyarrow
    python tests/score_edges.py P3M_500_NP-00000-of-00001.parquet <an empty folder>

Toys: a white sheet hangs in the photo at the depth where it cuts the person out best. Printed is how far the part of each
point that stays before the sheet is from the matte, in a band of 10 points around the edge when the photo is 960 long. Needs
Node.js with Playwright. The version of 22 December 2026 (57b099e) had 0.0691, the one before the edge network 0.0580, this one has 0.0509.

Refocus: the app's picture against one put together from the person and the background, each blurred by itself, with the matte.
Printed is the mean difference in the same band, of 255. With the lens on the person it was 3.96 before the edge network and is
2.78 now, with the lens on what is behind them 6.18 and 3.97. Photos smaller than 1280 are left out here, which leaves 121.
"""
import io
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pyarrow.parquet as parquet
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from do_sau import imaging, model  # noqa: E402


def around(matte):
    """The band around the edge."""
    line = cv2.morphologyEx((matte > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    line |= ((matte > 0.05) & (matte < 0.95)).astype(np.uint8)
    reach = round(max(matte.shape) * 10 / 960)
    return cv2.dilate(line, np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0


# The toys


def before_the_sheet(share, near, far, sheet):
    def hidden(depth):  # as written() in play.js
        t = np.clip((sheet - depth + 0.004) / 0.016, 0, 1)
        return t * t * (3 - 2 * t)

    return 1 - share * hidden(near) - (1 - share) * hidden(far)


def toys_error(layers, matte):
    band = around(matte)
    share, near, far = (layers[..., i][band] / scale for i, scale in enumerate((255, 65535, 65535)))
    return min(np.abs(before_the_sheet(share, near, far, sheet) - matte[band]).mean() for sheet in np.arange(0.04, 0.98, 0.02))


# Refocus


def filled(values, sure):
    """Keep the values where they are sure and fill the rest from around, the nearest first."""
    if values.ndim == 2:
        return filled(np.dstack([values] * 3), sure)[..., 0]
    sizes = [(values.astype(np.float32) * sure[..., None], sure.astype(np.float32))]
    while min(sizes[-1][1].shape) > 4:
        sizes.append(tuple(cv2.pyrDown(x) for x in sizes[-1]))
    out = sizes[-1][0] / np.maximum(sizes[-1][1], 1e-4)[..., None]
    for total, weight in sizes[-2::-1]:
        trust = np.clip(weight * 4, 0, 1)[..., None]
        out = total / np.maximum(weight, 1e-4)[..., None] * trust + cv2.pyrUp(out, dstsize=weight.shape[::-1]) * (1 - trust)
    return out


def blurred(light, depth, focus):
    """A lens on one layer by itself: every point spreads over a disc as large as its own distance makes it.
    Written apart from refocus(), which is what is being measured."""
    largest = 0.035 * 0.5 * max(depth.shape)
    sizes = [0.0, 1.0]
    while sizes[-1] < largest:
        sizes.append(sizes[-1] * 1.4 + 0.3)
    radius = np.maximum(np.abs(depth - focus) - 0.03, 0) * largest
    position = np.interp(radius, sizes, np.arange(len(sizes)))
    light = np.dstack([light, np.ones(depth.shape)]).astype(np.float32)
    out = np.zeros_like(light)
    for index, size in enumerate(sizes):
        weight = np.clip(1 - np.abs(position - index), 0, 1).astype(np.float32)
        if weight.any():
            layer = light * weight[..., None]
            out += imaging._disc_blur(layer, size) if size else layer
    return out[..., :-1] / np.maximum(out[..., -1:], 1e-4)


def references(photo, depth, matte):
    """What the refocused photo should be with the lens on the person and with the lens on what is behind: (focus, picture) each,
    and the band to look at. None if person and background are equally far away, so that there is nothing to blur."""
    colours, part = np.asarray(photo, np.float32), matte[..., None]
    front, back = filled(colours, matte > 0.97), filled(colours, matte < 0.03)
    rest = (colours - part * front - (1 - part) * back) / (part**2 + (1 - part) ** 2)
    front, back = (np.round(np.clip(x, 0, 255)).astype(np.uint8) for x in (front + rest * part, back + rest * (1 - part)))
    square = np.ones((15, 15), np.uint8)
    front_depth, back_depth = filled(depth, cv2.erode(matte, square) > 0.97), filled(depth, cv2.dilate(matte, square) < 0.03)
    band = around(matte)
    person, behind = float(np.median(depth[matte > 0.97])), float(np.median(back_depth[band]))
    if person - behind < 0.1:
        return None
    pictures = []
    for focus in (person, behind):
        cover = blurred(part, front_depth, focus)
        wanted = cover * blurred(imaging._to_linear(front), front_depth, focus)
        wanted += (1 - cover) * blurred(imaging._to_linear(back), back_depth, focus)
        pictures.append((focus, imaging._to_srgb(wanted) * 255))
    return pictures, band


def main(file, folder):
    folder = pathlib.Path(folder)
    folder.mkdir(exist_ok=True)
    rows = parquet.read_table(file).take(list(range(0, 500, 4))).to_pylist()
    network = model.DepthModel(model.fetch())
    mattes, lens = [], []
    for number, row in enumerate(rows):
        photo, _ = imaging.open_photo(row["image"]["bytes"])
        raw, _ = network.predict(photo, "vua")
        shown, small = imaging.spread(imaging.normalise(raw)), imaging.shrink(photo, 1280)
        depth = imaging.fit_to_photo(shown, small, 1280)
        share = model.edges(small, depth)
        height, width = depth.shape
        matte = Image.open(io.BytesIO(row["mask"]["bytes"])).convert("L").resize((width, height), Image.Resampling.LANCZOS)
        mattes.append(np.asarray(matte, np.float32) / 255)
        toys = [np.round(imaging.cut(depth) * 65535), np.round(share * 255)]
        np.stack(toys).astype(np.uint16).tofile(folder / f"{number}.toys")
        (folder / f"{number}.jpg").write_bytes(imaging.encode(np.asarray(small), "jpg"))
        (folder / f"{number}.json").write_text(json.dumps({"width": width, "height": height}))
        if small.size == (width, height) and (right := references(small, depth, mattes[-1])):
            pictures, band = right
            lens.append([np.abs(imaging.refocus(small, depth, share, focus, 0.5) - wanted)[band].mean() for focus, wanted in pictures])
        print(f"\r{number + 1} of {len(rows)}", end="", file=sys.stderr)
    subprocess.run(["node", pathlib.Path(__file__).with_suffix(".cjs"), folder], check=True)

    def toys_of(number):
        layers = np.fromfile(folder / f"{number}.layers", np.uint16)
        return toys_error(layers.reshape(*mattes[number].shape, 3), mattes[number])

    with ThreadPoolExecutor() as pool:
        cuts = list(pool.map(toys_of, range(len(rows))))
    person, behind = np.mean(lens, axis=0)
    print(f"\ntoys: {np.mean(cuts):.4f} on {len(cuts)} photos")
    print(f"refocus on {len(lens)} photos, of 255: {person:.2f} with the lens on the person, {behind:.2f} with the lens behind them")


if __name__ == "__main__":
    main(*sys.argv[1:])
