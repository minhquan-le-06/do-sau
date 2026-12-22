"""The version without a server draws in JavaScript. It must give the same pictures as the Python app."""
import json
import pathlib
import re
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from do_sau import imaging, model

HERE = pathlib.Path(__file__).parent
STATIC = HERE.parent / "do_sau" / "static"


@pytest.fixture(scope="module", params=[(640, 427), (300, 451)], ids=["landscape", "portrait"])
def both(request, tmp_path_factory):
    """The same photo and depth drawn by Python and by JavaScript."""
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    folder = tmp_path_factory.mktemp("draw")
    photo = Image.open(STATIC / "mau.jpg").resize(request.param)
    width, height = photo.size
    # Smooth ground with two objects standing on it, one of them slanted: slopes, cliffs and flat parts.
    y, x = np.mgrid[0:70, 0:90].astype(np.float32)
    raw = 2 + y / 20
    raw[20:50, 10:35] = 9
    raw[10:60, 55:75] = 6 + x[10:60, 55:75] / 40
    raw.tofile(folder / "raw")
    np.asarray(photo.convert("RGBA")).tofile(folder / "photo")
    sizes = {"small": [90, 70], "photo": [width, height], "focus": 0.5, "strength": 0.6, "short": 252}
    (folder / "sizes.json").write_text(json.dumps(sizes))
    subprocess.run(["node", HERE / "draw_in_node.mjs", folder], check=True, timeout=120)

    def javascript(name, kind=np.uint8):
        array = np.fromfile(folder / name, kind)
        return array.reshape(height, width, 4)[..., :3].astype(int) if kind == np.uint8 else array.reshape(height, width)

    return photo, imaging.fit_to_photo(imaging.normalise(raw), photo), javascript, folder


def test_model_sees_the_same_numbers(both):
    photo, _, _, folder = both
    size = model.input_size(*photo.size, 252)
    ours = (np.asarray(photo.resize(size, Image.Resampling.BICUBIC), np.float32) / 255 - model.MEAN) / model.STD
    theirs = np.fromfile(folder / "input", np.float32).reshape(3, size[1], size[0]).transpose(1, 2, 0)
    assert np.abs(ours - theirs).max() < 0.02  # one step of a byte is 0.017


def test_same_depth_and_relief(both):
    _, depth, javascript, folder = both
    assert np.abs(javascript("depth", np.float32) - depth).max() < 1e-3
    assert np.abs(javascript("relief", np.float32) - imaging.relief(depth)).max() < 2e-3
    saved = np.asarray(Image.open(folder / "depth16.png"))
    assert saved.max() == 65535 and np.abs(saved / 65535 - depth).max() < 1e-3


@pytest.mark.parametrize("palette", imaging.PALETTES)
def test_same_map(both, palette):
    _, depth, javascript, _ = both
    assert np.abs(javascript(f"map-{palette}") - imaging.draw_map(depth, palette)).max() <= 2


def test_same_contours(both):
    _, depth, javascript, _ = both
    difference = np.abs(javascript("map-lines") - imaging.draw_map(depth, "haido", 20))
    assert difference.mean() < 0.3 and (difference > 12).mean() < 0.002


def test_same_refocus(both):
    photo, depth, javascript, _ = both
    difference = np.abs(javascript("focus") - imaging.refocus(photo, depth, 0.5, 0.6))
    assert difference.mean() < 0.5 and (difference > 12).mean() < 0.002


def test_same_palettes_and_limits():
    script = (STATIC / "imaging.js").read_text(encoding="utf-8")
    for name, stops in imaging.PALETTES.items():
        assert re.search(rf"{name}: (\[.*?\])", script)[1] == json.dumps(stops)
    engine = (STATIC / "engine.js").read_text(encoding="utf-8")
    for name, short in model.DETAILS.items():
        assert f"{name}: {short}" in engine
