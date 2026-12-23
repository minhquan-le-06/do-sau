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
    # The same scene at twice the size, in other units and tilted, as a larger input to the model tends to give.
    (np.kron(raw, np.ones((2, 2), np.float32)) * 0.7 + 3 + np.linspace(0, 1.5, 180, dtype=np.float32)).tofile(folder / "fine")
    twig = imaging.normalise(raw)
    twig[:3, :3] = 3
    imaging.normalise(twig).tofile(folder / "twig")
    # Far background, a subject in the middle at 150, and near ground at the bottom.
    scene = np.full((height, width), 20, np.uint8)
    scene[height * 3 // 10 : height * 8 // 10, width * 3 // 10 : width * 7 // 10] = 150
    scene[height * 8 // 10 :] = 240
    scene.tofile(folder / "subject")
    # A red post in front of a green field that rises towards the eye.
    post = np.repeat(np.linspace(0, 0.4, 120, dtype=np.float32)[:, None], 160, 1)
    colour = np.full((120, 160, 4), (40, 160, 40, 255), np.uint8)
    post[20:90, 70:86], colour[20:90, 70:86, :3] = 0.9, (220, 30, 30)
    post.tofile(folder / "post")
    colour.tofile(folder / "post-colour")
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


def test_same_settling_of_two_sizes(both):
    folder = both[3]
    ours = model.settle(np.fromfile(folder / "fine", np.float32).reshape(140, 180), np.fromfile(folder / "raw", np.float32).reshape(70, 90))
    assert np.abs(np.fromfile(folder / "settled", np.float32).reshape(140, 180) - ours).max() < 0.02


def test_same_spread(both):
    folder = both[3]
    before, after = (np.fromfile(folder / name, np.float32) for name in ("twig", "spread"))
    assert after.max() > 0.99 and np.abs(after - imaging.spread(before)).max() < 1e-4 and np.abs(after - before).max() > 0.4


def test_first_guess_is_the_subject_in_the_middle(both):
    assert abs(json.loads((both[3] / "subject.json").read_text()) * 255 - 150) < 6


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


def test_the_tilted_view_shows_the_field_behind_a_post(both):
    folder = both[3]
    colour = np.fromfile(folder / "plate-colour", np.uint8).reshape(120, 160, 4)
    depth = np.fromfile(folder / "plate", np.float32).reshape(120, 160)
    assert (colour[..., :3] == (40, 160, 40)).all()  # nothing red is left
    assert depth.max() < 0.45
    field = np.linspace(0, 0.4, 120)
    assert np.abs(depth[60, 60:96] - field[60]).max() < 0.05
    assert np.abs(depth[:, 5] - field).max() < 1e-6  # far from the post nothing changes
