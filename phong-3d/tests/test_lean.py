"""Metric3D without the work on the empty frame: which patches go in, where the answers go back to, and that the changed file says the same."""
import pathlib
import shutil

import numpy as np
import pytest

from phong_3d import data, lean, predict, steps

MODEL = pathlib.Path(__file__).resolve().parents[2] / "do-sau" / "models" / "metric3d-v2-small-674a6650.onnx"
SHAPES = {"upright": (4, 3), "square": (1, 1), "wide": (3, 4), "very wide": (9, 16), "very upright": (2, 1)}


def box(shape):
    return lean.framed(np.zeros((SHAPES[shape][0] * 120, SHAPES[shape][1] * 120, 3), np.uint8))[1]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("way", [way for way, how in lean.WAYS.items() if how is not None])
def test_every_patch_of_the_photo_goes_in_and_comes_back(shape, way):
    top, left, height, width = box(shape)
    feed, (first, start, down, across) = lean.chosen((top, left, height, width), **lean.WAYS[way])
    rows, columns = (side // lean.PATCH for side in predict.TRAINED)
    keep = feed["keep"]
    assert keep[: lean.OWN].tolist() == list(range(lean.OWN)) and (np.diff(keep) > 0).all() and keep[-1] < lean.OWN + rows * columns
    back = keep[feed["back"]][lean.OWN :].reshape(down, across) - lean.OWN  # the patch whose answer lies at each place of the part that is seen
    y, x = np.mgrid[first : first + down, start : start + across]
    photo = (y * lean.PATCH < top + height) & ((y + 1) * lean.PATCH > top) & (x * lean.PATCH < left + width) & ((x + 1) * lean.PATCH > left)
    assert np.array_equal(back[photo], (y * columns + x)[photo])
    assert photo.sum() * lean.PATCH**2 >= height * width  # and no part of the photo lies outside
    assert feed["grid"].tolist() == [down, across] and down % 2 == across % 2 == 0


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("every", [2, 4, 8, 16])
def test_the_empty_patches_that_stay_count_for_all(shape, every):
    feed, _ = lean.chosen(box(shape), every=every, weighed=True)
    rows, columns = (side // lean.PATCH for side in predict.TRAINED)
    assert np.exp(feed["weigh"]).sum() == pytest.approx(lean.OWN + rows * columns)
    assert np.exp(feed["weigh"]).min() == pytest.approx(1)


def test_an_answer_is_kept_within_a_part_in_a_thousand(tmp_path):
    z = np.geomspace(0.05, 90, 480 * 640, dtype=np.float32).reshape(480, 640)
    (tmp_path / "out/small-full/x").mkdir(parents=True)
    np.savez(tmp_path / "out/small-full/x/a.npz", z=z)
    lean.pack(tmp_path / "out", tmp_path / "a.zip", "small")
    assert lean.unpack(tmp_path / "a.zip", tmp_path / "back") == 1
    assert np.allclose(np.load(tmp_path / "back/small-full/x/a.npz")["z"], z, rtol=2e-4)


def test_how_far_apart_is_told_in_depth_and_in_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(steps, "photos", lambda root, which: [(tmp_path / "a", "iBims-1", "x")])
    z = np.linspace(1, 5, 64 * 48, dtype=np.float32).reshape(64, 48)
    for way, much in (("full", 1), ("drop", 1.1)):
        target = data.answer(tmp_path, f"small-{way}", tmp_path / "a", "iBims-1")
        target.parent.mkdir(parents=True)
        np.savez(target, z=z * much)
    (one,) = lean.agree(tmp_path, tmp_path, "small", "tune", ["drop"])["drop"].values()
    assert one["photos"] == 1 and one["depth"][0] == pytest.approx(10, abs=0.01) and one["shape"][0] < 0.01


@pytest.mark.skipif(not MODEL.exists(), reason="the model file is fetched by the app, once its room tab is used")
def test_the_changed_file_says_the_same(tmp_path):
    pytest.importorskip("onnx")
    full, changed = shutil.copy(MODEL, tmp_path), tmp_path / "lean.onnx"  # a copy: the runtime follows no link to weights
    lean.make(full, changed)
    nets = lean.session(full), lean.session(changed)
    assert changed.stat().st_size < 2e6
    photo = np.random.default_rng(0).integers(0, 255, (8, 6, 3), np.uint8).repeat(60, 0).repeat(60, 1)
    full_answer, same, fewer = (lean.ask(nets[way != "full"], photo, 1.0, way)[0] for way in ("full", "same", "weigh2"))
    assert np.array_equal(full_answer, same)
    assert np.median(np.abs(fewer / full_answer - 1)) < 0.03
