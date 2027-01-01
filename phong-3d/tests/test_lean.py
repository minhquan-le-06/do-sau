"""Metric3D without the work on the empty frame: which patches go in, where the answers go back to, and that the changed file says the same."""
import pathlib
import shutil

import numpy as np
import pytest

from phong_3d import app, data, lean, predict, steps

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
    one = lean.agree(tmp_path, tmp_path, "small", "tune", ["drop"])["drop"]["upright"]
    assert one["photos"] == 1 and one["depth"][0] == pytest.approx(10, abs=0.01) and one["shape"][0] < 0.01


def test_upright_photos_are_told_by_themselves(tmp_path, monkeypatch):
    """A way that is worse only on upright photos must not hide behind the wide ones."""
    jobs = [(tmp_path / f"{i}", "iBims-1", f"iBims-1/{i}") for i in range(9)]
    for i, job in enumerate(jobs):
        target = data.answer(tmp_path, "small-full", *job[:2])
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, z=np.ones((4, 3) if i < 3 else (3, 4)))

    def errors(some, model, out, name):
        for i, job in enumerate(some):
            off = 0.03 if i < 3 and name == "small-drop" else 0.02
            yield job, [0], {(lens, count): np.full(200, off) for lens in ("read", "guessed") for count in app.COUNTS}

    monkeypatch.setattr(steps, "photos", lambda root, which: jobs)
    monkeypatch.setattr(app, "errors", errors)
    told = {some: part["read lens, 3 known"] for some, part in lean.score(tmp_path, tmp_path, "small", "t6", ["drop"])["drop"].items()}
    assert told["all"]["photos"] == 9 and told["all"]["difference"][0] == 0
    assert told["upright"]["photos"] == 3 and told["upright"]["difference"][0] == pytest.approx(1) and told["wide"]["difference"] == [0, 0, 0]


@pytest.mark.parametrize("size", [(160, 100), (172, 100), (160, 90)])
def test_nothing_is_left_out_when_hardly_anything_is_empty(size):
    place = lean.framed(np.zeros((size[1] * 5, size[0] * 5, 3), np.uint8))[1]
    feed, part = lean.chosen(place, every=4, margin=2, weighed=True)
    rows, columns = (side // lean.PATCH for side in predict.TRAINED)
    assert len(feed["keep"]) == lean.OWN + rows * columns and not feed["weigh"].any() and part == (0, 0, rows, columns)


def test_the_widest_measured_photos_are_run_the_way_they_were_measured():
    feed, _ = lean.chosen(lean.framed(np.zeros((1364, 2048, 3), np.uint8))[1], **lean.WAYS["weigh2-crop2"])
    assert feed["weigh"].any()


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
