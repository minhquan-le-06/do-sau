"""The measuring code on made-up rooms, where every answer is known."""
import base64
import json

import numpy as np
import pytest
from PIL import Image

from phong_3d import bench, borrow, data, focal_check, geometry, measure, page, together

FOCAL, CENTRE = (0.9, 0.9), (0.52, 0.47)


def box(height=240, width=320, half=2.0, floor=1.4, ceiling=1.3, back=5.0, focal=FOCAL, centre=CENTRE, turn=0.0):
    """Metres to the walls, floor and ceiling of an empty room, seen from inside, the camera turned by `turn` degrees."""
    ray = geometry.points(np.ones((height, width)), focal, centre)
    c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
    x, y, z = ray[..., 0] * c + ray[..., 2] * s, ray[..., 1], -ray[..., 0] * s + ray[..., 2] * c
    with np.errstate(divide="ignore"):
        away = [np.where(x > 0, half / x, -half / x), np.where(y > 0, floor / y, -ceiling / y), np.where(z > 0, back / z, np.inf)]
    return np.min(away, 0).astype(np.float32)


def room(z=None, **given):
    z = box() if z is None else z
    return data.Room("made up", given.get("name", "box"), "box", Image.new("RGB", (z.shape[1], z.shape[0])), z, given.get("focal", FOCAL), CENTRE)


def numbers(z, shift):
    """What the model would say if it saw everything right: 1 / z up to a scale and a shift, for the whole of d from 0 to 1."""
    return 3.0 / z + shift


def test_points_have_the_size_of_the_room():
    p = geometry.points(box(), FOCAL, CENTRE)
    assert p[..., 0].min() == pytest.approx(-2, abs=0.02) and p[..., 0].max() == pytest.approx(2, abs=0.02)
    assert p[..., 1].max() == pytest.approx(1.4, abs=0.02) and p[..., 2].max() == pytest.approx(5, abs=0.02)


@pytest.mark.parametrize("extra", [0.0, 0.7, 4.0])
def test_with_all_truths_nothing_is_left(extra):
    found = measure.app_room(room(), numbers(box(), extra))
    assert np.nanmax(found["errors"]["focal", "shift", "scale"]) < 0.01
    assert np.nanmax(found["errors"]["focal", "shift"]) < 0.01  # then one known length is enough
    assert max(found["walls"]["both"]) < 0.002 and max(found["corners"]["both"]) < 0.5


def test_each_missing_truth_shows_up_as_an_error_of_its_own():
    found = measure.app_room(room(), numbers(box(), 4.0))
    middle = {known: np.nanmedian(off) for known, off in found["errors"].items()}
    everything = middle["focal", "shift", "scale"]
    assert middle["shift", "scale"] > everything + 0.03  # the app takes 1.2 where the camera has 0.9
    assert middle["focal", "scale"] > everything + 0.01
    assert middle[()] > middle["focal", "shift", "scale"]


def test_a_wrong_shift_or_focal_length_turns_corners_but_leaves_walls_flat():
    z, true = box(turn=35), (FOCAL, CENTRE)
    wrong = 1 / (1 / z + 0.25)
    masks = geometry.walls(z, *true)
    assert len(masks) >= 3
    straight = [geometry.flatness(geometry.points(z, *true)[m]) for m in masks]
    bent = [geometry.flatness(geometry.points(wrong, *true)[m]) for m in masks]
    zoomed = [geometry.flatness(geometry.points(z, (1.4, 1.4), CENTRE)[m]) for m in masks]
    assert max(b for b, _ in straight) < 0.002
    # 1 / (1 / z + s) of a plane is a plane again, only turned: so the shift shows in the corners, not in the flatness.
    assert max(b for b, _ in bent) < 0.002
    turned = [abs(geometry.corner(a[1], b[1]) - geometry.corner(c[1], d[1])) for (a, b), (c, d) in zip(_couples(bent), _couples(straight))]
    opened = [abs(geometry.corner(a[1], b[1]) - geometry.corner(c[1], d[1])) for (a, b), (c, d) in zip(_couples(zoomed), _couples(straight))]
    assert max(turned) > 5 and max(opened) > 5


def _couples(walls):
    return [(walls[0], walls[1]), (walls[0], walls[2]), (walls[1], walls[2])]


def test_lengths_are_picked_in_every_span_and_measured_right():
    pairs = measure.pick_lengths(room())
    counts = np.histogram(pairs[2], measure.SPANS)[0]
    assert counts.sum() == len(pairs[2]) and (counts > 30).all()
    assert np.allclose(measure.lengths(geometry.points(box(), FOCAL, CENTRE), pairs), pairs[2], rtol=1e-6)


def test_one_reference_is_not_counted_as_a_measurement():
    pairs = measure.pick_lengths(room())
    off = measure.errors(pairs[2] * 1.7, pairs, "one")
    assert np.isnan(off).sum() == len(off) and np.nanmax(off) < 1e-9
    assert np.allclose(measure.errors(pairs[2] * 1.7, pairs, "none"), 0.7)


def test_the_true_shift_is_found_beside_wrong_points():
    z = box()
    d = 0.8 * (1 / z - (1 / z).min()) + 0.1
    truth = 0.8 * (1 / z).min() - 0.1
    assert geometry.true_shift(d, z) == pytest.approx(truth, abs=0.002)
    broken = z.copy()
    broken[:40, :60] *= 3
    assert geometry.true_shift(d, broken) == pytest.approx(truth, abs=0.01)


def test_slow_drift_is_taken_away_and_small_errors_stay():
    z = box()
    across = np.linspace(-0.2, 0.2, z.shape[1])
    assert np.median(np.abs(measure.take_away_bend(z * np.exp(across), z) / z - 1)) < 0.03
    noisy = z * np.exp(0.1 * np.sign(np.random.default_rng(0).normal(size=z.shape)))
    assert np.median(np.abs(measure.take_away_bend(noisy, z) / z - 1)) > 0.08


def test_depth_file_is_read_in_metres(tmp_path):
    from PIL import PngImagePlugin

    info = PngImagePlugin.PngInfo()
    info.add_text("near", "0.5")
    info.add_text("far", "8")
    Image.fromarray(np.array([[0, 1, 65534, 65535, 32767]], np.uint16)).save(tmp_path / "d.png", pnginfo=info)
    read = data.read_depth(tmp_path / "d.png")[0]
    assert np.isnan(read[[0, 3]]).all() and read[1] == pytest.approx(0.5) and read[2] == pytest.approx(8) and read[4] == pytest.approx(2, abs=0.01)


def test_two_photos_of_one_room_agree_only_when_their_sizes_do(tmp_path):
    turn = np.radians(8)
    half = turn / 2
    # The second camera is turned by 8 degrees about the upright axis, at the same place.
    (tmp_path / "images.txt").write_text(f"# note\n1 1 0 0 0 0 0 0 1 a/one.JPG\n\n2 {np.cos(half)} 0 {np.sin(half)} 0 0 0 0 1 a/two.JPG\n\n")
    poses = together.read_poses(tmp_path / "images.txt")
    one, two = room(name="one"), room(box(turn=-8), name="two")
    (first, second, places), = together.pairs_of_photos([one, two], poses)
    off, factor = together.disagreement(first, second, first.z, second.z, poses["one"], poses["two"], places)
    assert off < 0.01 and factor < 0.001
    off, factor = together.disagreement(first, second, first.z, second.z * 1.2, poses["one"], poses["two"], places)
    assert off > 0.15 and factor == pytest.approx(np.log(1.2), abs=1e-3)


def test_glass_counts_as_seen_or_seen_through():
    behind = box()
    pane = behind.copy()
    pane[60:160, 100:200] = 1.5
    for seen, share in ((pane, 0), (behind, 1)):
        d = 1 / seen
        d = (d - d.min()) / (d.max() - d.min())
        found = together.through_glass(d, pane, behind)
        assert np.median(found["where"]) == pytest.approx(share, abs=0.02)


def test_shares_of_the_causes_add_up_to_the_whole_error():
    rng = np.random.default_rng(3)
    table = {known: rng.random((5, 200)) * (4 - len(known)) for known in bench.KNOWN}
    parts = bench.shares(table, slice(None))
    assert sum(parts.values()) == pytest.approx(np.median(table[()]))
    same = {known: np.full((2, 200), 0.3 if "shift" in known else 0.5) for known in bench.KNOWN}  # only one cause matters
    parts = bench.shares(same, slice(None))
    assert parts["shift"] == pytest.approx(0.2) and parts["focal"] == pytest.approx(0) and parts["scale"] == pytest.approx(0)


def test_the_bootstrap_takes_whole_scenes_of_each_source():
    scenes = ["a/1", "a/1", "a/2", "b/1", "b/2", "b/2"]
    for picked in bench.draws(scenes, 20):
        count = [picked.count(i) for i in range(6)]
        assert count[0] == count[1] and count[4] == count[5]
        assert count[0] + count[2] == 2 and count[3] + count[4] == 2


def test_the_page_gets_the_distances_it_is_given():
    z = box()
    z[0, 0] = np.nan
    packed = page.pack(z, np.arange(0, 240, 2), np.arange(0, 320, 2))
    back = np.frombuffer(base64.b64decode(packed["z"]), "<u2").reshape(120, 160) * packed["step"]
    assert back[0, 0] == 0 and np.allclose(back[1:], z[2::2, ::2], atol=1e-3)


def test_right_angles_give_the_focal_length_away():
    rows = [row for turn in (25, 35, 50) for row in focal_check.right_angles(room(box(turn=turn)))]
    votes = np.sum(rows, 0)
    assert focal_check.TRIED[votes.argmax()] == pytest.approx(FOCAL[1], abs=0.05)


@pytest.fixture
def folder(tmp_path):
    """A photo as the public sets store it: 320 x 240, a box room."""
    from PIL import PngImagePlugin

    z, near, far = box(), 0.5, 20.0
    info = PngImagePlugin.PngInfo()
    info.add_text("near", str(near))
    info.add_text("far", str(far))
    place = tmp_path / "iBims-1" / "box"
    place.mkdir(parents=True)
    Image.fromarray((1 + 65533 * np.log(z / near) / np.log(far / near)).round().astype(np.uint16)).save(place / "depth.png", pnginfo=info)
    Image.new("RGB", (320, 240)).save(place / "image.jpg")
    # Across, the file counts in widths of the photo.
    (place / "meta.json").write_text(json.dumps({"intrinsics": [[FOCAL[0] * 240 / 320, 0, CENTRE[0]], [0, FOCAL[1], CENTRE[1]], [0, 0, 1]]}))
    return tmp_path


def save(out, model, **values):
    (out / model / "iBims-1").mkdir(parents=True)
    np.savez(out / model / "iBims-1" / "box.npz", **values)


def test_a_photo_goes_through_the_whole_bench(folder, tmp_path):
    (found, source, scene), = data.find_rooms(folder)
    assert (source, scene) == ("iBims-1", "iBims-1/box")
    read = data.read_room(found, source, scene)
    assert read.focal == pytest.approx(FOCAL) and read.centre == pytest.approx(CENTRE)
    assert np.allclose(read.z, box(), rtol=1e-3)
    out = tmp_path / "out"
    save(out, "app", raw=numbers(box(), 0.7))
    save(out, "da2-metric", z=box() * 1.25)
    save(out, "moge2", z=box() * 1.25, focal=1.4)
    rows = [bench.one_photo((found, source, scene, out))]
    app = bench.app_part(rows)
    assert app["lengths"]["focal+shift"]["median"][0] < 0.01 < app["lengths"]["focal"]["median"][0]
    assert app["corners"]["both"][0] < 0.5 < app["corners"]["naive"][0]
    turned = rows[0][3]["app"]["corners"]["naive"]
    rows[0][3]["app"]["walls"]["naive"] = [0.03]
    assert bench.app_part(rows)["walls"]["naive"][0] == 0.03 and np.median(turned) > 0.5
    assert app["walls"]["both"][0] < 0.002 and app["corners"]["count"] > 0
    assert app["no hint"]["share"] == 0 and set(app["drawn"]) == {"0% close", "100% close"}
    plain, own = (bench.metric_part(rows, name) for name in ("da2-metric", "moge2"))
    assert plain["size"]["median factor"] == pytest.approx(1.25, abs=0.01)
    assert plain["lengths"]["both+none"]["median"][0] == pytest.approx(0.25, abs=0.01)
    assert plain["lengths"]["both+one"]["median"][0] < 0.01
    assert own["lengths"]["both+one"]["median"][0] < 0.01 < own["lengths"]["own focal+one"]["median"][0]
    assert bench.metric_part(rows, "metric3d") is None


def test_the_shift_is_the_guess_of_the_app():
    from do_sau import imaging

    raw = numbers(box(), 2.0).astype(np.float32)
    z, d = measure.app_distance(raw, raw.shape)
    assert np.allclose(1 / z - d, imaging.beyond(raw), atol=1e-4) and imaging.beyond(raw) > 1
    assert np.allclose(1 / measure.app_distance(raw, raw.shape, 0.4)[0] - d, 0.4, atol=1e-4)


def test_one_reference_is_worse_than_the_best_scale_when_the_model_errs():
    noisy = box() * np.exp(0.1 * np.sin(np.arange(320) / 9))
    found = measure.app_room(room(), numbers(noisy, 0.0))["errors"]
    assert np.nanmedian(found["focal", "shift"]) > 1.2 * np.nanmedian(found["focal", "shift", "scale"])


def test_more_references_help():
    rng = np.random.default_rng(5)
    true = np.linspace(0.3, 4.7, 240)
    found = true * np.exp(rng.normal(0, 0.1, 240))
    found[:12] *= 30  # a middle value doesn't mind them, the largest would
    pairs = (None, None, true)
    one, five = (measure.by_references(found, pairs, count, 0.3, 4.8) for count in (1, 5))
    assert five < one < 0.2


def test_errors_are_put_down_to_the_right_place():
    z = box()
    wrong = np.where(z > np.percentile(z, 67), z * 1.2, z)
    found = measure.by_place(wrong, z)
    assert found["far"][0] == pytest.approx(0.2, abs=0.01) and found["near"][0] < 0.01


def test_points_hidden_in_the_other_photo_are_left_out():
    one, two = room(name="one"), room(np.where(np.arange(320) < 160, 1.0, box()).astype(np.float32), name="two")
    still = np.eye(3), np.zeros(3)
    first, second = together.shared(one, two, still, still)
    assert len(first) > 500 and (second[:, 1] >= 160).all()


def test_ranges_and_glass_are_counted_the_right_way_round():
    assert bench.with_range(5, np.arange(101)) == [5, 2.5, 97.5]
    rows = [{"where": np.array([0.0, 0.1, 0.2, 0.9]), "off glass": 0.1, "off clear": 0.02}] * 3
    assert bench.glass_table({"app": rows})["app"]["points put nearer to what is behind"] == [0.25, 0.25, 0.25]


def test_a_shift_can_be_borrowed_from_a_model_that_gives_metres(folder, tmp_path):
    (found, source, scene), = data.find_rooms(folder)
    out = tmp_path / "out"
    save(out, "app", raw=numbers(box(), 0.7))
    save(out, "metric3d", z=box() * 1.25)
    own, borrowed, no_length, alone = borrow.one_photo((found, source, scene, (out / "app/iBims-1/box.npz", "raw"), (out / "metric3d/iBims-1/box.npz", "z")))
    assert borrowed < 0.01 < own and alone < 0.01 and no_length == pytest.approx(0.25, abs=0.01)
