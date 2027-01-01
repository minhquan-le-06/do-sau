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
# low, high, spot, ground: as the page asks for them
CUTOUTS = {"behind": [0.3, 1, None, None], "between": [0.35, 0.8, [0.25, 0.5], None], "ground": [0, 1, [0.72, 0.5], [0.02, 0.2, 0.0]], "nothing": [0.5, 0.5, [0.1, 0.1], None],
           "painted": [0.3, 1, [0.5, 0.9], None, [[1, 0.06, 0.1, 0.1, 0.5, 0.3, 0.45, 0.02], [0, 0.03, 0.3, 0.2], [0, 0.1, 0.9, 1, 1, 0.8], [1, 0.01, 0.95, 0.9]]]}
FOCUSES = [0.1, 0.5, 0.9]  # on what is behind, in the middle, on what is in front


@pytest.fixture(scope="module", params=[(640, 427), (300, 451), (18, 600)], ids=["landscape", "portrait", "strip"])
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
    # A yard under a far sky, with a pillar on it; a face that fills the picture; and a head before a wall that leans a little.
    # The last two show no ground.
    y, x = (np.mgrid[0:200, 0:200].astype(np.float32) + 0.5) / 200
    yard = np.maximum(0.1 * x + 1.1 * y - 0.35, 0)
    yard[30:140, 90:130] = 0.7
    yard.tofile(folder / "yard")
    (0.9 - 1.5 * ((x - 0.5) ** 2 + (y - 0.5) ** 2)).tofile(folder / "face")
    backdrop = 0.1 * x + 0.16 * y
    backdrop[50:, 60:140] = 0.9
    backdrop.tofile(folder / "backdrop")
    np.asarray(photo.convert("RGBA")).tofile(folder / "photo")
    sizes = {"small": [90, 70], "photo": [width, height], "focuses": FOCUSES, "cutouts": CUTOUTS, "strength": 0.6, "short": 252}
    (folder / "sizes.json").write_text(json.dumps(sizes))
    depth = imaging.fit_to_photo(imaging.normalise(raw), photo)
    share = np.clip(depth * 4 - 1.2, 0, 1)  # soft at the edges, as at hair
    share.tofile(folder / "share")
    subprocess.run(["node", HERE / "draw_in_node.mjs", folder], check=True, timeout=120)

    def javascript(name, kind=np.uint8):
        array = np.fromfile(folder / name, kind)
        return array.reshape(height, width, 4)[..., :3].astype(int) if kind == np.uint8 else array.reshape(height, width)

    return photo, depth, javascript, folder, share


def test_model_sees_the_same_numbers(both):
    photo, _, _, folder, _ = both
    size = model.input_size(*photo.size, 252)
    ours = (np.asarray(photo.resize(size, Image.Resampling.BICUBIC), np.float32) / 255 - model.MEAN) / model.STD
    theirs = np.fromfile(folder / "input", np.float32).reshape(3, size[1], size[0]).transpose(1, 2, 0)
    assert np.abs(ours - theirs).max() < 0.02  # one step of a byte is 0.017


def test_same_depth_and_relief(both):
    _, depth, javascript, folder, _ = both
    assert np.abs(javascript("depth", np.float32) - depth).max() < 1e-3
    assert np.abs(javascript("relief", np.float32) - imaging.relief(depth)).max() < 2e-3
    saved = np.asarray(Image.open(folder / "depth16.png"))
    assert saved.max() == 65535 and np.abs(saved / 65535 - depth).max() < 1e-3


def test_same_cut_at_edges(both):
    _, depth, javascript, _, _ = both
    assert np.abs(javascript("cut", np.float32) - imaging.cut(depth)).max() < 2e-3


def test_same_settling_of_two_sizes(both):
    folder = both[3]
    ours = model.settle(np.fromfile(folder / "fine", np.float32).reshape(140, 180), np.fromfile(folder / "raw", np.float32).reshape(70, 90))
    assert np.abs(np.fromfile(folder / "settled", np.float32).reshape(140, 180) - ours).max() < 0.02


def test_same_distance_behind_the_farthest_point(both):
    folder = both[3]
    arrays = [np.fromfile(folder / name, np.float32) for name in ("raw", "fine", "twig")]
    assert json.loads((folder / "play.json").read_text())["beyonds"] == pytest.approx([imaging.beyond(a) for a in arrays], rel=1e-5)


def test_same_spread(both):
    folder = both[3]
    before, after = (np.fromfile(folder / name, np.float32) for name in ("twig", "spread"))
    assert after.max() > 0.99 and np.abs(after - imaging.spread(before)).max() < 1e-4 and np.abs(after - before).max() > 0.4


def test_first_guess_is_the_subject_in_the_middle(both):
    assert abs(json.loads((both[3] / "subject.json").read_text()) * 255 - 150) < 6


@pytest.mark.parametrize("palette", imaging.PALETTES)
def test_same_map(both, palette):
    _, depth, javascript, _, _ = both
    assert np.abs(javascript(f"map-{palette}") - imaging.draw_map(depth, palette)).max() <= 2


def test_same_contours(both):
    _, depth, javascript, _, _ = both
    difference = np.abs(javascript("map-lines") - imaging.draw_map(depth, "haido", 20))
    assert difference.mean() < 0.3 and (difference > 12).mean() < 0.002


@pytest.mark.parametrize("focus", FOCUSES)
def test_same_refocus(both, focus):
    photo, depth, javascript, _, share = both
    difference = np.abs(javascript(f"focus-{focus}") - imaging.refocus(photo, depth, share, focus, 0.6))
    assert difference.mean() < 0.5 and (difference > 12).mean() < 0.002


@pytest.mark.parametrize("name", CUTOUTS)
def test_same_cutout(both, name):
    photo, depth, _, folder, share = both
    ours = imaging.cutout(photo, depth, share, *CUTOUTS[name]).astype(int)
    theirs = np.fromfile(folder / f"cutout-{name}", np.uint8).reshape(ours.shape).astype(int)
    assert np.abs(ours - theirs)[..., 3].max() <= 2
    seen = ours[..., 3] > 8  # below this the colour hardly means anything
    assert np.abs(ours - theirs)[..., :3][seen].max(initial=0) <= 3
    for one in (ours, theirs):  # what was cut away is not in the file at all
        assert not one[one[..., 3] == 0].any() and (name == "all" or (one[..., 3] == 0).any())


def test_the_limit_behind_a_thing_lies_between_it_and_what_is_behind(both):
    found = json.loads((both[3] / "backs.json").read_text())
    assert 0.27 < found["backdrop"]["limit"] < 0.9  # a head before a leaning wall
    # A pillar on a yard: with the ground taken away, the pillar alone is left.
    yard = np.fromfile(both[3] / "yard", np.float32).reshape(200, 200)
    cover = imaging.cutout(Image.new("RGB", (200, 200)), yard, np.ones_like(yard), found["yard"]["limit"], 1, (0.5, 0.5), found["yard"]["plane"])[..., 3]
    pillar = np.zeros((200, 200), bool)
    pillar[30:125, 90:130] = True
    assert cover[pillar].mean() > 245 and cover[:, :80].max() == 0 and cover[150:].max() == 0


def test_same_palettes_and_limits():
    script = (STATIC / "imaging.js").read_text(encoding="utf-8")
    for name, stops in imaging.PALETTES.items():
        assert re.search(rf"{name}: (\[.*?\])", script)[1] == json.dumps(stops)
    engine = (STATIC / "engine.js").read_text(encoding="utf-8")
    assert f"GROUND = {imaging.GROUND};" in (STATIC / "pick.js").read_text(encoding="utf-8")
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


def test_a_stroke_keeps_its_way_with_fewer_points():
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    turn = np.linspace(0, 2 * np.pi, 400)
    ways = {
        "round": np.stack([0.5 + 0.3 * np.cos(turn), 0.5 + 0.3 * np.sin(turn)], 1),  # ends where it begins
        "corner": np.concatenate([np.linspace([0.1, 0.1], [0.9, 0.1], 200), np.linspace([0.9, 0.1], [0.9, 0.8], 200)]),
        "dot": np.array([[0.3, 0.6]]),
    }
    script = f"""import {{ withoutStraight }} from "{(STATIC / "pick.js").as_uri()}";
const ways = {json.dumps({name: way.ravel().tolist() for name, way in ways.items()})};
console.log(JSON.stringify(Object.fromEntries(Object.entries(ways).map(([name, way]) => [name, withoutStraight(way, 600, 400, 2.4)]))));"""
    fewer = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], check=True, capture_output=True, timeout=60).stdout)
    assert [len(fewer[name]) // 2 for name in ("corner", "dot")] == [3, 1] and len(fewer["round"]) // 2 < 40
    for name, way in ways.items():
        both_ways = (way.ravel().tolist(), fewer[name])
        for one, other in (both_ways, both_ways[::-1]):  # neither reaches further than the 2.4 points that are allowed beyond the other
            assert (imaging._painted((400, 600), 24 / 600, one) <= imaging._painted((400, 600), 26.5 / 600, other) + 1e-6).all(), name


PACE = """
import { Pace } from "%s";
// A screen that turns 60 times a second. drawing(turn) says whether something is drawn; a drawing makes the next turn late by `takes`.
const run = (pace, turns, takes, drawing = () => true) => {
  for (let i = 0, late = 0; i < turns; i++) {
    pace.now = (pace.now ?? 0) + Math.max(16.7, late);
    pace.turn(pace.now, drawing(i));
    late = drawing(i) ? (typeof takes === "number" ? takes : takes(pace)) : 0;
  }
  return pace.size;
};
const quick = new Pace();
const hidden = [1, 2, 3, 4, 5, 6].map(() => ((quick.now += 5000), run(quick, 1200, 10)));
// Wheel, keys and a slow mouse on a fast computer: one or two drawings, then nothing for a while.
const byHand = [2, 3, 4, 6, 9, 18].flatMap((gap) => [run(quick, 6000, 10, (i) => i %% gap === 0), run(quick, 6000, 10, (i) => i %% (gap + 1) < 2)]);
const slow = new Pace(), heavy = run(slow, 200, 70), recovered = run(slow, 60 * 60, 10);
const tired = new Pace();
for (let i = 0; i < 20; i++) run(tired, 200, 70), run(tired, 600, 10);
const afterMany = run(tired, 60 * 60, 10);
const edge = new Pace();
const crawl = run(new Pace(), 8, 400); // three seconds of it
let changes = 0, size = 1;
run(edge, 60 * 600, (pace) => (pace.size !== size && ((size = pace.size), changes++), pace.size > 0.7 ? 70 : 10));
console.log(JSON.stringify({ crawl, hidden, byHand, patience: quick.patience, heavy, recovered, afterMany, changes }));
"""


def test_the_toys_are_drawn_as_large_as_the_computer_can():
    if not shutil.which("node"):
        pytest.skip("Node.js is not installed")
    script = PACE % (STATIC / "toys.js").as_uri()
    found = json.loads(subprocess.run(["node", "--input-type=module", "-e", script], check=True, capture_output=True, timeout=60).stdout)
    assert found["hidden"] == [1] * 6  # a hidden window is not a slow computer
    assert found["byHand"] == [1] * 12 and found["patience"] == 1000  # nor is a person who takes their time
    assert found["heavy"] == 0.4
    assert found["crawl"] <= 0.55  # when every drawing holds up the page, it doesn't take long to notice
    assert found["recovered"] == 1  # a minute after a busy spell
    assert found["afterMany"] == 1  # also after twenty of them
    assert found["changes"] < 60  # in ten minutes at the edge of what the computer can do


def test_the_toys_find_the_ground_and_a_place_for_writing(both):
    found = json.loads((both[3] / "play.json").read_text())
    assert found["yard"] == pytest.approx([0.1, 1.1, -0.35], abs=0.02)  # the pillar and the sky don't bend it
    assert found["face"] is None and found["backdrop"] is None
    assert 0.15 < found["hiding"]["y"] < 0.7  # where the pillar is
    assert 0.35 < found["hiding"]["depth"] < 0.7  # behind the pillar, in front of the yard and the sky


def test_fog_begins_among_the_things_and_not_at_the_sky(both):
    slope, wide_sky, only_sky = json.loads((both[3] / "play.json").read_text())["fogs"]
    assert abs(slope - 0.6) < 0.01  # three fifths of the photo
    assert 0.35 < wide_sky < 0.5
    assert only_sky == 0


def test_the_air_has_the_colour_of_what_is_far_away(both):
    found = json.loads((both[3] / "play.json").read_text())
    (day, night), (nearest, farthest) = found["air"], found["distances"]
    assert day[2] > day[0] * 1.1 and 0.3 < day[1] < 0.8  # bluish and bright, like the sky
    assert max(night) < min(day) / 2  # dark at night, though never black
    assert nearest < 1.4 and farthest == pytest.approx(20)  # 1 / (depth + 0.05)
