"""The ways to make a better room, on made-up rooms: known lengths, right angles, several photos, glass."""
import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from phong_3d import geometry, join, measure, steps, straight
from do_sau import glass  # after phong_3d, which finds it
from test_phong_3d import CENTRE, FOCAL, box, room


def test_the_middle_of_three_known_lengths_shrugs_off_a_bad_one():
    true = np.full(200, 1.0)
    found = true.copy()
    found[:40] = 1.5  # one length in five is badly wrong
    one, three = (np.nanmean(steps.lengths_known(found, true, n, 0.5, 2.5)[:, 40:]) for n in (1, 3))
    assert three < one / 1.5


def test_the_known_lengths_themselves_are_not_counted():
    true = np.linspace(0.6, 2.4, 50)
    off = steps.lengths_known(true * 2, true, 3, 0.5, 2.5)
    assert (np.isnan(off).sum(1) == 3).all() and np.nanmax(off) < 1e-9
    assert steps.lengths_known(true, true, 3, 5, 6) is None


def test_right_angles_undo_most_of_a_gentle_bend():
    z = box(turn=35)
    bent = z * np.exp(0.12 * np.log(z / np.median(z))).astype(np.float32)
    better = straight.straighten(bent, FOCAL, CENTRE)
    off = lambda q: np.median(np.abs(q / z / np.median(q / z) - 1))
    assert off(better) < 0.5 * off(bent)


def test_known_lengths_give_the_size_and_mend_the_bend():
    z = box(turn=35)
    bent = 0.8 * z * np.exp(0.12 * np.log(z / np.median(z))).astype(np.float32)
    pairs = measure.pick_lengths(room(z))
    some = np.flatnonzero(pairs[2] > 1)[::60][:5]
    ends = np.stack([pairs[0][some], pairs[1][some]], 1)
    off = lambda q: np.median(np.abs(q / z - 1))
    assert off(straight.from_lengths(bent, FOCAL, CENTRE, ends, pairs[2][some])) < 0.5 * off(bent * np.median(z / bent))
    assert np.allclose(straight.from_lengths(z * 3, FOCAL, CENTRE, ends[:1], pairs[2][some[:1]]), z, rtol=1e-3)


def test_a_right_room_is_left_as_it_is_and_a_single_wall_too():
    z = box(turn=35)
    assert np.allclose(straight.straighten(z, FOCAL, CENTRE), z, rtol=0.01)
    wall = np.full((240, 320), 3.0, np.float32)
    assert straight.numbers(wall, FOCAL, CENTRE)[1] == 0 and np.array_equal(straight.straighten(wall, FOCAL, CENTRE), wall)


def seen_from(turn, at, height=480, width=640, half=(2.0, 1.35, 3.0), focal=0.9):
    """A papered box from inside: photo and metres. `turn`: room from camera."""
    ray = geometry.points(np.ones((height, width)), (focal, focal)) @ turn.T
    with np.errstate(divide="ignore"):
        away = np.where(ray > 0, (np.array(half) - at) / ray, (-np.array(half) - at) / ray)
    side = away.argmin(-1)
    z = away.min(-1)
    p = at + ray * z[..., None]
    paper = cv2.GaussianBlur(np.random.default_rng(0).random((3, 512, 512)).astype(np.float32).transpose(1, 2, 0), (0, 0), 1.5)
    paper = (paper - paper.min()) / (paper.max() - paper.min()) * 255
    others = np.array([[1, 2], [0, 2], [0, 1]])[side]
    a, b = (np.take_along_axis(p, others[..., i : i + 1], -1)[..., 0] for i in (0, 1))
    a = a + 0.7 * np.take_along_axis(np.sign(p), side[..., None], -1)[..., 0]  # opposite walls get different paper
    photo = np.stack([cv2.remap(paper[..., i], (a * 80 % 511).astype(np.float32), (b * 80 % 511).astype(np.float32), cv2.INTER_LINEAR) for i in range(3)], -1)
    return np.take_along_axis(photo, side[..., None], -1)[..., 0].astype(np.uint8), z.astype(np.float32)


@pytest.fixture(scope="module")
def three():
    cameras = [(Rotation.from_euler("y", d, degrees=True).as_matrix(), np.array(at)) for d, at in ((20, (-0.6, 0, -1.5)), (30, (0.0, 0.1, -1.6)), (12, (0.5, -0.1, -1.4)))]
    return cameras, [seen_from(*camera) for camera in cameras]


def test_three_photos_find_their_places_and_get_one_size(three):
    cameras, seen = three
    wrong = [z * k * np.exp(np.tensordot(x, straight.terms(z), 1)).astype(np.float32) for (_, z), k, x in zip(seen, (0.8, 1.0, 1.3), ((0.06, 0, 0.08), (-0.05, 0.04, -0.1), (0, -0.05, 0.1)))]
    (joined,) = join.join([join.View(photo, z, (0.9, 0.9)) for (photo, _), z in zip(seen, wrong)])
    assert sorted(joined) == [0, 1, 2]
    sizes = [np.median(joined[i][2] / seen[i][1]) for i in range(3)]
    assert max(sizes) / min(sizes) < 1.05  # they were 1.6 apart; the rest is the bend of each photo, which stays
    (t0, a0), (t2, a2) = cameras[0], cameras[2]
    turn = joined[2][0] @ joined[0][0].T
    assert np.degrees(Rotation.from_matrix(turn @ (t2.T @ t0).T).magnitude()) < 2
    place = lambda i: -joined[i][0].T @ joined[i][1]
    assert np.linalg.norm(place(2) - place(0)) / np.mean(sizes) == pytest.approx(np.linalg.norm(a2 - a0), rel=0.1)


def test_photos_of_different_rooms_are_not_joined(three):
    photo, z = three[1][0]
    other = cv2.GaussianBlur(np.random.default_rng(5).integers(0, 255, photo.shape).astype(np.uint8), (0, 0), 2)
    assert join.join([join.View(photo, z, (0.9, 0.9)), join.View(other, z, (0.9, 0.9))]) == []


def test_two_groups_that_share_nothing_stay_two(three):
    (a, za), (b, zb), _ = three[1]
    c, d = (np.flipud(np.fliplr(255 - x)).copy() for x in (a, b))  # another room, as far as the looks of points go
    groups = join.join([join.View(p, z, (0.9, 0.9)) for p, z in ((a, za), (c, np.rot90(za, 2).copy()), (b, zb), (d, np.rot90(zb, 2).copy()))])
    assert sorted(map(sorted, groups)) == [[0, 2], [1, 3]]


def test_no_photo_and_one_photo_are_no_room(three):
    photo, z = three[1][0]
    assert join.join([]) == [] and join.join([join.View(photo, z, (0.9, 0.9))]) == []


def test_a_depth_with_holes_is_refused():
    with pytest.raises(ValueError):
        straight.straighten(np.zeros((240, 320), np.float32), FOCAL, CENTRE)
    holed = box()
    holed[0, 0] = np.nan
    with pytest.raises(ValueError):
        straight.from_lengths(holed, FOCAL, CENTRE, [[[9, 9], [99, 99]]], [1.0])
    with pytest.raises(ValueError):
        straight.from_lengths(box(), FOCAL, CENTRE, [], [])


def test_a_pane_goes_back_into_its_frame():
    z = np.full((240, 320), 2.0, np.float32)
    z[60:180, 100:220] = 5.0  # a window in a wall, and the garden behind it
    mask = z > 3
    assert np.allclose(glass.put_back(z, mask), 2.0, rtol=0.01)
    assert np.array_equal(glass.put_back(z, np.zeros_like(mask)), z)


def test_what_stands_before_the_glass_stays():
    z = np.full((240, 320), 2.0, np.float32)
    z[60:180, 100:220], z[100:140, 140:160] = 5.0, 1.2
    mended = glass.put_back(z, (z > 3) | (z < 1.5))
    assert np.allclose(mended[100:140, 140:160], 1.2)


def test_a_known_room_measures_right_after_all_steps():
    made = room(box(turn=35))
    pairs = measure.pick_lengths(made)
    found = measure.lengths(geometry.points(made.z, FOCAL, CENTRE), pairs)
    assert np.nanmax(steps.lengths_known(found, pairs[2], *steps.KNOWN["3"])) < 1e-6
